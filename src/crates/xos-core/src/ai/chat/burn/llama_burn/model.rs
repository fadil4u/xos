use burn::{
    config::Config,
    module::{Module, Param},
    nn::{Embedding, EmbeddingConfig, Linear, LinearConfig},
    tensor::{
        activation::softmax,
        backend::Backend,
        Int, Tensor, TensorData,
    },
};

// ── config ────────────────────────────────────────────────────────────────────

#[derive(Config, Debug)]
pub struct LlamaConfig {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub max_seq_len: usize,
    pub rope_theta: f64,
}

impl LlamaConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_dim / self.n_heads
    }

    pub fn init<B: Backend>(&self, device: &B::Device) -> LlamaModel<B> {
        let layers = (0..self.n_layers)
            .map(|_| LlamaLayer::new(self, device))
            .collect();
        LlamaModel {
            embed: EmbeddingConfig::new(self.vocab_size, self.hidden_dim).init(device),
            layers,
            norm: RmsNorm::new(self.hidden_dim, device),
            output: LinearConfig::new(self.hidden_dim, self.vocab_size)
                .with_bias(false)
                .init(device),
        }
    }
}

// ── KV cache (not a Module — runtime state only) ──────────────────────────────

pub struct KvCache<B: Backend> {
    pub k: Tensor<B, 4>, // [1, n_kv_heads, seq_len, head_dim]
    pub v: Tensor<B, 4>,
}

// ── RmsNorm ───────────────────────────────────────────────────────────────────

#[derive(Module, Debug)]
pub struct RmsNorm<B: Backend> {
    weight: Param<Tensor<B, 1>>,
}

impl<B: Backend> RmsNorm<B> {
    pub fn new(dim: usize, device: &B::Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::ones([dim], device)),
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [_, _, d] = x.dims();
        let rms = x
            .clone()
            .powf_scalar(2.0_f32)
            .mean_dim(2)
            .add_scalar(1e-5_f32)
            .sqrt();
        let x_norm = x / rms;
        let w = self.weight.val().reshape([1, 1, d]);
        x_norm * w
    }
}

// ── Attention ─────────────────────────────────────────────────────────────────

#[derive(Module, Debug)]
pub struct LlamaAttention<B: Backend> {
    wq: Linear<B>,
    wk: Linear<B>,
    wv: Linear<B>,
    wo: Linear<B>,
}

impl<B: Backend> LlamaAttention<B> {
    pub fn new(cfg: &LlamaConfig, device: &B::Device) -> Self {
        let hd = cfg.head_dim();
        Self {
            wq: LinearConfig::new(cfg.hidden_dim, cfg.n_heads * hd)
                .with_bias(false)
                .init(device),
            wk: LinearConfig::new(cfg.hidden_dim, cfg.n_kv_heads * hd)
                .with_bias(false)
                .init(device),
            wv: LinearConfig::new(cfg.hidden_dim, cfg.n_kv_heads * hd)
                .with_bias(false)
                .init(device),
            wo: LinearConfig::new(cfg.n_heads * hd, cfg.hidden_dim)
                .with_bias(false)
                .init(device),
        }
    }

    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        cos: Tensor<B, 2>,
        sin: Tensor<B, 2>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        cache: Option<KvCache<B>>,
        mask: Option<Tensor<B, 2>>,
    ) -> (Tensor<B, 3>, KvCache<B>) {
        let [b, s, _] = x.dims();

        let q = self.wq.forward(x.clone()).reshape([b, s, n_heads, head_dim]).swap_dims(1, 2);
        let k = self.wk.forward(x.clone()).reshape([b, s, n_kv_heads, head_dim]).swap_dims(1, 2);
        let v = self.wv.forward(x).reshape([b, s, n_kv_heads, head_dim]).swap_dims(1, 2);

        let q = apply_rope(q, cos.clone(), sin.clone());
        let k = apply_rope(k, cos, sin);

        let (k, v) = if let Some(c) = cache {
            (Tensor::cat(vec![c.k, k], 2), Tensor::cat(vec![c.v, v], 2))
        } else {
            (k, v)
        };

        let new_cache = KvCache { k: k.clone(), v: v.clone() };

        let k = repeat_kv(k, n_heads / n_kv_heads);
        let v = repeat_kv(v, n_heads / n_kv_heads);

        let [_, _, s_kv, _] = k.dims();
        let scale = (head_dim as f32).sqrt();
        let scores = q.matmul(k.swap_dims(2, 3)).div_scalar(scale);

        let scores = if let Some(m) = mask {
            scores + m.reshape([1, 1, s, s_kv])
        } else {
            scores
        };

        let attn = softmax(scores, 3);
        let out = attn.matmul(v);
        let out = out.swap_dims(1, 2).reshape([b, s, n_heads * head_dim]);
        let out = self.wo.forward(out);
        (out, new_cache)
    }
}

// ── Feed-forward (SwiGLU) ─────────────────────────────────────────────────────

#[derive(Module, Debug)]
pub struct LlamaFeedForward<B: Backend> {
    w1: Linear<B>,
    w2: Linear<B>,
    w3: Linear<B>,
}

impl<B: Backend> LlamaFeedForward<B> {
    pub fn new(cfg: &LlamaConfig, device: &B::Device) -> Self {
        Self {
            w1: LinearConfig::new(cfg.hidden_dim, cfg.intermediate_dim)
                .with_bias(false)
                .init(device),
            w2: LinearConfig::new(cfg.intermediate_dim, cfg.hidden_dim)
                .with_bias(false)
                .init(device),
            w3: LinearConfig::new(cfg.hidden_dim, cfg.intermediate_dim)
                .with_bias(false)
                .init(device),
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let gate = silu(self.w1.forward(x.clone()));
        let up = self.w3.forward(x);
        self.w2.forward(gate * up)
    }
}

// ── Transformer layer ─────────────────────────────────────────────────────────

#[derive(Module, Debug)]
pub struct LlamaLayer<B: Backend> {
    attention_norm: RmsNorm<B>,
    attention: LlamaAttention<B>,
    ffn_norm: RmsNorm<B>,
    feed_forward: LlamaFeedForward<B>,
}

impl<B: Backend> LlamaLayer<B> {
    pub fn new(cfg: &LlamaConfig, device: &B::Device) -> Self {
        Self {
            attention_norm: RmsNorm::new(cfg.hidden_dim, device),
            attention: LlamaAttention::new(cfg, device),
            ffn_norm: RmsNorm::new(cfg.hidden_dim, device),
            feed_forward: LlamaFeedForward::new(cfg, device),
        }
    }

    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        cos: Tensor<B, 2>,
        sin: Tensor<B, 2>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        cache: Option<KvCache<B>>,
        mask: Option<Tensor<B, 2>>,
    ) -> (Tensor<B, 3>, KvCache<B>) {
        let normed = self.attention_norm.forward(x.clone());
        let (attn_out, kv) =
            self.attention
                .forward(normed, cos, sin, n_heads, n_kv_heads, head_dim, cache, mask);
        let x = x + attn_out;
        let x = x.clone() + self.feed_forward.forward(self.ffn_norm.forward(x));
        (x, kv)
    }
}

// ── Full model ────────────────────────────────────────────────────────────────

#[derive(Module, Debug)]
pub struct LlamaModel<B: Backend> {
    pub embed: Embedding<B>,
    pub layers: Vec<LlamaLayer<B>>,
    pub norm: RmsNorm<B>,
    pub output: Linear<B>,
}

impl<B: Backend> LlamaModel<B> {
    pub fn device(&self) -> B::Device {
        self.embed.devices()[0].clone()
    }

    pub fn forward(
        &self,
        cfg: &LlamaConfig,
        tokens: Tensor<B, 2, Int>,
        caches: Option<Vec<KvCache<B>>>,
        cos: Tensor<B, 2>,
        sin: Tensor<B, 2>,
    ) -> (Tensor<B, 3>, Vec<KvCache<B>>) {
        let [b, s] = tokens.dims();
        let device = self.device();
        let mask = if s > 1 { Some(causal_mask::<B>(s, &device)) } else { None };

        let mut x = self.embed.forward(tokens);
        let mut new_caches: Vec<KvCache<B>> = Vec::with_capacity(self.layers.len());

        for (i, layer) in self.layers.iter().enumerate() {
            let cache = caches.as_ref().and_then(|cs| {
                cs.get(i).map(|c| KvCache { k: c.k.clone(), v: c.v.clone() })
            });
            let (out, kv) = layer.forward(
                x,
                cos.clone(),
                sin.clone(),
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim(),
                cache,
                mask.clone(),
            );
            x = out;
            new_caches.push(kv);
        }

        let x = self.norm.forward(x);
        let logits = self.output.forward(x);
        (logits, new_caches)
    }
}

// ── RoPE helpers ──────────────────────────────────────────────────────────────

pub fn precompute_rope<B: Backend>(
    head_dim: usize,
    max_seq_len: usize,
    theta: f64,
    device: &B::Device,
) -> (Tensor<B, 2>, Tensor<B, 2>) {
    let half = head_dim / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|i| 1.0_f32 / (theta as f32).powf(2.0 * i as f32 / head_dim as f32))
        .collect();
    let positions: Vec<f32> = (0..max_seq_len).map(|i| i as f32).collect();
    let pos =
        Tensor::<B, 2>::from_data(TensorData::new(positions, [max_seq_len, 1]), device);
    let freq_t =
        Tensor::<B, 2>::from_data(TensorData::new(freqs, [1, half]), device);
    let table = pos.matmul(freq_t); // [max_seq_len, half]
    let cos = Tensor::cat(vec![table.clone().cos(), table.clone().cos()], 1);
    let sin = Tensor::cat(vec![table.clone().sin(), table.sin()], 1);
    (cos, sin)
}

fn apply_rope<B: Backend>(
    x: Tensor<B, 4>,
    cos: Tensor<B, 2>,
    sin: Tensor<B, 2>,
) -> Tensor<B, 4> {
    let [b, h, s, d] = x.dims();
    let cos = cos.reshape([1, 1, s, d]);
    let sin = sin.reshape([1, 1, s, d]);
    let half = d / 2;
    let x1 = x.clone().slice([0..b, 0..h, 0..s, 0..half]);
    let x2 = x.clone().slice([0..b, 0..h, 0..s, half..d]);
    let x_rot = Tensor::cat(vec![x2.neg(), x1], 3);
    x.clone() * cos + x_rot * sin
}

fn repeat_kv<B: Backend>(x: Tensor<B, 4>, n_rep: usize) -> Tensor<B, 4> {
    if n_rep == 1 {
        return x;
    }
    let [b, nkv, s, d] = x.dims();
    let mut out = Vec::with_capacity(nkv * n_rep);
    for i in 0..nkv {
        let head = x.clone().slice([0..b, i..i + 1, 0..s, 0..d]);
        for _ in 0..n_rep {
            out.push(head.clone());
        }
    }
    Tensor::cat(out, 1)
}

fn causal_mask<B: Backend>(seq_len: usize, device: &B::Device) -> Tensor<B, 2> {
    let neg_inf = f32::NEG_INFINITY;
    let mut data = vec![0.0f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            data[i * seq_len + j] = neg_inf;
        }
    }
    Tensor::from_data(TensorData::new(data, [seq_len, seq_len]), device)
}

fn silu<B: Backend>(x: Tensor<B, 3>) -> Tensor<B, 3> {
    use burn::tensor::activation::sigmoid;
    x.clone() * sigmoid(x)
}
