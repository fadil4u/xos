use std::sync::mpsc::SyncSender;

use burn::tensor::{backend::Backend, ElementConversion, Int, Tensor, TensorData};

use super::model::{KvCache, LlamaConfig, LlamaModel};
use super::token::LlamaTokenizer;

const DEFAULT_MAX_NEW_TOKENS: usize = 512;

/// Blocking generation — runs the full decode loop and returns the complete reply.
pub fn generate<B: Backend>(
    model: &LlamaModel<B>,
    config: &LlamaConfig,
    rope_cos: &Tensor<B, 2>,
    rope_sin: &Tensor<B, 2>,
    tokenizer: &LlamaTokenizer,
    prompt: &str,
) -> Result<String, String> {
    let mut result = String::new();
    run_decode(model, config, rope_cos, rope_sin, tokenizer, prompt, |token| {
        result.push_str(&token);
    })?;
    Ok(result)
}

/// Streaming generation — sends each decoded token via `token_tx`.
/// Sends `None` when generation is complete or on EOS.
pub fn generate_streaming<B: Backend>(
    model: &LlamaModel<B>,
    config: &LlamaConfig,
    rope_cos: &Tensor<B, 2>,
    rope_sin: &Tensor<B, 2>,
    tokenizer: &LlamaTokenizer,
    prompt: &str,
    token_tx: SyncSender<Option<String>>,
) -> Result<(), String> {
    run_decode(model, config, rope_cos, rope_sin, tokenizer, prompt, |token| {
        let _ = token_tx.send(Some(token));
    })?;
    let _ = token_tx.send(None);
    Ok(())
}

// ── shared decode loop ────────────────────────────────────────────────────────

fn run_decode<B: Backend>(
    model: &LlamaModel<B>,
    config: &LlamaConfig,
    rope_cos: &Tensor<B, 2>,
    rope_sin: &Tensor<B, 2>,
    tokenizer: &LlamaTokenizer,
    prompt: &str,
    mut on_token: impl FnMut(String),
) -> Result<(), String> {
    let device = model.device();
    let head_dim = config.head_dim();

    // Tokenize prompt
    let input_ids = tokenizer.encode(prompt)?;
    if input_ids.is_empty() {
        return Ok(());
    }
    let prompt_len = input_ids.len();

    // Prefill: forward all prompt tokens at once
    let tokens = int_tensor_from_ids(&input_ids, [1, prompt_len], &device);
    let cos = slice_rope(rope_cos, 0, prompt_len, head_dim);
    let sin = slice_rope(rope_sin, 0, prompt_len, head_dim);
    let (logits, mut caches) = model.forward(config, tokens, None, cos, sin);

    // Sample from last position
    let mut next_id = greedy_last(logits, prompt_len)?;
    let mut pos = prompt_len;

    // Decode loop
    for _ in 0..DEFAULT_MAX_NEW_TOKENS {
        if tokenizer.is_eos(next_id) {
            break;
        }
        let token_str = tokenizer.decode_single(next_id)?;
        on_token(token_str);

        let token = int_tensor_from_ids(&[next_id], [1, 1], &device);
        let cos = slice_rope(rope_cos, pos, 1, head_dim);
        let sin = slice_rope(rope_sin, pos, 1, head_dim);
        let (logits, new_caches) = model.forward(config, token, Some(caches), cos, sin);
        caches = new_caches;
        next_id = greedy_last(logits, 1)?;
        pos += 1;
    }
    Ok(())
}

// ── helpers ───────────────────────────────────────────────────────────────────

fn int_tensor_from_ids<B: Backend>(
    ids: &[u32],
    shape: [usize; 2],
    device: &B::Device,
) -> Tensor<B, 2, Int> {
    let data: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
    Tensor::from_ints(TensorData::new(data, shape), device)
}

fn slice_rope<B: Backend>(
    table: &Tensor<B, 2>,
    start: usize,
    len: usize,
    head_dim: usize,
) -> Tensor<B, 2> {
    table.clone().slice([start..start + len, 0..head_dim])
}

fn greedy_last<B: Backend>(
    logits: Tensor<B, 3>, // [1, seq_len, vocab_size]
    seq_len: usize,
) -> Result<u32, String> {
    let [_, _, vocab] = logits.dims();
    let last = logits
        .slice([0..1, (seq_len - 1)..seq_len, 0..vocab])
        .reshape([vocab]);
    Ok(last.argmax(0).into_scalar().elem::<u32>())
}
