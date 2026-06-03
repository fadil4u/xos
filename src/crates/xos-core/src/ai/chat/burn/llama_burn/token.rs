use tokenizers::Tokenizer;

pub struct LlamaTokenizer {
    inner: Tokenizer,
    pub eos_ids: Vec<u32>,
}

impl LlamaTokenizer {
    pub fn from_file(path: &str) -> Result<Self, String> {
        let inner =
            Tokenizer::from_file(path).map_err(|e| format!("tokenizer load '{path}': {e}"))?;
        // Collect known EOS tokens — stop on any of these during generation.
        let eos_ids = ["<|eot_id|>", "<|end_of_text|>", "</s>"]
            .iter()
            .filter_map(|t| inner.token_to_id(t))
            .collect();
        Ok(Self { inner, eos_ids })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| format!("encode: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Decode a single token ID to its string representation.
    pub fn decode_single(&self, id: u32) -> Result<String, String> {
        self.inner
            .decode(&[id], false)
            .map_err(|e| format!("decode: {e}"))
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
    }
}
