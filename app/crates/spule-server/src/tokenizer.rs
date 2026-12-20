// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! Text tokenizer backed by a Hugging Face `tokenizer.json`.
//!
//! Besides plain encode/decode this keeps the table of special (control)
//! tokens. The prompt builder uses it to keep user-provided text from turning
//! into control tokens, and the output parser uses it to recognise reasoning
//! and tool-call markers.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use tokenizers::Tokenizer;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerError(pub String);

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tokenizer: {}", self.0)
    }
}

impl std::error::Error for TokenizerError {}

fn tok_err(e: impl fmt::Display) -> TokenizerError {
    TokenizerError(e.to_string())
}

/// The special (control) tokens of a vocabulary.
#[derive(Debug, Default)]
pub struct SpecialTokens {
    by_id: HashMap<u32, String>,
    by_text: HashMap<String, u32>,
    /// Distinct literal lengths in bytes, longest first.
    lengths: Vec<usize>,
    /// First bytes that can start a literal.
    first_bytes: HashSet<u8>,
    /// Proper prefixes and suffixes of the literals: text that could complete a
    /// literal together with neighbouring text.
    prefixes: HashSet<String>,
    suffixes: HashSet<String>,
}

impl SpecialTokens {
    pub fn new(pairs: impl IntoIterator<Item = (u32, String)>) -> Self {
        let mut out = Self::default();
        for (id, text) in pairs {
            if text.is_empty() {
                continue;
            }
            out.first_bytes.insert(text.as_bytes()[0]);
            for (i, _) in text.char_indices().skip(1) {
                out.prefixes.insert(text[..i].to_string());
                out.suffixes.insert(text[i..].to_string());
            }
            out.by_text.insert(text.clone(), id);
            out.by_id.insert(id, text);
        }
        let lengths: HashSet<usize> = out.by_text.keys().map(String::len).collect();
        out.lengths = lengths.into_iter().collect();
        out.lengths.sort_unstable_by(|a, b| b.cmp(a));
        out
    }

    pub fn id(&self, text: &str) -> Option<u32> {
        self.by_text.get(text).copied()
    }

    pub fn text(&self, id: u32) -> Option<&str> {
        self.by_id.get(&id).map(String::as_str)
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.by_id.contains_key(&id)
    }

    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    /// Byte ranges of special-token literals in `s`, leftmost-longest and non-overlapping.
    pub fn find_literals(&self, s: &str) -> Vec<(usize, usize)> {
        let bytes = s.as_bytes();
        let mut found = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            if self.first_bytes.contains(&bytes[i]) {
                let hit = self.lengths.iter().find_map(|&len| {
                    let candidate = s.get(i..i.checked_add(len)?)?;
                    self.by_text.contains_key(candidate).then_some(len)
                });
                if let Some(len) = hit {
                    found.push((i, i + len));
                    i += len;
                    continue;
                }
            }
            i += 1;
        }
        found
    }

    /// True if `s` contains the literal text of any special token.
    pub fn contains_literal(&self, s: &str) -> bool {
        !self.find_literals(s).is_empty()
    }

    /// True if `s` could form a literal together with text around it: it ends with
    /// the beginning of a literal or starts with the end of one (e.g. `"Hi[/IN"`
    /// followed by `"ST]"`).
    pub fn touches_literal(&self, s: &str) -> bool {
        let longest = self.lengths.first().copied().unwrap_or(0);
        let ends_with_prefix = s
            .char_indices()
            .rev()
            .take_while(|(i, _)| s.len() - i < longest)
            .any(|(i, _)| self.prefixes.contains(&s[i..]));
        let starts_with_suffix = s
            .char_indices()
            .map(|(i, c)| i + c.len_utf8())
            .take_while(|end| *end < longest)
            .any(|end| self.suffixes.contains(&s[..end]));
        ends_with_prefix || starts_with_suffix
    }

    /// Rewrites special-token literals inside serialized JSON so they stay plain text.
    ///
    /// The first character of each literal is replaced by its `\uXXXX` escape. A JSON
    /// parser decodes that to the same string, but the tokenizer no longer sees the
    /// literal. Special tokens consist of characters that cannot occur in JSON syntax
    /// outside strings, so every hit lies inside a string.
    pub fn escape_literals_in_json(&self, json: &str) -> String {
        let hits = self.find_literals(json);
        if hits.is_empty() {
            return json.to_string();
        }
        let mut out = String::with_capacity(json.len() + hits.len() * 6);
        let mut last = 0;
        for (start, end) in hits {
            out.push_str(&json[last..start]);
            let literal = &json[start..end];
            let mut chars = literal.chars();
            if let Some(first) = chars.next() {
                let mut units = [0u16; 2];
                for unit in first.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
                out.push_str(chars.as_str());
            }
            last = end;
        }
        out.push_str(&json[last..]);
        out
    }
}

/// A Hugging Face tokenizer plus its special-token table.
pub struct TextTokenizer {
    inner: Tokenizer,
    /// Same tokenizer, but special-token literals in the input stay plain text.
    literal: OnceLock<Tokenizer>,
    specials: Arc<SpecialTokens>,
    max_token_bytes: OnceLock<usize>,
}

impl fmt::Debug for TextTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextTokenizer")
            .field("vocab_size", &self.vocab_size())
            .field("special_tokens", &self.specials.len())
            .finish()
    }
}

impl TextTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, TokenizerError> {
        let inner = Tokenizer::from_file(path)
            .map_err(|e| TokenizerError(format!("{}: {e}", path.display())))?;
        Ok(Self::from_tokenizer(inner))
    }

    pub fn from_json(json: &str) -> Result<Self, TokenizerError> {
        let inner: Tokenizer = json.parse().map_err(tok_err)?;
        Ok(Self::from_tokenizer(inner))
    }

    fn from_tokenizer(inner: Tokenizer) -> Self {
        let specials = SpecialTokens::new(
            inner
                .get_added_tokens_decoder()
                .into_iter()
                .filter(|(_, token)| token.special)
                .map(|(id, token)| (id, token.content)),
        );
        Self {
            inner,
            literal: OnceLock::new(),
            specials: Arc::new(specials),
            max_token_bytes: OnceLock::new(),
        }
    }

    /// Bytes of the longest vocabulary entry. Text of `n` tokens has at most `n`
    /// times that many bytes (vocabulary strings are never shorter than the text
    /// they stand for), so longer text cannot fit `n` tokens.
    pub fn max_token_bytes(&self) -> usize {
        *self.max_token_bytes.get_or_init(|| {
            self.inner
                .get_vocab(true)
                .keys()
                .map(String::len)
                .max()
                .unwrap_or(1)
                .max(1)
        })
    }

    pub fn specials(&self) -> &Arc<SpecialTokens> {
        &self.specials
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Encodes rendered template text: special-token literals become control tokens.
    /// No post-processor runs, because the template already emits the BOS token.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let enc = self.inner.encode_fast(text, false).map_err(tok_err)?;
        Ok(enc.get_ids().to_vec())
    }

    /// Encodes untrusted text: special-token literals are tokenized as plain text.
    pub fn encode_literal(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let literal = self.literal.get_or_init(|| {
            let mut t = self.inner.clone();
            t.set_encode_special_tokens(true);
            t
        });
        let enc = literal.encode_fast(text, false).map_err(tok_err)?;
        Ok(enc.get_ids().to_vec())
    }

    /// Decodes token ids to text; special tokens are dropped.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.inner.decode(ids, true).map_err(tok_err)
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    //! A byte-level toy vocabulary for tests that must not depend on model files.

    use super::TextTokenizer;

    /// Special tokens of the toy vocabulary, in id order starting at 0.
    pub const TOY_SPECIALS: &[&str] = &[
        "<unk>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[TOOL_CALLS]",
        "[IMG]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[ARGS]",
        "[CALL_ID]",
        "[THINK]",
        "[/THINK]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[IMG_BREAK]",
        "[IMG_END]",
    ];

    /// Builds a byte-level BPE tokenizer without merges: every byte of normal text is
    /// one token (ids from `TOY_SPECIALS.len()`), so decode(encode(x)) == x exactly.
    pub fn toy_tokenizer() -> TextTokenizer {
        toy_tokenizer_with_merges(&[])
    }

    /// The toy vocabulary plus BPE merges of printable ASCII pairs, whose tokens get
    /// the ids after the byte tokens (so text without the pairs encodes as before).
    pub fn toy_tokenizer_with_merges(merges: &[(&str, &str)]) -> TextTokenizer {
        let base = TOY_SPECIALS.len() as u32;
        let alphabet = byte_level_alphabet();
        let mut vocab = serde_json::Map::new();
        for (i, s) in TOY_SPECIALS.iter().enumerate() {
            vocab.insert((*s).to_string(), serde_json::json!(i));
        }
        for (i, ch) in alphabet.iter().enumerate() {
            vocab.insert(ch.to_string(), serde_json::json!(base + i as u32));
        }
        for (i, (a, b)) in merges.iter().enumerate() {
            let id = base + alphabet.len() as u32 + i as u32;
            vocab.insert(format!("{a}{b}"), serde_json::json!(id));
        }
        let merges: Vec<String> = merges.iter().map(|(a, b)| format!("{a} {b}")).collect();
        let added: Vec<serde_json::Value> = TOY_SPECIALS
            .iter()
            .enumerate()
            .map(|(i, s)| {
                serde_json::json!({
                    "id": i, "content": s, "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": false, "special": true
                })
            })
            .collect();
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "model": {
                "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                "ignore_merges": false, "vocab": vocab, "merges": merges
            }
        });
        TextTokenizer::from_json(&json.to_string()).expect("toy tokenizer")
    }

    /// GPT-2 byte-to-unicode table, in byte order.
    fn byte_level_alphabet() -> Vec<char> {
        let mut printable: Vec<u32> = (b'!' as u32..=b'~' as u32)
            .chain(0xA1..=0xAC)
            .chain(0xAE..=0xFF)
            .collect();
        let mut chars: Vec<u32> = printable.clone();
        let mut extra = 0;
        for b in 0..256u32 {
            if !printable.contains(&b) {
                printable.push(b);
                chars.push(256 + extra);
                extra += 1;
            }
        }
        let mut table: Vec<(u32, u32)> = printable.into_iter().zip(chars).collect();
        table.sort_by_key(|(byte, _)| *byte);
        table
            .into_iter()
            .map(|(_, c)| char::from_u32(c).expect("valid char"))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{toy_tokenizer, TOY_SPECIALS};
    use super::*;

    #[test]
    fn toy_tokenizer_round_trips_bytes() {
        let tok = toy_tokenizer();
        let text = "Hallo Wörld! 😀\n\ttabs";
        let ids = tok.encode(text).unwrap();
        assert_eq!(ids.len(), text.len());
        assert_eq!(tok.decode(&ids).unwrap(), text);
    }

    #[test]
    fn specials_are_parsed_or_kept_literal() {
        let tok = toy_tokenizer();
        let inst = TOY_SPECIALS.iter().position(|s| *s == "[INST]").unwrap() as u32;
        let ids = tok.encode("[INST]hi[/INST]").unwrap();
        assert_eq!(ids[0], inst);
        assert_eq!(ids.len(), 4);
        let literal = tok.encode_literal("[INST]hi").unwrap();
        assert_eq!(literal.len(), "[INST]hi".len());
        assert!(literal.iter().all(|id| !tok.specials().is_special(*id)));
    }

    #[test]
    fn literal_search_is_leftmost_longest() {
        let sp = SpecialTokens::new([(1, "[A]".into()), (2, "[AB]".into()), (3, "<s>".into())]);
        assert_eq!(sp.find_literals("x[AB]y[A]<s>"), vec![(1, 5), (6, 9), (9, 12)]);
        assert!(!sp.contains_literal("[ABC] <x>"));
        assert_eq!(sp.escape_literals_in_json(r#"{"a": "[A] and <s>"}"#), r#"{"a": "\u005bA] and \u003cs>"}"#);
    }
}
