// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! Serving-related files of a Hugging Face model directory.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde_json::Value as Json;

use crate::backend::SamplingParams;
use crate::prompt::PromptBuilder;
use crate::template::ChatTemplate;
use crate::tokenizer::TextTokenizer;

/// Everything the server needs from a model directory besides the weights.
pub struct ServingFiles {
    pub tokenizer: Arc<TextTokenizer>,
    pub prompts: PromptBuilder,
    pub defaults: SamplingParams,
    pub eos: Vec<u32>,
    pub name: String,
    /// Problems that do not stop the server but change its behaviour.
    pub warnings: Vec<String>,
}

impl std::fmt::Debug for ServingFiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServingFiles")
            .field("name", &self.name)
            .field("eos", &self.eos)
            .field("defaults", &self.defaults)
            .finish_non_exhaustive()
    }
}

/// Loads tokenizer, chat template and generation defaults of `dir`.
pub fn load_serving_files(dir: &Path) -> Result<ServingFiles, String> {
    let tokenizer = Arc::new(TextTokenizer::from_file(&dir.join("tokenizer.json")).map_err(|e| e.to_string())?);
    // Computed once here, not on the first request.
    tokenizer.max_token_bytes();
    let template = ChatTemplate::from_model_dir(dir, Some(Arc::clone(tokenizer.specials())))
        .map_err(|e| e.to_string())?;
    let eos = eos_token_ids(dir, &tokenizer, &template);
    if eos.is_empty() {
        return Err(format!(
            "{}: no end-of-sequence token (eos_token in tokenizer_config.json or eos_token_id in generation_config.json)",
            dir.display()
        ));
    }
    let mut warnings = Vec::new();
    if !dir.join("tokenizer_config.json").is_file() {
        warnings.push(format!(
            "{}: no tokenizer_config.json, so the chat template gets no special-token names",
            dir.display()
        ));
    }
    if template.global_str("bos_token").is_none() {
        warnings.push("no bos_token in tokenizer_config.json: prompts start without one".into());
    }
    let (defaults, problems) = read_generation_defaults(dir);
    warnings.extend(problems);
    Ok(ServingFiles {
        defaults,
        name: default_model_name(dir),
        prompts: PromptBuilder::new(template, Arc::clone(&tokenizer)),
        tokenizer,
        eos,
        warnings,
    })
}

/// Sampling defaults from `generation_config.json`, used for fields a request leaves out.
pub fn generation_defaults(dir: &Path) -> SamplingParams {
    read_generation_defaults(dir).0
}

/// Like [`generation_defaults`], plus a note for every value outside the range the
/// engine accepts (such a value is ignored; it would fail every request).
pub fn read_generation_defaults(dir: &Path) -> (SamplingParams, Vec<String>) {
    let mut p = SamplingParams::greedy();
    let mut problems = Vec::new();
    let Some(cfg) = read_json(&dir.join("generation_config.json")) else {
        return (p, problems);
    };
    let mut read = |key: &str, ok: fn(f64) -> bool, slot: &mut f32| {
        if let Some(v) = cfg.get(key).and_then(Json::as_f64) {
            if ok(v) && (v as f32).is_finite() {
                *slot = v as f32;
            } else {
                problems.push(format!("generation_config.json: {key} = {v} is out of range, ignored"));
            }
        }
    };
    let sampling = cfg.get("do_sample").and_then(Json::as_bool).unwrap_or(true);
    if sampling {
        p.temperature = 1.0;
        read("temperature", |v| v >= 0.0, &mut p.temperature);
    }
    read("top_p", |v| v > 0.0 && v <= 1.0, &mut p.top_p);
    read("min_p", |v| (0.0..=1.0).contains(&v), &mut p.min_p);
    read("repetition_penalty", |v| v > 0.0, &mut p.repeat_penalty);
    if let Some(v) = cfg.get("top_k").and_then(Json::as_u64) {
        p.top_k = u32::try_from(v).unwrap_or(0);
    }
    (p, problems)
}

/// End-of-sequence token ids: the template's `eos_token` plus `eos_token_id` from
/// `generation_config.json` (an id or a list of ids).
pub fn eos_token_ids(dir: &Path, tokenizer: &TextTokenizer, template: &ChatTemplate) -> Vec<u32> {
    let mut ids = Vec::new();
    if let Some(id) = template
        .global_str("eos_token")
        .and_then(|t| tokenizer.specials().id(t))
    {
        ids.push(id);
    }
    if let Some(cfg) = read_json(&dir.join("generation_config.json")) {
        let mut push = |v: &Json| {
            if let Some(id) = v.as_u64().and_then(|x| u32::try_from(x).ok()) {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        };
        match cfg.get("eos_token_id") {
            Some(Json::Array(list)) => list.iter().for_each(&mut push),
            Some(v) => push(v),
            None => {}
        }
    }
    ids
}

/// A readable model name: `org/name` for Hugging Face cache snapshots
/// (`.../models--org--name/snapshots/<rev>`), else the directory name.
pub fn default_model_name(dir: &Path) -> String {
    for part in dir.components().rev() {
        let part = part.as_os_str().to_string_lossy();
        if let Some(rest) = part.strip_prefix("models--") {
            return rest.replacen("--", "/", 1);
        }
    }
    dir.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "spule-model".to_string())
}

fn read_json(path: &Path) -> Option<Json> {
    serde_json::from_str(&fs::read_to_string(path).ok()?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn model_names_from_paths() {
        let hf = PathBuf::from("/c/hub/models--turboderp--NemoChonk-Nano-exl3/snapshots/52e1");
        assert_eq!(default_model_name(&hf), "turboderp/NemoChonk-Nano-exl3");
        assert_eq!(default_model_name(&PathBuf::from("/m/my-model")), "my-model");
    }

    #[test]
    fn generation_defaults_read_the_config() {
        let dir = std::env::temp_dir().join(format!("spule-gencfg-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("generation_config.json"),
            r#"{"do_sample": true, "temperature": 0.7, "top_p": 0.9, "min_p": 0.005, "eos_token_id": [2, 7]}"#,
        )
        .unwrap();
        let p = generation_defaults(&dir);
        assert_eq!((p.temperature, p.top_p, p.min_p), (0.7, 0.9, 0.005));
        assert_eq!(p.repeat_penalty, 1.0);

        // Values the engine would refuse are ignored, with a note.
        fs::write(
            dir.join("generation_config.json"),
            r#"{"temperature": 0.6, "top_p": 1.5, "repetition_penalty": 0, "min_p": -1}"#,
        )
        .unwrap();
        let (p, problems) = read_generation_defaults(&dir);
        assert_eq!((p.temperature, p.top_p, p.repeat_penalty, p.min_p), (0.6, 1.0, 1.0, 0.0));
        assert_eq!(problems.len(), 3, "{problems:?}");
        assert!(p.validate().is_ok());
        let _ = fs::remove_dir_all(&dir);
    }
}
