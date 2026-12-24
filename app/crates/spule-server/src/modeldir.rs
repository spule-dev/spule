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
use crate::vision::VisionConfig;

/// Everything the server needs from a model directory besides the weights.
pub struct ServingFiles {
    pub tokenizer: Arc<TextTokenizer>,
    pub prompts: PromptBuilder,
    pub defaults: SamplingParams,
    pub eos: Vec<u32>,
    pub name: String,
    pub vision: Option<VisionConfig>,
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
    load_serving_files_with_model_dir(dir, dir)
}

/// Like [`load_serving_files`], loading tokenizer/template/defaults from `files_dir`
/// while reading vision metadata (`config.json` / `preprocessor_config.json`) from
/// `model_dir` (falling back to `files_dir` when `model_dir` has no vision config).
pub fn load_serving_files_with_model_dir(
    files_dir: &Path,
    model_dir: &Path,
) -> Result<ServingFiles, String> {
    let tokenizer = Arc::new(
        TextTokenizer::from_file(&files_dir.join("tokenizer.json")).map_err(|e| e.to_string())?,
    );
    // Computed once here, not on the first request.
    tokenizer.max_token_bytes();
    let template = ChatTemplate::from_model_dir(files_dir, Some(Arc::clone(tokenizer.specials())))
        .map_err(|e| e.to_string())?;
    let eos = eos_token_ids(files_dir, &tokenizer, &template);
    if eos.is_empty() {
        return Err(format!(
            "{}: no end-of-sequence token (eos_token in tokenizer_config.json or eos_token_id in generation_config.json)",
            files_dir.display()
        ));
    }
    let mut warnings = Vec::new();
    if !files_dir.join("tokenizer_config.json").is_file() {
        warnings.push(format!(
            "{}: no tokenizer_config.json, so the chat template gets no special-token names",
            files_dir.display()
        ));
    }
    if template.global_str("bos_token").is_none() {
        warnings.push("no bos_token in tokenizer_config.json: prompts start without one".into());
    }
    let (defaults, problems) = read_generation_defaults(files_dir);
    warnings.extend(problems);
    let mut vision = read_vision_config(model_dir);
    if vision.is_none() && model_dir != files_dir {
        vision = read_vision_config(files_dir);
    }
    if let Some(vc) = vision {
        let specials = tokenizer.specials();
        if !specials.is_special(vc.image_token_id)
            || !specials.is_special(vc.image_break_token_id)
            || !specials.is_special(vc.image_end_token_id)
        {
            warnings.push(format!(
                "vision token IDs ({}, {}, {}) are not registered as special tokens in tokenizer.json; disabling vision",
                vc.image_token_id, vc.image_break_token_id, vc.image_end_token_id
            ));
            vision = None;
        }
    }
    Ok(ServingFiles {
        defaults,
        name: default_model_name(files_dir),
        prompts: PromptBuilder::with_vision(template, Arc::clone(&tokenizer), vision),
        tokenizer,
        eos,
        vision,
        warnings,
    })
}

/// Reads Pixtral vision geometry and special token IDs from `config.json` (and
/// optional `preprocessor_config.json`), returning `None` for text-only models.
/// A Mistral-native checkpoint has no `vision_config` there; its params file
/// (`params.json`, or the one `spule-model.json` names) carries the same keys in
/// `vision_encoder` and is used instead.
pub fn read_vision_config(dir: &Path) -> Option<VisionConfig> {
    let hf = read_json(&dir.join("config.json"))
        .filter(|c| c.get("vision_config").is_some_and(Json::is_object));
    let cfg = match hf {
        Some(c) => c,
        None => {
            let params_name = read_json(&dir.join("spule-model.json"))
                .and_then(|m| m.get("params").and_then(Json::as_str).map(str::to_owned))
                // Same rule as the core's manifest: relative, no "." or ".." component, no '\\'.
                .filter(|n| {
                    !n.is_empty()
                        && !n.starts_with('/')
                        && !n.contains('\\')
                        && !n.contains('\0')
                        && n.split('/').all(|c| !c.is_empty() && c != "." && c != "..")
                })
                .unwrap_or_else(|| "params.json".to_owned());
            let params = read_json(&dir.join(params_name))?;
            let enc = params.get("vision_encoder")?.as_object()?.clone();
            let mut wrapped = serde_json::Map::new();
            wrapped.insert("vision_config".into(), Json::Object(enc));
            Json::Object(wrapped)
        }
    };
    let vis = cfg.get("vision_config")?.as_object()?;
    let opt_u32 = |v: Option<&Json>| v.and_then(Json::as_u64).and_then(|x| u32::try_from(x).ok());
    let patch_size = opt_u32(vis.get("patch_size"))?;
    let spatial_merge_size = opt_u32(vis.get("spatial_merge_size"))
        .or_else(|| opt_u32(cfg.get("spatial_merge_size")))?;
    let mut longest_edge = opt_u32(vis.get("image_size")).unwrap_or(0);
    if let Some(pp) = read_json(&dir.join("preprocessor_config.json")) {
        if let Some(le) = opt_u32(pp.get("size").and_then(|s| s.get("longest_edge"))) {
            if le > 0 {
                longest_edge = le;
            }
        }
    }
    let u32_key = |key: &str, def: u32| {
        opt_u32(cfg.get(key))
            .or_else(|| opt_u32(vis.get(key)))
            .unwrap_or(def)
    };
    let vc = VisionConfig {
        patch_size,
        spatial_merge_size,
        longest_edge,
        image_token_id: u32_key("image_token_id", 10),
        image_break_token_id: u32_key("image_break_token_id", 12),
        image_end_token_id: u32_key("image_end_token_id", 13),
    };
    vc.is_valid().then_some(vc)
}

/// Sampling defaults from `generation_config.json`, used for fields a request leaves out.
pub fn generation_defaults(dir: &Path) -> SamplingParams {
    read_generation_defaults(dir).0
}

/// Like [`generation_defaults`], plus a note for every value outside the range the
/// engine accepts (such a value is ignored; it would fail every request) and one if the
/// file is missing.
pub fn read_generation_defaults(dir: &Path) -> (SamplingParams, Vec<String>) {
    let mut p = SamplingParams::greedy();
    let mut problems = Vec::new();
    let Some(cfg) = read_json(&dir.join("generation_config.json")) else {
        problems.push(
            "no readable generation_config.json: requests without a temperature are answered greedily (temperature 0)"
                .into(),
        );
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

        // Without the file the defaults are greedy, which must not go unnoticed.
        fs::remove_file(dir.join("generation_config.json")).unwrap();
        let (p, problems) = read_generation_defaults(&dir);
        assert_eq!(p.temperature, 0.0);
        assert!(problems.len() == 1 && problems[0].contains("generation_config.json"), "{problems:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vision_config_handles_null_fallbacks_and_preprocessor_override() {
        let dir = std::env::temp_dir().join(format!("spule-viscfg-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{
                "spatial_merge_size": 2,
                "image_token_id": null,
                "image_break_token_id": 12,
                "image_end_token_id": -1,
                "vision_config": {
                    "patch_size": 14,
                    "spatial_merge_size": null,
                    "image_size": 1540,
                    "image_token_id": 10,
                    "image_end_token_id": 13
                }
            }"#,
        )
        .unwrap();
        fs::write(
            dir.join("preprocessor_config.json"),
            r#"{"size": {"longest_edge": 2016}}"#,
        )
        .unwrap();
        let vc = read_vision_config(&dir).expect("vision config");
        assert_eq!(vc.patch_size, 14);
        assert_eq!(vc.spatial_merge_size, 2);
        assert_eq!(vc.longest_edge, 2016);
        assert_eq!(vc.image_token_id, 10);
        assert_eq!(vc.image_break_token_id, 12);
        assert_eq!(vc.image_end_token_id, 13);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vision_config_falls_back_to_mistral_params() {
        let dir = std::env::temp_dir().join(format!("spule-visparams-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        // A Mistral-native checkpoint: config.json without vision_config, params.json with
        // a vision_encoder block.
        fs::write(dir.join("config.json"), r#"{"model_type": "mistral_large5"}"#).unwrap();
        fs::write(
            dir.join("params.json"),
            r#"{"dim": 5632, "vision_encoder": {"patch_size": 14, "spatial_merge_size": 2,
                "image_size": 1540, "max_image_size": 1540, "image_token_id": 10,
                "image_break_token_id": 12, "image_end_token_id": 13}}"#,
        )
        .unwrap();
        let vc = read_vision_config(&dir).expect("vision config from params.json");
        assert_eq!((vc.patch_size, vc.spatial_merge_size, vc.longest_edge), (14, 2, 1540));
        assert_eq!((vc.image_token_id, vc.image_break_token_id, vc.image_end_token_id), (10, 12, 13));

        // The manifest may name another params file.
        let enc = fs::read_to_string(dir.join("params.json")).unwrap();
        fs::write(dir.join("flash-params.json"), enc).unwrap();
        fs::write(dir.join("params.json"), r#"{"dim": 5632}"#).unwrap();
        assert!(read_vision_config(&dir).is_none(), "a text-only params.json stays text-only");
        fs::write(
            dir.join("spule-model.json"),
            r#"{"dialect": "mistral_large5", "params": "flash-params.json"}"#,
        )
        .unwrap();
        assert_eq!(read_vision_config(&dir), Some(vc));
        let _ = fs::remove_dir_all(&dir);
    }
}
