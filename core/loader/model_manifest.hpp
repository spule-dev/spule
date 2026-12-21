// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_LOADER_MODEL_MANIFEST_HPP
#define SPULE_LOADER_MODEL_MANIFEST_HPP

#include <string>
#include <vector>

namespace spule::loader {

// One additional safetensors file whose tensors join the archive, restricted to names that start
// with one of include_prefixes (checkpoint-native names, before any renaming). Used to take the
// vision weights from the original checkpoint next to an EXL3 text checkpoint.
struct ManifestExtraSource {
    std::string file;  // relative to the model directory, no ".." components
    std::vector<std::string> include_prefixes;
};

// Optional spule-model.json in a composed model directory:
//   { "dialect": "mistral_large5", "params": "params.json",
//     "extra_sources": [ { "file": "...", "include_prefixes": ["vision_encoder.", ...] } ] }
struct ModelManifest {
    bool present = false;
    std::string dialect;       // "" (= from config.json model_type) or "mistral_large5"
    std::string params_file;   // "" = params.json if the dialect needs it
    std::vector<ManifestExtraSource> extra_sources;
};

inline constexpr const char* kModelManifestFile = "spule-model.json";

// absent file -> true with present = false; malformed file or unknown key -> false with err.
bool load_model_manifest(const std::string& model_dir, ModelManifest& out, std::string& err);

// True when rel is a plain relative path: not absolute, no "." or ".." components. The check is
// lexical; symlinks inside the model directory are followed on purpose (composed model directories
// are made of symlinks into the downloaded snapshots).
bool is_safe_relative_path(const std::string& rel);

}  // namespace spule::loader

#endif  // SPULE_LOADER_MODEL_MANIFEST_HPP
