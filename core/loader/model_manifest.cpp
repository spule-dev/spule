// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "loader/model_manifest.hpp"

#include <filesystem>

#include "loader/json_lite.hpp"

namespace spule::loader {

bool is_safe_relative_path(const std::string& rel) {
    namespace fs = std::filesystem;
    if (rel.empty() || rel.find('\0') != std::string::npos || rel.find('\\') != std::string::npos) {
        return false;
    }
    const fs::path p(rel);
    if (p.is_absolute()) return false;
    for (const auto& part : p) {
        if (part == ".." || part == ".") return false;
    }
    return true;
}

bool load_model_manifest(const std::string& model_dir, ModelManifest& out, std::string& err) {
    namespace fs = std::filesystem;
    out = ModelManifest{};
    const fs::path path = fs::path(model_dir) / kModelManifestFile;
    std::error_code ec;
    if (!fs::exists(path, ec) || ec) {
        return true;
    }
    if (!fs::is_regular_file(path, ec) || ec) {
        err = std::string(kModelManifestFile) + " is not a regular file";
        return false;
    }
    JsonValue root;
    if (!parse_json_file(path.string(), root, err)) {
        return false;
    }
    if (!root.is_object()) {
        err = std::string(kModelManifestFile) + ": root must be an object";
        return false;
    }
    for (const auto& [key, val] : root.as_object()) {
        if (key == "dialect") {
            if (!val.is_string() || (val.as_string() != "mistral_large5" && val.as_string() != "nemochonk")) {
                err = std::string(kModelManifestFile) + ": dialect must be \"mistral_large5\" or \"nemochonk\"";
                return false;
            }
            out.dialect = val.as_string();
        } else if (key == "params") {
            if (!val.is_string() || !is_safe_relative_path(val.as_string())) {
                err = std::string(kModelManifestFile) + ": params must be a relative file name";
                return false;
            }
            out.params_file = val.as_string();
        } else if (key == "extra_sources") {
            if (!val.is_array()) {
                err = std::string(kModelManifestFile) + ": extra_sources must be an array";
                return false;
            }
            for (const auto& item : val.as_array()) {
                ManifestExtraSource src;
                if (!item.is_object()) {
                    err = std::string(kModelManifestFile) + ": extra_sources entries must be objects";
                    return false;
                }
                for (const auto& [k2, v2] : item.as_object()) {
                    if (k2 == "file") {
                        if (!v2.is_string() || !is_safe_relative_path(v2.as_string())) {
                            err = std::string(kModelManifestFile) + ": extra_sources.file must be a relative file name";
                            return false;
                        }
                        src.file = v2.as_string();
                    } else if (k2 == "include_prefixes") {
                        if (!v2.is_array() || v2.as_array().empty()) {
                            err = std::string(kModelManifestFile) +
                                  ": extra_sources.include_prefixes must be a non-empty array";
                            return false;
                        }
                        for (const auto& pre : v2.as_array()) {
                            if (!pre.is_string() || pre.as_string().empty()) {
                                err = std::string(kModelManifestFile) +
                                      ": extra_sources.include_prefixes entries must be non-empty strings";
                                return false;
                            }
                            src.include_prefixes.push_back(pre.as_string());
                        }
                    } else {
                        err = std::string(kModelManifestFile) + ": unknown key extra_sources." + k2;
                        return false;
                    }
                }
                if (src.file.empty() || src.include_prefixes.empty()) {
                    err = std::string(kModelManifestFile) + ": extra_sources entries need file and include_prefixes";
                    return false;
                }
                out.extra_sources.push_back(std::move(src));
            }
        } else {
            err = std::string(kModelManifestFile) + ": unknown key " + key;
            return false;
        }
    }
    out.present = true;
    return true;
}

}  // namespace spule::loader
