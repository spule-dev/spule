// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

fn is_valid_build_dir(p: &Path) -> bool {
    p.join("spule_link_info.txt").is_file() && p.join("libspule_core.a").is_file()
}

fn find_core_build_dir(manifest_dir: &Path) -> PathBuf {
    if let Ok(explicit) = env::var("SPULE_CORE_BUILD_DIR") {
        let p = PathBuf::from(explicit);
        if is_valid_build_dir(&p) {
            return p;
        }
        panic!(
            "SPULE_CORE_BUILD_DIR={} does not contain both spule_link_info.txt and libspule_core.a",
            p.display()
        );
    }

    let repo_root = manifest_dir.join("../../..");
    let rocm_lib_hint = env::var("ROCM_PATH")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| format!("{}/lib", s.trim_end_matches('/')));

    let mut candidates: Vec<(PathBuf, Option<String>, SystemTime)> = Vec::new();
    for preset in ["rocm10", "rocm7", "rocm7-debug"] {
        let candidate = repo_root.join("build").join(preset);
        if is_valid_build_dir(&candidate) {
            let info = parse_link_info(&candidate.join("spule_link_info.txt"));
            let rocm_lib = info.get("ROCM_LIB_DIR").cloned();
            let mtime = fs::metadata(candidate.join("libspule_core.a"))
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            candidates.push((candidate, rocm_lib, mtime));
        }
    }

    if candidates.is_empty() {
        panic!(
            "Could not locate a built spule core directory (checked build/rocm10, build/rocm7, build/rocm7-debug). \
             Build core first with `cmake --preset rocm10 && cmake --build --preset rocm10`, \
             or set SPULE_CORE_BUILD_DIR."
        );
    }

    if let Some(ref hint) = rocm_lib_hint {
        if let Some((path, _, _)) = candidates
            .iter()
            .find(|(_, lib, _)| lib.as_deref() == Some(hint.as_str()))
        {
            return path.clone();
        }
    }

    candidates.sort_by_key(|a| std::cmp::Reverse(a.2));
    if candidates.len() > 1 {
        println!(
            "cargo:warning=spule-ffi: multiple built core presets found; selecting newest {} (set SPULE_CORE_BUILD_DIR or ROCM_PATH to override)",
            candidates[0].0.display()
        );
    }
    candidates[0].0.clone()
}

fn parse_link_info(path: &Path) -> HashMap<String, String> {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let mut map = HashMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once('=') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    map
}

fn main() {
    println!("cargo:rerun-if-env-changed=SPULE_CORE_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let build_dir = find_core_build_dir(&manifest_dir);
    let info_path = build_dir.join("spule_link_info.txt");
    println!("cargo:rerun-if-changed={}", info_path.display());

    let info = parse_link_info(&info_path);
    let lib_dir = info
        .get("LIB_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| build_dir.clone());

    println!("cargo:rerun-if-changed={}", lib_dir.join("libspule_core.a").display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=spule_core");
    println!("cargo:rustc-link-lib=dylib=stdc++");

    let mut rocm_rpath = String::new();
    if info.get("HAVE_HIP").map(String::as_str) == Some("1") {
        if let Some(rocm_lib_dir) = info.get("ROCM_LIB_DIR").filter(|s| !s.is_empty()) {
            println!("cargo:rustc-link-search=native={rocm_lib_dir}");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{rocm_lib_dir}");
            rocm_rpath = rocm_lib_dir.clone();
        }
        println!("cargo:rustc-link-lib=dylib=amdhip64");
    }
    println!("cargo:rocm_lib_dir={rocm_rpath}");

    let mut ib_rpath = String::new();
    if info.get("HAVE_RDMA").map(String::as_str) == Some("1") {
        if let Some(ib_lib_dir) = info.get("IBVERBS_LIB_DIR").filter(|s| !s.is_empty()) {
            println!("cargo:rustc-link-search=native={ib_lib_dir}");
            if ib_lib_dir != "/usr/lib/x86_64-linux-gnu" && ib_lib_dir != "/usr/lib" {
                println!("cargo:rustc-link-arg=-Wl,-rpath,{ib_lib_dir}");
                ib_rpath = ib_lib_dir.clone();
            }
        }
        println!("cargo:rustc-link-lib=dylib=ibverbs");
    }
    println!("cargo:ibverbs_lib_dir={ib_rpath}");
}
