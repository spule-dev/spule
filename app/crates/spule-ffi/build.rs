// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn find_core_build_dir(manifest_dir: &Path) -> PathBuf {
    if let Ok(explicit) = env::var("SPULE_CORE_BUILD_DIR") {
        let p = PathBuf::from(explicit);
        if p.join("spule_link_info.txt").is_file() {
            return p;
        }
        panic!(
            "SPULE_CORE_BUILD_DIR={} does not contain spule_link_info.txt",
            p.display()
        );
    }

    let repo_root = manifest_dir.join("../../..");
    for preset in ["rocm7", "rocm10"] {
        let candidate = repo_root.join("build").join(preset);
        if candidate.join("spule_link_info.txt").is_file() {
            return candidate;
        }
    }

    panic!(
        "Could not locate spule core build directory (checked build/rocm7 and build/rocm10). \
         Build core first with `cmake --preset rocm7 && cmake --build --preset rocm7`, \
         or set SPULE_CORE_BUILD_DIR."
    );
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

    if info.get("HAVE_HIP").map(String::as_str) == Some("1") {
        if let Some(rocm_lib_dir) = info.get("ROCM_LIB_DIR").filter(|s| !s.is_empty()) {
            println!("cargo:rustc-link-search=native={rocm_lib_dir}");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{rocm_lib_dir}");
        }
        println!("cargo:rustc-link-lib=dylib=amdhip64");
    }

    if info.get("HAVE_RDMA").map(String::as_str) == Some("1") {
        if let Some(ib_lib_dir) = info.get("IBVERBS_LIB_DIR").filter(|s| !s.is_empty()) {
            println!("cargo:rustc-link-search=native={ib_lib_dir}");
            if ib_lib_dir != "/usr/lib/x86_64-linux-gnu" && ib_lib_dir != "/usr/lib" {
                println!("cargo:rustc-link-arg=-Wl,-rpath,{ib_lib_dir}");
            }
        }
        println!("cargo:rustc-link-lib=dylib=ibverbs");
    }
}
