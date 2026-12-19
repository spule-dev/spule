// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_SPULE_CORE_ROCM_LIB_DIR");
    println!("cargo:rerun-if-env-changed=DEP_SPULE_CORE_IBVERBS_LIB_DIR");

    if let Ok(rocm_dir) = env::var("DEP_SPULE_CORE_ROCM_LIB_DIR") {
        if !rocm_dir.is_empty() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{rocm_dir}");
        }
    }
    if let Ok(ib_dir) = env::var("DEP_SPULE_CORE_IBVERBS_LIB_DIR") {
        if !ib_dir.is_empty() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{ib_dir}");
        }
    }
}
