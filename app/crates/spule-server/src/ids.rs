// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! Random ids and seeds (not for cryptography).

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A random non-zero 64-bit value, from the standard library's randomly keyed
/// hasher over a counter and the clock.
pub fn random_u64() -> u64 {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let v = RandomState::new().hash_one((n, SystemTime::now()));
    if v == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        v
    }
}

/// `prefix` followed by `len` random alphanumerics, e.g. `call_` ids.
pub fn random_id(prefix: &str, len: usize) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    let mut state = random_u64();
    let mut id = String::with_capacity(prefix.len() + len);
    id.push_str(prefix);
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        id.push(ALPHABET[(state % ALPHABET.len() as u64) as usize] as char);
    }
    id
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_have_the_requested_shape_and_differ() {
        let a = random_id("call_", 24);
        let b = random_id("call_", 24);
        assert_eq!(a.len(), 29);
        assert!(a.starts_with("call_") && a[5..].chars().all(|c| c.is_ascii_alphanumeric()));
        assert_ne!(a, b);
        assert_ne!(random_u64(), 0);
    }
}
