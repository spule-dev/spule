// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! OpenAI-compatible serving layer for the spule engine: chat templates,
//! tokenization, output parsing, prefix caching and the HTTP/SSE API.

pub mod backend;
pub mod cache;
pub mod disk_cache;
pub mod engine;
pub mod ids;
#[cfg(test)]
mod engine_tests;
#[doc(hidden)]
pub mod mock;
pub mod modeldir;
pub mod openai;
pub mod parse;
pub mod prompt;
pub mod pyjson;
pub mod realign;
pub mod server;
#[cfg(test)]
mod server_tests;
pub mod stop;
pub mod template;
pub mod tokenizer;
pub mod vision;
