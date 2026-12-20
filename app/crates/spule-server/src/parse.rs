// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! Streaming parser for model output.
//!
//! Mistral-format models mark structure with control tokens:
//! `[THINK]reasoning[/THINK]content[TOOL_CALLS]name[ARGS]{json}...</s>`.
//! The parser works on token ids, so a marker is never confused with text that
//! merely looks like one, and turns the stream into reasoning, content and
//! tool-call events. End-of-sequence handling stays with the caller.

use std::sync::Arc;

use crate::tokenizer::{SpecialTokens, TextTokenizer};

/// Control-token ids the parser reacts to. Missing markers are simply never matched.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MarkerIds {
    pub think: Option<u32>,
    pub think_end: Option<u32>,
    pub tool_calls: Option<u32>,
    pub args: Option<u32>,
    pub call_id: Option<u32>,
}

impl MarkerIds {
    pub fn from_specials(sp: &SpecialTokens) -> Self {
        Self {
            think: sp.id("[THINK]"),
            think_end: sp.id("[/THINK]"),
            tool_calls: sp.id("[TOOL_CALLS]"),
            args: sp.id("[ARGS]"),
            call_id: sp.id("[CALL_ID]"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputEvent {
    Reasoning(String),
    Content(String),
    ToolCallStart { index: usize, id: String, name: String },
    ToolCallArgs { index: usize, delta: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Content,
    Reasoning,
    ToolName,
    ToolCallId,
    ToolArgs,
}

/// Turns generated token ids into text deltas without splitting UTF-8 sequences.
#[derive(Debug, Default)]
struct IncrementalDecoder {
    ids: Vec<u32>,
    prefix_offset: usize,
    read_offset: usize,
}

impl IncrementalDecoder {
    fn push(&mut self, tok: &TextTokenizer, id: u32) -> Option<String> {
        self.ids.push(id);
        let prefix = tok
            .decode(&self.ids[self.prefix_offset..self.read_offset])
            .unwrap_or_default();
        let full = tok.decode(&self.ids[self.prefix_offset..]).unwrap_or_default();
        // An incomplete multi-byte character decodes to U+FFFD: wait for more tokens.
        if full.len() <= prefix.len() || full.ends_with('\u{FFFD}') {
            return None;
        }
        let delta = full.get(prefix.len()..).unwrap_or_default().to_string();
        self.prefix_offset = self.read_offset;
        self.read_offset = self.ids.len();
        // Keep the id buffer short; only the window from prefix_offset matters.
        if self.prefix_offset > 64 {
            self.ids.drain(..self.prefix_offset);
            self.read_offset -= self.prefix_offset;
            self.prefix_offset = 0;
        }
        Some(delta)
    }

    fn flush(&mut self, tok: &TextTokenizer) -> Option<String> {
        let out = if self.read_offset < self.ids.len() {
            let prefix = tok
                .decode(&self.ids[self.prefix_offset..self.read_offset])
                .unwrap_or_default();
            let full = tok.decode(&self.ids[self.prefix_offset..]).unwrap_or_default();
            full.get(prefix.len()..)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        } else {
            None
        };
        self.ids.clear();
        self.prefix_offset = 0;
        self.read_offset = 0;
        out
    }
}

pub struct OutputParser {
    tokenizer: Arc<TextTokenizer>,
    markers: MarkerIds,
    state: State,
    decoder: IncrementalDecoder,
    name_ids: Vec<u32>,
    id_ids: Vec<u32>,
    pending_name: Option<String>,
    tool_calls: usize,
    /// The current call has produced argument text.
    args_seen: bool,
}

impl OutputParser {
    pub fn new(tokenizer: Arc<TextTokenizer>, markers: MarkerIds) -> Self {
        Self {
            tokenizer,
            markers,
            state: State::Content,
            decoder: IncrementalDecoder::default(),
            name_ids: Vec::new(),
            id_ids: Vec::new(),
            pending_name: None,
            tool_calls: 0,
            args_seen: false,
        }
    }

    /// Number of tool calls started so far. Complete after [`Self::finish`].
    pub fn tool_calls(&self) -> usize {
        self.tool_calls
    }

    pub fn in_reasoning(&self) -> bool {
        self.state == State::Reasoning
    }

    pub fn push(&mut self, token: u32, out: &mut Vec<OutputEvent>) {
        let m = self.markers;
        let is = |marker: Option<u32>| marker == Some(token);
        if is(m.think) {
            self.end_section(out);
            self.state = State::Reasoning;
            return;
        }
        if is(m.think_end) {
            // Also ends a tool call: what follows is answer text.
            self.end_section(out);
            self.state = State::Content;
            return;
        }
        if is(m.tool_calls) {
            self.end_section(out);
            self.name_ids.clear();
            self.id_ids.clear();
            self.state = State::ToolName;
            return;
        }
        if is(m.call_id) && self.state == State::ToolName {
            self.pending_name = Some(self.decode_trimmed(&self.name_ids));
            self.state = State::ToolCallId;
            return;
        }
        if is(m.args) && matches!(self.state, State::ToolName | State::ToolCallId) {
            // Arguments without a name cannot be a call; pass them on as text.
            self.state = if self.start_call(out) { State::ToolArgs } else { State::Content };
            return;
        }
        if self.tokenizer.specials().is_special(token) {
            // Other control tokens carry no text for the client.
            return;
        }
        match self.state {
            State::ToolName => self.name_ids.push(token),
            State::ToolCallId => self.id_ids.push(token),
            State::Content | State::Reasoning | State::ToolArgs => {
                if let Some(text) = self.decoder.push(&self.tokenizer, token) {
                    self.emit_text(text, out);
                }
            }
        }
    }

    /// Flushes buffered text and completes a dangling tool call at the end of
    /// generation.
    pub fn finish(&mut self, out: &mut Vec<OutputEvent>) {
        self.end_section(out);
        self.state = State::Content;
    }

    /// Flushes text and closes the current tool call, if any.
    fn end_section(&mut self, out: &mut Vec<OutputEvent>) {
        self.flush_text(out);
        self.close_pending_call(out);
        if self.state == State::ToolArgs {
            self.close_args(out);
        }
    }

    fn emit_text(&mut self, text: String, out: &mut Vec<OutputEvent>) {
        if text.is_empty() {
            return;
        }
        out.push(match self.state {
            State::Reasoning => OutputEvent::Reasoning(text),
            State::ToolArgs => {
                self.args_seen = true;
                OutputEvent::ToolCallArgs {
                    index: self.tool_calls.saturating_sub(1),
                    delta: text,
                }
            }
            _ => OutputEvent::Content(text),
        });
    }

    /// A call whose arguments never came gets `{}`, so clients can parse them.
    fn close_args(&mut self, out: &mut Vec<OutputEvent>) {
        if !self.args_seen {
            out.push(OutputEvent::ToolCallArgs {
                index: self.tool_calls.saturating_sub(1),
                delta: "{}".into(),
            });
        }
        self.args_seen = true;
        self.state = State::Content;
    }

    fn flush_text(&mut self, out: &mut Vec<OutputEvent>) {
        if let Some(text) = self.decoder.flush(&self.tokenizer) {
            self.emit_text(text, out);
        }
    }

    /// A `[TOOL_CALLS]name` that never reached `[ARGS]` still becomes a call (with
    /// `{}` as arguments); one without a name is dropped.
    fn close_pending_call(&mut self, out: &mut Vec<OutputEvent>) {
        if matches!(self.state, State::ToolName | State::ToolCallId) {
            if self.start_call(out) {
                self.close_args(out);
            }
            self.state = State::Content;
        }
    }

    /// Emits the start of a call. Returns false (and emits nothing) if the model
    /// produced no name.
    fn start_call(&mut self, out: &mut Vec<OutputEvent>) -> bool {
        let name = match self.pending_name.take() {
            Some(name) => name,
            None => self.decode_trimmed(&self.name_ids),
        };
        let model_id = self.decode_trimmed(&self.id_ids);
        self.name_ids.clear();
        self.id_ids.clear();
        if name.is_empty() {
            return false;
        }
        let id = if model_id.is_empty() {
            self.new_call_id()
        } else {
            model_id
        };
        out.push(OutputEvent::ToolCallStart {
            index: self.tool_calls,
            id,
            name,
        });
        self.tool_calls += 1;
        self.args_seen = false;
        true
    }

    fn decode_trimmed(&self, ids: &[u32]) -> String {
        self.tokenizer
            .decode(ids)
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    }

    /// OpenAI-style call id: `call_` plus 24 alphanumerics.
    fn new_call_id(&self) -> String {
        crate::ids::random_id("call_", 24)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::test_support::toy_tokenizer;

    fn setup() -> (Arc<TextTokenizer>, OutputParser) {
        let tok = Arc::new(toy_tokenizer());
        let markers = MarkerIds::from_specials(tok.specials());
        let parser = OutputParser::new(Arc::clone(&tok), markers);
        (tok, parser)
    }

    fn run(tok: &TextTokenizer, parser: &mut OutputParser, text: &str) -> Vec<OutputEvent> {
        let ids = tok.encode(text).unwrap();
        let mut out = Vec::new();
        for id in ids {
            parser.push(id, &mut out);
        }
        parser.finish(&mut out);
        out
    }

    /// Joins consecutive text deltas of the same kind.
    fn collapse(events: Vec<OutputEvent>) -> Vec<OutputEvent> {
        let mut out: Vec<OutputEvent> = Vec::new();
        for ev in events {
            match (out.last_mut(), ev) {
                (Some(OutputEvent::Content(a)), OutputEvent::Content(b)) => a.push_str(&b),
                (Some(OutputEvent::Reasoning(a)), OutputEvent::Reasoning(b)) => a.push_str(&b),
                (Some(OutputEvent::ToolCallArgs { index: i, delta: a }), OutputEvent::ToolCallArgs { index: j, delta: b }) if *i == j => a.push_str(&b),
                (_, ev) => out.push(ev),
            }
        }
        out
    }

    #[test]
    fn splits_reasoning_and_content() {
        let (tok, mut p) = setup();
        let ev = collapse(run(&tok, &mut p, "[THINK]Erst denken… 🤔[/THINK]Antwort: 4"));
        assert_eq!(
            ev,
            vec![
                OutputEvent::Reasoning("Erst denken… 🤔".into()),
                OutputEvent::Content("Antwort: 4".into())
            ]
        );
    }

    #[test]
    fn multibyte_characters_are_never_split() {
        let (tok, mut p) = setup();
        let events = run(&tok, &mut p, "äöü😀");
        for ev in &events {
            if let OutputEvent::Content(s) = ev {
                assert!(!s.contains('\u{FFFD}'), "split character in {s:?}");
            }
        }
        assert_eq!(collapse(events), vec![OutputEvent::Content("äöü😀".into())]);
    }

    #[test]
    fn parses_multiple_tool_calls() {
        let (tok, mut p) = setup();
        let ev = collapse(run(
            &tok,
            &mut p,
            "Moment.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Köln\"}[TOOL_CALLS]get_time[CALL_ID]abc123XYZ[ARGS]{}",
        ));
        assert_eq!(ev.len(), 5, "{ev:?}");
        assert_eq!(ev[0], OutputEvent::Content("Moment.".into()));
        match &ev[1] {
            OutputEvent::ToolCallStart { index: 0, id, name } => {
                assert_eq!(name, "get_weather");
                assert!(id.starts_with("call_") && id.len() == 29, "{id}");
            }
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(ev[2], OutputEvent::ToolCallArgs { index: 0, delta: "{\"city\": \"Köln\"}".into() });
        assert_eq!(
            ev[3],
            OutputEvent::ToolCallStart { index: 1, id: "abc123XYZ".into(), name: "get_time".into() }
        );
        assert_eq!(ev[4], OutputEvent::ToolCallArgs { index: 1, delta: "{}".into() });
        assert_eq!(p.tool_calls(), 2);
    }

    #[test]
    fn unexpected_control_tokens_are_dropped() {
        let (tok, mut p) = setup();
        let ev = collapse(run(&tok, &mut p, "a[INST]b[IMG]c"));
        assert_eq!(ev, vec![OutputEvent::Content("abc".into())]);
    }

    #[test]
    fn dangling_tool_name_still_becomes_a_call() {
        let (tok, mut p) = setup();
        let ev = run(&tok, &mut p, "[TOOL_CALLS]lookup");
        assert!(
            matches!(&ev[..], [OutputEvent::ToolCallStart { index: 0, name, .. }, OutputEvent::ToolCallArgs { index: 0, delta }] if name == "lookup" && delta == "{}"),
            "{ev:?}"
        );
        assert_eq!(p.tool_calls(), 1);
    }

    #[test]
    fn malformed_tool_calls_stay_parseable() {
        // No name: no call, and arguments without a name are plain text.
        let (tok, mut p) = setup();
        assert!(run(&tok, &mut p, "[TOOL_CALLS]").is_empty());
        assert_eq!(p.tool_calls(), 0);
        let (tok, mut p) = setup();
        assert_eq!(collapse(run(&tok, &mut p, "[TOOL_CALLS] [ARGS]{}")), vec![OutputEvent::Content("{}".into())]);
        assert_eq!(p.tool_calls(), 0);
        // [ARGS] reached, but no argument text.
        let (tok, mut p) = setup();
        let ev = run(&tok, &mut p, "[TOOL_CALLS]ping[ARGS]");
        assert_eq!(ev.last(), Some(&OutputEvent::ToolCallArgs { index: 0, delta: "{}".into() }));
        // [/THINK] ends the arguments; the rest is content.
        let (tok, mut p) = setup();
        let ev = collapse(run(&tok, &mut p, "[THINK]a[TOOL_CALLS]x[ARGS]{}[/THINK]tail"));
        assert_eq!(ev[0], OutputEvent::Reasoning("a".into()));
        assert_eq!(ev[2], OutputEvent::ToolCallArgs { index: 0, delta: "{}".into() });
        assert_eq!(ev[3], OutputEvent::Content("tail".into()));
    }
}
