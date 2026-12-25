// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! Continuing a saved state whose text the client sent back.
//!
//! A chat client returns a generated reply as text, the template renders it into
//! the next prompt, and the tokenizer encodes it again. Byte-level BPE can spell
//! the same text with different tokens, and a sampling model does not always pick
//! the spelling the tokenizer would, so the next prompt often differs from the
//! saved history in a few tokens although its text is the same. The saved state
//! is then no prefix of the prompt, and the whole reply would be prefilled again.
//!
//! [`realign`] compares a history with a prompt in runs of ordinary tokens between
//! control tokens: control tokens must be equal, runs must decode to the same
//! text. If the whole history matches like this, the prompt's matching part is
//! replaced by the history's tokens, so the model continues from exactly the
//! tokens it saw, and the saved state covers that part.
//!
//! Tool-call arguments may also differ in how their JSON is written: many clients parse
//! them and send them back serialized anew (`{"a": 1}` returns as `{"a":1}`). Such a run
//! matches if both sides hold the same JSON tokens in the same order.
//!
//! This assumes that equal decoded text means equal bytes, as with byte-level BPE
//! (Tekken, GPT-2 style): a run whose text holds U+FFFD never matches.

/// What a token is to [`realign`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    /// Part of a run of text.
    Text,
    /// A control token: must be equal on both sides.
    Control,
    /// The control token in front of a tool call's JSON arguments.
    ArgsMarker,
}

/// A prompt whose start was replaced by an equivalent saved history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Realigned {
    /// The history followed by the rest of the original prompt.
    pub prompt: Vec<u32>,
    /// Runs whose tokens differed (and whose text, or JSON arguments, did not).
    pub runs: usize,
    /// Token-identical stretches of the original prompt: `(start, end, new_start)`.
    same: Vec<(usize, usize, usize)>,
}

impl Realigned {
    /// Where the original prompt's tokens `start..start + len` are in the new prompt,
    /// if they lie in one token-identical stretch (an image span always does: its
    /// tokens are control tokens). `None` for tokens of a respelled run.
    pub fn map_span(&self, start: usize, len: usize) -> Option<usize> {
        let end = start.checked_add(len)?;
        self.same
            .iter()
            .find(|&&(s, e, _)| s <= start && end <= e)
            .map(|&(s, _, new_start)| new_start + (start - s))
    }
}

/// Matches `history` against the start of `prompt` (see the module docs). Returns
/// `None` if they differ in text, JSON arguments or control tokens, if the history is
/// longer, or if the history already is a token prefix of the prompt (nothing to realign).
pub fn realign(
    history: &[u32],
    prompt: &[u32],
    kind: impl Fn(u32) -> TokenKind,
    decode: impl Fn(&[u32]) -> Option<String>,
) -> Option<Realigned> {
    let is_control = |t: u32| kind(t) != TokenKind::Text;
    let run_end = |toks: &[u32], from: usize| {
        toks[from..]
            .iter()
            .position(|&t| is_control(t))
            .map_or(toks.len(), |n| from + n)
    };
    let (mut i, mut j) = (0usize, 0usize);
    let mut same: Vec<(usize, usize, usize)> = Vec::new();
    // Records that prompt tokens j0..j1 sit at i0.. in the new prompt.
    let note_same = |same: &mut Vec<(usize, usize, usize)>, j0: usize, j1: usize, i0: usize| {
        match same.last_mut() {
            // Continues the previous stretch (adjacent, same shift).
            Some((s, e, n)) if *e == j0 && *n + (*e - *s) == i0 => *e = j1,
            _ => same.push((j0, j1, i0)),
        }
    };
    let mut runs = 0usize;
    while i < history.len() {
        if j >= prompt.len() {
            return None;
        }
        let (h, p) = (history[i], prompt[j]);
        if is_control(h) || is_control(p) {
            if h != p {
                return None;
            }
            note_same(&mut same, j, j + 1, i);
            i += 1;
            j += 1;
            continue;
        }
        let (hi, pj) = (run_end(history, i), run_end(prompt, j));
        if history[i..hi] == prompt[j..pj] {
            note_same(&mut same, j, pj, i);
            i = hi;
            j = pj;
            continue;
        }
        // A respelling changes the token count only slightly (whitespace in JSON arguments
        // counts for more); skip decoding runs that cannot hold the same text (a different
        // conversation, a long document).
        let args = i > 0 && kind(history[i - 1]) == TokenKind::ArgsMarker;
        let (hn, pn) = (hi - i, pj - j);
        if hn.abs_diff(pn) > 8 + hn.max(pn) / if args { 2 } else { 8 } {
            return None;
        }
        // A lossy decode (U+FFFD for invalid UTF-8, as in a reply cut off inside a
        // character) can make different bytes look the same: trust only clean text.
        let text = decode(&history[i..hi])?;
        if text.contains(char::REPLACEMENT_CHARACTER) {
            return None;
        }
        let sent = decode(&prompt[j..pj])?;
        if text != sent && !(args && same_json(&text, &sent)) {
            return None;
        }
        runs += 1;
        i = hi;
        j = pj;
    }
    if runs == 0 {
        return None;
    }
    note_same(&mut same, j, prompt.len(), history.len());
    let mut new_prompt = Vec::with_capacity(history.len() + prompt.len() - j);
    new_prompt.extend_from_slice(history);
    new_prompt.extend_from_slice(&prompt[j..]);
    Some(Realigned {
        prompt: new_prompt,
        runs,
        same,
    })
}

/// Whether two JSON texts consist of the same tokens in the same order: they may differ in
/// the whitespace between tokens and in how strings escape their characters. Anything else
/// (key order, duplicate keys, the spelling of a number) counts as different, which only
/// costs the reuse. Neither text is checked to be valid JSON as a whole.
fn same_json(a: &str, b: &str) -> bool {
    let (mut a, mut b) = (a, b);
    loop {
        match (next_json_token(&mut a), next_json_token(&mut b)) {
            (Some(""), Some("")) => return true,
            (Some(x), Some(y)) if x == y => {}
            (Some(x), Some(y)) if x.starts_with('"') && y.starts_with('"') => {
                let unescape = |s: &str| serde_json::from_str::<String>(s).ok();
                match (unescape(x), unescape(y)) {
                    (Some(x), Some(y)) if x == y => {}
                    _ => return false,
                }
            }
            _ => return false,
        }
    }
}

/// Takes the next JSON token off `rest`: a string with its quotes, a punctuation character,
/// or a number or literal. `""` at the end of the text, `None` for an unterminated string.
fn next_json_token<'a>(rest: &mut &'a str) -> Option<&'a str> {
    const SPACE: [char; 4] = [' ', '\t', '\n', '\r'];
    const PUNCTUATION: [char; 6] = ['{', '}', '[', ']', ':', ','];
    let text = rest.trim_start_matches(SPACE);
    let len = match text.chars().next() {
        None => 0,
        Some('"') => {
            let mut escaped = false;
            let close = text.bytes().skip(1).position(|c| {
                let closes = c == b'"' && !escaped;
                escaped = c == b'\\' && !escaped;
                closes
            })?;
            close + 2
        }
        Some(c) if PUNCTUATION.contains(&c) => 1,
        Some(_) => text
            .find(|c| c == '"' || SPACE.contains(&c) || PUNCTUATION.contains(&c))
            .unwrap_or(text.len()),
    };
    let (token, after) = text.split_at(len);
    *rest = after;
    Some(token)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Control tokens are below 10; ordinary tokens spell text, some of it two ways.
    const BOS: u32 = 1;
    const EOS: u32 = 2;
    const INST: u32 = 3;
    const INST_END: u32 = 4;
    const THINK: u32 = 5;
    const THINK_END: u32 = 6;
    const TOOL_CALLS: u32 = 7;
    const ARGS: u32 = 8;

    fn spell(t: u32) -> Option<&'static str> {
        Some(match t {
            100 => "a",
            101 => "b",
            102 => "ab",
            103 => "c",
            104 => " ",
            105 => "abc",
            // Two byte tokens of an invalid UTF-8 sequence: both decode to U+FFFD.
            106 | 107 => "\u{FFFD}",
            110 => "{\"a\": ",
            111 => "{\"a\":",
            112 => "1}",
            113 => "2}",
            _ => return None,
        })
    }

    fn run(history: &[u32], prompt: &[u32]) -> Option<Realigned> {
        let kind = |t| match t {
            ARGS => TokenKind::ArgsMarker,
            t if t < 10 => TokenKind::Control,
            _ => TokenKind::Text,
        };
        realign(history, prompt, kind, |ids| ids.iter().map(|&t| spell(t)).collect())
    }

    #[test]
    fn a_respelled_reply_is_replaced_by_the_generated_tokens() {
        // History: the prompt "a", then the model's "ab" spelled as one token.
        let history = [BOS, INST, 100, INST_END, THINK, 100, THINK_END, 102, EOS];
        // The client sent the same text back; the tokenizer spelled "ab" as "a" "b".
        let prompt = [BOS, INST, 100, INST_END, THINK, 100, THINK_END, 100, 101, EOS, INST, 103, INST_END];
        let r = run(&history, &prompt).expect("same text");
        assert_eq!(r.runs, 1);
        assert_eq!(r.prompt, [&history[..], &[INST, 103, INST_END]].concat());
        // Tokens before and after the respelled run keep their place relative to it.
        assert_eq!(r.map_span(1, 3), Some(1));
        assert_eq!(r.map_span(9, 1), Some(8));
        assert_eq!(r.map_span(10, 3), Some(9));
        // The respelled tokens themselves have no place, nor does a span across them.
        assert_eq!(r.map_span(7, 1), None);
        assert_eq!(r.map_span(6, 3), None);
    }

    #[test]
    fn several_respelled_turns_realign_at_once() {
        let history = [BOS, INST, 100, INST_END, 105, EOS, INST, 103, INST_END, 102, 103, EOS];
        let prompt = [
            BOS, INST, 100, INST_END, 100, 101, 103, EOS, INST, 103, INST_END, 100, 101, 103, EOS, INST, 104, INST_END,
        ];
        let r = run(&history, &prompt).expect("same text");
        assert_eq!(r.runs, 2);
        assert_eq!(r.prompt, [&history[..], &[INST, 104, INST_END]].concat());
        assert_eq!(r.map_span(8, 3), Some(6));
        assert_eq!(r.map_span(15, 3), Some(12));
    }

    #[test]
    fn a_reply_cut_off_mid_run_realigns_up_to_the_template_stop() {
        // max_tokens ended the generation after "ab": no EOS in the history, while the
        // template closes the reply with one.
        let history = [BOS, INST, 100, INST_END, 102];
        let prompt = [BOS, INST, 100, INST_END, 100, 101, EOS, INST, 103, INST_END];
        let r = run(&history, &prompt).expect("same text");
        assert_eq!(r.prompt, [BOS, INST, 100, INST_END, 102, EOS, INST, 103, INST_END]);
    }

    #[test]
    fn different_text_or_markers_do_not_realign() {
        let history = [BOS, INST, 100, INST_END, 102, EOS];
        // Different text.
        assert_eq!(run(&history, &[BOS, INST, 100, INST_END, 100, 103, EOS]), None);
        // The client dropped text (here: the reply ends earlier).
        assert_eq!(run(&history, &[BOS, INST, 100, INST_END, 100, EOS]), None);
        // The client dropped the reasoning markers.
        let thought = [BOS, INST, 100, INST_END, THINK, 100, THINK_END, 102, EOS];
        assert_eq!(run(&thought, &[BOS, INST, 100, INST_END, 100, 101, EOS]), None);
        // The prompt ends inside the history.
        assert_eq!(run(&history, &[BOS, INST, 100, INST_END, 100, 101]), None);
        // An unknown token cannot be decoded.
        assert_eq!(run(&history, &[BOS, INST, 100, INST_END, 999, EOS]), None);
    }

    #[test]
    fn reserialized_tool_arguments_keep_the_generated_tokens() {
        // The model wrote `{"a": 1}`, the client sent back `{"a":1}`.
        let history = [BOS, INST, 100, INST_END, 102, TOOL_CALLS, 103, ARGS, 110, 112, EOS];
        let sent = [BOS, INST, 100, INST_END, 102, TOOL_CALLS, 103, ARGS, 111, 112, EOS, INST, 100, INST_END];
        let r = run(&history, &sent).expect("same arguments");
        assert_eq!(r.runs, 1);
        assert_eq!(r.prompt, [&history[..], &[INST, 100, INST_END]].concat());
        // Other values are other arguments.
        let mut other = sent;
        other[9] = 113;
        assert_eq!(run(&history, &other), None);
        // Outside tool arguments the text itself counts, JSON or not.
        let history = [BOS, INST, 100, INST_END, 110, 112, EOS];
        assert_eq!(run(&history, &[BOS, INST, 100, INST_END, 111, 112, EOS]), None);
    }

    #[test]
    fn same_json_ignores_only_whitespace_and_escapes() {
        for (a, b) in [
            (r#"{"a": 1, "b": [true, null]}"#, r#"{"a":1,"b":[true,null]}"#),
            ("{\n  \"a\": {}\n}\n", r#"{"a":{}}"#),
            (r#"{"p": "a\/b\u00fc\n"}"#, r#"{"p":"a/bü\n"}"#),
            (r#"{"q": "say \"x: y\", \\"}"#, r#"{"q":"say \"x: y\", \\"}"#),
            ("", " "),
        ] {
            assert!(same_json(a, b), "{a} vs {b}");
            assert!(same_json(b, a), "{b} vs {a}");
        }
        for (a, b) in [
            // Whitespace inside a string is content.
            (r#"{"a": "x y"}"#, r#"{"a":"xy"}"#),
            (r#"{"a": "x: y"}"#, r#"{"a":"x:y"}"#),
            (r#"{"a": 1, "b": 2}"#, r#"{"b":2,"a":1}"#),
            (r#"{"a": 1, "a": 2}"#, r#"{"a":2}"#),
            (r#"{"a": 1}"#, r#"{"a":"1"}"#),
            (r#"{"a": 1.0}"#, r#"{"a":1}"#),
            ("[1 2]", "[12]"),
            (r#"{"a": 1}"#, r#"{"a":1"#),
            // Cut off inside a string, also behind an escaped quote.
            (r#"{"a": "x"#, r#"{"a":"x"#),
            (r#"{"a": "x\""#, r#"{"a":"x\""#),
        ] {
            assert!(!same_json(a, b), "{a} vs {b}");
            assert!(!same_json(b, a), "{b} vs {a}");
        }
    }

    #[test]
    fn text_that_decoded_lossily_does_not_realign() {
        // A reply cut off inside a character: other bytes would look the same.
        let history = [BOS, INST, 100, INST_END, 100, 106, EOS];
        assert_eq!(run(&history, &[BOS, INST, 100, INST_END, 100, 107, EOS, INST]), None);
    }

    #[test]
    fn a_history_that_is_already_a_prefix_needs_no_realignment() {
        let history = [BOS, INST, 100, INST_END, 102, EOS];
        assert_eq!(run(&history, &[&history[..], &[INST]].concat()), None);
    }
}
