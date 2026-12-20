// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! Stop sequences (`stop` in the OpenAI API) on streamed content.
//!
//! Text that might be the start of a stop sequence is held back until the next
//! delta shows whether it matches, so a stop sequence never reaches the client,
//! even when it is split across tokens.

#[derive(Debug, Default)]
pub struct StopMatcher {
    stops: Vec<String>,
    /// Longest stop sequence minus one byte: the most text that can be held back.
    hold: usize,
    buffer: String,
}

impl StopMatcher {
    pub fn new(stops: impl IntoIterator<Item = String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let hold = stops.iter().map(String::len).max().unwrap_or(0).saturating_sub(1);
        Self {
            stops,
            hold,
            buffer: String::new(),
        }
    }

    pub fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    /// Feeds content. Returns the text that can be sent now, and whether a stop
    /// sequence matched (text from the match on is dropped).
    pub fn push(&mut self, text: &str) -> (String, bool) {
        if !self.is_active() {
            return (text.to_string(), false);
        }
        self.buffer.push_str(text);
        let first_match = self
            .stops
            .iter()
            .filter_map(|stop| self.buffer.find(stop.as_str()))
            .min();
        if let Some(pos) = first_match {
            let out = self.buffer[..pos].to_string();
            self.buffer.clear();
            return (out, true);
        }
        let mut split = self.buffer.len().saturating_sub(self.hold);
        while !self.buffer.is_char_boundary(split) {
            split -= 1;
        }
        let rest = self.buffer.split_off(split);
        (std::mem::replace(&mut self.buffer, rest), false)
    }

    /// Releases held-back text, e.g. when content ends or a tool call starts.
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inactive_matcher_passes_everything() {
        let mut m = StopMatcher::new(Vec::new());
        assert_eq!(m.push("abc"), ("abc".into(), false));
    }

    #[test]
    fn stop_split_across_deltas_is_cut() {
        let mut m = StopMatcher::new(vec!["###".to_string(), "ENDE".to_string()]);
        let mut sent = String::new();
        for piece in ["Hallo ", "Welt E", "N", "DE und mehr"] {
            let (out, stopped) = m.push(piece);
            sent.push_str(&out);
            if stopped {
                assert_eq!(sent, "Hallo Welt ");
                return;
            }
        }
        panic!("stop sequence not found");
    }

    #[test]
    fn held_text_is_released_when_no_match() {
        let mut m = StopMatcher::new(vec!["STOP".to_string()]);
        let (a, _) = m.push("abcST");
        let (b, _) = m.push("x");
        let rest = m.flush();
        assert_eq!(format!("{a}{b}{rest}"), "abcSTx");
    }

    #[test]
    fn earliest_match_wins_and_utf8_is_respected() {
        let mut m = StopMatcher::new(vec!["Ü".to_string(), "zz".to_string()]);
        let (out, stopped) = m.push("aäzzbÜ");
        assert!(stopped);
        assert_eq!(out, "aä");
    }
}
