// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! JSON serialization matching Python's `json.dumps`.
//!
//! Hugging Face chat templates call `tojson`, which transformers maps to
//! `json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`.
//! Prompts must match the reference renderer byte for byte, so this module
//! reproduces Python's separators, string escaping and float formatting.

use std::fmt::Write as _;

use serde_json::{Number, Value};

/// Options of `json.dumps` that chat templates use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DumpOptions {
    pub indent: Option<String>,
    pub item_separator: String,
    pub key_separator: String,
    pub ensure_ascii: bool,
    pub sort_keys: bool,
}

impl Default for DumpOptions {
    fn default() -> Self {
        Self {
            indent: None,
            item_separator: ", ".to_string(),
            key_separator: ": ".to_string(),
            ensure_ascii: false,
            sort_keys: false,
        }
    }
}

impl DumpOptions {
    /// Python switches the default item separator to `","` once an indent is set.
    pub fn with_indent(indent: String) -> Self {
        Self {
            indent: Some(indent),
            item_separator: ",".to_string(),
            ..Self::default()
        }
    }
}

/// Serializes `value` like Python's `json.dumps` with the given options.
pub fn dumps(value: &Value, opts: &DumpOptions) -> String {
    let mut out = String::new();
    write_value(&mut out, value, opts, 0);
    out
}

/// Escapes `s` as the body of a JSON string (without the surrounding quotes).
pub fn escape_str(s: &str, ensure_ascii: bool) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    write_string_body(&mut out, s, ensure_ascii);
    out
}

fn write_value(out: &mut String, value: &Value, opts: &DumpOptions, depth: usize) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => write_number(out, n),
        Value::String(s) => {
            out.push('"');
            write_string_body(out, s, opts.ensure_ascii);
            out.push('"');
        }
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(&opts.item_separator);
                }
                newline_indent(out, opts, depth + 1);
                write_value(out, item, opts, depth + 1);
            }
            newline_indent(out, opts, depth);
            out.push(']');
        }
        Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            if opts.sort_keys {
                // Rust compares UTF-8 bytes, which orders like Python's code points.
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            out.push('{');
            for (i, (key, item)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(&opts.item_separator);
                }
                newline_indent(out, opts, depth + 1);
                out.push('"');
                write_string_body(out, key, opts.ensure_ascii);
                out.push('"');
                out.push_str(&opts.key_separator);
                write_value(out, item, opts, depth + 1);
            }
            newline_indent(out, opts, depth);
            out.push('}');
        }
    }
}

fn newline_indent(out: &mut String, opts: &DumpOptions, depth: usize) {
    if let Some(indent) = &opts.indent {
        out.push('\n');
        for _ in 0..depth {
            out.push_str(indent);
        }
    }
}

fn write_number(out: &mut String, n: &Number) {
    if let Some(i) = n.as_i64() {
        let _ = write!(out, "{i}");
    } else if let Some(u) = n.as_u64() {
        let _ = write!(out, "{u}");
    } else if let Some(f) = n.as_f64() {
        out.push_str(&python_float_repr(f));
    }
}

fn write_string_body(out: &mut String, s: &str, ensure_ascii: bool) {
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            // Like Python, ensure_ascii also escapes DEL.
            c if ensure_ascii && (c as u32) >= 0x7f => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
}

/// Python's `repr(float)`: shortest round-trip digits, positional notation for
/// decimal exponents in `[-4, 16)` and `e-07` / `e+16` style exponents otherwise.
pub fn python_float_repr(f: f64) -> String {
    if f.is_nan() {
        return "NaN".to_string();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0" } else { "0.0" }.to_string();
    }
    // `{:e}` yields the shortest round-trip digits as `d.ddde<exp>`.
    let sci = format!("{f:e}");
    let (mantissa, exp) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let mut s = String::with_capacity(digits.len() + 8);
    if negative {
        s.push('-');
    }
    if (-4..16).contains(&exp) {
        if exp >= 0 {
            let int_len = exp as usize + 1;
            if digits.len() <= int_len {
                s.push_str(&digits);
                s.extend(std::iter::repeat_n('0', int_len - digits.len()));
                s.push_str(".0");
            } else {
                s.push_str(&digits[..int_len]);
                s.push('.');
                s.push_str(&digits[int_len..]);
            }
        } else {
            s.push_str("0.");
            s.extend(std::iter::repeat_n('0', (-exp - 1) as usize));
            s.push_str(&digits);
        }
    } else {
        s.push_str(&digits[..1]);
        if digits.len() > 1 {
            s.push('.');
            s.push_str(&digits[1..]);
        }
        s.push('e');
        s.push(if exp < 0 { '-' } else { '+' });
        let _ = write!(s, "{:02}", exp.abs());
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn default_separators_match_python() {
        let v = json!({"type": "function", "function": {"name": "f", "params": [1, 2.5, true, null]}});
        assert_eq!(
            dumps(&v, &DumpOptions::default()),
            r#"{"type": "function", "function": {"name": "f", "params": [1, 2.5, true, null]}}"#
        );
    }

    #[test]
    fn indent_layout_matches_python() {
        let v = json!({"a": [1, {}], "b": []});
        let expected = "{\n  \"a\": [\n    1,\n    {}\n  ],\n  \"b\": []\n}";
        assert_eq!(dumps(&v, &DumpOptions::with_indent("  ".into())), expected);
    }

    #[test]
    fn string_escaping_matches_python() {
        let v = json!("a\"b\\c\nd\te\u{1}f/é😀<>&'");
        assert_eq!(dumps(&v, &DumpOptions::default()), "\"a\\\"b\\\\c\\nd\\te\\u0001f/é😀<>&'\"");
        let ascii = DumpOptions {
            ensure_ascii: true,
            ..DumpOptions::default()
        };
        assert_eq!(dumps(&json!("é😀"), &ascii), "\"\\u00e9\\ud83d\\ude00\"");
        // DEL is escaped with ensure_ascii only, as in Python.
        assert_eq!(dumps(&json!("a\u{7f}"), &ascii), "\"a\\u007f\"");
        assert_eq!(dumps(&json!("a\u{7f}"), &DumpOptions::default()), "\"a\u{7f}\"");
    }

    #[test]
    fn sort_keys_orders_by_code_point() {
        let v = json!({"b": 1, "a": 2, "Z": 3});
        let opts = DumpOptions {
            sort_keys: true,
            ..DumpOptions::default()
        };
        assert_eq!(dumps(&v, &opts), r#"{"Z": 3, "a": 2, "b": 1}"#);
    }

    #[test]
    fn float_repr_matches_python() {
        let cases = [
            (1.0, "1.0"),
            (0.1, "0.1"),
            (2.5, "2.5"),
            (-3.25, "-3.25"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1.5e-7, "1.5e-07"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (123456.789, "123456.789"),
            (-0.0, "-0.0"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
        ];
        for (f, expected) in cases {
            assert_eq!(python_float_repr(f), expected, "repr({f})");
        }
    }
}
