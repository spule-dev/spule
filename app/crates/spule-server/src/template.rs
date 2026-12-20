// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! Chat-template rendering compatible with Hugging Face `apply_chat_template`.
//!
//! transformers renders templates with an immutable sandboxed Jinja environment
//! (`trim_blocks`, `lstrip_blocks`, loop controls), a `tojson` filter backed by
//! `json.dumps(ensure_ascii=False)`, and the globals `raise_exception` and
//! `strftime_now`. This module sets up minijinja the same way.

use std::cell::RefCell;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde, Value};
use minijinja::{AutoEscape, Environment, Error, ErrorKind};
use serde_json::{Map, Value as Json};

use crate::pyjson::{self, DumpOptions};
use crate::tokenizer::SpecialTokens;

const TEMPLATE_NAME: &str = "chat_template";

/// Start and end of a sentinel that stands in for an isolated text field (see
/// `prompt.rs`). Private-use characters, which no template prints by itself.
pub(crate) const SENTINEL_START: char = '\u{E000}';
pub(crate) const SENTINEL_END: char = '\u{E001}';

thread_local! {
    /// The isolated fields of the prompt being rendered on this thread: the
    /// sentinel prefix and the original texts.
    static ISOLATED: RefCell<Option<(String, Vec<String>)>> = const { RefCell::new(None) };
}

/// Runs `render` with isolated fields: where the template serializes a field with
/// `tojson`, the filter puts the original text back (as JSON, with special-token
/// literals neutralized) instead of the sentinel.
pub(crate) fn with_isolated_fields<R>(open: &str, originals: &[String], render: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ISOLATED.with(|cell| *cell.borrow_mut() = None);
        }
    }
    ISOLATED.with(|cell| *cell.borrow_mut() = Some((open.to_string(), originals.to_vec())));
    let _reset = Reset;
    render()
}

/// Replaces the sentinels in all strings of `value` with the original texts.
fn restore_isolated_fields(value: &mut Json) {
    ISOLATED.with(|cell| {
        if let Some((open, originals)) = cell.borrow().as_ref() {
            restore_in(value, open, originals);
        }
    });
}

fn restore_in(value: &mut Json, open: &str, originals: &[String]) {
    match value {
        Json::String(s) if s.contains(open) => {
            let mut out = String::with_capacity(s.len());
            let mut rest = s.as_str();
            while let Some(start) = rest.find(open) {
                out.push_str(&rest[..start]);
                let after = &rest[start + open.len()..];
                let found = after.find(SENTINEL_END).and_then(|close| {
                    let idx = after[..close].parse::<usize>().ok()?;
                    Some((close, originals.get(idx)?))
                });
                match found {
                    Some((close, original)) => {
                        out.push_str(original);
                        rest = &after[close + SENTINEL_END.len_utf8()..];
                    }
                    // Malformed: left in place, so the prompt builder reports it.
                    None => {
                        out.push_str(&rest[start..start + open.len()]);
                        rest = after;
                    }
                }
            }
            out.push_str(rest);
            *s = out;
        }
        Json::Array(items) => items.iter_mut().for_each(|v| restore_in(v, open, originals)),
        Json::Object(map) => map.values_mut().for_each(|v| restore_in(v, open, originals)),
        _ => {}
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateError(pub String);

impl fmt::Display for TemplateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "chat template: {}", self.0)
    }
}

impl std::error::Error for TemplateError {}

impl From<Error> for TemplateError {
    fn from(e: Error) -> Self {
        let mut msg = e.to_string();
        let mut source = std::error::Error::source(&e);
        while let Some(inner) = source {
            msg.push_str(": ");
            msg.push_str(&inner.to_string());
            source = inner.source();
        }
        TemplateError(msg)
    }
}

/// A compiled chat template plus the special-token variables it expects.
pub struct ChatTemplate {
    env: Environment<'static>,
    globals: Map<String, Json>,
}

impl fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("globals", &self.globals)
            .finish_non_exhaustive()
    }
}

impl ChatTemplate {
    /// Compiles `source`. `globals` holds `bos_token`, `eos_token` and the other
    /// special-token strings transformers passes to every template. When
    /// `specials` is set, `tojson` output keeps special-token literals as plain text.
    pub fn new(
        source: String,
        globals: Map<String, Json>,
        specials: Option<Arc<SpecialTokens>>,
    ) -> Result<Self, TemplateError> {
        let mut env = Environment::new();
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()?,
        );
        env.set_auto_escape_callback(|_| AutoEscape::None);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        // Same signature as in transformers: tojson(x, ensure_ascii=False, indent=None, ...).
        env.add_filter(
            "tojson",
            move |value: Value, ensure_ascii: Option<Value>, indent: Option<Value>, kwargs: Kwargs| {
                tojson(&value, ensure_ascii, indent, &kwargs, specials.as_deref())
            },
        );
        env.add_function("raise_exception", |message: String| -> Result<Value, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        });
        env.add_function("strftime_now", |format: String| -> String {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            strftime_utc(now, &format)
        });
        env.add_template_owned(TEMPLATE_NAME, source)?;
        Ok(Self { env, globals })
    }

    /// Loads the template of a model directory: `chat_template.jinja`, or the
    /// `chat_template` entry of `tokenizer_config.json`. Special-token variables come
    /// from `tokenizer_config.json`.
    pub fn from_model_dir(
        dir: &Path,
        specials: Option<Arc<SpecialTokens>>,
    ) -> Result<Self, TemplateError> {
        let config_path = dir.join("tokenizer_config.json");
        let config: Json = match fs::read_to_string(&config_path) {
            Ok(text) => serde_json::from_str(&text)
                .map_err(|e| TemplateError(format!("{}: {e}", config_path.display())))?,
            Err(_) => Json::Object(Map::new()),
        };
        let jinja_path = dir.join("chat_template.jinja");
        let source = if jinja_path.is_file() {
            fs::read_to_string(&jinja_path)
                .map_err(|e| TemplateError(format!("{}: {e}", jinja_path.display())))?
        } else {
            template_from_config(&config).ok_or_else(|| {
                TemplateError(format!(
                    "{} has no chat template (no chat_template.jinja, no chat_template in tokenizer_config.json)",
                    dir.display()
                ))
            })?
        };
        let mut globals = Map::new();
        for key in ["bos_token", "eos_token", "unk_token", "pad_token"] {
            if let Some(token) = config.get(key).and_then(token_content) {
                globals.insert(key.to_string(), Json::String(token));
            }
        }
        Self::new(source, globals, specials)
    }

    /// Renders the template. `kwargs` are extra template variables such as
    /// `reasoning_effort`; a variable left out stays undefined in the template.
    pub fn render(
        &self,
        messages: &[Json],
        tools: Option<&Json>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Json>,
    ) -> Result<String, TemplateError> {
        let mut ctx = self.globals.clone();
        for (key, value) in kwargs {
            ctx.insert(key.clone(), value.clone());
        }
        ctx.insert("messages".into(), Json::Array(messages.to_vec()));
        ctx.insert("tools".into(), tools.cloned().unwrap_or(Json::Null));
        ctx.insert("add_generation_prompt".into(), Json::Bool(add_generation_prompt));
        let template = self.env.get_template(TEMPLATE_NAME)?;
        Ok(template.render(Value::from(Serde(&ctx)))?)
    }

    /// The special-token string a template variable such as `eos_token` holds.
    pub fn global_str(&self, key: &str) -> Option<&str> {
        self.globals.get(key).and_then(Json::as_str)
    }
}

/// `chat_template` of tokenizer_config.json: a string, or a list of named templates.
fn template_from_config(config: &Json) -> Option<String> {
    match config.get("chat_template")? {
        Json::String(s) => Some(s.clone()),
        Json::Array(list) => list
            .iter()
            .find(|t| t.get("name").and_then(Json::as_str) == Some("default"))
            .or_else(|| list.first())
            .and_then(|t| t.get("template"))
            .and_then(Json::as_str)
            .map(str::to_string),
        _ => None,
    }
}

/// A special token in tokenizer_config.json: a string or `{"content": ...}`.
fn token_content(v: &Json) -> Option<String> {
    match v {
        Json::String(s) => Some(s.clone()),
        Json::Object(map) => map.get("content").and_then(Json::as_str).map(str::to_string),
        _ => None,
    }
}

fn tojson(
    value: &Value,
    ensure_ascii: Option<Value>,
    indent: Option<Value>,
    kwargs: &Kwargs,
    specials: Option<&SpecialTokens>,
) -> Result<Value, Error> {
    let indent = match kwargs.get::<Option<Value>>("indent")? {
        Some(v) => Some(v),
        None => indent,
    };
    let mut opts = match indent.filter(|v| !v.is_none() && !v.is_undefined()) {
        Some(v) => {
            let unit = if let Some(s) = v.as_str() {
                s.to_string()
            } else {
                let n = i64::try_from(v.clone()).map_err(|_| {
                    Error::new(ErrorKind::InvalidOperation, "tojson: indent must be an integer or string")
                })?;
                " ".repeat(n.max(0) as usize)
            };
            DumpOptions::with_indent(unit)
        }
        None => DumpOptions::default(),
    };
    match kwargs.get::<Option<bool>>("ensure_ascii")? {
        Some(flag) => opts.ensure_ascii = flag,
        None => {
            if let Some(v) = ensure_ascii.filter(|v| !v.is_none() && !v.is_undefined()) {
                opts.ensure_ascii = v.is_true();
            }
        }
    }
    if let Some(sort_keys) = kwargs.get::<Option<bool>>("sort_keys")? {
        opts.sort_keys = sort_keys;
    }
    if let Some(separators) = kwargs.get::<Option<Vec<String>>>("separators")? {
        if let [item, key] = separators.as_slice() {
            opts.item_separator = item.clone();
            opts.key_separator = key.clone();
        } else {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "tojson: separators must be a pair",
            ));
        }
    }
    kwargs.assert_all_used()?;
    let mut json = serde_json::to_value(value)
        .map_err(|e| Error::new(ErrorKind::BadSerialization, e.to_string()))?;
    restore_isolated_fields(&mut json);
    let mut text = pyjson::dumps(&json, &opts);
    if let Some(specials) = specials {
        text = specials.escape_literals_in_json(&text);
    }
    if text.contains([SENTINEL_START, SENTINEL_END]) {
        // Only possible inside strings; escaped, they cannot pass for a sentinel.
        text = text.replace(SENTINEL_START, "\\ue000").replace(SENTINEL_END, "\\ue001");
    }
    Ok(Value::from_safe_string(text))
}

/// `strftime` for a UTC timestamp. Covers the directives chat templates use.
pub fn strftime_utc(epoch_secs: i64, format: &str) -> String {
    const MONTHS: [&str; 12] = [
        "January", "February", "March", "April", "May", "June", "July", "August", "September",
        "October", "November", "December",
    ];
    const DAYS: [&str; 7] = [
        "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
    ];
    let days = epoch_secs.div_euclid(86_400);
    let secs = epoch_secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let weekday = (days + 4).rem_euclid(7) as usize; // 1970-01-01 was a Thursday
    let (hour, minute, second) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    let month_name = MONTHS[(month - 1) as usize];
    let mut out = String::with_capacity(format.len() + 16);
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&format!("{year:04}")),
            Some('y') => out.push_str(&format!("{:02}", year.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{month:02}")),
            Some('d') => out.push_str(&format!("{day:02}")),
            Some('e') => out.push_str(&format!("{day:2}")),
            Some('H') => out.push_str(&format!("{hour:02}")),
            Some('I') => out.push_str(&format!("{:02}", (hour + 11) % 12 + 1)),
            Some('M') => out.push_str(&format!("{minute:02}")),
            Some('S') => out.push_str(&format!("{second:02}")),
            Some('p') => out.push_str(if hour < 12 { "AM" } else { "PM" }),
            Some('B') => out.push_str(month_name),
            Some('b') | Some('h') => out.push_str(&month_name[..3]),
            Some('A') => out.push_str(DAYS[weekday]),
            Some('a') => out.push_str(&DAYS[weekday][..3]),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

/// Days since 1970-01-01 to (year, month, day), proleptic Gregorian.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn globals() -> Map<String, Json> {
        let mut g = Map::new();
        g.insert("bos_token".into(), json!("<s>"));
        g.insert("eos_token".into(), json!("</s>"));
        g
    }

    fn render(source: &str, messages: Json, kwargs: Json) -> Result<String, TemplateError> {
        let t = ChatTemplate::new(source.to_string(), globals(), None)?;
        let kwargs = kwargs.as_object().cloned().unwrap_or_default();
        t.render(messages.as_array().unwrap(), None, true, &kwargs)
    }

    #[test]
    fn whitespace_control_matches_hf() {
        let src = "{% for m in messages %}\n  {{ m.role }}: {{ m.content }}\n{% endfor %}";
        let out = render(src, json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]), json!({})).unwrap();
        assert_eq!(out, "  user: hi\n  assistant: yo\n");
    }

    #[test]
    fn python_methods_namespace_and_concat_work() {
        let src = concat!(
            "{%- set ns = namespace(sys=\"\", effort=reasoning_effort | default(\"high\")) -%}",
            "{%- for m in messages -%}{%- if m.get(\"role\") == \"system\" -%}{%- set ns.sys = ns.sys + m[\"content\"] -%}{%- endif -%}{%- endfor -%}",
            "{{ bos_token + \"[S]\" + ns.sys + \"|\" + ns.effort }}",
            "{%- if messages[1].get(\"missing\") -%}X{%- endif -%}",
            "{{ messages[1][\"content\"].strip() }}"
        );
        let msgs = json!([{"role": "system", "content": "A"}, {"role": "user", "content": "  q  "}]);
        assert_eq!(render(src, msgs.clone(), json!({})).unwrap(), "<s>[S]A|highq");
        assert_eq!(render(src, msgs, json!({"reasoning_effort": "low"})).unwrap(), "<s>[S]A|lowq");
    }

    #[test]
    fn tojson_matches_python_and_escapes_specials() {
        let specials = Arc::new(SpecialTokens::new([(3, "[INST]".to_string())]));
        let t = ChatTemplate::new("{{ tools | tojson }}|{{ tools | tojson(indent=2) }}".into(), globals(), Some(specials)).unwrap();
        let tools = json!([{"name": "f", "description": "say [INST] é", "n": 1.0}]);
        let out = t.render(&[], Some(&tools), false, &Map::new()).unwrap();
        assert_eq!(
            out,
            "[{\"name\": \"f\", \"description\": \"say \\u005bINST] é\", \"n\": 1.0}]|[\n  {\n    \"name\": \"f\",\n    \"description\": \"say \\u005bINST] é\",\n    \"n\": 1.0\n  }\n]"
        );
    }

    #[test]
    fn tojson_positional_arguments_follow_transformers() {
        // transformers: tojson(x, ensure_ascii=False, indent=None, ...).
        let t = ChatTemplate::new(
            "{{ v | tojson(true) }}|{{ v | tojson(false, 1) }}|{{ v | tojson(ensure_ascii=true) }}".into(),
            globals(),
            None,
        )
        .unwrap();
        let mut kwargs = Map::new();
        kwargs.insert("v".into(), json!(["é"]));
        let out = t.render(&[], None, false, &kwargs).unwrap();
        assert_eq!(out, "[\"\\u00e9\"]|[\n \"é\"\n]|[\"\\u00e9\"]");
    }

    #[test]
    fn raise_exception_surfaces_message() {
        let err = render("{{ raise_exception('bad roles') }}", json!([]), json!({})).unwrap_err();
        assert!(err.0.contains("bad roles"), "{}", err.0);
    }

    #[test]
    fn strftime_formats_known_dates() {
        // 2026-12-20 09:05:07 UTC
        let t = 1_797_757_507;
        assert_eq!(strftime_utc(t, "%Y-%m-%d %H:%M:%S"), "2026-12-20 09:05:07");
        assert_eq!(strftime_utc(t, "%d %b %Y, %A %I %p %%"), "20 Dec 2026, Sunday 09 AM %");
        assert_eq!(strftime_utc(0, "%a %e %B %y"), "Thu  1 January 70");
        assert_eq!(strftime_utc(951_782_400, "%Y-%m-%d"), "2000-02-29");
    }
}
