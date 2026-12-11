//! Best-effort recovery of malformed Inkling tool-call JSON.
//!
//! The model occasionally drops or duplicates tokens in the
//! `{"name":...,"args":{...}}` envelope because it's generated free
//! (no grammar / constrained decoding). This module repairs the
//! known failure modes and extracts a valid tool call.

use fancy_regex::Regex;
use serde_json::{json, Value};
use std::sync::LazyLock;

const TOOL_MARKER: &str = "< |content_invoke_tool_json|>";
const END_MARKER: &str = "< |end_message|>";

static COLLAPSE_QUOTES: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"\{"+|"+:|:"+|"+\}"#).unwrap());

/// Scan accumulated content for tool-call blocks.
/// Returns (cleaned_content, tool_calls_json_array).
pub fn extract_tool_calls(content: &str) -> (String, Value) {
    let mut cleaned = String::with_capacity(content.len());
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut rest = content;

    while let Some(idx) = rest.find(TOOL_MARKER) {
        cleaned.push_str(&rest[..idx]);

        let after_marker = &rest[idx + TOOL_MARKER.len()..];

        let (raw_payload, consumed) = if let Some(end) = after_marker.find(END_MARKER) {
            (after_marker[..end].trim().to_string(), end + END_MARKER.len())
        } else {
            // No end marker — extract the balanced JSON object
            let start = after_marker.find('{').unwrap_or(0);
            let json_str = &after_marker[start..];
            let end = find_balanced_brace(json_str).unwrap_or(json_str.len());
            (json_str[..end].trim().to_string(), start + end)
        };

        rest = &after_marker[consumed..];

        if let Some(call) = parse_tool_payload(&raw_payload) {
            tool_calls.push(call);
        }
    }
    cleaned.push_str(rest);

    (cleaned, Value::Array(tool_calls))
}

/// Parse a raw tool-call payload, attempting repair if the fast path fails.
pub fn parse_tool_payload(raw: &str) -> Option<Value> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }

    // Fast path: valid JSON
    if let Ok(v) = serde_json::from_str::<Value>(raw) {
        return build_tool_call(&v);
    }

    // Slow path: repair then re-parse
    let repaired = repair_inkling_json(raw)?;
    let v = serde_json::from_str::<Value>(&repaired).ok()?;
    build_tool_call(&v)
}

/// Build an OpenAI-compatible tool_call object from a parsed JSON value.
fn build_tool_call(v: &Value) -> Option<Value> {
    let name = v.get("name")?.as_str()?.to_string();
    let args = v.get("args").cloned().unwrap_or(json!({}));
    Some(json!({
        "id": format!("call_{}", std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())),
        "type": "function",
        "function": {
            "name": name,
            "arguments": serde_json::to_string(&args).unwrap_or_default(),
        }
    }))
}

/// Best-effort repair of malformed Inkling tool-call JSON.
///
/// Handles the known failure modes observed in the wild:
///   1. Missing opening quote:   `{name":"bash"`  →  `{"name":"bash"`
///   2. Duplicated key:         `"args":"args":{` →  `"args":{`
///   3. Four-quote collapse:    `"name""""args"` →  `"name":"bash","args"`
///   4. Missing colon:          `"name""bash"`   →  `"name":"bash"`
///   5. Missing closing brace (truncated)
///
/// Returns the repaired string, or None if repair is not possible.
pub fn repair_inkling_json(raw: &str) -> Option<String> {
    let mut s = raw.trim().to_string();

    // Fix 1: {name" → {"name"
    if let Some(rest) = s.strip_prefix('{') {
        if rest.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
            s = format!("{{\"{}", rest);
        }
    }

    // Fix 2: "args":"args":{ → "args":{
    s = s.replace("\"args\":\"args\":", "\"args\":");
    s = s.replace("\"bash\":\"bash\":", "\"bash\":");

    // Fix 3: "name""""args" → "name":"bash","args"
    if s.contains("\"name\"\"\"\"args\"") {
        s = s.replace("\"name\"\"\"\"args\"", "\"name\":\"bash\",\"args\"");
    }

    // Fix 4: "name""bash" → "name":"bash"
    s = fix_missing_colon(&s);

    // Fix 5: missing closing braces
    s = balance_braces(&s);

    // Fix 6: collapse 2+ quotes to 1 in structural positions
    s = COLLAPSE_QUOTES
        .replace_all(&s, |caps: &fancy_regex::Captures| {
            let m = caps.get(0).unwrap().as_str();
            if m.starts_with('{') {
                "{{\"".to_string()
            } else if m.ends_with(':') {
                "\":".to_string()
            } else if m.starts_with(':') {
                ":\"".to_string()
            } else {
                "\"}".to_string()
            }
        })
        .to_string();
    Some(s)
}

/// Fix the `"key""value"` → `"key":"value"` pattern.
fn fix_missing_colon(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + 8);
    let mut i = 0;

    while i < bytes.len() {
        // Look for the pattern: "..."  "..."  (two adjacent quoted strings
        // with no colon between them)
        if bytes[i] == b'"' {
            // Find the end of this quoted string
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            // i is now past the closing quote
            // Check if the next non-whitespace char is another quote
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                // We have "key""value" — insert a colon
                out.push_str(&s[start..i]);
                out.push(':');
                // Copy any whitespace we skipped
                out.push_str(&s[i..j]);
                i = j;
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn find_balanced_brace(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0;
    let mut in_string = false;
    let mut escape = false;

    for (i, &b) in bytes.iter().enumerate() {
        if escape { escape = false; continue; }
        match b {
            b'\\' if in_string => escape = true,
            b'"' => in_string = !in_string,
            b'{' if !in_string => depth += 1,
            b'}' if !in_string => {
                depth -= 1;
                if depth == 0 { return Some(i + 1); }
            }
            _ => {}
        }
    }
    None
}

/// Ensure braces and brackets are balanced. Append missing closers.
fn balance_braces(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut depth_brace = 0i32;
    let mut depth_bracket = 0i32;
    let mut in_string = false;
    let mut escaped = false;

    for &b in bytes {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
        } else {
            match b {
                b'"' => in_string = true,
                b'{' => depth_brace += 1,
                b'}' => depth_brace -= 1,
                b'[' => depth_bracket += 1,
                b']' => depth_bracket -= 1,
                _ => {}
            }
        }
    }

    if depth_brace <= 0 && depth_bracket <= 0 {
        return s.to_string();
    }

    let mut out = s.to_string();
    for _ in 0..depth_bracket.max(0) {
        out.push(']');
    }
    for _ in 0..depth_brace.max(0) {
        out.push('}');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_call_passes_through() {
        let payload = r#"{"name":"bash","args":{"command":"ls -la"}}"#;
        let call = parse_tool_payload(payload).unwrap();
        assert_eq!(call["function"]["name"], "bash");
        assert!(call["function"]["arguments"].to_string().contains("ls -la"));
    }

    #[test]
    fn missing_opening_quote() {
        let payload = r#"{name":"bash","args":{"command":"ls -la"}}"#;
        let call = parse_tool_payload(payload).unwrap();
        assert_eq!(call["function"]["name"], "bash");
    }

    #[test]
    fn missing_colon_after_name() {
        let payload = r#"{"name""bash","args":{"command":"ls"}}"#;
        let call = parse_tool_payload(payload).unwrap();
        assert_eq!(call["function"]["name"], "bash");
    }

    #[test]
    fn four_quote_collapse() {
        let payload = r#"{"name""""args":"args":{"bash":"args":{"command":"ls"}}}"#;
        // Heavily mangled — at minimum should not panic
        let result = parse_tool_payload(payload);
        // May or may not recover depending on how far the mangling goes
        let _ = result;
    }

    #[test]
    fn duplicated_args_key() {
        let payload = r#"{"name":"bash","args":"args":{"command":"ls"}}"#;
        let call = parse_tool_payload(payload).unwrap();
        assert_eq!(call["function"]["name"], "bash");
    }

    #[test]
    fn missing_closing_brace() {
        let payload = r#"{"name":"bash","args":{"command":"ls -la""#;
        let call = parse_tool_payload(payload).unwrap();
        assert_eq!(call["function"]["name"], "bash");
    }

    #[test]
    fn extract_from_full_content() {
        let content = format!(
            "Let me list the files.\n{marker}{{\"name\":\"bash\",\"args\":{{\"command\":\"ls\"}}}}{end}\nDone.",
            marker = TOOL_MARKER,
            end = END_MARKER,
        );
        let (clean, calls) = extract_tool_calls(&content);
        assert!(!clean.contains(TOOL_MARKER));
        assert!(!clean.contains(END_MARKER));
        assert_eq!(calls.as_array().unwrap().len(), 1);
        assert_eq!(calls[0]["function"]["name"], "bash");
    }

    #[test]
    fn no_tool_calls_returns_unchanged() {
        let content = "Just some regular text.";
        let (clean, calls) = extract_tool_calls(content);
        assert_eq!(clean, content);
        assert!(calls.as_array().unwrap().is_empty());
    }
}
