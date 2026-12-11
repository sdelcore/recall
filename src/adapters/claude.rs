use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read};

const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;
#[derive(Clone, Debug, PartialEq)]
pub struct ClaudeSession {
    pub session_id: Option<String>,
    pub records: Vec<ClaudeRecord>,
    pub unsupported: Vec<UnsupportedEntry>,
    pub incomplete_tail: bool,
    pub agent_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClaudeRecord {
    pub id: Option<String>,
    pub parent_id: Option<String>,
    pub timestamp: Option<String>,
    pub kind: String,
    pub data: Value,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UnsupportedEntry {
    pub line: usize,
    pub entry_type: Option<String>,
    pub data: Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    Io(String),
    InvalidJson { line: usize, error: String },
    LineTooLong { line: usize, max_bytes: usize },
    MissingSession { line: usize },
    MixedSession { line: usize },
    ExpansionTooLarge,
}
impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::InvalidJson { line, error } => {
                write!(f, "invalid Claude JSONL on line {line}: {error}")
            }
            Self::LineTooLong { line, max_bytes } => {
                write!(f, "Claude JSONL line {line} exceeds {max_bytes} bytes")
            }
            Self::MissingSession { line } => {
                write!(f, "Claude JSONL record lacks a session ID on line {line}")
            }
            Self::MixedSession { line } => write!(
                f,
                "Claude JSONL contains conflicting session IDs on line {line}"
            ),
            Self::ExpansionTooLarge => write!(f, "Claude transcript expands beyond capture limit"),
        }
    }
}
impl std::error::Error for ParseError {}
impl From<std::io::Error> for ParseError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value.to_string())
    }
}
fn read_until_bounded<R: BufRead>(
    reader: &mut R,
    delimiter: u8,
    buf: &mut Vec<u8>,
    max: usize,
) -> std::io::Result<usize> {
    let mut read = 0;
    while read < max {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            break;
        }
        let count = available
            .iter()
            .position(|&byte| byte == delimiter)
            .map_or(available.len(), |index| index + 1);
        let count = count.min(max - read);
        let terminated = available[count - 1] == delimiter;
        buf.extend_from_slice(&available[..count]);
        read += count;
        reader.consume(count);
        if terminated {
            break;
        }
    }
    Ok(read)
}

fn parse_entry(
    value: Value,
    line: usize,
) -> (Option<String>, Vec<ClaudeRecord>, Vec<UnsupportedEntry>) {
    let entry_type = value.get("type").and_then(Value::as_str).unwrap_or("");
    let session_id = value
        .get("sessionId")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let mut records = Vec::new();
    let mut unsupported = Vec::new();
    if matches!(entry_type, "user" | "assistant") {
        let message = value.get("message");
        if let Some(parts) = message
            .and_then(|m| m.get("content"))
            .and_then(Value::as_array)
        {
            for part in parts {
                if matches!(
                    part.get("type").and_then(Value::as_str),
                    Some("tool_use" | "tool_result")
                ) {
                    records.push(ClaudeRecord {
                        id: part
                            .get("id")
                            .or_else(|| part.get("tool_use_id"))
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                        parent_id: value.get("uuid").and_then(Value::as_str).map(str::to_owned),
                        timestamp: value
                            .get("timestamp")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                        kind: part["type"].as_str().unwrap().to_owned(),
                        data: json!({"entry": value, "part": part}),
                    });
                }
            }
        }
        if value
            .get("uuid")
            .and_then(Value::as_str)
            .is_some_and(|id| !id.is_empty())
        {
            records.push(ClaudeRecord {
                id: value.get("uuid").and_then(Value::as_str).map(str::to_owned),
                parent_id: value
                    .get("parentUuid")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                timestamp: value
                    .get("timestamp")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                kind: entry_type.to_owned(),
                data: value,
            });
        } else if records.is_empty() {
            unsupported.push(UnsupportedEntry {
                line,
                entry_type: Some(entry_type.to_owned()),
                data: value,
            });
        }
    } else {
        unsupported.push(UnsupportedEntry {
            line,
            entry_type: value.get("type").and_then(Value::as_str).map(str::to_owned),
            data: value,
        });
    }
    (session_id, records, unsupported)
}

pub fn parse<R: Read>(reader: R) -> Result<ClaudeSession, ParseError> {
    let mut reader = BufReader::new(reader);
    let mut session_id = None;
    let mut agent_id = None;
    let mut records = Vec::new();
    let mut unsupported = Vec::new();
    let mut line = Vec::new();
    let mut line_number = 0;
    let mut incomplete_tail = false;
    let mut retained_bytes = 0usize;
    loop {
        line.clear();
        let read = read_until_bounded(&mut reader, b'\n', &mut line, MAX_LINE_BYTES + 1)?;
        if read == 0 {
            break;
        }
        line_number += 1;
        if line.len() > MAX_LINE_BYTES {
            return Err(ParseError::LineTooLong {
                line: line_number,
                max_bytes: MAX_LINE_BYTES,
            });
        }
        if line.last() != Some(&b'\n') {
            incomplete_tail = true;
            break;
        }
        let bytes = line.strip_suffix(b"\n").unwrap_or(&line);
        let bytes = bytes.strip_suffix(b"\r").unwrap_or(bytes);
        if bytes.is_empty() {
            continue;
        }
        let value: Value = match serde_json::from_slice(bytes) {
            Ok(value) => value,
            Err(error) => {
                return Err(ParseError::InvalidJson {
                    line: line_number,
                    error: error.to_string(),
                })
            }
        };
        let parts = value
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(Value::as_array)
            .map_or(0, |parts| {
                parts
                    .iter()
                    .filter(|part| {
                        matches!(
                            part.get("type").and_then(Value::as_str),
                            Some("tool_use" | "tool_result")
                        )
                    })
                    .count()
            });
        retained_bytes =
            retained_bytes.saturating_add(read.saturating_mul(parts.saturating_add(1)));
        if retained_bytes > crate::ingest::MAX_BATCH_BYTES {
            return Err(ParseError::ExpansionTooLarge);
        }
        let found_agent = value
            .get("agentId")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());
        if let Some(found) = found_agent {
            if agent_id
                .as_deref()
                .is_some_and(|expected| expected != found)
            {
                return Err(ParseError::MixedSession { line: line_number });
            }
            agent_id = Some(found.to_owned());
        }
        let (found_session_id, entry_records, entry_unsupported) = parse_entry(value, line_number);
        if !entry_records.is_empty() && found_session_id.as_deref().is_none_or(str::is_empty) {
            return Err(ParseError::MissingSession { line: line_number });
        }
        if let (Some(expected), Some(found)) = (&session_id, &found_session_id) {
            if expected != found {
                return Err(ParseError::MixedSession { line: line_number });
            }
        }
        if session_id.is_none() {
            session_id = found_session_id;
        }
        records.extend(entry_records);
        unsupported.extend(entry_unsupported);
    }
    Ok(ClaudeSession {
        session_id,
        records,
        unsupported,
        incomplete_tail,
        agent_id,
    })
}

/// Parse the distinct transcript identified by the documented SubagentStart hook input.
pub fn parse_subagent_hook<R: Read>(
    reader: R,
) -> Result<Option<(String, String, String)>, ParseError> {
    let hook: Value = serde_json::from_reader(reader).map_err(|error| ParseError::InvalidJson {
        line: 1,
        error: error.to_string(),
    })?;
    if !matches!(
        hook.get("hook_event_name").and_then(Value::as_str),
        Some("SubagentStart" | "SubagentStop")
    ) {
        return Ok(None);
    }
    let Some(session_id) = hook
        .get("session_id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
    else {
        return Ok(None);
    };
    let Some(agent_id) = hook
        .get("agent_id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
    else {
        return Ok(None);
    };
    let Some(path) = hook
        .get("agent_transcript_path")
        .and_then(Value::as_str)
        .filter(|path| !path.is_empty())
    else {
        return Ok(None);
    };
    Ok(Some((
        path.to_owned(),
        agent_id.to_owned(),
        session_id.to_owned(),
    )))
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_tool_record_expansion_before_cloning() {
        let parts: Vec<_> = (0..200).map(|n| serde_json::json!({"type":"tool_use","id":format!("tool-{n}"),"input":{"text":"x".repeat(500)}})).collect();
        let line = serde_json::json!({"type":"assistant","uuid":"message","sessionId":"session","message":{"content":parts}}).to_string() + "\n";
        assert!(line.len() < crate::ingest::MAX_BATCH_BYTES);
        assert!(matches!(
            parse(line.as_bytes()),
            Err(ParseError::ExpansionTooLarge)
        ));
    }

    #[test]
    fn parses_subagent_hook_metadata_separately_and_tags_agent_records() {
        let root = std::env::temp_dir().join(format!("recall-claude-agent-{}", std::process::id()));
        let _ = std::fs::remove_file(&root);
        std::fs::write(&root, b"{\"type\":\"assistant\",\"uuid\":\"a\",\"sessionId\":\"s\",\"agentId\":\"agent-1\"}\n").unwrap();
        let hook = format!("{{\"hook_event_name\":\"SubagentStop\",\"session_id\":\"s\",\"agent_id\":\"agent-1\",\"agent_transcript_path\":{}}}", serde_json::to_string(root.to_str().unwrap()).unwrap());
        let (path, agent_id, session_id) = parse_subagent_hook(hook.as_bytes()).unwrap().unwrap();
        assert_eq!(path, root.to_string_lossy());
        assert_eq!(agent_id, "agent-1");
        assert_eq!(session_id, "s");
        let session = parse(std::fs::read(&root).unwrap().as_slice()).unwrap();
        assert_eq!(session.agent_id.as_deref(), Some("agent-1"));
        std::fs::remove_file(root).unwrap();
    }

    #[test]
    fn rejects_message_missing_session_identity() {
        let input = b"{\"type\":\"user\",\"uuid\":\"a\",\"sessionId\":\"one\"}\n{\"type\":\"user\",\"uuid\":\"b\"}\n";
        assert!(matches!(
            parse(input.as_slice()),
            Err(ParseError::MissingSession { line: 2 })
        ));
    }

    #[test]
    fn rejects_mixed_session_transcript_without_relabeling_records() {
        let input = b"{\"type\":\"user\",\"uuid\":\"a\",\"sessionId\":\"one\"}\n{\"type\":\"user\",\"uuid\":\"b\",\"sessionId\":\"two\"}\n";
        assert!(matches!(
            parse(input.as_slice()),
            Err(ParseError::MixedSession { line: 2 })
        ));
    }

    #[test]
    fn parses_subagent_fixture_and_preserves_payloads() {
        let session =
            parse(include_bytes!("../../tests/fixtures/claude-subagent.jsonl").as_slice()).unwrap();
        assert_eq!(
            session.session_id.as_deref(),
            Some("fixture-claude-session")
        );
        assert_eq!(session.records.len(), 6);
        assert_eq!(session.records[0].kind, "user");
        assert_eq!(session.records[1].kind, "tool_use");
        assert_eq!(
            session.records[1].parent_id.as_deref(),
            Some("fixture-assistant-1")
        );
        assert_eq!(session.records[2].kind, "assistant");
        assert_eq!(session.records[3].kind, "tool_result");
        assert_eq!(
            session.records[3].timestamp.as_deref(),
            Some("2026-12-02T10:01:02.000Z")
        );
        assert_eq!(
            session.records[4].parent_id.as_deref(),
            Some("fixture-assistant-1")
        );
        assert_eq!(
            session.records[1].data["part"]["input"]["description"],
            "Inspect the sample module"
        );
        assert!(session.unsupported.is_empty());
        assert!(!session.incomplete_tail);
    }

    #[test]
    fn preserves_tool_parts_when_message_wrapper_has_no_uuid() {
        let input = br#"{"type":"assistant","sessionId":"s","message":{"content":[{"type":"tool_use","id":"call-1","name":"Bash","input":{"command":"echo ok"}}]}}"#;
        let session = parse([input.as_slice(), b"\n"].concat().as_slice()).unwrap();
        assert_eq!(session.records.len(), 1);
        assert_eq!(session.records[0].kind, "tool_use");
        assert_eq!(session.records[0].id.as_deref(), Some("call-1"));
        assert!(session.unsupported.is_empty());
    }

    #[test]
    fn surfaces_message_without_native_identity_as_unsupported() {
        let input = b"{\"type\":\"assistant\",\"sessionId\":\"s\",\"message\":{\"content\":\"visible text\"}}\n";
        let session = parse(input.as_slice()).unwrap();
        assert!(session.records.is_empty());
        assert_eq!(session.unsupported.len(), 1);
        assert_eq!(
            session.unsupported[0].entry_type.as_deref(),
            Some("assistant")
        );
        assert_eq!(
            session.unsupported[0].data["message"]["content"],
            "visible text"
        );
    }
    #[test]
    fn rejects_oversized_complete_line() {
        let mut input = vec![b' '; MAX_LINE_BYTES + 1];
        input.push(b'\n');
        assert!(matches!(
            parse(input.as_slice()),
            Err(ParseError::LineTooLong {
                line: 1,
                max_bytes: MAX_LINE_BYTES
            })
        ));
    }

    #[test]
    fn ignores_partial_json_record() {
        let session = parse(&b"{\"type\":\"assistant\",\"uuid\":\"first\",\"sessionId\":\"s\"}\n{\"type\":\"assistant\",\"uuid\":\"partial\"}"[..]).unwrap();
        assert!(session.incomplete_tail);
        assert_eq!(session.records.len(), 1);
        assert_eq!(session.records[0].kind, "assistant");
    }

    #[test]
    fn ignores_incomplete_trailing_record_until_completed_on_rescan() {
        let first = b"{\"type\":\"assistant\",\"uuid\":\"first\",\"sessionId\":\"s\"}\n{\"type\":\"assistant\",\"sessionId\":\"s\",\"uuid\":\"final\"";
        let session = parse(&first[..]).unwrap();
        assert!(session.incomplete_tail);
        assert_eq!(
            session
                .records
                .iter()
                .map(|record| record.id.as_deref())
                .collect::<Vec<_>>(),
            [Some("first")]
        );

        let completed = [first.as_slice(), b"}\n"].concat();
        let rescanned = parse(completed.as_slice()).unwrap();
        assert!(!rescanned.incomplete_tail);
        assert_eq!(
            rescanned
                .records
                .iter()
                .map(|record| record.id.as_deref())
                .collect::<Vec<_>>(),
            [Some("first"), Some("final")]
        );
    }

    #[test]
    fn ignores_complete_json_record_without_final_newline() {
        let session = parse(&b"{\"type\":\"assistant\",\"uuid\":\"final\"}"[..]).unwrap();
        assert!(session.incomplete_tail);
        assert!(session.records.is_empty());
    }

    #[test]
    fn marks_invalid_unterminated_tail_incomplete() {
        let session =
            parse(&b"{\"type\":\"assistant\",\"uuid\":\"prior\",\"sessionId\":\"s\"}\n "[..])
                .unwrap();
        assert!(session.incomplete_tail);
        assert_eq!(session.records.len(), 1);
    }

    #[test]
    fn rejects_oversized_unterminated_tail() {
        let input = vec![b'x'; MAX_LINE_BYTES + 1];
        assert!(matches!(
            parse(input.as_slice()),
            Err(ParseError::LineTooLong { .. })
        ));
    }
}
