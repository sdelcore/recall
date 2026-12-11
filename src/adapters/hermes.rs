use rusqlite::{Connection, OpenFlags};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn quote_identifier(identifier: &str) -> String {
    format!("\"{}\"", identifier.replace('\"', "\"\""))
}
#[derive(Clone, Debug, PartialEq)]
pub struct HermesSession {
    pub id: String,
    pub source: String,
    pub title: Option<String>,
    pub parent_session_id: Option<String>,
    pub messages: Vec<HermesMessage>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HermesMessage {
    pub id: i64,
    pub role: String,
    pub content: Option<String>,
    pub timestamp: f64,
    pub active: Option<bool>,
    pub compacted: Option<bool>,
    pub fields: BTreeMap<String, Option<Value>>,
}

const MAX_SESSIONS: usize = 10_000;
const MAX_MESSAGES: usize = 100_000;
const MAX_RECORD_BYTES: usize = 1024 * 1024;
const MAX_CAPTURE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Sqlite(rusqlite::Error),
    MissingColumn {
        table: &'static str,
        column: &'static str,
    },
    InvalidRecord(&'static str),
    LimitExceeded {
        limit: &'static str,
        max: usize,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Sqlite(e) => write!(f, "{e}"),
            Self::MissingColumn { table, column } => write!(
                f,
                "Hermes {table} table is missing required column {column}"
            ),
            Self::InvalidRecord(field) => write!(f, "Hermes message has invalid {field}"),
            Self::LimitExceeded { limit, max } => {
                write!(f, "Hermes capture exceeds {limit} limit of {max}")
            }
        }
    }
}
impl std::error::Error for Error {}
impl From<rusqlite::Error> for Error {
    fn from(value: rusqlite::Error) -> Self {
        Self::Sqlite(value)
    }
}

/// Resolves either a Hermes state.db path or a profile directory containing it.
pub fn resolve_state_db(path: impl AsRef<Path>) -> Result<PathBuf, Error> {
    let path = path.as_ref();
    let metadata = std::fs::metadata(path).map_err(Error::Io)?;
    let db = if metadata.is_dir() {
        path.join("state.db")
    } else {
        path.to_path_buf()
    };
    if !db.is_file() {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("Hermes state.db not found at {}", db.display()),
        )));
    }
    std::fs::canonicalize(db).map_err(Error::Io)
}

/// Reads the documented Hermes state.db schema without creating or migrating it.
pub fn read_sessions(path: impl AsRef<Path>) -> Result<Vec<HermesSession>, Error> {
    let path = resolve_state_db(path)?;
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    conn.execute_batch("BEGIN DEFERRED")?;
    let result = read_transaction(&conn);
    let _ = conn.execute_batch("ROLLBACK");
    result
}

fn read_transaction(conn: &Connection) -> Result<Vec<HermesSession>, Error> {
    let session_columns = columns(conn, "sessions")?;
    let message_columns = columns(conn, "messages")?;
    for (table, cols, required) in [
        (
            "sessions",
            &session_columns,
            &["id", "source", "title", "parent_session_id", "started_at"][..],
        ),
        (
            "messages",
            &message_columns,
            &["id", "session_id", "role", "content", "timestamp"][..],
        ),
    ] {
        for column in required {
            if !cols.iter().any(|c| c == column) {
                return Err(Error::MissingColumn { table, column });
            }
        }
    }
    let mut stmt = conn.prepare("SELECT id, source, title, parent_session_id FROM sessions ORDER BY started_at, id LIMIT ?1")?;
    let rows = stmt.query_map([MAX_SESSIONS as i64 + 1], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, Option<String>>(2)?,
            row.get::<_, Option<String>>(3)?,
        ))
    })?;
    let mut sessions = Vec::new();
    let mut total_messages = 0usize;
    let mut total_bytes = 0usize;
    for row in rows {
        let (id, source, title, parent_session_id) = row?;
        let session_bytes = id.len()
            + source.len()
            + title.as_ref().map_or(0, String::len)
            + parent_session_id.as_ref().map_or(0, String::len);
        check_record(session_bytes)?;
        add_total(&mut total_bytes, session_bytes)?;
        let selected_columns = message_columns
            .iter()
            .filter(|c| c.as_str() != "session_id")
            .collect::<Vec<_>>();
        let sql = format!(
            "SELECT {} FROM messages WHERE {} = ?1 ORDER BY {}, {} LIMIT ?2",
            selected_columns
                .iter()
                .map(|c| quote_identifier(c))
                .collect::<Vec<_>>()
                .join(", "),
            quote_identifier("session_id"),
            quote_identifier("timestamp"),
            quote_identifier("id")
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map((&id, MAX_MESSAGES as i64 + 1), |row| {
            let mut values = Vec::with_capacity(selected_columns.len());
            let mut bytes = 0usize;
            for index in 0..selected_columns.len() {
                let value: rusqlite::types::Value = row.get(index)?;
                bytes = bytes.saturating_add(match &value {
                    rusqlite::types::Value::Null => 0,
                    rusqlite::types::Value::Integer(_) | rusqlite::types::Value::Real(_) => 8,
                    rusqlite::types::Value::Text(s) => s.len(),
                    rusqlite::types::Value::Blob(b) => b.len(),
                });
                if bytes > MAX_RECORD_BYTES {
                    return Err(rusqlite::Error::InvalidQuery);
                }
                values.push(value);
            }
            let pos = |name: &str| {
                selected_columns
                    .iter()
                    .position(|c| c.as_str() == name)
                    .unwrap()
            };
            let id = match &values[pos("id")] {
                rusqlite::types::Value::Integer(n) => *n,
                _ => {
                    return Err(rusqlite::Error::InvalidColumnType(
                        pos("id"),
                        "id".into(),
                        values[pos("id")].data_type(),
                    ))
                }
            };
            let role = match &values[pos("role")] {
                rusqlite::types::Value::Text(s) => s.clone(),
                _ => {
                    return Err(rusqlite::Error::InvalidColumnType(
                        pos("role"),
                        "role".into(),
                        values[pos("role")].data_type(),
                    ))
                }
            };
            let content = match &values[pos("content")] {
                rusqlite::types::Value::Null => None,
                rusqlite::types::Value::Text(s) => Some(s.clone()),
                _ => {
                    return Err(rusqlite::Error::InvalidColumnType(
                        pos("content"),
                        "content".into(),
                        values[pos("content")].data_type(),
                    ))
                }
            };
            let timestamp = match &values[pos("timestamp")] {
                rusqlite::types::Value::Integer(n) => *n as f64,
                rusqlite::types::Value::Real(n) => *n,
                _ => {
                    return Err(rusqlite::Error::InvalidColumnType(
                        pos("timestamp"),
                        "timestamp".into(),
                        values[pos("timestamp")].data_type(),
                    ))
                }
            };
            if !timestamp.is_finite() {
                return Err(rusqlite::Error::InvalidColumnType(
                    pos("timestamp"),
                    "timestamp".into(),
                    values[pos("timestamp")].data_type(),
                ));
            }
            Ok((id, role, content, timestamp, values, bytes))
        })?;
        let mut messages = Vec::new();
        for row in rows {
            let (id, role, content, timestamp, values, bytes) = row.map_err(|e| match e {
                rusqlite::Error::InvalidQuery => Error::LimitExceeded {
                    limit: "record bytes",
                    max: MAX_RECORD_BYTES,
                },
                rusqlite::Error::InvalidColumnType(_, name, _) => {
                    Error::InvalidRecord(match name.as_str() {
                        "id" => "id",
                        "role" => "role",
                        "content" => "content",
                        "timestamp" => "timestamp",
                        _ => "session_id",
                    })
                }
                other => Error::Sqlite(other),
            })?;
            total_messages += 1;
            if total_messages > MAX_MESSAGES {
                return Err(Error::LimitExceeded {
                    limit: "message count",
                    max: MAX_MESSAGES,
                });
            }
            add_total(&mut total_bytes, bytes)?;
            let mut fields = BTreeMap::new();
            for (index, name) in selected_columns.iter().enumerate() {
                let value = match &values[index] {
                    rusqlite::types::Value::Null => None,
                    rusqlite::types::Value::Integer(n) => Some(Value::from(*n)),
                    rusqlite::types::Value::Real(n) => Some(Value::from(*n)),
                    rusqlite::types::Value::Text(s) => {
                        Some(serde_json::from_str(s).unwrap_or(Value::String(s.clone())))
                    }
                    rusqlite::types::Value::Blob(b) => Some(Value::String(format!(
                        "blob:{}",
                        b.iter().map(|v| format!("{v:02x}")).collect::<String>()
                    ))),
                };
                fields.insert((*name).clone(), value);
            }
            let active = fields
                .get("active")
                .and_then(|v| v.as_ref())
                .and_then(Value::as_i64)
                .map(|v| v != 0);
            if fields.get("active").is_some_and(Option::is_some) && active.is_none() {
                return Err(Error::InvalidRecord("active"));
            }
            let compacted = fields
                .get("compacted")
                .and_then(|v| v.as_ref())
                .and_then(Value::as_i64)
                .map(|v| v != 0);
            if fields.get("compacted").is_some_and(Option::is_some) && compacted.is_none() {
                return Err(Error::InvalidRecord("compacted"));
            }
            messages.push(HermesMessage {
                id,
                role,
                content,
                timestamp,
                active,
                compacted,
                fields,
            });
        }
        sessions.push(HermesSession {
            id,
            source,
            title,
            parent_session_id,
            messages,
        });
        if sessions.len() > MAX_SESSIONS {
            return Err(Error::LimitExceeded {
                limit: "session count",
                max: MAX_SESSIONS,
            });
        }
    }
    Ok(sessions)
}

fn check_record(bytes: usize) -> Result<(), Error> {
    if bytes > MAX_RECORD_BYTES {
        Err(Error::LimitExceeded {
            limit: "record bytes",
            max: MAX_RECORD_BYTES,
        })
    } else {
        Ok(())
    }
}

fn add_total(total: &mut usize, bytes: usize) -> Result<(), Error> {
    *total = total.saturating_add(bytes);
    if *total > MAX_CAPTURE_BYTES {
        Err(Error::LimitExceeded {
            limit: "capture bytes",
            max: MAX_CAPTURE_BYTES,
        })
    } else {
        Ok(())
    }
}

fn columns(conn: &Connection, table: &str) -> Result<Vec<String>, Error> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let result = stmt
        .query_map([], |row| row.get(1))?
        .collect::<Result<Vec<String>, _>>()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn malformed_message_reports_field_not_size_limit() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE sessions(id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at REAL); CREATE TABLE messages(id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL); INSERT INTO sessions VALUES('s','cli',NULL,NULL,1); INSERT INTO messages VALUES(1,'s','user','text','not-a-time');").unwrap();
        drop(conn);
        assert!(matches!(
            read_sessions(&path),
            Err(Error::InvalidRecord("timestamp"))
        ));
    }

    #[test]
    fn rejects_invalid_generation_flags() {
        for column in ["active", "compacted"] {
            let dir = tempdir().unwrap();
            let path = dir.path().join("state.db");
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch("CREATE TABLE sessions(id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at REAL); CREATE TABLE messages(id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL, active, compacted); INSERT INTO sessions VALUES('s','cli',NULL,NULL,1); INSERT INTO messages VALUES(1,'s','user','text',1,1,0);").unwrap();
            conn.execute(&format!("UPDATE messages SET {column} = 'invalid'"), [])
                .unwrap();
            drop(conn);
            assert!(
                matches!(read_sessions(&path), Err(Error::InvalidRecord(field)) if field == column)
            );
        }
    }

    #[test]
    fn rejects_nonfinite_message_timestamps() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE sessions(id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at REAL); CREATE TABLE messages(id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL); INSERT INTO sessions VALUES('s','cli',NULL,NULL,1); INSERT INTO messages VALUES(1,'s','user','text',1e999);").unwrap();
        drop(conn);
        assert!(matches!(
            read_sessions(&path),
            Err(Error::InvalidRecord("timestamp"))
        ));
    }

    #[test]
    fn malformed_session_reports_sqlite_type_error() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE sessions(id, source, title, parent_session_id, started_at); CREATE TABLE messages(id INTEGER, session_id, role, content, timestamp); INSERT INTO sessions VALUES('s',NULL,NULL,NULL,1);").unwrap();
        drop(conn);
        assert!(matches!(
            read_sessions(&path),
            Err(Error::Sqlite(rusqlite::Error::InvalidColumnType(_, _, _)))
        ));
    }

    #[test]
    fn resolves_profile_directory_and_rejects_missing_state_db() {
        let dir = tempdir().unwrap();
        let db = dir.path().join("state.db");
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch("CREATE TABLE sessions(id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at REAL); CREATE TABLE messages(id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL); INSERT INTO sessions VALUES('profile-session','cli',NULL,NULL,1);").unwrap();
        drop(conn);

        assert_eq!(
            resolve_state_db(dir.path()).unwrap(),
            std::fs::canonicalize(&db).unwrap()
        );
        assert_eq!(read_sessions(dir.path()).unwrap()[0].id, "profile-session");

        let empty = tempdir().unwrap();
        assert!(matches!(
            resolve_state_db(empty.path()),
            Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::NotFound
        ));
    }

    #[test]
    fn read_transaction_retains_consistent_wal_snapshot() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.db");
        let writer = Connection::open(&path).unwrap();
        writer.execute_batch("PRAGMA journal_mode=WAL; CREATE TABLE sessions(id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at REAL); CREATE TABLE messages(id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL); INSERT INTO sessions VALUES('session','cli',NULL,NULL,1); INSERT INTO messages VALUES(1,'session','user','before',1);").unwrap();
        let reader = Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
        reader.execute_batch("BEGIN DEFERRED").unwrap();
        assert_eq!(
            read_transaction(&reader).unwrap()[0].messages[0]
                .content
                .as_deref(),
            Some("before")
        );
        writer
            .execute("UPDATE messages SET content='after' WHERE id=1", [])
            .unwrap();
        assert_eq!(
            read_transaction(&reader).unwrap()[0].messages[0]
                .content
                .as_deref(),
            Some("before")
        );
        reader.execute_batch("ROLLBACK").unwrap();
        assert_eq!(
            read_sessions(&path).unwrap()[0].messages[0]
                .content
                .as_deref(),
            Some("after")
        );
    }

    #[test]
    fn reads_literal_path_with_uri_delimiters() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state?#.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE sessions(id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at REAL); CREATE TABLE messages(id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL); INSERT INTO sessions VALUES('correct','cli',NULL,NULL,1); INSERT INTO messages VALUES(1,'correct','user','retained',1);").unwrap();
        drop(conn);
        let sessions = read_sessions(&path).unwrap();
        assert_eq!(sessions[0].id, "correct");
        assert_eq!(sessions[0].messages[0].content.as_deref(), Some("retained"));
    }

    #[test]
    fn rejects_oversized_message_field_before_conversion() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE sessions(id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at REAL); CREATE TABLE messages(id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL);").unwrap();
        conn.execute("INSERT INTO sessions VALUES('s','cli',NULL,NULL,1)", [])
            .unwrap();
        conn.execute(
            "INSERT INTO messages VALUES(1,'s','assistant',?1,1)",
            ["x".repeat(MAX_RECORD_BYTES + 1)],
        )
        .unwrap();
        drop(conn);
        assert!(matches!(
            read_sessions(&path),
            Err(Error::LimitExceeded {
                limit: "record bytes",
                ..
            })
        ));
    }

    #[test]
    fn rejects_cumulative_message_count_and_capture_bytes() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE sessions(id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at REAL); CREATE TABLE messages(id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL);").unwrap();
        conn.execute("INSERT INTO sessions VALUES('s','cli',NULL,NULL,1)", [])
            .unwrap();
        conn.execute("WITH RECURSIVE seq(x) AS (VALUES(0) UNION ALL SELECT x+1 FROM seq WHERE x < ?1) INSERT INTO messages SELECT x, 's', 'a', '', x FROM seq", [MAX_MESSAGES as i64]).unwrap();
        drop(conn);
        assert!(matches!(
            read_sessions(&path),
            Err(Error::LimitExceeded {
                limit: "message count",
                ..
            })
        ));

        let path = dir.path().join("bytes.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE sessions(id TEXT, source TEXT, title TEXT, parent_session_id TEXT, started_at REAL); CREATE TABLE messages(id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL);").unwrap();
        for id in 0..17 {
            let session = format!("s{id}");
            conn.execute(
                "INSERT INTO sessions VALUES(?1,'cli',NULL,NULL,?2)",
                (&session, id),
            )
            .unwrap();
            conn.execute(
                "INSERT INTO messages VALUES(?1,?2,'a',?3,1)",
                (id, session, "x".repeat(MAX_RECORD_BYTES - 64)),
            )
            .unwrap();
        }
        drop(conn);
        assert!(matches!(
            read_sessions(&path),
            Err(Error::LimitExceeded {
                limit: "capture bytes",
                ..
            })
        ));
    }
    #[test]
    fn preserves_identity_order_and_compaction_generations_read_only() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT NOT NULL, title TEXT, parent_session_id TEXT, started_at REAL NOT NULL); CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, timestamp REAL, active INTEGER, compacted INTEGER); INSERT INTO sessions VALUES('sess-stable','cli','fixture',NULL,1); INSERT INTO messages VALUES(2,'sess-stable','assistant','new generation',2,1,0); INSERT INTO messages VALUES(1,'sess-stable','assistant','archived generation',2,0,1); INSERT INTO messages VALUES(3,'sess-stable','assistant','inactive but not compacted',3,0,0); INSERT INTO messages VALUES(4,'sess-stable','assistant','active compacted record',4,1,1);").unwrap();
        drop(conn);
        let before = std::fs::read(&path).unwrap();
        let sessions = read_sessions(&path).unwrap();
        let after = std::fs::read(&path).unwrap();
        assert_eq!(before, after);
        assert_eq!(sessions[0].id, "sess-stable");
        assert_eq!(
            sessions[0]
                .messages
                .iter()
                .map(|m| (m.id, m.active, m.compacted))
                .collect::<Vec<_>>(),
            vec![
                (1, Some(false), Some(true)),
                (2, Some(true), Some(false)),
                (3, Some(false), Some(false)),
                (4, Some(true), Some(true)),
            ]
        );
    }

    #[test]
    fn safely_reads_messages_with_quoted_dynamic_column_names() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT NOT NULL, title TEXT, parent_session_id TEXT, started_at REAL NOT NULL); CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, timestamp REAL, \"tool\"\"name\" TEXT); INSERT INTO sessions VALUES('s','cli',NULL,NULL,1); INSERT INTO messages VALUES(1,'s','assistant','ok',2,'value');").unwrap();
        drop(conn);
        let sessions = read_sessions(&path).unwrap();
        assert_eq!(
            sessions[0].messages[0].fields["tool\"name"]
                .as_ref()
                .unwrap(),
            "value"
        );
    }
}
