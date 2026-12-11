use crate::archive::EventArchive;
use crate::capture::{CaptureDecision, CapturePolicy};
use crate::contracts::EventV1;
use crate::ingest::{import_jsonl, ImportPolicy, RecordOutcome, MAX_LINE_BYTES};
use chrono::DateTime;
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Duration;
pub(crate) const MAX_REMOTE_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
const REMOTE_RETRY_BASE: Duration = Duration::from_secs(5);
const REMOTE_RETRY_MAX: Duration = Duration::from_secs(3600);
const MAX_SPOOL_LINE_BYTES: usize = MAX_LINE_BYTES + 64 * 1024;
const MAX_PENDING_BYTES: usize = 64 * 1024 * 1024;

#[cfg(unix)]
fn private_file_options(options: &mut OpenOptions) {
    use std::os::unix::fs::OpenOptionsExt;
    options.mode(0o600);
    options
        .custom_flags((rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits() as i32);
}

#[cfg(not(unix))]
fn private_file_options(_: &mut OpenOptions) {}

#[cfg(unix)]
fn ensure_private(file: &File, path: &Path) -> Result<(), SpoolError> {
    if !file.metadata()?.is_file() {
        return Err(SpoolError::Invalid(format!(
            "spool file {} must be a regular file",
            path.display()
        )));
    }
    use std::os::unix::fs::PermissionsExt;
    if file.metadata()?.permissions().mode() & 0o077 != 0 {
        return Err(SpoolError::Invalid(format!(
            "spool file {} has overly permissive permissions",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(not(unix))]
fn ensure_private(_: &File, _: &Path) -> Result<(), SpoolError> {
    Ok(())
}

static OPEN_SPOOLS: LazyLock<Mutex<HashMap<PathBuf, ()>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
const VERSION: u8 = 1;
const COMPACT_THRESHOLD: u64 = 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpoolItem {
    pub operation_id: String,
    pub payload: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ack {
    Accepted,
    Duplicate,
    Suppressed,
    Rejected(String),
    Conflict(String),
}

#[derive(Debug)]
pub enum SpoolError {
    Io(std::io::Error),
    Invalid(String),
    Ingest(String),
    Full,
    Poisoned,
}
impl std::fmt::Display for SpoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "collector spool I/O: {e}"),
            Self::Invalid(e) => write!(f, "invalid collector spool: {e}"),
            Self::Ingest(e) => write!(f, "collector delivery: {e}"),
            Self::Full => write!(f, "collector spool capacity reached"),
            Self::Poisoned => write!(f, "collector spool lock poisoned"),
        }
    }
}
impl std::error::Error for SpoolError {}
impl From<std::io::Error> for SpoolError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

#[cfg(unix)]
fn lock_spool(file: &File) -> Result<(), SpoolError> {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }
    if unsafe { flock(file.as_raw_fd(), 2 | 4) } != 0 {
        let error = std::io::Error::last_os_error();
        if error.kind() == std::io::ErrorKind::WouldBlock {
            return Err(SpoolError::Invalid("spool is already open".into()));
        }
        return Err(error.into());
    }
    Ok(())
}

#[cfg(not(unix))]
fn lock_spool(_: &File) -> Result<(), SpoolError> {
    Err(SpoolError::Invalid(
        "cross-process spool locking is unsupported on this platform".into(),
    ))
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
enum Record {
    Put {
        version: u8,
        item: SpoolItem,
        hash: String,
        #[serde(default)]
        enqueued_at: Option<String>,
    },
    Remove {
        version: u8,
        operation_id: String,
        #[serde(default)]
        suppressed: bool,
    },
    Retry {
        version: u8,
        operation_id: String,
        #[serde(default)]
        retry_at: Option<String>,
        #[serde(default)]
        attempts: u32,
    },
}

struct State {
    file: File,
    failed: bool,
    entries: HashMap<String, (SpoolItem, String, Option<String>)>,
    retry_at: HashMap<String, (Option<String>, u32)>,
    pending_bytes: usize,
    compacted_len: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpoolInspection {
    pub pending: usize,
    pub bytes: u64,
    pub oldest_pending_at: Option<String>,
    pub earliest_retry_at: Option<String>,
    pub max_attempts: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpoolTarget {
    pub endpoint: String,
    pub collection: String,
    pub namespace: String,
    pub source_id: String,
}

pub struct CollectorSpool {
    target: Mutex<Option<SpoolTarget>>,
    path: PathBuf,
    capacity: usize,
    state: Mutex<State>,
    _ownership: File,
}
impl CollectorSpool {
    pub fn inspect_read_only(
        path: impl AsRef<Path>,
    ) -> Result<Option<(usize, u64, Option<String>)>, SpoolError> {
        Ok(Self::inspect_read_only_status(path)?
            .map(|status| (status.pending, status.bytes, status.oldest_pending_at)))
    }

    pub fn inspect_read_only_status(
        path: impl AsRef<Path>,
    ) -> Result<Option<SpoolInspection>, SpoolError> {
        let path = path.as_ref();
        if !path.try_exists()? {
            return Ok(None);
        }
        let mut lock_path = path.as_os_str().to_os_string();
        lock_path.push(".lock");
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(
                (rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits() as i32,
            );
        }
        let lock = options.open(PathBuf::from(lock_path))?;
        ensure_private(&lock, path)?;
        lock_spool(&lock)?;
        let file = options.open(path)?;
        ensure_private(&file, path)?;
        let bytes = file.metadata()?.len();
        let mut entries: HashMap<String, (String, Option<String>)> = HashMap::new();
        let mut retries = HashMap::new();
        let mut reader = BufReader::new(file);
        loop {
            let mut line = Vec::new();
            let n = read_bounded_line(&mut reader, &mut line)?;
            if n == 0 {
                break;
            }
            if n > MAX_SPOOL_LINE_BYTES {
                return Err(SpoolError::Invalid("oversized spool record".into()));
            }
            if line.last() != Some(&b'\n') {
                return Err(SpoolError::Invalid(
                    "incomplete trailing spool record".into(),
                ));
            }
            let record: Record = serde_json::from_slice(&line[..line.len() - 1])
                .map_err(|_| SpoolError::Invalid("corrupt spool record".into()))?;
            match record {
                Record::Put {
                    version,
                    item,
                    hash,
                    enqueued_at,
                } if version == VERSION => {
                    if let Some(timestamp) = &enqueued_at {
                        DateTime::parse_from_rfc3339(timestamp).map_err(|_| {
                            SpoolError::Invalid("invalid spool enqueue timestamp".into())
                        })?;
                    }
                    if item.operation_id.is_empty() || item_hash(&item)? != hash {
                        return Err(SpoolError::Invalid(
                            "invalid spool item identity or hash".into(),
                        ));
                    }
                    let enqueued_at = match entries.get(&item.operation_id) {
                        Some((old_hash, _)) if old_hash != &hash => {
                            return Err(SpoolError::Invalid(
                                "conflicting duplicate spool item".into(),
                            ))
                        }
                        Some((_, old_time)) => old_time.clone(),
                        _ => enqueued_at,
                    };
                    entries.insert(item.operation_id, (hash, enqueued_at));
                }
                Record::Remove {
                    version,
                    operation_id,
                    ..
                } if version == VERSION => {
                    entries.remove(&operation_id);
                    retries.remove(&operation_id);
                }
                Record::Retry {
                    version,
                    operation_id,
                    retry_at,
                    attempts,
                } if version == VERSION => {
                    if let Some(timestamp) = &retry_at {
                        DateTime::parse_from_rfc3339(timestamp)
                            .map_err(|_| SpoolError::Invalid("invalid retry timestamp".into()))?;
                    }
                    retries.insert(operation_id, (retry_at, attempts));
                }
                _ => {
                    return Err(SpoolError::Invalid(
                        "unsupported or corrupt spool record".into(),
                    ))
                }
            }
        }
        let oldest_pending_at = oldest_timestamp(entries.values().map(|(_, at)| at.as_deref()))?;
        let retries: HashMap<_, _> = retries
            .into_iter()
            .filter(|(id, _)| entries.contains_key(id))
            .collect();
        let earliest_retry_at = oldest_timestamp(retries.values().map(|(at, _)| at.as_deref()))?;
        let max_attempts = retries
            .values()
            .filter(|(at, _)| at.is_some())
            .map(|(_, attempts)| *attempts)
            .max()
            .unwrap_or(0);
        Ok(Some(SpoolInspection {
            pending: entries.len(),
            bytes,
            oldest_pending_at,
            earliest_retry_at,
            max_attempts,
        }))
    }
}
impl CollectorSpool {
    pub fn open(path: impl AsRef<Path>, capacity: usize) -> Result<Self, SpoolError> {
        if capacity == 0 {
            return Err(SpoolError::Invalid("capacity must be positive".into()));
        }
        let path = path.as_ref().to_path_buf();
        let mut lock_path = path.as_os_str().to_os_string();
        lock_path.push(".lock");
        let mut lock_options = OpenOptions::new();
        lock_options.create(true).read(true).write(true);
        private_file_options(&mut lock_options);
        let lock = lock_options.open(PathBuf::from(lock_path))?;
        ensure_private(&lock, &path)?;
        lock_spool(&lock)?;
        let ownership = OPEN_SPOOLS.lock().map_err(|_| SpoolError::Poisoned)?;
        if ownership.contains_key(&path) {
            return Err(SpoolError::Invalid("spool is already open".into()));
        }
        drop(ownership);
        let mut spool_options = OpenOptions::new();
        spool_options.create(true).read(true).append(true);
        private_file_options(&mut spool_options);
        let file = spool_options.open(&path)?;
        ensure_private(&file, &path)?;
        sync_parent(&path)?;
        let mut retry_at = HashMap::new();
        let mut entries: HashMap<String, (SpoolItem, String, Option<String>)> = HashMap::new();
        let mut reader = BufReader::new(file.try_clone()?);
        let mut valid_end = 0u64;
        let mut suppression_cleanup = false;
        loop {
            let mut line = Vec::new();
            let n = read_bounded_line(&mut reader, &mut line)?;
            if n == 0 {
                break;
            }
            if n > MAX_SPOOL_LINE_BYTES {
                return Err(SpoolError::Invalid("oversized spool record".into()));
            }
            if line.last() != Some(&b'\n') {
                break;
            }
            let record: Record = serde_json::from_slice(&line[..line.len() - 1])
                .map_err(|e| SpoolError::Invalid(e.to_string()))?;
            match record {
                Record::Put {
                    version,
                    item,
                    hash,
                    enqueued_at,
                } if version == VERSION => {
                    if let Some(timestamp) = &enqueued_at {
                        DateTime::parse_from_rfc3339(timestamp).map_err(|_| {
                            SpoolError::Invalid("invalid spool enqueue timestamp".into())
                        })?;
                    }
                    if item.operation_id.is_empty() || item_hash(&item)? != hash {
                        return Err(SpoolError::Invalid("invalid item identity or hash".into()));
                    }
                    let enqueued_at = match entries.get(&item.operation_id) {
                        Some((_, old_hash, _)) if old_hash != &hash => {
                            return Err(SpoolError::Invalid(
                                "conflicting duplicate spool item".into(),
                            ))
                        }
                        Some((_, _, old_time)) => old_time.clone(),
                        _ => enqueued_at,
                    };
                    entries.insert(item.operation_id.clone(), (item, hash, enqueued_at));
                }
                Record::Remove {
                    version,
                    operation_id,
                    suppressed,
                } if version == VERSION => {
                    entries.remove(&operation_id);
                    retry_at.remove(&operation_id);
                    suppression_cleanup |= suppressed;
                }
                Record::Retry {
                    version,
                    operation_id,
                    retry_at: at,
                    attempts,
                } if version == VERSION => {
                    if let Some(timestamp) = &at {
                        DateTime::parse_from_rfc3339(timestamp)
                            .map_err(|_| SpoolError::Invalid("invalid retry timestamp".into()))?;
                    }
                    retry_at.insert(operation_id, (at, attempts));
                }
                _ => return Err(SpoolError::Invalid("unsupported record version".into())),
            }
            valid_end += n as u64;
        }
        if valid_end < file.metadata()?.len() {
            file.set_len(valid_end)?;
        }
        #[cfg(test)]
        if FAIL_RECOVERY_SYNC.with(|fail| fail.get()) {
            return Err(std::io::Error::other("injected spool recovery sync failure").into());
        }
        file.sync_all()?;
        cleanup_compaction_temps(&path)?;
        let pending_bytes = entries.values().try_fold(0usize, |sum, (item, _, _)| {
            let bytes = serde_json::to_vec(item)
                .map_err(|e| SpoolError::Invalid(e.to_string()))?
                .len();
            sum.checked_add(bytes).ok_or(SpoolError::Full)
        })?;
        retry_at.retain(|id, _| entries.contains_key(id));
        let target = read_target(&path)?;
        let mut ownership = OPEN_SPOOLS.lock().map_err(|_| SpoolError::Poisoned)?;
        if ownership.contains_key(&path) {
            return Err(SpoolError::Invalid("spool is already open".into()));
        }
        ownership.insert(path.clone(), ());
        drop(ownership);
        let compacted_len = 0;
        let spool = Self {
            path: path.clone(),
            capacity,
            state: Mutex::new(State {
                file,
                entries,
                retry_at,
                failed: false,
                compacted_len,
                pending_bytes,
            }),
            target: Mutex::new(target),
            _ownership: lock,
        };
        if suppression_cleanup {
            let mut state = spool.state.lock().map_err(|_| SpoolError::Poisoned)?;
            spool.compact_locked(&mut state, true)?;
        } else {
            spool.compact_if_needed()?;
        }
        Ok(spool)
    }

    pub fn enqueue_event(
        &self,
        operation_id: impl Into<String>,
        event: &EventV1,
        tool: &str,
        policy: &CapturePolicy,
    ) -> Result<Option<SpoolItem>, SpoolError> {
        let event = match policy.apply(event, tool) {
            CaptureDecision::Captured(event) => event,
            CaptureDecision::Disabled { .. } | CaptureDecision::ToolNotAllowed { .. } => {
                return Ok(None)
            }
        };
        let payload =
            serde_json::to_value(event).map_err(|e| SpoolError::Invalid(e.to_string()))?;
        self.enqueue(operation_id, payload).map(Some)
    }

    pub fn bind_target(&self, target: &SpoolTarget) -> Result<(), SpoolError> {
        let mut current = self.target.lock().map_err(|_| SpoolError::Poisoned)?;
        let mut state = self.state.lock().map_err(|_| SpoolError::Poisoned)?;
        if state.failed {
            return Err(SpoolError::Poisoned);
        }
        if let Some(existing) = current.as_ref() {
            return if existing == target {
                Ok(())
            } else {
                Err(SpoolError::Invalid(
                    "collector spool is bound to a different delivery target".into(),
                ))
            };
        }
        if !state.entries.is_empty() {
            return Err(SpoolError::Invalid(
                "unbound nonempty collector spool cannot be assigned a delivery target".into(),
            ));
        }
        let path = target_path(&self.path);
        let bytes = serde_json::to_vec(target).map_err(|e| SpoolError::Invalid(e.to_string()))?;
        let temp = path.with_file_name(format!(
            ".{}-{}-{}.tmp",
            path.file_name().unwrap_or_default().to_string_lossy(),
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        #[cfg(test)]
        if COLLIDE_TARGET_TEMP.with(|flag| flag.get()) {
            fs::write(&temp, "preserve")?;
        }
        let mut options = OpenOptions::new();
        options.create_new(true).write(true);
        private_file_options(&mut options);
        let mut file = options.open(&temp)?;
        let result = (|| -> Result<(), SpoolError> {
            file.write_all(&bytes)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            fs::hard_link(&temp, &path)?;
            #[cfg(test)]
            if FAIL_TARGET_SYNC.with(|fail| fail.get()) {
                return Err(std::io::Error::other("injected target directory sync failure").into());
            }
            sync_parent(&path)?;
            Ok(())
        })();
        let _ = fs::remove_file(&temp);
        if let Err(error) = result {
            state.failed = true;
            return Err(error);
        }
        *current = Some(target.clone());
        Ok(())
    }

    pub fn enqueue_events_atomically(
        &self,
        events: &[EventV1],
        tool: &str,
        policy: &CapturePolicy,
    ) -> Result<(), SpoolError> {
        let mut state = self.state.lock().map_err(|_| SpoolError::Poisoned)?;
        if state.failed {
            return Err(SpoolError::Poisoned);
        }
        let mut staged: HashMap<String, (SpoolItem, String, Option<String>)> = HashMap::new();
        let mut staged_bytes = 0usize;
        for event in events {
            let captured = match policy.apply(event, tool) {
                CaptureDecision::Captured(event) => event,
                _ => return Err(SpoolError::Invalid("capture policy denied event".into())),
            };
            let operation_id = serde_json::to_string(&(
                &captured.namespace,
                &captured.source_id,
                &captured.event_id,
                captured.revision,
            ))
            .map_err(|e| SpoolError::Invalid(e.to_string()))?;
            let payload =
                serde_json::to_value(captured).map_err(|e| SpoolError::Invalid(e.to_string()))?;
            if serde_json::to_vec(&payload)
                .map_err(|e| SpoolError::Invalid(e.to_string()))?
                .len()
                + 1
                > MAX_LINE_BYTES
            {
                return Err(SpoolError::Invalid(
                    "spool payload exceeds ingest line limit".into(),
                ));
            }
            let item = SpoolItem {
                operation_id: operation_id.clone(),
                payload,
            };
            if let Some((old, _, _)) = state.entries.get(&operation_id) {
                if !retry_payload_matches(&old.payload, &item.payload) {
                    return Err(SpoolError::Invalid(
                        "conflicting batch event identity".into(),
                    ));
                }
                continue;
            }
            if let Some((old, _, _)) = staged.get(&operation_id) {
                if !retry_payload_matches(&old.payload, &item.payload) {
                    return Err(SpoolError::Invalid(
                        "conflicting batch event identity".into(),
                    ));
                }
                continue;
            }
            let hash = item_hash(&item)?;
            let encoded = serde_json::to_vec(&item)
                .map_err(|e| SpoolError::Invalid(e.to_string()))?
                .len();
            staged_bytes = staged_bytes.checked_add(encoded).ok_or(SpoolError::Full)?;
            if staged_bytes > MAX_PENDING_BYTES.saturating_sub(state.pending_bytes)
                || staged.len() >= self.capacity.saturating_sub(state.entries.len())
            {
                return Err(SpoolError::Full);
            }
            staged.insert(
                operation_id,
                (item, hash, Some(chrono::Utc::now().to_rfc3339())),
            );
        }
        if staged.is_empty() {
            state.file.sync_all()?;
            return Ok(());
        }
        state.entries.extend(staged);
        state.pending_bytes += staged_bytes;
        if let Err(error) = self.compact_locked(&mut state, true) {
            state.failed = true;
            return Err(error);
        }
        Ok(())
    }

    pub fn enqueue(
        &self,
        operation_id: impl Into<String>,
        payload: serde_json::Value,
    ) -> Result<SpoolItem, SpoolError> {
        let operation_id = operation_id.into();
        if operation_id.is_empty() {
            return Err(SpoolError::Invalid("operation ID must not be empty".into()));
        }
        if serde_json::to_vec(&payload)
            .map_err(|e| SpoolError::Invalid(e.to_string()))?
            .len()
            + 1
            > MAX_LINE_BYTES
        {
            return Err(SpoolError::Invalid(
                "spool payload exceeds ingest line limit".into(),
            ));
        }
        let item = SpoolItem {
            operation_id: operation_id.clone(),
            payload,
        };
        let mut state = self.state.lock().map_err(|_| SpoolError::Poisoned)?;
        if state.failed {
            return Err(SpoolError::Poisoned);
        }
        if let Some((old, _, _)) = state.entries.get(&operation_id) {
            if !retry_payload_matches(&old.payload, &item.payload) {
                return Err(SpoolError::Invalid(format!(
                    "operation ID {operation_id:?} conflicts with existing payload"
                )));
            }
            let old = old.clone();
            state.file.sync_all()?;
            return Ok(old);
        }
        if state.entries.len() >= self.capacity {
            return Err(SpoolError::Full);
        }
        let item_bytes = serde_json::to_vec(&item)
            .map_err(|e| SpoolError::Invalid(e.to_string()))?
            .len();
        if item_bytes > MAX_PENDING_BYTES.saturating_sub(state.pending_bytes) {
            return Err(SpoolError::Full);
        }
        let hash = item_hash(&item)?;
        let enqueued_at = chrono::Utc::now().to_rfc3339();
        if let Err(error) = append(
            &mut state.file,
            &Record::Put {
                version: VERSION,
                item: item.clone(),
                hash: hash.clone(),
                enqueued_at: Some(enqueued_at.clone()),
            },
        ) {
            if matches!(error, SpoolError::Io(_)) {
                state.failed = true;
            }
            return Err(error);
        }
        state
            .entries
            .insert(operation_id, (item.clone(), hash, Some(enqueued_at)));
        state.pending_bytes += item_bytes;
        self.compact_locked(&mut state, false)?;
        Ok(item)
    }

    pub fn pending(&self) -> Result<Vec<SpoolItem>, SpoolError> {
        let state = self.state.lock().map_err(|_| SpoolError::Poisoned)?;
        if state.failed {
            return Err(SpoolError::Poisoned);
        }
        let mut items: Vec<_> = state
            .entries
            .values()
            .map(|(item, _, _)| item.clone())
            .collect();
        items.sort_by(|a, b| a.operation_id.cmp(&b.operation_id));
        Ok(items)
    }
    fn retry_ready(&self, operation_id: &str) -> Result<bool, SpoolError> {
        let state = self.state.lock().map_err(|_| SpoolError::Poisoned)?;
        let Some((Some(at), _)) = state.retry_at.get(operation_id) else {
            return Ok(true);
        };
        let at =
            DateTime::parse_from_rfc3339(at).map_err(|e| SpoolError::Invalid(e.to_string()))?;
        Ok(chrono::Utc::now() >= at.with_timezone(&chrono::Utc))
    }

    fn defer_remote(&self, operation_id: &str) -> Result<(), SpoolError> {
        let mut state = self.state.lock().map_err(|_| SpoolError::Poisoned)?;
        let attempts = state
            .retry_at
            .get(operation_id)
            .map_or(0, |(_, attempts)| *attempts)
            .saturating_add(1);
        let seconds = REMOTE_RETRY_BASE
            .as_secs()
            .saturating_mul(1u64 << attempts.saturating_sub(1).min(20))
            .min(REMOTE_RETRY_MAX.as_secs());
        let retry_at =
            (chrono::Utc::now() + chrono::TimeDelta::seconds(seconds as i64)).to_rfc3339();
        if let Err(error) = append(
            &mut state.file,
            &Record::Retry {
                version: VERSION,
                operation_id: operation_id.into(),
                retry_at: Some(retry_at.clone()),
                attempts,
            },
        ) {
            state.failed = true;
            return Err(error);
        }
        state
            .retry_at
            .insert(operation_id.into(), (Some(retry_at), attempts));
        if state.file.metadata()?.len() > COMPACT_THRESHOLD {
            self.compact_locked(&mut state, false)?;
        }
        Ok(())
    }
    pub fn deliver_pending_with_capture_policy(
        &self,
        archive: &EventArchive,
        import_policy: &ImportPolicy,
        capture_policy: &CapturePolicy,
        trusted_tool: &str,
    ) -> Result<Vec<(String, Ack, Option<crate::archive::Receipt>)>, SpoolError> {
        self.check_local_target(archive, import_policy)?;
        let mut outcomes = Vec::new();
        for item in self.pending()? {
            let event: EventV1 = match serde_json::from_value(item.payload.clone()) {
                Ok(event) => event,
                Err(error) => {
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected(format!("invalid recovered event: {error}")),
                        None,
                    ));
                    continue;
                }
            };
            let captured = match capture_policy.apply(&event, trusted_tool) {
                CaptureDecision::Captured(event) => event,
                CaptureDecision::Disabled { source } => {
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected(format!("capture policy denies source {source:?}")),
                        None,
                    ));
                    continue;
                }
                CaptureDecision::ToolNotAllowed { tool } => {
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected(format!("capture policy denies tool {tool:?}")),
                        None,
                    ));
                    continue;
                }
            };
            let payload =
                serde_json::to_value(&captured).map_err(|e| SpoolError::Invalid(e.to_string()))?;
            if payload != item.payload {
                outcomes.push((item.operation_id, Ack::Rejected("recovered event differs from current capture policy; plaintext retained for explicit handling".into()), None));
                continue;
            }
            let mut line =
                serde_json::to_vec(&captured).map_err(|e| SpoolError::Invalid(e.to_string()))?;
            line.push(b'\n');
            let imported = import_jsonl(line.as_slice(), archive, import_policy)
                .map_err(|e| SpoolError::Ingest(e.to_string()))?;
            let outcome = imported
                .into_iter()
                .next()
                .ok_or_else(|| SpoolError::Ingest("import produced no outcome".into()))?;
            let ack = match outcome.outcome {
                RecordOutcome::Accepted => Ack::Accepted,
                RecordOutcome::Duplicate => Ack::Duplicate,
                RecordOutcome::Suppressed => Ack::Suppressed,
                RecordOutcome::Conflict => Ack::Conflict("archive identity conflict".into()),
                RecordOutcome::Rejected(reason) => Ack::Rejected(reason),
            };
            self.acknowledge(&item.operation_id, ack.clone())?;
            outcomes.push((item.operation_id, ack, outcome.receipt));
        }
        Ok(outcomes)
    }

    pub fn deliver_remote(
        &self,
        endpoint: &str,
        token: &str,
        import_policy: &ImportPolicy,
        timeout: Duration,
        capture_policy: &CapturePolicy,
        trusted_tool: &str,
    ) -> Result<Vec<(String, Ack, Option<crate::archive::Receipt>)>, SpoolError> {
        let url = reqwest::Url::parse(endpoint)
            .map_err(|e| SpoolError::Invalid(format!("invalid collector endpoint: {e}")))?;
        let loopback = url.host_str().is_some_and(|host| {
            host.eq_ignore_ascii_case("localhost")
                || host
                    .parse::<std::net::IpAddr>()
                    .is_ok_and(|ip| ip.is_loopback())
        });
        if !(url.scheme() == "https" || (url.scheme() == "http" && loopback))
            || url.host_str().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || (url.path() != "/" && url.path() != "/api/v1/ingest")
        {
            return Err(SpoolError::Invalid("collector endpoint must be HTTPS or loopback HTTP, without credentials, query, or fragment".into()));
        }
        let mut url = url;
        url.set_path("/api/v1/ingest");
        self.bind_target(&SpoolTarget {
            endpoint: url.as_str().into(),
            collection: import_policy.collection_id.clone(),
            namespace: import_policy.namespace.clone(),
            source_id: import_policy.source_id.clone(),
        })?;
        let client = Client::builder()
            .timeout(timeout)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| SpoolError::Ingest(e.to_string()))?;
        let mut outcomes = Vec::new();
        for item in self.pending()? {
            if !self.retry_ready(&item.operation_id)? {
                outcomes.push((
                    item.operation_id,
                    Ack::Rejected(
                        "remote delivery deferred by retry backoff; retained for retry".into(),
                    ),
                    None,
                ));
                break;
            }
            let event: EventV1 = match serde_json::from_value(item.payload.clone()) {
                Ok(event) => event,
                Err(error) => {
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected(format!("invalid recovered event: {error}")),
                        None,
                    ));
                    continue;
                }
            };
            let captured = match capture_policy.apply(&event, trusted_tool) {
                CaptureDecision::Captured(event) => event,
                CaptureDecision::Disabled { source } => {
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected(format!("capture policy denies source {source:?}")),
                        None,
                    ));
                    continue;
                }
                CaptureDecision::ToolNotAllowed { tool } => {
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected(format!("capture policy denies tool {tool:?}")),
                        None,
                    ));
                    continue;
                }
            };
            let captured_payload =
                serde_json::to_value(captured).map_err(|e| SpoolError::Invalid(e.to_string()))?;
            if captured_payload != item.payload {
                outcomes.push((item.operation_id, Ack::Rejected("recovered event differs from current capture policy; plaintext retained for explicit handling".into()), None));
                continue;
            }
            if event.namespace != import_policy.namespace
                || event.source_id != import_policy.source_id
                || event.scope.kind != crate::contracts::ScopeKind::Collection
                || event
                    .scope
                    .extensions
                    .get("id")
                    .and_then(serde_json::Value::as_str)
                    != Some(import_policy.collection_id.as_str())
            {
                outcomes.push((item.operation_id, Ack::Rejected("event scope does not match remote delivery policy; retained for explicit handling".into()), None));
                continue;
            }
            let mut line = serde_json::to_vec(&item.payload)
                .map_err(|e| SpoolError::Invalid(e.to_string()))?;
            line.push(b'\n');
            if line.len() > crate::ingest::MAX_LINE_BYTES {
                outcomes.push((
                    item.operation_id,
                    Ack::Rejected("record exceeds remote ingest line limit".into()),
                    None,
                ));
                continue;
            }
            let body = serde_json::json!({"collection": import_policy.collection_name.as_deref().unwrap_or(&import_policy.collection_id), "namespace": import_policy.namespace, "source_id": import_policy.source_id, "records": String::from_utf8(line).map_err(|e| SpoolError::Invalid(e.to_string()))?});
            let body = serde_json::to_vec(&body).map_err(|e| SpoolError::Invalid(e.to_string()))?;
            if body.len() > crate::ingest::MAX_LINE_BYTES {
                outcomes.push((
                    item.operation_id,
                    Ack::Rejected("remote request exceeds 1 MiB limit; retained for retry".into()),
                    None,
                ));
                continue;
            }
            let response = match client
                .post(url.clone())
                .bearer_auth(token)
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(body)
                .send()
            {
                Ok(response) => response,
                Err(error) => {
                    self.defer_remote(&item.operation_id)?;
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected(format!(
                            "remote delivery failed; retained for retry: {error}"
                        )),
                        None,
                    ));
                    break;
                }
            };
            if !response.status().is_success() {
                let status = response.status();
                if status.is_server_error() || status == reqwest::StatusCode::TOO_MANY_REQUESTS {
                    self.defer_remote(&item.operation_id)?;
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected(format!(
                            "remote ingest returned {status}; retained for retry"
                        )),
                        None,
                    ));
                } else {
                    outcomes.push((item.operation_id, Ack::Rejected(format!("remote ingest returned permanent HTTP status {status}; retained for retry")), None));
                }
                break;
            }
            let mut bytes = Vec::new();
            let read_result = std::io::Read::read_to_end(
                &mut std::io::Read::take(response, (MAX_REMOTE_RESPONSE_BYTES + 1) as u64),
                &mut bytes,
            );
            let invalid_ack = if let Err(error) = read_result {
                Some(format!("could not read remote acknowledgment: {error}"))
            } else if bytes.len() > MAX_REMOTE_RESPONSE_BYTES {
                Some("remote acknowledgment too large".into())
            } else {
                match serde_json::from_slice::<serde_json::Value>(&bytes) {
                    Err(error) => Some(format!("invalid remote acknowledgment: {error}")),
                    Ok(parsed) => {
                        match parsed.get("outcomes").and_then(serde_json::Value::as_array) {
                            None => Some("remote acknowledgment has no outcomes".into()),
                            Some(rows)
                                if rows.len() != 1
                                    || rows[0].get("line").and_then(serde_json::Value::as_u64)
                                        != Some(1) =>
                            {
                                Some(
                                    "remote acknowledgment does not identify exactly this record"
                                        .into(),
                                )
                            }
                            _ => None,
                        }
                    }
                }
            };
            if let Some(reason) = invalid_ack {
                self.defer_remote(&item.operation_id)?;
                outcomes.push((
                    item.operation_id,
                    Ack::Rejected(format!("{reason}; retained for retry")),
                    None,
                ));
                break;
            }
            let parsed: serde_json::Value = serde_json::from_slice(&bytes)
                .map_err(|error| SpoolError::Ingest(error.to_string()))?;
            let rows = parsed
                .get("outcomes")
                .and_then(serde_json::Value::as_array)
                .expect("validated outcomes");
            let row = &rows[0];
            let ack = match row.get("outcome") {
                Some(serde_json::Value::String(name)) if name == "Accepted" => Ack::Accepted,
                Some(serde_json::Value::String(name)) if name == "Duplicate" => Ack::Duplicate,
                Some(serde_json::Value::String(name)) if name == "Suppressed" => Ack::Suppressed,
                Some(serde_json::Value::String(name)) if name == "Conflict" => {
                    Ack::Conflict("remote identity conflict".into())
                }
                Some(serde_json::Value::Object(reason))
                    if reason.len() == 1 && reason.contains_key("Rejected") =>
                {
                    Ack::Rejected(
                        reason["Rejected"]
                            .as_str()
                            .unwrap_or("remote rejected record")
                            .to_owned(),
                    )
                }
                _ => {
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected("unknown remote outcome; retained for retry".into()),
                        None,
                    ));
                    continue;
                }
            };
            if matches!(ack, Ack::Accepted | Ack::Duplicate | Ack::Suppressed) {
                let event: EventV1 = match serde_json::from_value(item.payload.clone()) {
                    Ok(event) => event,
                    Err(error) => {
                        outcomes.push((
                            item.operation_id,
                            Ack::Rejected(format!("invalid recovered event: {error}")),
                            None,
                        ));
                        continue;
                    }
                };
                let expected_hash = crate::archive::payload_hash(&event)
                    .map_err(|e| SpoolError::Ingest(e.to_string()))?;
                if row
                    .get("input_payload_hash")
                    .and_then(serde_json::Value::as_str)
                    != Some(expected_hash.as_str())
                {
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected(
                            "remote input payload hash mismatch or missing; retained for retry"
                                .into(),
                        ),
                        None,
                    ));
                    continue;
                }
                if matches!(ack, Ack::Suppressed) {
                    self.acknowledge(&item.operation_id, ack.clone())?;
                    outcomes.push((item.operation_id, ack, None));
                    continue;
                }
                let receipt = row.get("receipt").and_then(|value| {
                    serde_json::from_value::<crate::archive::Receipt>(value.clone()).ok()
                });
                let Some(receipt) = receipt else {
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected(
                            "successful remote outcome lacks a valid receipt; retained for retry"
                                .into(),
                        ),
                        None,
                    ));
                    continue;
                };
                let Some(stored_event) = row
                    .get("stored_event")
                    .and_then(|value| serde_json::from_value::<EventV1>(value.clone()).ok())
                else {
                    outcomes.push((item.operation_id, Ack::Rejected("successful remote outcome lacks a valid stored event; retained for retry".into()), None));
                    continue;
                };
                let stored_hash = crate::archive::payload_hash(&stored_event)
                    .map_err(|e| SpoolError::Ingest(e.to_string()))?;
                if receipt.payload_hash != stored_hash {
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected(
                            "remote receipt payload hash mismatch; retained for retry".into(),
                        ),
                        None,
                    ));
                    continue;
                }
                if stored_event.namespace != import_policy.namespace
                    || stored_event.source_id != import_policy.source_id
                    || stored_event.event_id != event.event_id
                    || stored_event.revision != event.revision
                    || stored_event.scope.kind != crate::contracts::ScopeKind::Collection
                {
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected(
                            "remote stored event identity or scope mismatch; retained for retry"
                                .into(),
                        ),
                        None,
                    ));
                    continue;
                }
                if receipt.identity.0 != import_policy.namespace
                    || receipt.identity.1 != import_policy.source_id
                    || receipt.identity.2 != event.event_id
                    || receipt.identity.3 != event.revision
                {
                    outcomes.push((
                        item.operation_id,
                        Ack::Rejected(
                            "remote receipt identity mismatch; retained for retry".into(),
                        ),
                        None,
                    ));
                    continue;
                }
                self.acknowledge(&item.operation_id, ack.clone())?;
                outcomes.push((item.operation_id, ack, Some(receipt)));
                continue;
            }
            self.acknowledge(&item.operation_id, ack.clone())?;
            outcomes.push((item.operation_id, ack, None));
        }
        Ok(outcomes)
    }

    pub fn deliver_pending(
        &self,
        archive: &EventArchive,
        policy: &ImportPolicy,
    ) -> Result<Vec<(String, Ack)>, SpoolError> {
        self.check_local_target(archive, policy)?;
        let mut outcomes = Vec::new();
        for item in self.pending()? {
            let mut line = serde_json::to_vec(&item.payload)
                .map_err(|e| SpoolError::Invalid(e.to_string()))?;
            line.push(b'\n');
            let imported = import_jsonl(line.as_slice(), archive, policy)
                .map_err(|e| SpoolError::Ingest(e.to_string()))?;
            let outcome = imported
                .into_iter()
                .next()
                .ok_or_else(|| SpoolError::Ingest("import produced no outcome".into()))?;
            let ack = match outcome.outcome {
                RecordOutcome::Accepted => Ack::Accepted,
                RecordOutcome::Duplicate => Ack::Duplicate,
                RecordOutcome::Suppressed => Ack::Suppressed,
                RecordOutcome::Conflict => Ack::Conflict("archive identity conflict".into()),
                RecordOutcome::Rejected(reason) => Ack::Rejected(reason),
            };
            self.acknowledge(&item.operation_id, ack.clone())?;
            outcomes.push((item.operation_id, ack));
        }
        Ok(outcomes)
    }

    fn check_local_target(
        &self,
        archive: &EventArchive,
        policy: &ImportPolicy,
    ) -> Result<(), SpoolError> {
        let target = SpoolTarget {
            endpoint: archive
                .path()
                .canonicalize()?
                .to_string_lossy()
                .into_owned(),
            collection: policy.collection_id.clone(),
            namespace: policy.namespace.clone(),
            source_id: policy.source_id.clone(),
        };
        self.bind_target(&target)
    }

    pub fn acknowledge(&self, operation_id: &str, result: Ack) -> Result<bool, SpoolError> {
        if !matches!(result, Ack::Accepted | Ack::Duplicate | Ack::Suppressed) {
            return Ok(false);
        }
        let mut state = self.state.lock().map_err(|_| SpoolError::Poisoned)?;
        if state.failed {
            return Err(SpoolError::Poisoned);
        }
        if !state.entries.contains_key(operation_id) {
            return Ok(false);
        }
        if let Err(error) = append(
            &mut state.file,
            &Record::Remove {
                version: VERSION,
                operation_id: operation_id.to_owned(),
                suppressed: matches!(result, Ack::Suppressed),
            },
        ) {
            if matches!(error, SpoolError::Io(_)) {
                state.failed = true;
            }
            return Err(error);
        }
        let (removed, _, _) = state
            .entries
            .remove(operation_id)
            .expect("entry checked above");
        state.pending_bytes -= serde_json::to_vec(&removed)
            .map_err(|e| SpoolError::Invalid(e.to_string()))?
            .len();
        state.retry_at.remove(operation_id);
        self.compact_locked(&mut state, matches!(result, Ack::Suppressed))?;
        Ok(true)
    }

    fn compact_if_needed(&self) -> Result<(), SpoolError> {
        let mut state = self.state.lock().map_err(|_| SpoolError::Poisoned)?;
        self.compact_locked(&mut state, false)
    }

    fn compact_locked(&self, state: &mut State, force: bool) -> Result<(), SpoolError> {
        cleanup_compaction_temps(&self.path)?;
        if !force
            && state
                .file
                .metadata()?
                .len()
                .saturating_sub(state.compacted_len)
                <= COMPACT_THRESHOLD.max(state.compacted_len)
        {
            return Ok(());
        }
        let mut temp = None;
        for _ in 0..128 {
            let name = format!(
                ".{}-{}-{}.tmp",
                self.path.file_name().unwrap_or_default().to_string_lossy(),
                std::process::id(),
                TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
            );
            let path = self.path.with_file_name(name);
            let mut options = OpenOptions::new();
            options.create_new(true).read(true).append(true);
            private_file_options(&mut options);
            match options.open(&path) {
                Ok(file) => {
                    temp = Some((path, file));
                    break;
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error.into()),
            }
        }
        let (temp_path, mut file) = temp.ok_or_else(|| {
            SpoolError::Invalid("could not allocate unique compaction file".into())
        })?;
        let result = (|| {
            for (item, hash, enqueued_at) in state.entries.values() {
                append_buffered(
                    &mut file,
                    &Record::Put {
                        version: VERSION,
                        item: item.clone(),
                        hash: hash.clone(),
                        enqueued_at: enqueued_at.clone(),
                    },
                )?;
            }
            for (operation_id, (retry_at, attempts)) in &state.retry_at {
                append_buffered(
                    &mut file,
                    &Record::Retry {
                        version: VERSION,
                        operation_id: operation_id.clone(),
                        retry_at: retry_at.clone(),
                        attempts: *attempts,
                    },
                )?;
            }
            #[cfg(test)]
            if FAIL_COMPACTION_FILE_SYNC.with(|fail| fail.get()) {
                return Err(std::io::Error::other("injected compaction file sync failure").into());
            }
            file.sync_all()?;
            #[cfg(test)]
            if FAIL_BEFORE_COMPACTION_RENAME.with(|fail| fail.get()) {
                return Err(std::io::Error::other("injected before compaction rename").into());
            }
            std::fs::rename(&temp_path, &self.path)?;
            state.compacted_len = file.metadata()?.len();
            state.file = file;
            #[cfg(test)]
            if FAIL_COMPACTION_SYNC.with(|fail| fail.get()) {
                return Err(
                    std::io::Error::other("injected compaction directory sync failure").into(),
                );
            }
            sync_parent(&self.path)?;
            Ok(())
        })();
        if result.is_err() {
            state.failed = true;
            let _ = fs::remove_file(&temp_path);
        }
        result
    }
}

fn sync_parent(path: &Path) -> Result<(), SpoolError> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    File::open(parent)?.sync_all()?;
    Ok(())
}
fn cleanup_compaction_temps(path: &Path) -> Result<(), SpoolError> {
    #[cfg(test)]
    if FAIL_BATCH_CLEANUP.with(|flag| flag.get()) {
        return Err(std::io::Error::other("injected cleanup failure").into());
    }
    let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
        return Ok(());
    };
    let prefix = format!(".{file_name}-");
    let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .or(Some(Path::new(".")))
    else {
        return Ok(());
    };
    let mut removed = false;
    for entry in fs::read_dir(parent)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(rest) = name
            .strip_prefix(&prefix)
            .and_then(|name| name.strip_suffix(".tmp"))
        else {
            continue;
        };
        let mut parts = rest.split('-');
        if !parts
            .next()
            .is_some_and(|pid| !pid.is_empty() && pid.bytes().all(|byte| byte.is_ascii_digit()))
            || !parts.next().is_some_and(|sequence| {
                !sequence.is_empty() && sequence.bytes().all(|byte| byte.is_ascii_digit())
            })
            || parts.next().is_some()
        {
            continue;
        }
        if entry.file_type()?.is_file() {
            fs::remove_file(entry.path())?;
            removed = true;
        }
    }
    if removed {
        sync_parent(path)?;
    }
    Ok(())
}

fn target_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".target");
    PathBuf::from(name)
}

fn read_target(path: &Path) -> Result<Option<SpoolTarget>, SpoolError> {
    let path = target_path(path);
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(
            (rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits() as i32,
        );
    }
    let file = match options.open(&path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    ensure_private(&file, &path)?;
    if !file.metadata()?.is_file() || file.metadata()?.len() > 16 * 1024 {
        return Err(SpoolError::Invalid("invalid collector target file".into()));
    }
    let target = serde_json::from_reader(std::io::Read::take(file, 16 * 1024 + 1))
        .map_err(|e| SpoolError::Invalid(format!("invalid collector target binding: {e}")))?;
    sync_parent(&path)?;
    Ok(Some(target))
}

#[cfg(test)]
thread_local! {
    static FAIL_BATCH_CLEANUP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_COMPACTION_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_COMPACTION_FILE_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_RECOVERY_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_BEFORE_COMPACTION_RENAME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_TARGET_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static COLLIDE_TARGET_TEMP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

impl CollectorSpool {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for CollectorSpool {
    fn drop(&mut self) {
        if let Ok(mut open) = OPEN_SPOOLS.lock() {
            #[cfg(unix)]
            {
                use std::os::fd::AsRawFd;
                unsafe extern "C" {
                    fn flock(fd: i32, operation: i32) -> i32;
                }
                unsafe {
                    flock(self._ownership.as_raw_fd(), 8);
                }
            }
            open.remove(&self.path);
        }
    }
}

fn read_bounded_line(reader: &mut impl BufRead, line: &mut Vec<u8>) -> Result<usize, SpoolError> {
    let mut total = 0;
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(total);
        }
        let take = available
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or(available.len(), |index| index + 1);
        if total + take > MAX_SPOOL_LINE_BYTES {
            return Err(SpoolError::Invalid("oversized spool record".into()));
        }
        line.extend_from_slice(&available[..take]);
        reader.consume(take);
        total += take;
        if line.last() == Some(&b'\n') {
            return Ok(total);
        }
    }
}

fn oldest_timestamp<'a>(
    timestamps: impl Iterator<Item = Option<&'a str>>,
) -> Result<Option<String>, SpoolError> {
    let mut oldest: Option<(chrono::DateTime<chrono::Utc>, String)> = None;
    let mut unknown = false;
    for timestamp in timestamps {
        let Some(timestamp) = timestamp else {
            unknown = true;
            continue;
        };
        let parsed = DateTime::parse_from_rfc3339(timestamp)
            .map_err(|_| SpoolError::Invalid("invalid spool enqueue timestamp".into()))?
            .with_timezone(&chrono::Utc);
        if oldest.as_ref().is_none_or(|(current, _)| parsed < *current) {
            oldest = Some((parsed, timestamp.to_owned()));
        }
    }
    Ok(if unknown {
        None
    } else {
        oldest.map(|(_, timestamp)| timestamp)
    })
}
fn item_hash(item: &SpoolItem) -> Result<String, SpoolError> {
    let bytes = serde_json::to_vec(item).map_err(|e| SpoolError::Invalid(e.to_string()))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

fn append_buffered(file: &mut File, record: &Record) -> Result<(), SpoolError> {
    let bytes = serde_json::to_vec(record).map_err(|e| SpoolError::Invalid(e.to_string()))?;
    if bytes.len() + 1 > MAX_SPOOL_LINE_BYTES {
        return Err(SpoolError::Invalid("oversized spool record".into()));
    }
    file.write_all(&bytes)?;
    file.write_all(b"\n")?;
    Ok(())
}

fn append(file: &mut File, record: &Record) -> Result<(), SpoolError> {
    append_with(file, record, |file, bytes| {
        file.write_all(bytes)?;
        file.write_all(b"\n")?;
        file.sync_all()
    })
}

fn append_with(
    file: &mut File,
    record: &Record,
    write: impl FnOnce(&mut File, &[u8]) -> std::io::Result<()>,
) -> Result<(), SpoolError> {
    let bytes = serde_json::to_vec(record).map_err(|e| SpoolError::Invalid(e.to_string()))?;
    if bytes.len() + 1 > MAX_SPOOL_LINE_BYTES {
        return Err(SpoolError::Invalid("oversized spool record".into()));
    }
    let start = file.metadata()?.len();
    if let Err(error) = write(file, &bytes) {
        file.set_len(start)?;
        file.sync_all()?;
        return Err(error.into());
    }
    Ok(())
}
fn retry_payload_matches(existing: &serde_json::Value, retry: &serde_json::Value) -> bool {
    fn without_ingested_at(value: &mut serde_json::Value) {
        if let Some(times) = value
            .get_mut("times")
            .and_then(serde_json::Value::as_object_mut)
        {
            times.remove("ingested_at");
        }
    }
    let mut existing = existing.clone();
    let mut retry = retry.clone();
    without_ingested_at(&mut existing);
    without_ingested_at(&mut retry);
    existing == retry
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use tempfile::tempdir;

    #[test]
    fn atomic_batch_conflict_does_not_publish_any_new_event() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let policy: CapturePolicy = serde_json::from_str(
            r#"{"allowed_sources":["meeting-notes"],"allowed_tools":["terminal"]}"#,
        )
        .unwrap();
        let mut event: EventV1 =
            serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
        event.provenance.source = "meeting-notes".into();
        let mut conflict = event.clone();
        conflict.content.value = serde_json::json!("different payload");
        let spool = CollectorSpool::open(&path, 4).unwrap();
        assert!(matches!(
            spool.enqueue_events_atomically(&[event, conflict], "terminal", &policy),
            Err(SpoolError::Invalid(_))
        ));
        drop(spool);
        assert!(CollectorSpool::open(&path, 4)
            .unwrap()
            .pending()
            .unwrap()
            .is_empty());
    }

    #[test]
    fn atomic_batch_capacity_failure_preserves_existing_queue() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let policy: CapturePolicy = serde_json::from_str(
            r#"{"allowed_sources":["meeting-notes"],"allowed_tools":["terminal"]}"#,
        )
        .unwrap();
        let mut first: EventV1 =
            serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
        first.provenance.source = "meeting-notes".into();
        let mut second = first.clone();
        second.event_id = "second".into();
        let spool = CollectorSpool::open(&path, 1).unwrap();
        spool
            .enqueue_events_atomically(&[first.clone()], "terminal", &policy)
            .unwrap();
        spool
            .enqueue_events_atomically(&[first.clone()], "terminal", &policy)
            .unwrap();
        assert!(matches!(
            spool.enqueue_events_atomically(&[first, second], "terminal", &policy),
            Err(SpoolError::Full)
        ));
        drop(spool);
        assert_eq!(
            CollectorSpool::open(&path, 1)
                .unwrap()
                .pending()
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn atomic_batch_cleanup_failure_never_exposes_unpublished_events() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 4).unwrap();
        let policy: CapturePolicy = serde_json::from_str(
            r#"{"allowed_sources":["meeting-notes"],"allowed_tools":["terminal"]}"#,
        )
        .unwrap();
        let mut event: EventV1 =
            serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
        event.provenance.source = "meeting-notes".into();
        FAIL_BATCH_CLEANUP.with(|flag| flag.set(true));
        assert!(spool
            .enqueue_events_atomically(&[event], "terminal", &policy)
            .is_err());
        FAIL_BATCH_CLEANUP.with(|flag| flag.set(false));
        assert!(matches!(spool.pending(), Err(SpoolError::Poisoned)));
        drop(spool);
        assert!(CollectorSpool::open(&path, 4)
            .unwrap()
            .pending()
            .unwrap()
            .is_empty());
    }

    #[test]
    fn atomic_event_batch_recovers_before_and_after_publication() {
        let policy: CapturePolicy = serde_json::from_str(r#"{"allowed_sources":["meeting-notes"],"allowed_tools":["terminal"],"redacted_fields":["password"]}"#).unwrap();
        let mut first: EventV1 =
            serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
        first.provenance.source = "meeting-notes".into();
        first.content.value = serde_json::json!({"password":"secret-one"});
        let mut second = first.clone();
        second.event_id = "second".into();
        second.content.value = serde_json::json!({"password":"secret-two"});
        for after in [false, true] {
            let dir = tempdir().unwrap();
            let path = dir.path().join("spool");
            let spool = CollectorSpool::open(&path, 4).unwrap();
            spool
                .enqueue("existing", serde_json::json!("prior"))
                .unwrap();
            FAIL_BEFORE_COMPACTION_RENAME.with(|v| v.set(!after));
            FAIL_COMPACTION_SYNC.with(|v| v.set(after));
            assert!(spool
                .enqueue_events_atomically(&[first.clone(), second.clone()], "terminal", &policy)
                .is_err());
            FAIL_BEFORE_COMPACTION_RENAME.with(|v| v.set(false));
            FAIL_COMPACTION_SYNC.with(|v| v.set(false));
            assert!(matches!(spool.pending(), Err(SpoolError::Poisoned)));
            drop(spool);
            let spool = CollectorSpool::open(&path, 4).unwrap();
            assert_eq!(spool.pending().unwrap().len(), if after { 3 } else { 1 });
            assert!(!std::fs::read_to_string(&path)
                .unwrap()
                .contains("secret-one"));
            spool
                .enqueue_events_atomically(&[first.clone(), second.clone()], "terminal", &policy)
                .unwrap();
            assert_eq!(spool.pending().unwrap().len(), 3);
        }
    }

    #[test]
    fn read_only_inspection_reports_active_retry_schedule() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 4).unwrap();
        spool.enqueue("first", serde_json::json!({"n": 1})).unwrap();
        spool
            .enqueue("second", serde_json::json!({"n": 2}))
            .unwrap();
        {
            let mut state = spool.state.lock().unwrap();
            append(
                &mut state.file,
                &Record::Retry {
                    version: VERSION,
                    operation_id: "first".into(),
                    retry_at: Some("2026-01-02T00:00:00Z".into()),
                    attempts: 3,
                },
            )
            .unwrap();
            state
                .retry_at
                .insert("first".into(), (Some("2026-01-02T00:00:00Z".into()), 3));
            append(
                &mut state.file,
                &Record::Retry {
                    version: VERSION,
                    operation_id: "second".into(),
                    retry_at: Some("2026-01-01T00:00:00Z".into()),
                    attempts: 7,
                },
            )
            .unwrap();
            state
                .retry_at
                .insert("second".into(), (Some("2026-01-01T00:00:00Z".into()), 7));
            append(
                &mut state.file,
                &Record::Retry {
                    version: VERSION,
                    operation_id: "removed".into(),
                    retry_at: Some("2025-01-01T00:00:00Z".into()),
                    attempts: 99,
                },
            )
            .unwrap();
        }
        drop(spool);
        let status = CollectorSpool::inspect_read_only_status(&path)
            .unwrap()
            .unwrap();
        assert_eq!(status.pending, 2);
        assert_eq!(
            status.earliest_retry_at.as_deref(),
            Some("2026-01-01T00:00:00Z")
        );
        assert_eq!(status.max_attempts, 7);
        assert_eq!(
            CollectorSpool::inspect_read_only(&path).unwrap().unwrap().0,
            2
        );
    }
    #[test]
    fn spool_over_reconfigured_count_limit_can_be_drained() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 3).unwrap();
        spool.enqueue("first", serde_json::json!(1)).unwrap();
        spool.enqueue("second", serde_json::json!(2)).unwrap();
        drop(spool);
        let spool = CollectorSpool::open(&path, 1).unwrap();
        assert_eq!(spool.pending().unwrap().len(), 2);
        assert!(matches!(
            spool.enqueue("third", serde_json::json!(3)),
            Err(SpoolError::Full)
        ));
        assert!(spool.acknowledge("first", Ack::Accepted).unwrap());
        assert!(matches!(
            spool.enqueue("third", serde_json::json!(3)),
            Err(SpoolError::Full)
        ));
        assert!(spool.acknowledge("second", Ack::Duplicate).unwrap());
        spool.enqueue("third", serde_json::json!(3)).unwrap();
    }

    #[test]
    fn oversized_legacy_spool_can_be_drained_without_new_enqueues() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 128).unwrap();
        let payload = serde_json::json!("x".repeat(MAX_LINE_BYTES - 128));
        let mut count = 0;
        while spool
            .enqueue(format!("record-{count}"), payload.clone())
            .is_ok()
        {
            count += 1;
        }
        let extra = SpoolItem {
            operation_id: "legacy-extra".into(),
            payload: payload.clone(),
        };
        {
            let mut state = spool.state.lock().unwrap();
            append(
                &mut state.file,
                &Record::Put {
                    version: VERSION,
                    hash: item_hash(&extra).unwrap(),
                    item: extra,
                    enqueued_at: None,
                },
            )
            .unwrap();
        }
        drop(spool);
        let spool = CollectorSpool::open(&path, 128).unwrap();
        assert_eq!(spool.pending().unwrap().len(), count + 1);
        assert!(matches!(
            spool.enqueue("blocked", payload.clone()),
            Err(SpoolError::Full)
        ));
        assert!(spool.acknowledge("legacy-extra", Ack::Accepted).unwrap());
        assert!(spool.acknowledge("record-0", Ack::Accepted).unwrap());
        spool.enqueue("replacement", payload).unwrap();
    }

    #[test]
    fn pending_byte_limit_preserves_records_and_releases_capacity() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 128).unwrap();
        let payload = serde_json::json!("x".repeat(MAX_LINE_BYTES - 128));
        let mut count = 0;
        loop {
            match spool.enqueue(format!("record-{count}"), payload.clone()) {
                Ok(_) => count += 1,
                Err(SpoolError::Full) => break,
                Err(error) => panic!("unexpected enqueue error: {error}"),
            }
        }
        assert!(count > 1 && count < 128);
        assert_eq!(spool.pending().unwrap().len(), count);
        drop(spool);
        let spool = CollectorSpool::open(&path, 128).unwrap();
        assert_eq!(spool.pending().unwrap().len(), count);
        assert!(spool.acknowledge("record-0", Ack::Accepted).unwrap());
        spool.enqueue("replacement", payload).unwrap();
        assert_eq!(spool.pending().unwrap().len(), count);
    }

    #[test]
    fn compaction_sync_failure_requires_reopen_before_acknowledgement() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 3).unwrap();
        spool
            .enqueue(
                "first",
                serde_json::json!("x".repeat(COMPACT_THRESHOLD as usize / 2)),
            )
            .unwrap();
        FAIL_COMPACTION_SYNC.with(|fail| fail.set(true));
        let result = spool.enqueue(
            "second",
            serde_json::json!("x".repeat(COMPACT_THRESHOLD as usize / 2)),
        );
        FAIL_COMPACTION_SYNC.with(|fail| fail.set(false));
        assert!(result.is_err());
        assert!(matches!(
            spool.enqueue(
                "second",
                serde_json::json!("x".repeat(COMPACT_THRESHOLD as usize / 2))
            ),
            Err(SpoolError::Poisoned)
        ));
        assert!(matches!(spool.pending(), Err(SpoolError::Poisoned)));
        drop(spool);
        let reopened = CollectorSpool::open(&path, 3).unwrap();
        assert_eq!(reopened.pending().unwrap().len(), 2);
        assert_eq!(
            reopened
                .enqueue(
                    "second",
                    serde_json::json!("x".repeat(COMPACT_THRESHOLD as usize / 2))
                )
                .unwrap()
                .operation_id,
            "second"
        );
    }

    #[test]
    fn failed_compaction_file_sync_preserves_durable_spool() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 3).unwrap();
        let payload = serde_json::json!("x".repeat(COMPACT_THRESHOLD as usize / 2));
        spool.enqueue("first", payload.clone()).unwrap();
        FAIL_COMPACTION_FILE_SYNC.with(|fail| fail.set(true));
        let result = spool.enqueue("second", payload);
        FAIL_COMPACTION_FILE_SYNC.with(|fail| fail.set(false));
        assert!(result.is_err());
        assert!(matches!(spool.pending(), Err(SpoolError::Poisoned)));
        drop(spool);
        let reopened = CollectorSpool::open(&path, 3).unwrap();
        assert_eq!(reopened.pending().unwrap().len(), 2);
    }

    #[test]
    fn large_pending_backlog_does_not_recompact_after_each_append() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 8).unwrap();
        let payload = serde_json::json!("x".repeat(COMPACT_THRESHOLD as usize / 2));
        spool.enqueue("first", payload.clone()).unwrap();
        spool.enqueue("second", payload.clone()).unwrap();
        let baseline = spool.state.lock().unwrap().compacted_len;
        assert!(baseline > COMPACT_THRESHOLD);
        FAIL_COMPACTION_SYNC.with(|fail| fail.set(true));
        let result = spool.enqueue("third", payload);
        FAIL_COMPACTION_SYNC.with(|fail| fail.set(false));
        assert!(result.is_ok());
        assert_eq!(spool.pending().unwrap().len(), 3);
        assert_eq!(spool.state.lock().unwrap().compacted_len, baseline);
        drop(spool);
        assert_eq!(
            CollectorSpool::open(&path, 8)
                .unwrap()
                .pending()
                .unwrap()
                .len(),
            3
        );
    }

    #[test]
    fn torn_put_and_remove_roll_back_before_reopen() {
        for remove in [false, true] {
            let dir = tempdir().unwrap();
            let path = dir.path().join("spool");
            let spool = CollectorSpool::open(&path, 4).unwrap();
            spool.enqueue("first", serde_json::json!("one")).unwrap();
            let item = SpoolItem {
                operation_id: "second".into(),
                payload: serde_json::json!("two"),
            };
            let record = if remove {
                Record::Remove {
                    version: VERSION,
                    operation_id: "first".into(),
                    suppressed: false,
                }
            } else {
                Record::Put {
                    version: VERSION,
                    hash: item_hash(&item).unwrap(),
                    item,
                    enqueued_at: None,
                }
            };
            let before = std::fs::read(&path).unwrap();
            let mut state = spool.state.lock().unwrap();
            let result = append_with(&mut state.file, &record, |file, bytes| {
                file.write_all(bytes)?;
                Err(std::io::Error::other("injected before newline"))
            });
            assert!(result.is_err());
            assert_eq!(std::fs::read(&path).unwrap(), before);
            drop(state);
            drop(spool);
            let reopened = CollectorSpool::open(&path, 4).unwrap();
            assert_eq!(reopened.pending().unwrap()[0].operation_id, "first");
            assert_eq!(reopened.pending().unwrap().len(), 1);
        }
    }

    #[test]
    fn recovered_removal_is_durable_before_spool_is_exposed() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 2).unwrap();
        spool.enqueue("one", serde_json::json!("payload")).unwrap();
        drop(spool);
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        let remove = serde_json::to_vec(&Record::Remove {
            version: VERSION,
            operation_id: "one".into(),
            suppressed: false,
        })
        .unwrap();
        file.write_all(&remove).unwrap();
        file.write_all(b"\n").unwrap();
        drop(file);
        FAIL_RECOVERY_SYNC.with(|fail| fail.set(true));
        let failed = CollectorSpool::open(&path, 2);
        FAIL_RECOVERY_SYNC.with(|fail| fail.set(false));
        assert!(failed.is_err());
        let reopened = CollectorSpool::open(&path, 2).unwrap();
        assert!(reopened.pending().unwrap().is_empty());
        drop(reopened);
        assert!(CollectorSpool::open(&path, 2)
            .unwrap()
            .pending()
            .unwrap()
            .is_empty());
    }

    #[test]
    fn suppression_removal_replays_cleanup_before_open_returns() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 4).unwrap();
        spool
            .enqueue("forgotten", serde_json::json!("sensitive-content"))
            .unwrap();
        spool
            .enqueue("retained", serde_json::json!("keep-content"))
            .unwrap();
        drop(spool);
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        append(
            &mut file,
            &Record::Remove {
                version: VERSION,
                operation_id: "forgotten".into(),
                suppressed: true,
            },
        )
        .unwrap();
        drop(file);
        let reopened = CollectorSpool::open(&path, 4).unwrap();
        assert_eq!(reopened.pending().unwrap()[0].operation_id, "retained");
        assert!(!std::fs::read_to_string(&path)
            .unwrap()
            .contains("sensitive-content"));
        drop(reopened);
        assert_eq!(
            CollectorSpool::open(&path, 4)
                .unwrap()
                .pending()
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn target_binding_preserves_preexisting_temporary_file() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 4).unwrap();
        COLLIDE_TARGET_TEMP.with(|flag| flag.set(true));
        let target = SpoolTarget {
            endpoint: "https://example.test/api/v1/ingest".into(),
            collection: "notes".into(),
            namespace: "ns".into(),
            source_id: "source".into(),
        };
        assert!(spool.bind_target(&target).is_err());
        COLLIDE_TARGET_TEMP.with(|flag| flag.set(false));
        let collision = fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| path.extension().is_some_and(|ext| ext == "tmp"))
            .unwrap();
        assert_eq!(fs::read_to_string(collision).unwrap(), "preserve");
    }

    #[test]
    fn target_publication_failure_requires_reopen_and_preserves_binding() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let target = SpoolTarget {
            endpoint: "https://example.test/api/v1/ingest".into(),
            collection: "notes".into(),
            namespace: "ns".into(),
            source_id: "source".into(),
        };
        let spool = CollectorSpool::open(&path, 4).unwrap();
        FAIL_TARGET_SYNC.with(|fail| fail.set(true));
        let result = spool.bind_target(&target);
        FAIL_TARGET_SYNC.with(|fail| fail.set(false));
        assert!(result.is_err());
        assert!(matches!(
            spool.enqueue("one", serde_json::json!("payload")),
            Err(SpoolError::Poisoned)
        ));
        drop(spool);
        let reopened = CollectorSpool::open(&path, 4).unwrap();
        reopened.bind_target(&target).unwrap();
        let mut other = target.clone();
        other.endpoint = "https://other.test/api/v1/ingest".into();
        assert!(reopened.bind_target(&other).is_err());
        reopened
            .enqueue("one", serde_json::json!("payload"))
            .unwrap();
    }
    #[test]
    fn bound_remote_spool_rejects_each_destination_change_after_reopen() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let target = SpoolTarget {
            endpoint: "https://example.test/api/v1/ingest".into(),
            collection: "notes".into(),
            namespace: "ns".into(),
            source_id: "source".into(),
        };
        {
            let spool = CollectorSpool::open(&path, 4).unwrap();
            spool.bind_target(&target).unwrap();
            spool
                .enqueue("pending", serde_json::json!({"body": "kept"}))
                .unwrap();
        }

        let mut changed_targets = Vec::new();
        let mut changed = target.clone();
        changed.endpoint = "https://other.test/api/v1/ingest".into();
        changed_targets.push(changed);
        let mut changed = target.clone();
        changed.collection = "other-notes".into();
        changed_targets.push(changed);
        let mut changed = target.clone();
        changed.namespace = "other-ns".into();
        changed_targets.push(changed);
        let mut changed = target.clone();
        changed.source_id = "other-source".into();
        changed_targets.push(changed);

        let spool = CollectorSpool::open(&path, 4).unwrap();
        assert_eq!(spool.pending().unwrap().len(), 1);
        for changed in changed_targets {
            assert!(matches!(
                spool.bind_target(&changed),
                Err(SpoolError::Invalid(_))
            ));
            assert_eq!(spool.target.lock().unwrap().as_ref(), Some(&target));
        }
        spool.bind_target(&target).unwrap();
        assert_eq!(spool.pending().unwrap()[0].operation_id, "pending");
    }

    #[test]
    fn failed_binding_does_not_change_existing_destination() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 4).unwrap();
        spool
            .enqueue("pending", serde_json::json!({"body": "kept"}))
            .unwrap();
        let remote = SpoolTarget {
            endpoint: "https://example.test/api/v1/ingest".into(),
            collection: "notes".into(),
            namespace: "ns".into(),
            source_id: "source".into(),
        };
        assert!(spool.bind_target(&remote).is_err());
        assert!(spool.target.lock().unwrap().is_none());
        let local = SpoolTarget {
            endpoint: "file:///archive".into(),
            collection: "notes".into(),
            namespace: "ns".into(),
            source_id: "source".into(),
        };
        assert!(spool.bind_target(&local).is_err());
        assert!(spool.target.lock().unwrap().is_none());
        let archive = EventArchive::open(dir.path().join("archive")).unwrap();
        let policy = ImportPolicy {
            namespace: "ns".into(),
            source_id: "source".into(),
            collection_id: "notes".into(),
            collection_name: None,
        };
        assert!(matches!(
            spool.deliver_pending(&archive, &policy),
            Err(SpoolError::Invalid(_))
        ));
        assert_eq!(spool.pending().unwrap()[0].operation_id, "pending");
        drop(spool);
        let reopened = CollectorSpool::open(&path, 4).unwrap();
        assert!(reopened.bind_target(&local).is_err());
        assert!(reopened.bind_target(&remote).is_err());
        assert_eq!(reopened.pending().unwrap()[0].operation_id, "pending");
    }

    #[test]
    fn suppressed_cleanup_recovers_after_compaction_failure() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 4).unwrap();
        spool
            .enqueue("forgotten", serde_json::json!("sensitive-content"))
            .unwrap();
        spool
            .enqueue("retained", serde_json::json!("keep-content"))
            .unwrap();
        FAIL_BEFORE_COMPACTION_RENAME.with(|fail| fail.set(true));
        let result = spool.acknowledge("forgotten", Ack::Suppressed);
        FAIL_BEFORE_COMPACTION_RENAME.with(|fail| fail.set(false));
        assert!(result.is_err());
        assert!(matches!(spool.pending(), Err(SpoolError::Poisoned)));
        drop(spool);
        let recovered = CollectorSpool::open(&path, 4).unwrap();
        assert_eq!(recovered.pending().unwrap()[0].operation_id, "retained");
        assert!(!std::fs::read_to_string(&path)
            .unwrap()
            .contains("sensitive-content"));
    }

    #[test]
    fn interrupted_compaction_payloads_are_removed_on_reopen() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 4).unwrap();
        spool
            .enqueue("retained", serde_json::json!("keep-content"))
            .unwrap();
        drop(spool);
        let orphan = dir
            .path()
            .join(format!(".spool-{}-77.tmp", std::process::id()));
        let unrelated = dir
            .path()
            .join(format!(".other-{}-77.tmp", std::process::id()));
        std::fs::write(&orphan, "staged sensitive payload").unwrap();
        std::fs::write(&unrelated, "leave alone").unwrap();
        let reopened = CollectorSpool::open(&path, 4).unwrap();
        assert!(!orphan.exists());
        assert_eq!(std::fs::read_to_string(unrelated).unwrap(), "leave alone");
        assert_eq!(reopened.pending().unwrap()[0].operation_id, "retained");
    }

    #[test]
    fn interrupted_suppression_compaction_payload_is_removed_before_open_returns() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 4).unwrap();
        spool
            .enqueue("forgotten", serde_json::json!("sensitive-content"))
            .unwrap();
        spool
            .enqueue("retained", serde_json::json!("keep-content"))
            .unwrap();
        FAIL_BEFORE_COMPACTION_RENAME.with(|fail| fail.set(true));
        assert!(spool.acknowledge("forgotten", Ack::Suppressed).is_err());
        FAIL_BEFORE_COMPACTION_RENAME.with(|fail| fail.set(false));
        drop(spool);
        let orphan = dir
            .path()
            .join(format!(".spool-{}-78.tmp", std::process::id()));
        std::fs::write(&orphan, "sensitive-content staged").unwrap();
        let reopened = CollectorSpool::open(&path, 4).unwrap();
        assert!(!orphan.exists());
        assert_eq!(reopened.pending().unwrap()[0].operation_id, "retained");
        assert!(!std::fs::read_to_string(&path)
            .unwrap()
            .contains("sensitive-content"));
    }

    #[cfg(unix)]
    #[test]
    fn orphan_cleanup_does_not_follow_symlink_victims() {
        use std::os::unix::fs::symlink;
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let victim = dir.path().join("victim");
        let orphan = dir
            .path()
            .join(format!(".spool-{}-79.tmp", std::process::id()));
        std::fs::write(&victim, "untouched").unwrap();
        symlink(&victim, &orphan).unwrap();
        let spool = CollectorSpool::open(&path, 4).unwrap();
        assert!(orphan.exists());
        assert_eq!(std::fs::read_to_string(victim).unwrap(), "untouched");
        drop(spool);
    }

    #[cfg(unix)]
    #[test]
    fn target_sidecar_rejects_symlink_and_fifo() {
        use std::os::unix::fs::symlink;
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let target = target_path(&path);
        let original = dir.path().join("original");
        std::fs::write(&original, "untouched").unwrap();
        symlink(&original, &target).unwrap();
        assert!(CollectorSpool::open(&path, 4).is_err());
        assert_eq!(std::fs::read_to_string(&original).unwrap(), "untouched");
        std::fs::remove_file(&target).unwrap();
        rustix::fs::mknodat(
            rustix::fs::CWD,
            &target,
            rustix::fs::FileType::Fifo,
            rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
            0,
        )
        .unwrap();
        assert!(CollectorSpool::open(&path, 4).is_err());
    }

    #[test]
    fn oversized_operation_id_does_not_disable_existing_spool() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 4).unwrap();
        spool
            .enqueue("first", serde_json::json!("retained"))
            .unwrap();
        assert!(matches!(
            spool.enqueue("x".repeat(MAX_SPOOL_LINE_BYTES), serde_json::json!("small")),
            Err(SpoolError::Invalid(_))
        ));
        assert_eq!(spool.pending().unwrap()[0].operation_id, "first");
        spool.enqueue("second", serde_json::json!("new")).unwrap();
        drop(spool);
        assert_eq!(
            CollectorSpool::open(&path, 4)
                .unwrap()
                .pending()
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn write_failure_requires_reopen_before_retry() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 4).unwrap();
        spool.enqueue("first", serde_json::json!("one")).unwrap();
        spool.state.lock().unwrap().file = File::open(&path).unwrap();
        assert!(spool.enqueue("second", serde_json::json!("two")).is_err());
        assert!(matches!(spool.pending(), Err(SpoolError::Poisoned)));
        assert!(matches!(
            spool.enqueue("second", serde_json::json!("two")),
            Err(SpoolError::Poisoned)
        ));
        drop(spool);
        let reopened = CollectorSpool::open(&path, 4).unwrap();
        reopened
            .enqueue("second", serde_json::json!("two"))
            .unwrap();
        assert_eq!(reopened.pending().unwrap().len(), 2);
    }

    #[test]
    fn oldest_timestamp_uses_utc_instants_and_rejects_invalid_values() {
        let oldest = oldest_timestamp(
            [
                Some("2026-01-01T02:00:00+02:00"),
                Some("2026-01-01T01:30:00Z"),
            ]
            .into_iter(),
        )
        .unwrap();
        assert_eq!(oldest.as_deref(), Some("2026-01-01T02:00:00+02:00"));
        assert_eq!(oldest_timestamp([None].into_iter()).unwrap(), None);
        assert!(matches!(
            oldest_timestamp([Some("not-a-timestamp")].into_iter()),
            Err(SpoolError::Invalid(_))
        ));
    }

    #[test]
    fn replay_preserves_first_enqueue_time_and_rejects_invalid_timestamp() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let item = SpoolItem {
            operation_id: "one".into(),
            payload: serde_json::json!("payload"),
        };
        let hash = item_hash(&item).unwrap();
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))
                .unwrap();
        }
        for time in [None, Some("2026-01-01T00:00:00Z".to_owned())] {
            append(
                &mut file,
                &Record::Put {
                    version: VERSION,
                    item: item.clone(),
                    hash: hash.clone(),
                    enqueued_at: time,
                },
            )
            .unwrap();
        }
        drop(file);
        let spool = CollectorSpool::open(&path, 2).unwrap();
        drop(spool);
        assert_eq!(
            CollectorSpool::inspect_read_only(&path).unwrap().unwrap().2,
            None
        );
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        append(
            &mut file,
            &Record::Put {
                version: VERSION,
                item,
                hash,
                enqueued_at: Some("invalid".into()),
            },
        )
        .unwrap();
        drop(file);
        assert!(CollectorSpool::inspect_read_only(&path).is_err());
        assert!(CollectorSpool::open(&path, 2).is_err());
    }

    #[test]
    fn rejects_unreplayable_records_without_writing() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 2).unwrap();
        let before = std::fs::metadata(&path).unwrap().len();
        assert!(spool
            .enqueue("x", serde_json::json!("x".repeat(MAX_LINE_BYTES)))
            .is_err());
        assert!(spool
            .enqueue("x".repeat(MAX_SPOOL_LINE_BYTES), serde_json::json!("ok"))
            .is_err());
        assert_eq!(std::fs::metadata(&path).unwrap().len(), before);
        drop(spool);
        assert!(CollectorSpool::open(&path, 2)
            .unwrap()
            .pending()
            .unwrap()
            .is_empty());
        assert!(oldest_timestamp([None, Some("invalid")].into_iter()).is_err());
        assert!(oldest_timestamp([Some("invalid"), None].into_iter()).is_err());
    }

    #[test]
    fn oversized_spool_lines_fail_read_only_and_normal_replay() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        std::fs::write(&path, vec![b'x'; MAX_SPOOL_LINE_BYTES + 1]).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let mut options = OpenOptions::new();
        options.create(true).read(true).write(true);
        private_file_options(&mut options);
        let lock = options.open(dir.path().join("spool.lock")).unwrap();
        assert!(
            matches!(CollectorSpool::inspect_read_only(&path), Err(SpoolError::Invalid(message)) if message.contains("oversized"))
        );
        drop(lock);
        assert!(
            matches!(CollectorSpool::open(&path, 1), Err(SpoolError::Invalid(message)) if message.contains("oversized"))
        );
    }

    #[test]
    fn sync_parent_accepts_filename_only_path() {
        sync_parent(Path::new("filename-only-spool")).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn new_spool_and_compaction_files_are_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 2).unwrap();
        spool
            .enqueue(
                "first",
                serde_json::json!({"payload": "x".repeat(COMPACT_THRESHOLD as usize / 2)}),
            )
            .unwrap();
        spool
            .enqueue(
                "large",
                serde_json::json!({"payload": "x".repeat(COMPACT_THRESHOLD as usize / 2)}),
            )
            .unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            std::fs::metadata(dir.path().join("spool.lock"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }
    #[cfg(unix)]
    #[test]
    fn compaction_does_not_truncate_preexisting_temp_symlink() {
        use std::os::unix::fs::symlink;
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let victim = dir.path().join("victim");
        std::fs::write(&victim, b"preserve me").unwrap();
        symlink(
            &victim,
            dir.path()
                .join(format!(".spool-{}-0.tmp", std::process::id())),
        )
        .unwrap();
        let spool = CollectorSpool::open(&path, 2).unwrap();
        spool
            .enqueue(
                "first",
                serde_json::json!({"payload": "x".repeat(COMPACT_THRESHOLD as usize / 2)}),
            )
            .unwrap();
        spool
            .enqueue(
                "large",
                serde_json::json!({"payload": "x".repeat(COMPACT_THRESHOLD as usize / 2)}),
            )
            .unwrap();
        assert_eq!(std::fs::read(&victim).unwrap(), b"preserve me");
    }

    #[test]
    fn compaction_temp_names_are_distinct_for_separate_spools() {
        let dir = tempdir().unwrap();
        let a = CollectorSpool::open(dir.path().join("a"), 2).unwrap();
        let b = CollectorSpool::open(dir.path().join("b"), 2).unwrap();
        for spool in [&a, &b] {
            spool
                .enqueue(
                    "first",
                    serde_json::json!({"payload": "x".repeat(COMPACT_THRESHOLD as usize / 2)}),
                )
                .unwrap();
        }
        a.enqueue(
            "large-a",
            serde_json::json!({"payload": "x".repeat(COMPACT_THRESHOLD as usize / 2)}),
        )
        .unwrap();
        b.enqueue(
            "large-b",
            serde_json::json!({"payload": "x".repeat(COMPACT_THRESHOLD as usize / 2)}),
        )
        .unwrap();
        assert!(a
            .pending()
            .unwrap()
            .iter()
            .any(|item| item.operation_id == "large-a"));
        assert!(b
            .pending()
            .unwrap()
            .iter()
            .any(|item| item.operation_id == "large-b"));
    }

    #[cfg(unix)]
    #[test]
    fn spool_and_lock_reject_symlinks_and_fifos() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let dir = tempdir().unwrap();
        let victim = dir.path().join("victim");
        std::fs::write(&victim, b"keep").unwrap();
        std::fs::set_permissions(&victim, std::fs::Permissions::from_mode(0o600)).unwrap();
        for suffix in ["", ".lock"] {
            for fifo in [false, true] {
                let path = dir.path().join(format!("spool-{}-{}", suffix.len(), fifo));
                let target = std::path::PathBuf::from(format!("{}{suffix}", path.display()));
                if suffix == ".lock" {
                    let mut options = OpenOptions::new();
                    options.create_new(true).write(true);
                    private_file_options(&mut options);
                    options.open(&path).unwrap();
                } else {
                    let mut options = OpenOptions::new();
                    options.create_new(true).write(true);
                    private_file_options(&mut options);
                    options.open(format!("{}.lock", path.display())).unwrap();
                }
                if fifo {
                    rustix::fs::mknodat(
                        rustix::fs::CWD,
                        &target,
                        rustix::fs::FileType::Fifo,
                        rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
                        0,
                    )
                    .unwrap();
                } else {
                    symlink(&victim, &target).unwrap();
                }
                assert!(CollectorSpool::open(&path, 2).is_err());
                assert!(CollectorSpool::inspect_read_only_status(&path).is_err());
                assert_eq!(std::fs::read(&victim).unwrap(), b"keep");
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn rejects_permissive_existing_spool_without_truncating_it() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        std::fs::write(&path, b"retained payload").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(matches!(
            CollectorSpool::open(&path, 2),
            Err(SpoolError::Invalid(_))
        ));
        assert_eq!(std::fs::read(&path).unwrap(), b"retained payload");
    }
    #[test]
    fn durable_idempotent_bounded_and_acknowledged_partially() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool.jsonl");
        let spool = CollectorSpool::open(&path, 2).unwrap();
        let one = spool
            .enqueue("one", serde_json::json!({"kind":"one"}))
            .unwrap();
        assert_eq!(
            spool
                .enqueue("one", serde_json::json!({"kind":"one"}))
                .unwrap(),
            one
        );
        let two = spool
            .enqueue("two", serde_json::json!({"kind":"two"}))
            .unwrap();
        assert!(matches!(
            spool.enqueue("three", serde_json::json!({"kind":"three"})),
            Err(SpoolError::Full)
        ));
        assert!(!spool
            .acknowledge(&one.operation_id, Ack::Rejected("bad".into()))
            .unwrap());
        drop(spool);
        let spool = CollectorSpool::open(&path, 2).unwrap();
        assert_eq!(spool.pending().unwrap().len(), 2);
        assert!(spool.acknowledge(&one.operation_id, Ack::Accepted).unwrap());
        drop(spool);
        let spool = CollectorSpool::open(&path, 2).unwrap();
        assert_eq!(spool.pending().unwrap(), vec![two]);
    }

    #[test]
    fn identical_payloads_with_distinct_ids_are_distinct_and_retry_is_idempotent() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 3).unwrap();
        let a = spool
            .enqueue("origin:1", serde_json::json!({"same":true}))
            .unwrap();
        let b = spool
            .enqueue("origin:2", serde_json::json!({"same":true}))
            .unwrap();
        assert_ne!(a.operation_id, b.operation_id);
        drop(spool); // Simulates a lost acknowledgement: retry the same stable ID after restart.
        let spool = CollectorSpool::open(&path, 3).unwrap();
        assert_eq!(
            spool
                .enqueue("origin:1", serde_json::json!({"same":true}))
                .unwrap(),
            a
        );
        assert_eq!(spool.pending().unwrap(), vec![a, b]);
    }

    #[test]
    fn same_id_with_different_payload_conflicts() {
        let dir = tempdir().unwrap();
        let spool = CollectorSpool::open(dir.path().join("spool"), 2).unwrap();
        spool.enqueue("stable", serde_json::json!({"x":1})).unwrap();
        assert!(matches!(
            spool.enqueue("stable", serde_json::json!({"x":2})),
            Err(SpoolError::Invalid(_))
        ));
    }

    #[test]
    fn compaction_bounds_file_growth_across_churn() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let spool = CollectorSpool::open(&path, 1).unwrap();
        for n in 0..400 {
            let id = format!("event-{n}");
            spool.enqueue(&id, serde_json::json!({"n":n})).unwrap();
            assert!(spool.acknowledge(&id, Ack::Accepted).unwrap());
        }
        assert!(std::fs::metadata(&path).unwrap().len() < COMPACT_THRESHOLD);
        assert!(spool.pending().unwrap().is_empty());
    }

    #[test]
    fn duplicate_and_conflict_acknowledgements_remain_pending() {
        let dir = tempdir().unwrap();
        let spool = CollectorSpool::open(dir.path().join("spool"), 1).unwrap();
        let item = spool.enqueue("x", serde_json::json!({"x":1})).unwrap();
        assert!(!spool
            .acknowledge(&item.operation_id, Ack::Conflict("identity".into()))
            .unwrap());
        assert!(!spool
            .acknowledge(&item.operation_id, Ack::Rejected("invalid".into()))
            .unwrap());
        assert_eq!(spool.pending().unwrap(), vec![item]);
    }
    #[test]
    fn delivery_retries_conflicts_and_denied_scope_but_acknowledges_duplicates() {
        use crate::archive::EventArchive;
        use crate::contracts::*;
        use crate::ingest::ImportPolicy;
        use std::collections::BTreeMap;

        fn event(namespace: &str, id: &str, collection: &str, content: &str) -> EventV1 {
            EventV1 {
                schema_version: 1,
                namespace: namespace.into(),
                source_id: "collector".into(),
                session_id: None,
                event_id: id.into(),
                revision: 1,
                content_hash: content.into(),
                retained_payload_hash: content.into(),
                name: None,
                kind: EventKind::Message,
                role: EventRole::User,
                lineage: EventLineage {
                    root_event_id: id.into(),
                    parent_event_id: None,
                    causation_id: None,
                    correlation_id: None,
                    native: None,
                    extensions: BTreeMap::new(),
                },
                times: EventTimes {
                    occurred_at: None,
                    ingested_at: "2026-01-01T00:00:00Z".into(),
                    source_time: None,
                    source_time_status: Some(SourceTimeStatus::Unknown),
                    extensions: BTreeMap::new(),
                },
                scope: Scope {
                    kind: ScopeKind::Collection,
                    audience: None,
                    extensions: BTreeMap::from([("id".into(), serde_json::json!(collection))]),
                },
                content: TypedContent {
                    content_type: ContentType::Text,
                    value: serde_json::json!(content),
                    media_type: Some("text/plain".into()),
                    extensions: BTreeMap::new(),
                },
                provenance: Provenance {
                    source: "test".into(),
                    source_id: Some(Some("collector".into())),
                    ingestor: "test".into(),
                    actor: None,
                    transformations: Some(vec![]),
                    extensions: BTreeMap::new(),
                },
                fidelity: Fidelity {
                    level: FidelityLevel::Normalized,
                    losses: Some(vec![]),
                    confidence: Some(1.0),
                    redactions: Some(vec![]),
                    truncations: Some(vec![]),
                    unavailable_fields: Some(vec![]),
                    unavailable_artifacts: Some(vec![]),
                    extensions: BTreeMap::new(),
                },
                metadata: BTreeMap::new(),
                extensions: BTreeMap::new(),
            }
        }

        let dir = tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("archive")).unwrap();
        let policy = ImportPolicy {
            namespace: "allowed".into(),
            source_id: "collector".into(),
            collection_id: "notes".into(),
            collection_name: None,
        };
        archive
            .append(event("allowed", "conflict", "notes", "original"))
            .unwrap();
        let spool_path = dir.path().join("spool");
        let spool = CollectorSpool::open(&spool_path, 4).unwrap();
        spool.check_local_target(&archive, &policy).unwrap();
        spool
            .enqueue(
                "01-duplicate",
                serde_json::to_value(event("allowed", "conflict", "notes", "original")).unwrap(),
            )
            .unwrap();
        spool
            .enqueue(
                "02-conflict",
                serde_json::to_value(event("allowed", "conflict", "notes", "changed")).unwrap(),
            )
            .unwrap();
        spool
            .enqueue(
                "03-denied",
                serde_json::to_value(event("other", "denied", "notes", "payload")).unwrap(),
            )
            .unwrap();
        spool
            .enqueue(
                "04-accepted",
                serde_json::to_value(event("allowed", "accepted", "notes", "payload")).unwrap(),
            )
            .unwrap();

        let first = spool.deliver_pending(&archive, &policy).unwrap();
        assert_eq!(
            first.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
            vec!["01-duplicate", "02-conflict", "03-denied", "04-accepted"]
        );
        assert!(matches!(first[0].1, Ack::Duplicate));
        assert!(matches!(first[1].1, Ack::Conflict(_)));
        assert!(matches!(first[2].1, Ack::Rejected(_)));
        assert!(matches!(first[3].1, Ack::Accepted));
        assert_eq!(
            spool
                .pending()
                .unwrap()
                .iter()
                .map(|item| item.operation_id.as_str())
                .collect::<Vec<_>>(),
            vec!["02-conflict", "03-denied"]
        );
        drop(spool);

        let spool = CollectorSpool::open(&spool_path, 4).unwrap();
        let retry = spool.deliver_pending(&archive, &policy).unwrap();
        assert!(matches!(retry[0].1, Ack::Conflict(_)));
        assert!(matches!(retry[1].1, Ack::Rejected(_)));
        assert_eq!(
            spool
                .pending()
                .unwrap()
                .iter()
                .map(|item| item.operation_id.as_str())
                .collect::<Vec<_>>(),
            vec!["02-conflict", "03-denied"]
        );
        assert_eq!(spool.pending().unwrap().len(), 2);
    }
    #[test]
    fn event_policy_redacts_before_spool_and_archive() {
        use crate::archive::EventArchive;
        use crate::capture::CapturePolicy;
        use crate::contracts::*;
        use crate::ingest::ImportPolicy;
        use std::collections::BTreeMap;

        let dir = tempdir().unwrap();
        let spool_path = dir.path().join("spool");
        let archive_path = dir.path().join("archive");
        let archive = EventArchive::open(&archive_path).unwrap();
        let spool = CollectorSpool::open(&spool_path, 2).unwrap();
        let import = ImportPolicy {
            namespace: "n".into(),
            source_id: "s".into(),
            collection_id: "c".into(),
            collection_name: None,
        };
        spool.check_local_target(&archive, &import).unwrap();
        let secret = "unique-native-secret-9381";
        let event = EventV1 {
            schema_version: 1,
            namespace: "n".into(),
            source_id: "s".into(),
            session_id: None,
            event_id: "e".into(),
            revision: 1,
            content_hash: "content".into(),
            retained_payload_hash: "retained".into(),
            name: None,
            kind: EventKind::Message,
            role: EventRole::User,
            lineage: EventLineage {
                root_event_id: "e".into(),
                parent_event_id: None,
                causation_id: None,
                correlation_id: None,
                native: Some(Some(BTreeMap::from([(
                    "credential".into(),
                    serde_json::json!(secret),
                )]))),
                extensions: BTreeMap::new(),
            },
            times: EventTimes {
                occurred_at: None,
                ingested_at: "2026-01-01T00:00:00Z".into(),
                source_time: None,
                source_time_status: Some(SourceTimeStatus::Unknown),
                extensions: BTreeMap::new(),
            },
            scope: Scope {
                kind: ScopeKind::Collection,
                audience: None,
                extensions: BTreeMap::from([("id".into(), serde_json::json!("c"))]),
            },
            content: TypedContent {
                content_type: ContentType::Text,
                value: serde_json::json!("duplicated content"),
                media_type: None,
                extensions: BTreeMap::new(),
            },
            provenance: Provenance {
                source: "test".into(),
                source_id: Some(Some("s".into())),
                ingestor: "test".into(),
                actor: None,
                transformations: Some(vec![]),
                extensions: BTreeMap::new(),
            },
            fidelity: Fidelity {
                level: FidelityLevel::Normalized,
                losses: Some(vec![]),
                confidence: Some(1.0),
                unavailable_artifacts: Some(vec![]),
                redactions: Some(vec![]),
                truncations: Some(vec![]),
                unavailable_fields: Some(vec![]),
                extensions: BTreeMap::new(),
            },
            metadata: BTreeMap::new(),
            extensions: BTreeMap::from([("credential".into(), serde_json::json!(secret))]),
        };
        let policy = CapturePolicy {
            allowed_sources: BTreeSet::from(["test".into()]),
            allowed_tools: BTreeSet::from(["capture".into()]),
            redacted_fields: BTreeSet::from(["credential".into()]),
        };
        assert!(spool
            .enqueue_event("disabled", &event, "capture", &CapturePolicy::default())
            .unwrap()
            .is_none());
        assert!(spool
            .enqueue_event("wrong-tool", &event, "other", &policy)
            .unwrap()
            .is_none());
        assert!(spool.pending().unwrap().is_empty());
        let item = spool
            .enqueue_event("op", &event, "capture", &policy)
            .unwrap()
            .unwrap();
        let spool_bytes = std::fs::read(&spool_path).unwrap();
        assert!(!String::from_utf8_lossy(&spool_bytes).contains(secret));
        assert!(String::from_utf8_lossy(&spool_bytes).contains("duplicated content"));
        assert_eq!(
            spool.deliver_pending(&archive, &import).unwrap(),
            vec![("op".into(), Ack::Accepted)]
        );
        let archived = archive.get("n", "s", "e", 1).unwrap().unwrap();
        let archive_bytes = std::fs::read(archive_path).unwrap();
        assert!(!String::from_utf8_lossy(&archive_bytes).contains(secret));
        assert_eq!(
            archived.lineage.native.unwrap().unwrap()["credential"],
            serde_json::json!("[REDACTED]")
        );
        assert_eq!(
            archived.extensions["credential"],
            serde_json::json!("[REDACTED]")
        );
        assert_eq!(item.payload["credential"], serde_json::json!("[REDACTED]"));
        assert_eq!(
            item.payload["lineage"]["native"]["credential"],
            serde_json::json!("[REDACTED]")
        );
    }
    #[test]
    fn recovered_event_is_rechecked_before_archive_delivery() {
        use crate::archive::EventArchive;
        use crate::capture::CapturePolicy;
        use crate::contracts::*;
        use crate::ingest::ImportPolicy;
        use std::collections::{BTreeMap, BTreeSet};
        let dir = tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("archive")).unwrap();
        let path = dir.path().join("spool");
        let event = EventV1 {
            schema_version: 1,
            namespace: "n".into(),
            source_id: "s".into(),
            session_id: None,
            event_id: "stale".into(),
            revision: 1,
            content_hash: "h".into(),
            retained_payload_hash: "h".into(),
            name: None,
            kind: EventKind::Message,
            role: EventRole::User,
            lineage: EventLineage {
                root_event_id: "stale".into(),
                parent_event_id: None,
                causation_id: None,
                correlation_id: None,
                native: Some(Some(BTreeMap::from([(
                    "credential".into(),
                    serde_json::json!("plaintext-secret"),
                )]))),
                extensions: BTreeMap::new(),
            },
            times: EventTimes {
                occurred_at: None,
                ingested_at: "2026-01-01T00:00:00Z".into(),
                source_time: None,
                source_time_status: Some(SourceTimeStatus::Unknown),
                extensions: BTreeMap::new(),
            },
            scope: Scope {
                kind: ScopeKind::Collection,
                audience: None,
                extensions: BTreeMap::from([("id".into(), serde_json::json!("c"))]),
            },
            content: TypedContent {
                content_type: ContentType::Text,
                value: serde_json::json!("body"),
                media_type: None,
                extensions: BTreeMap::new(),
            },
            provenance: Provenance {
                source: "s".into(),
                source_id: Some(Some("s".into())),
                ingestor: "test".into(),
                actor: None,
                transformations: Some(vec![]),
                extensions: BTreeMap::new(),
            },
            fidelity: Fidelity {
                level: FidelityLevel::Normalized,
                losses: Some(vec![]),
                confidence: Some(1.0),
                redactions: Some(vec![]),
                truncations: Some(vec![]),
                unavailable_fields: Some(vec![]),
                unavailable_artifacts: Some(vec![]),
                extensions: BTreeMap::new(),
            },
            metadata: BTreeMap::new(),
            extensions: BTreeMap::new(),
        };
        let original = serde_json::to_value(&event).unwrap();
        {
            let spool = CollectorSpool::open(&path, 2).unwrap();
            let import = ImportPolicy {
                namespace: "n".into(),
                source_id: "s".into(),
                collection_id: "c".into(),
                collection_name: None,
            };
            spool.check_local_target(&archive, &import).unwrap();
            spool.enqueue("stale", original.clone()).unwrap();
        }
        let spool = CollectorSpool::open(&path, 2).unwrap();
        let capture = CapturePolicy {
            allowed_sources: BTreeSet::from(["s".into()]),
            allowed_tools: BTreeSet::from(["capture".into()]),
            redacted_fields: BTreeSet::from(["credential".into()]),
        };
        let import = ImportPolicy {
            namespace: "n".into(),
            source_id: "s".into(),
            collection_id: "c".into(),
            collection_name: None,
        };
        let results = spool
            .deliver_pending_with_capture_policy(&archive, &import, &capture, "capture")
            .unwrap();
        assert!(
            matches!(&results[0].1, Ack::Rejected(reason) if reason.contains("current capture policy"))
        );
        assert_eq!(spool.pending().unwrap()[0].payload, original);
        assert!(archive.get("n", "s", "stale", 1).unwrap().is_none());
    }

    #[test]
    fn event_retry_ignores_ingested_at_but_keeps_original_payload() {
        use crate::contracts::*;
        use std::collections::BTreeMap;
        let dir = tempdir().unwrap();
        let spool = CollectorSpool::open(dir.path().join("spool"), 2).unwrap();
        let make = |timestamp: &str, body: &str| EventV1 {
            schema_version: 1,
            namespace: "n".into(),
            source_id: "s".into(),
            session_id: None,
            event_id: "e".into(),
            revision: 1,
            content_hash: "h".into(),
            retained_payload_hash: "h".into(),
            name: None,
            kind: EventKind::Message,
            role: EventRole::User,
            lineage: EventLineage {
                root_event_id: "e".into(),
                parent_event_id: None,
                causation_id: None,
                correlation_id: None,
                native: None,
                extensions: BTreeMap::new(),
            },
            times: EventTimes {
                occurred_at: None,
                ingested_at: timestamp.into(),
                source_time: None,
                source_time_status: Some(SourceTimeStatus::Unknown),
                extensions: BTreeMap::new(),
            },
            scope: Scope {
                kind: ScopeKind::Collection,
                audience: None,
                extensions: BTreeMap::new(),
            },
            content: TypedContent {
                content_type: ContentType::Text,
                value: serde_json::json!(body),
                media_type: None,
                extensions: BTreeMap::new(),
            },
            provenance: Provenance {
                source: "test".into(),
                source_id: None,
                ingestor: "test".into(),
                actor: None,
                transformations: Some(vec![]),
                extensions: BTreeMap::new(),
            },
            fidelity: Fidelity {
                level: FidelityLevel::Normalized,
                losses: Some(vec![]),
                confidence: Some(1.0),
                redactions: Some(vec![]),
                truncations: Some(vec![]),
                unavailable_fields: Some(vec![]),
                unavailable_artifacts: Some(vec![]),
                extensions: BTreeMap::new(),
            },
            metadata: BTreeMap::new(),
            extensions: BTreeMap::new(),
        };
        let policy = CapturePolicy {
            allowed_sources: std::collections::BTreeSet::from(["test".into()]),
            allowed_tools: std::collections::BTreeSet::from(["capture".into()]),
            redacted_fields: std::collections::BTreeSet::new(),
        };
        let first = spool
            .enqueue_event(
                "stable",
                &make("2026-01-01T00:00:00Z", "body"),
                "capture",
                &policy,
            )
            .unwrap()
            .unwrap();
        let retry = spool
            .enqueue_event(
                "stable",
                &make("2026-01-02T00:00:00Z", "body"),
                "capture",
                &policy,
            )
            .unwrap()
            .unwrap();
        assert_eq!(retry, first);
        assert_eq!(
            retry.payload["times"]["ingested_at"],
            "2026-01-01T00:00:00Z"
        );
        assert!(matches!(
            spool.enqueue_event(
                "stable",
                &make("2026-01-02T00:00:00Z", "changed"),
                "capture",
                &policy
            ),
            Err(SpoolError::Invalid(_))
        ));
    }

    #[test]
    fn legacy_put_stays_unknown_on_retry_and_compaction() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let item = SpoolItem {
            operation_id: "legacy".into(),
            payload: serde_json::json!({"secret": "payload"}),
        };
        let hash = item_hash(&item).unwrap();
        let mut file = File::create(&path).unwrap();
        append(
            &mut file,
            &Record::Put {
                version: VERSION,
                item: item.clone(),
                hash,
                enqueued_at: None,
            },
        )
        .unwrap();
        drop(file);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let spool = CollectorSpool::open(&path, 3).unwrap();
        assert_eq!(spool.enqueue("legacy", item.payload.clone()).unwrap(), item);
        spool
            .enqueue(
                "first",
                serde_json::json!({"payload": "x".repeat(COMPACT_THRESHOLD as usize / 2)}),
            )
            .unwrap();
        spool
            .enqueue(
                "large",
                serde_json::json!({"payload": "x".repeat(COMPACT_THRESHOLD as usize / 2)}),
            )
            .unwrap();
        drop(spool);
        let records = std::fs::read_to_string(&path).unwrap();
        let legacy: serde_json::Value = serde_json::from_str(
            records
                .lines()
                .find(|line| line.contains("legacy"))
                .unwrap(),
        )
        .unwrap();
        assert!(legacy.get("enqueued_at").is_none() || legacy["enqueued_at"].is_null());
        assert_eq!(
            CollectorSpool::inspect_read_only(&path).unwrap().unwrap().2,
            None
        );
    }

    #[test]
    fn recovery_truncates_torn_tail_but_rejects_corrupt_complete_record() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        {
            let spool = CollectorSpool::open(&path, 2).unwrap();
            spool
                .enqueue("kept", serde_json::json!({"ok":true}))
                .unwrap();
        }
        let valid_len = std::fs::metadata(&path).unwrap().len();
        OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"{\"record\":")
            .unwrap();
        let spool = CollectorSpool::open(&path, 2).unwrap();
        assert_eq!(spool.pending().unwrap().len(), 1);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), valid_len);
        drop(spool);
        OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"not-json\n")
            .unwrap();
        let corrupt_len = std::fs::metadata(&path).unwrap().len();
        assert!(matches!(
            CollectorSpool::open(&path, 2),
            Err(SpoolError::Invalid(_))
        ));
        assert_eq!(std::fs::metadata(&path).unwrap().len(), corrupt_len);
    }

    #[test]
    fn cross_process_lock_releases_with_owner() {
        const CHILD: &str = "RECALL_COLLECTOR_LOCK_CHILD";
        if let Some(path) = std::env::var_os(CHILD) {
            if std::env::var_os("RECALL_COLLECTOR_LOCK_EXPECT_BLOCKED").is_some() {
                assert!(matches!(
                    CollectorSpool::open(Path::new(&path), 2),
                    Err(SpoolError::Invalid(_))
                ));
            } else {
                assert!(
                    CollectorSpool::open(Path::new(&path), 2).is_ok(),
                    "spool should open after owner releases it"
                );
            }
            return;
        }
        let dir = tempdir().unwrap();
        let path = dir.path().join("spool");
        let owner = CollectorSpool::open(&path, 2).unwrap();
        let run_child = |expect_blocked: bool| {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args([
                    "--exact",
                    "collector::tests::cross_process_lock_releases_with_owner",
                ])
                .env(CHILD, &path);
            if expect_blocked {
                command.env("RECALL_COLLECTOR_LOCK_EXPECT_BLOCKED", "1");
            }
            command.output().unwrap()
        };
        let blocked = run_child(true);
        assert!(
            blocked.status.success(),
            "child failed to confirm lock contention: {}",
            String::from_utf8_lossy(&blocked.stderr)
        );
        drop(owner);
        let released = run_child(false);
        assert!(
            released.status.success(),
            "child failed after owner released spool: {}",
            String::from_utf8_lossy(&released.stderr)
        );
    }

    #[test]
    fn suppression_is_terminal_delivery_acknowledgement() {
        use crate::archive::EventArchive;
        use crate::contracts::*;
        use crate::ingest::ImportPolicy;
        use std::collections::BTreeMap;

        let dir = tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("archive")).unwrap();
        let event = EventV1 {
            schema_version: 1,
            namespace: "n".into(),
            source_id: "s".into(),
            session_id: None,
            event_id: "e".into(),
            revision: 1,
            content_hash: "h".into(),
            retained_payload_hash: "h".into(),
            name: None,
            kind: EventKind::Message,
            role: EventRole::User,
            lineage: EventLineage {
                root_event_id: "e".into(),
                parent_event_id: None,
                causation_id: None,
                correlation_id: None,
                native: None,
                extensions: BTreeMap::new(),
            },
            times: EventTimes {
                occurred_at: None,
                ingested_at: "2026-01-01T00:00:00Z".into(),
                source_time: None,
                source_time_status: Some(SourceTimeStatus::Unknown),
                extensions: BTreeMap::new(),
            },
            scope: Scope {
                kind: ScopeKind::Collection,
                audience: None,
                extensions: BTreeMap::from([("id".into(), serde_json::json!("c"))]),
            },
            content: TypedContent {
                content_type: ContentType::Text,
                value: serde_json::json!("body"),
                media_type: None,
                extensions: BTreeMap::new(),
            },
            provenance: Provenance {
                source: "test".into(),
                source_id: Some(Some("s".into())),
                ingestor: "test".into(),
                actor: None,
                transformations: Some(vec![]),
                extensions: BTreeMap::new(),
            },
            fidelity: Fidelity {
                level: FidelityLevel::Normalized,
                losses: Some(vec![]),
                confidence: Some(1.0),
                redactions: Some(vec![]),
                truncations: Some(vec![]),
                unavailable_fields: Some(vec![]),
                unavailable_artifacts: Some(vec![]),
                extensions: BTreeMap::new(),
            },
            metadata: BTreeMap::new(),
            extensions: BTreeMap::new(),
        };
        archive.suppress("n", "s", "e").unwrap();
        let spool = CollectorSpool::open(dir.path().join("spool"), 1).unwrap();
        let policy = ImportPolicy {
            namespace: "n".into(),
            source_id: "s".into(),
            collection_id: "c".into(),
            collection_name: None,
        };
        spool.check_local_target(&archive, &policy).unwrap();
        spool
            .enqueue("operation", serde_json::to_value(event).unwrap())
            .unwrap();
        crate::archive::FAIL_CONTROL_SYNC.with(|fail| fail.set(true));
        let failed = spool.deliver_pending(&archive, &policy);
        crate::archive::FAIL_CONTROL_SYNC.with(|fail| fail.set(false));
        assert!(failed.is_err());
        assert_eq!(spool.pending().unwrap()[0].operation_id, "operation");
        drop(spool);
        let spool = CollectorSpool::open(dir.path().join("spool"), 1).unwrap();
        assert_eq!(spool.pending().unwrap().len(), 1);
        assert_eq!(
            spool.deliver_pending(&archive, &policy).unwrap(),
            vec![("operation".into(), Ack::Suppressed)]
        );
        assert!(spool.pending().unwrap().is_empty());
    }
}
