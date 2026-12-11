use chrono::{DateTime, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(target_os = "linux")]
const fn no_follow_flag() -> i32 {
    0x20000
}
#[cfg(target_os = "macos")]
const fn no_follow_flag() -> i32 {
    0x100
}
#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
compile_error!("source checkpoints require a platform O_NOFOLLOW constant");
#[cfg(unix)]
const fn private_mode() -> u32 {
    0o600
}
#[cfg(not(unix))]
const fn no_follow_flag() -> i32 {
    0
}
#[cfg(not(unix))]
const fn private_mode() -> u32 {
    0
}

const VERSION: u32 = 1;
const MAX_SOURCE_ID: usize = 256;
const MAX_RECORD_ID: usize = 1024;
const MAX_REVISION: usize = 1024;
const MAX_RECORDS: usize = 100_000;
const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;
static TEMP_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Checkpoint {
    version: u32,
    source_id: String,
    generation: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    snapshot_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_success_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_attempt_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_failure: Option<Failure>,
    records: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Failure {
    at: String,
    reason: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Reconciliation {
    pub generation: u64,
    pub added: Vec<String>,
    pub changed: Vec<String>,
    pub missing: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceCheckpointStatus {
    pub generation: u64,
    pub count: Option<usize>,
    pub known_count: usize,
    pub last_success_at: Option<String>,
    pub last_attempt_at: Option<String>,
    pub last_attempt_succeeded: Option<bool>,
    pub last_failure_at: Option<String>,
    pub last_failure_reason: Option<String>,
}

pub struct SourceCheckpoint {
    path: PathBuf,
    source_id: String,
}

impl SourceCheckpoint {
    /// Opens durable checkpoint metadata for one configured source; source data is never modified.
    pub fn open(path: impl Into<PathBuf>, source_id: impl Into<String>) -> io::Result<Self> {
        let source_id = source_id.into();
        validate_text(&source_id, MAX_SOURCE_ID, "source identity")?;
        Ok(Self {
            path: path.into(),
            source_id,
        })
    }

    pub fn generation(&self) -> io::Result<u64> {
        Ok(self.status()?.generation)
    }

    /// Read-only health view of the latest successfully committed snapshot.
    pub fn status(&self) -> io::Result<SourceCheckpointStatus> {
        let checkpoint = self.read()?;
        Ok(SourceCheckpointStatus {
            generation: checkpoint.generation,
            count: checkpoint
                .snapshot_count
                .or_else(|| (checkpoint.generation == 0).then_some(0)),
            known_count: checkpoint.records.len(),
            last_attempt_succeeded: checkpoint
                .last_attempt_at
                .as_ref()
                .map(|_| checkpoint.last_failure.is_none()),
            last_attempt_at: checkpoint.last_attempt_at,
            last_success_at: checkpoint.last_success_at,
            last_failure_at: checkpoint
                .last_failure
                .as_ref()
                .map(|failure| failure.at.clone()),
            last_failure_reason: checkpoint.last_failure.map(|failure| failure.reason),
        })
    }

    /// Persists a bounded, content-free reason for an unsupported or failed source scan.
    pub fn record_failure(&self, reason: &str) -> io::Result<()> {
        validate_text(reason, 256, "source failure reason")?;
        let _lock = lock(&self.path)?;
        let mut checkpoint = self.read()?;
        let at = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
        checkpoint.last_attempt_at = Some(at.clone());
        checkpoint.last_failure = Some(Failure {
            at,
            reason: reason.to_owned(),
        });
        validate_checkpoint(&checkpoint)?;
        self.write(&checkpoint)
    }
    /// Validates a snapshot against current checkpoint limits without committing it.
    pub fn validate_snapshot(
        &self,
        expected_generation: u64,
        snapshot: &[(String, String)],
    ) -> io::Result<()> {
        let incoming = validated_records(snapshot)?;
        let _lock = lock(&self.path)?;
        let mut checkpoint = self.read()?;
        if checkpoint.generation != expected_generation {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "source checkpoint changed during scan",
            ));
        }
        checkpoint.snapshot_count = Some(incoming.len());
        checkpoint.records.extend(incoming);
        checkpoint.generation = checkpoint
            .generation
            .checked_add(1)
            .ok_or_else(|| invalid_data("source checkpoint generation exhausted"))?;
        checkpoint.last_success_at = Some("9999-12-31T23:59:59Z".into());
        checkpoint.last_attempt_at = checkpoint.last_success_at.clone();
        checkpoint.last_failure = None;
        validate_checkpoint(&checkpoint)?;
        let bytes =
            serde_json::to_vec(&checkpoint).map_err(|error| invalid_data(error.to_string()))?;
        if bytes.len() as u64 + 1 > MAX_FILE_BYTES {
            return Err(invalid_input("source checkpoint exceeds size limit"));
        }
        Ok(())
    }

    /// Commits a complete snapshot only when the generation read before scanning is still current.
    pub fn reconcile_snapshot(
        &self,
        expected_generation: u64,
        snapshot: &[(String, String)],
    ) -> io::Result<Reconciliation> {
        let incoming = validated_records(snapshot)?;
        let _lock = lock(&self.path)?;
        let mut checkpoint = self.read()?;
        if checkpoint.generation != expected_generation {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "source checkpoint changed during scan",
            ));
        }
        let mut added = Vec::new();
        let mut changed = Vec::new();
        for (id, revision) in &incoming {
            match checkpoint.records.get(id) {
                None => added.push(id.clone()),
                Some(old) if old != revision => changed.push(id.clone()),
                Some(_) => {}
            }
        }
        let present = incoming.keys().collect::<BTreeSet<_>>();
        let missing = checkpoint
            .records
            .keys()
            .filter(|id| !present.contains(id))
            .cloned()
            .collect::<Vec<_>>();
        checkpoint.snapshot_count = Some(incoming.len());
        checkpoint.records.extend(incoming);
        checkpoint.generation = checkpoint
            .generation
            .checked_add(1)
            .ok_or_else(|| invalid_data("source checkpoint generation exhausted"))?;
        let at = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
        checkpoint.last_success_at = Some(at.clone());
        checkpoint.last_attempt_at = Some(at);
        checkpoint.last_failure = None;
        validate_checkpoint(&checkpoint)?;
        self.write(&checkpoint)?;
        Ok(Reconciliation {
            generation: checkpoint.generation,
            added,
            changed,
            missing,
        })
    }

    fn read(&self) -> io::Result<Checkpoint> {
        let mut file = match OpenOptions::new()
            .read(true)
            .custom_flags(no_follow_flag())
            .open(&self.path)
        {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(Checkpoint {
                    version: VERSION,
                    source_id: self.source_id.clone(),
                    generation: 0,
                    snapshot_count: None,
                    last_success_at: None,
                    last_attempt_at: None,
                    last_failure: None,
                    records: BTreeMap::new(),
                })
            }
            Err(error) => return Err(error),
        };
        let mut bytes = Vec::new();
        Read::take(&mut file, MAX_FILE_BYTES + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_FILE_BYTES {
            return Err(invalid_data("source checkpoint exceeds size limit"));
        }
        let checkpoint: Checkpoint =
            serde_json::from_slice(&bytes).map_err(|error| invalid_data(error.to_string()))?;
        validate_checkpoint(&checkpoint)?;
        if checkpoint.source_id != self.source_id {
            return Err(invalid_data("source checkpoint identity mismatch"));
        }
        Ok(checkpoint)
    }

    fn write(&self, checkpoint: &Checkpoint) -> io::Result<()> {
        let bytes =
            serde_json::to_vec(checkpoint).map_err(|error| invalid_data(error.to_string()))?;
        if bytes.len() as u64 + 1 > MAX_FILE_BYTES {
            return Err(invalid_data("source checkpoint exceeds size limit"));
        }
        let path = &self.path;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent)?;
        let name = path
            .file_name()
            .ok_or_else(|| invalid_input("checkpoint path has no filename"))?;
        let temp = (0..100)
            .find_map(|_| {
                let candidate = parent.join(format!(
                    ".{}.{}.{}.tmp",
                    name.to_string_lossy(),
                    std::process::id(),
                    TEMP_ID.fetch_add(1, Ordering::Relaxed)
                ));
                match OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .custom_flags(no_follow_flag())
                    .mode(private_mode())
                    .open(&candidate)
                {
                    Ok(file) => Some(Ok((candidate, file))),
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => None,
                    Err(error) => Some(Err(error)),
                }
            })
            .transpose()?
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "could not allocate checkpoint temp file",
                )
            })?;
        let (temp_path, mut file) = temp;
        let result = (|| {
            file.write_all(&bytes)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temp_path, path)?;
            File::open(parent)?.sync_all()?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(temp_path);
        }
        result
    }
}

fn validate_checkpoint(checkpoint: &Checkpoint) -> io::Result<()> {
    if checkpoint.version != VERSION {
        return Err(invalid_data("unsupported source checkpoint version"));
    }
    validate_text(&checkpoint.source_id, MAX_SOURCE_ID, "source identity")
        .map_err(|_| invalid_data("invalid source identity"))?;
    if checkpoint.records.len() > MAX_RECORDS {
        return Err(invalid_data("source checkpoint exceeds record limit"));
    }
    if checkpoint
        .snapshot_count
        .is_some_and(|count| count > checkpoint.records.len())
    {
        return Err(invalid_data("invalid source snapshot count"));
    }
    if let Some(timestamp) = &checkpoint.last_attempt_at {
        DateTime::parse_from_rfc3339(timestamp)
            .map_err(|_| invalid_data("invalid source checkpoint timestamp"))?;
    }
    if let Some(timestamp) = &checkpoint.last_success_at {
        DateTime::parse_from_rfc3339(timestamp)
            .map_err(|_| invalid_data("invalid source checkpoint timestamp"))?;
    }
    if let Some(failure) = &checkpoint.last_failure {
        DateTime::parse_from_rfc3339(&failure.at)
            .map_err(|_| invalid_data("invalid source failure timestamp"))?;
        validate_text(&failure.reason, 256, "source failure reason")
            .map_err(|_| invalid_data("invalid source failure reason"))?;
    }
    for (id, revision) in &checkpoint.records {
        validate_text(id, MAX_RECORD_ID, "record identifier")
            .map_err(|_| invalid_data("invalid record identifier"))?;
        validate_text(revision, MAX_REVISION, "record revision")
            .map_err(|_| invalid_data("invalid record revision"))?;
    }
    Ok(())
}
fn validated_records(snapshot: &[(String, String)]) -> io::Result<BTreeMap<String, String>> {
    if snapshot.len() > MAX_RECORDS {
        return Err(invalid_input("snapshot exceeds record limit"));
    }
    let mut records = BTreeMap::new();
    for (id, revision) in snapshot {
        validate_text(id, MAX_RECORD_ID, "record identifier")?;
        validate_text(revision, MAX_REVISION, "record revision")?;
        if records.insert(id.clone(), revision.clone()).is_some() {
            return Err(invalid_input(
                "snapshot contains duplicate record identifiers",
            ));
        }
    }
    Ok(records)
}

fn validate_text(value: &str, max: usize, label: &str) -> io::Result<()> {
    if value.trim().is_empty() || value.len() > max || value.chars().any(char::is_control) {
        return Err(invalid_input(format!("invalid {label}")));
    }
    Ok(())
}
fn invalid_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}
fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

struct Lock(File);
impl Drop for Lock {
    fn drop(&mut self) {
        unlock(&self.0);
    }
}
fn lock(path: &Path) -> io::Result<Lock> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut lock_path = path.as_os_str().to_os_string();
    lock_path.push(".lock");
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .custom_flags(no_follow_flag())
        .mode(private_mode())
        .open(lock_path)?;
    lock_file(&file)?;
    Ok(Lock(file))
}
#[cfg(unix)]
fn lock_file(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }
    if unsafe { flock(file.as_raw_fd(), 2) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}
#[cfg(unix)]
fn unlock(file: &File) {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }
    let _ = unsafe { flock(file.as_raw_fd(), 8) };
}
#[cfg(windows)]
fn lock_file(file: &File) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        event: *mut std::ffi::c_void,
    }
    #[link(name = "Kernel32")]
    unsafe extern "system" {
        fn LockFileEx(
            file: *mut std::ffi::c_void,
            flags: u32,
            reserved: u32,
            low: u32,
            high: u32,
            overlapped: *mut Overlapped,
        ) -> i32;
    }
    let mut overlapped = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: 0,
        offset_high: 0,
        event: std::ptr::null_mut(),
    };
    if unsafe { LockFileEx(file.as_raw_handle().cast(), 2, 0, 1, 0, &mut overlapped) } != 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}
#[cfg(windows)]
fn unlock(file: &File) {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        event: *mut std::ffi::c_void,
    }
    #[link(name = "Kernel32")]
    unsafe extern "system" {
        fn UnlockFileEx(
            file: *mut std::ffi::c_void,
            reserved: u32,
            low: u32,
            high: u32,
            overlapped: *mut Overlapped,
        ) -> i32;
    }
    let mut overlapped = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: 0,
        offset_high: 0,
        event: std::ptr::null_mut(),
    };
    let _ = unsafe { UnlockFileEx(file.as_raw_handle().cast(), 0, 1, 0, &mut overlapped) };
}
#[cfg(not(any(unix, windows)))]
fn lock_file(_: &File) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "checkpoint locking unsupported",
    ))
}
#[cfg(not(any(unix, windows)))]
fn unlock(_: &File) {}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;
    fn source(path: &Path) -> SourceCheckpoint {
        SourceCheckpoint::open(path, "configured-source").unwrap()
    }

    #[test]
    fn new_parent_is_created_and_oversized_merge_preserves_old_checkpoint() {
        let dir = tempdir().unwrap();
        let store = source(&dir.path().join("new").join("state.json"));
        assert_eq!(store.generation().unwrap(), 0);
        assert!(
            !dir.path().join("new").exists(),
            "status must not create checkpoint directories"
        );
        let first = (0..90)
            .map(|n| (format!("a{n}"), "x".repeat(1000)))
            .collect::<Vec<_>>();
        store.reconcile_snapshot(0, &first).unwrap();
        let second = (0..17_000)
            .map(|n| (format!("b{n}"), "y".repeat(1000)))
            .collect::<Vec<_>>();
        assert!(store.reconcile_snapshot(1, &second).is_err());
        assert_eq!(store.generation().unwrap(), 1);
        assert_eq!(store.read().unwrap().records.len(), first.len());
    }

    #[test]
    fn complete_snapshot_reports_and_retains_missing_records() {
        let dir = tempdir().unwrap();
        let store = source(&dir.path().join("state.json"));
        let first = store
            .reconcile_snapshot(0, &[("a".into(), "r1".into()), ("b".into(), "r1".into())])
            .unwrap();
        assert_eq!(first.added, ["a", "b"]);
        let next = store
            .reconcile_snapshot(
                first.generation,
                &[("a".into(), "r2".into()), ("c".into(), "r1".into())],
            )
            .unwrap();
        assert_eq!(next.changed, ["a"]);
        assert_eq!(next.added, ["c"]);
        assert_eq!(next.missing, ["b"]);
        assert_eq!(store.read().unwrap().records["b"], "r1");
        let reopened = source(&dir.path().join("state.json"));
        assert_eq!(reopened.status().unwrap().count, Some(2));
        assert_eq!(reopened.status().unwrap().known_count, 3);
        reopened.reconcile_snapshot(next.generation, &[]).unwrap();
        assert_eq!(reopened.status().unwrap().count, Some(0));
        assert_eq!(reopened.status().unwrap().known_count, 3);
    }
    #[test]
    fn stale_snapshot_rejected_and_retry_uses_new_generation() {
        let dir = tempdir().unwrap();
        let store = source(&dir.path().join("state.json"));
        let first = store
            .reconcile_snapshot(0, &[("a".into(), "r1".into())])
            .unwrap();
        assert_eq!(
            store
                .reconcile_snapshot(0, &[("b".into(), "r1".into())])
                .unwrap_err()
                .kind(),
            io::ErrorKind::WouldBlock
        );
        let retry = store
            .reconcile_snapshot(first.generation, &[("b".into(), "r1".into())])
            .unwrap();
        assert_eq!(retry.added, ["b"]);
    }
    #[test]
    fn concurrent_snapshots_have_one_winner_and_preserve_winner() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.json");
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let handles: Vec<_> = ["first", "second"]
            .into_iter()
            .map(|id| {
                let store = source(&path);
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    (
                        id,
                        store.reconcile_snapshot(0, &[(id.into(), "revision".into())]),
                    )
                })
            })
            .collect();
        let outcomes: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        let winner = outcomes
            .iter()
            .find(|(_, result)| result.is_ok())
            .unwrap()
            .0;
        assert_eq!(
            outcomes.iter().filter(|(_, result)| result.is_ok()).count(),
            1
        );
        assert_eq!(
            outcomes
                .iter()
                .find_map(|(_, result)| result.as_ref().err())
                .unwrap()
                .kind(),
            io::ErrorKind::WouldBlock
        );
        let reopened = source(&path);
        assert_eq!(reopened.generation().unwrap(), 1);
        assert_eq!(
            reopened
                .read()
                .unwrap()
                .records
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            [winner]
        );
    }

    #[test]
    fn status_tracks_only_successful_commits_and_survives_reopen() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.json");
        let store = source(&path);
        assert_eq!(
            store.status().unwrap(),
            SourceCheckpointStatus {
                generation: 0,
                count: Some(0),
                known_count: 0,
                last_success_at: None,
                last_attempt_at: None,
                last_attempt_succeeded: None,
                last_failure_at: None,
                last_failure_reason: None,
            }
        );
        store
            .reconcile_snapshot(0, &[("a".into(), "r1".into())])
            .unwrap();
        let committed = store.status().unwrap();
        assert_eq!(committed.generation, 1);
        assert_eq!(committed.count, Some(1));
        let timestamp = committed.last_success_at.clone().unwrap();
        assert_eq!(committed.last_attempt_at, committed.last_success_at);
        assert_eq!(committed.last_attempt_succeeded, Some(true));
        DateTime::parse_from_rfc3339(&timestamp).unwrap();

        assert!(store
            .reconcile_snapshot(0, &[("b".into(), "r1".into())])
            .is_err());
        assert!(store
            .reconcile_snapshot(1, &[("bad".into(), "x".repeat(MAX_REVISION + 1))])
            .is_err());
        assert_eq!(store.status().unwrap(), committed);

        let reopened = source(&path);
        assert_eq!(reopened.status().unwrap(), committed);
        assert_eq!(reopened.generation().unwrap(), committed.generation);
    }

    #[test]
    fn legacy_checkpoint_without_timestamp_remains_readable() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.json");
        fs::write(
            &path,
            r#"{"version":1,"source_id":"configured-source","generation":3,"records":{"a":"r1"}}"#,
        )
        .unwrap();
        assert_eq!(
            source(&path).status().unwrap(),
            SourceCheckpointStatus {
                generation: 3,
                count: None,
                known_count: 1,
                last_success_at: None,
                last_attempt_at: None,
                last_attempt_succeeded: None,
                last_failure_at: None,
                last_failure_reason: None,
            }
        );
    }

    #[test]
    fn failure_health_survives_restart_and_clears_on_success_without_leaking_input() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.json");
        let store = source(&path);
        store
            .reconcile_snapshot(0, &[("safe-id".into(), "r1".into())])
            .unwrap();
        store.record_failure("unsupported format").unwrap();

        let failed = source(&path).status().unwrap();
        assert_eq!(failed.generation, 1);
        assert_eq!(failed.count, Some(1));
        assert_eq!(failed.known_count, 1);
        assert_eq!(
            failed.last_failure_reason.as_deref(),
            Some("unsupported format")
        );
        assert_eq!(failed.last_attempt_at, failed.last_failure_at);
        assert_eq!(failed.last_attempt_succeeded, Some(false));
        DateTime::parse_from_rfc3339(failed.last_failure_at.as_deref().unwrap()).unwrap();
        let serialized: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(serialized["last_failure"]["reason"], "unsupported format");
        assert_eq!(serialized["records"]["safe-id"], "r1");

        assert!(source(&path).record_failure(&"x".repeat(257)).is_err());
        assert!(source(&path).status().unwrap().last_failure_at.is_some());
        source(&path)
            .reconcile_snapshot(1, &[("safe-id".into(), "r2".into())])
            .unwrap();
        let recovered = source(&path).status().unwrap();
        assert!(recovered.last_failure_at.is_none());
        assert_eq!(recovered.last_attempt_succeeded, Some(true));
        assert!(recovered.last_failure_reason.is_none());
    }
    #[test]
    fn preflight_rejects_oversized_ids_and_serialized_checkpoints_without_advancing() {
        let dir = tempdir().unwrap();
        let store = source(&dir.path().join("state.json"));
        assert!(store
            .validate_snapshot(0, &[("x".repeat(MAX_RECORD_ID + 1), "r".into())])
            .is_err());
        assert_eq!(store.generation().unwrap(), 0);

        let oversized = (0..17_000)
            .map(|n| (format!("record-{n:05}"), "r".repeat(MAX_REVISION)))
            .collect::<Vec<_>>();
        assert!(store.validate_snapshot(0, &oversized).is_err());
        assert_eq!(store.generation().unwrap(), 0);
        assert!(!dir.path().join("state.json").exists());
    }

    #[test]
    fn preflight_accounts_for_attempt_timestamp_at_byte_limit() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.json");
        let store = source(&path);
        let records = (0..16_000)
            .map(|n| (format!("record-{n:05}"), "r".repeat(MAX_REVISION)))
            .collect::<Vec<_>>();
        let mut checkpoint = store.read().unwrap();
        checkpoint.generation = 1;
        checkpoint.records.extend(records.iter().cloned());
        checkpoint.last_success_at = Some("9999-12-31T23:59:59Z".into());
        let without_attempt = serde_json::to_vec(&checkpoint).unwrap().len() + 1;
        let mut snapshot = records;
        let mut remaining = MAX_FILE_BYTES as usize - without_attempt;
        let mut n = 0;
        while remaining > MAX_REVISION + 64 {
            let id = format!("padding-{n:05}");
            let value = "x".repeat(MAX_REVISION);
            remaining -= serde_json::to_string(&id).unwrap().len()
                + serde_json::to_string(&value).unwrap().len()
                + 2;
            snapshot.push((id, value));
            n += 1;
        }
        snapshot.push(("last".into(), "x".repeat(remaining - 10)));
        checkpoint.records = snapshot.iter().cloned().collect();
        assert!((serde_json::to_vec(&checkpoint).unwrap().len() as u64) < MAX_FILE_BYTES);
        checkpoint.last_attempt_at = checkpoint.last_success_at.clone();
        assert!(serde_json::to_vec(&checkpoint).unwrap().len() as u64 >= MAX_FILE_BYTES);
        checkpoint.last_attempt_at = None;
        let old = Checkpoint {
            generation: 0,
            records: BTreeMap::new(),
            last_success_at: None,
            ..checkpoint
        };
        fs::write(&path, serde_json::to_vec(&old).unwrap()).unwrap();
        assert!(store.validate_snapshot(0, &snapshot).is_err());
        assert_eq!(store.generation().unwrap(), 0);
    }

    #[test]
    fn legacy_snapshot_preflight_allows_commit_with_attempt_metadata() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.json");
        fs::write(
            &path,
            r#"{"version":1,"source_id":"configured-source","generation":3,"records":{"a":"r1"}}"#,
        )
        .unwrap();
        let store = source(&path);
        let snapshot = [("a".into(), "r2".into())];
        store.validate_snapshot(3, &snapshot).unwrap();
        store.reconcile_snapshot(3, &snapshot).unwrap();
        assert_eq!(store.status().unwrap().last_attempt_succeeded, Some(true));
    }

    #[test]
    fn restart_preserves_identity_and_rejects_other_source() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.json");
        source(&path)
            .reconcile_snapshot(0, &[("stable-id".into(), "revision".into())])
            .unwrap();
        let restarted = source(&path);
        assert_eq!(restarted.generation().unwrap(), 1);
        assert_eq!(restarted.read().unwrap().records["stable-id"], "revision");
        assert!(SourceCheckpoint::open(&path, "different-source")
            .unwrap()
            .generation()
            .is_err());
    }
    #[test]
    fn duplicate_and_unbounded_inputs_are_rejected() {
        let dir = tempdir().unwrap();
        let store = source(&dir.path().join("state.json"));
        assert!(store
            .reconcile_snapshot(0, &[("a".into(), "r".into()), ("a".into(), "s".into())])
            .is_err());
        assert!(store
            .reconcile_snapshot(0, &[(" ".into(), "r".into())])
            .is_err());
    }

    #[test]
    fn oversized_checkpoint_is_rejected_with_bounded_read() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.json");
        let mut file = File::create(&path).unwrap();
        file.write_all(&vec![b'x'; (MAX_FILE_BYTES + 1) as usize])
            .unwrap();
        assert_eq!(
            source(&path).generation().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[cfg(unix)]
    #[test]
    fn checkpoint_and_lock_symlinks_are_refused() {
        use std::os::unix::fs::symlink;
        let dir = tempdir().unwrap();
        let target = dir.path().join("target");
        fs::write(&target, b"{}").unwrap();
        let checkpoint = dir.path().join("state.json");
        symlink(&target, &checkpoint).unwrap();
        assert!(source(&checkpoint).generation().is_err());

        let checkpoint = dir.path().join("other.json");
        let lock_target = dir.path().join("lock-target");
        fs::write(&lock_target, b"").unwrap();
        symlink(&lock_target, checkpoint.with_extension("json.lock")).unwrap();
        assert!(source(&checkpoint).reconcile_snapshot(0, &[]).is_err());
    }
}
