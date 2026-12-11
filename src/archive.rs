use crate::contracts::EventV1;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Debug, Serialize)]
pub struct EventErasureCandidate {
    #[serde(flatten)]
    pub latest: crate::memory::EventReference,
    pub revisions: Vec<u64>,
}

const ARCHIVE_VERSION: u8 = 2;
const LEDGER_VERSION: u8 = 1;
const SEGMENT_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ManifestState {
    Ready,
    Rotating,
    Consolidating,
}

#[derive(Serialize, Deserialize)]
struct SegmentManifest {
    version: u8,
    state: ManifestState,
    segments: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    replacement_sha256: Option<String>,
    #[serde(default)]
    segment_sha256: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending_active_sha256: Option<String>,
}

fn manifest_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".segments");
    PathBuf::from(name)
}

fn write_manifest_state(
    path: &Path,
    segments: &[PathBuf],
    state: ManifestState,
) -> Result<(), ArchiveError> {
    use std::os::unix::fs::OpenOptionsExt;
    let manifest = manifest_path(path);
    let temp_path = rewrite_path(&manifest);
    let names = segments
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let replacement_sha256 = if state == ManifestState::Consolidating {
        Some(file_digest(path)?)
    } else {
        None
    };
    let previous = read_manifest(path)?;
    let mut segment_sha256 = Vec::with_capacity(segments.len());
    for (index, segment) in segments.iter().enumerate() {
        let name = segment.file_name().unwrap().to_string_lossy();
        let old = previous
            .as_ref()
            .and_then(|m| {
                m.segments
                    .iter()
                    .position(|entry| entry == &name)
                    .and_then(|i| m.segment_sha256.get(i))
            })
            .cloned();
        let pending = state == ManifestState::Rotating && index + 1 == segments.len();
        segment_sha256.push(match old {
            Some(hash) => hash,
            None if pending && !segment.exists() => file_digest(path)?,
            None => file_digest(segment)?,
        });
    }
    let pending_active_sha256 = if state == ManifestState::Rotating {
        segment_sha256.last().cloned()
    } else {
        None
    };
    let bytes = serde_json::to_vec(&SegmentManifest {
        version: 3,
        state,
        segments: names,
        replacement_sha256,
        segment_sha256,
        pending_active_sha256,
    })
    .map_err(|e| ArchiveError::Invalid(e.to_string()))?;
    let mut temp = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(&temp_path)?;
    temp.write_all(&bytes)?;
    temp.write_all(b"\n")?;
    temp.sync_all()?;
    std::fs::rename(&temp_path, manifest)?;
    sync_parent(path)
}

fn file_digest(path: &Path) -> Result<String, ArchiveError> {
    let mut file = open_existing_private(path)?;
    let mut digest = Sha256::new();
    std::io::copy(&mut file, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}

fn write_manifest(path: &Path, segments: &[PathBuf]) -> Result<(), ArchiveError> {
    write_manifest_state(path, segments, ManifestState::Ready)
}

fn sync_parent(path: &Path) -> Result<(), ArchiveError> {
    File::open(path.parent().unwrap_or_else(|| Path::new(".")))?.sync_all()?;
    Ok(())
}

fn read_manifest(path: &Path) -> Result<Option<SegmentManifest>, ArchiveError> {
    let bytes = match std::fs::read(manifest_path(path)) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let parsed: SegmentManifest = serde_json::from_slice(&bytes)
        .map_err(|e| ArchiveError::Invalid(format!("invalid segment manifest: {e}")))?;
    if !matches!(parsed.version, 1..=3) {
        return Err(ArchiveError::Invalid(
            "unsupported segment manifest version".into(),
        ));
    }
    if parsed.version < 3
        && (!parsed.segment_sha256.is_empty() || parsed.pending_active_sha256.is_some())
    {
        return Err(ArchiveError::Invalid(
            "legacy manifest contains unsupported segment integrity metadata".into(),
        ));
    }
    if parsed.version >= 2
        && ((parsed.state == ManifestState::Consolidating) != parsed.replacement_sha256.is_some())
    {
        return Err(ArchiveError::Invalid(
            "invalid consolidation integrity metadata".into(),
        ));
    }
    if parsed.version == 3
        && (parsed.segment_sha256.len() != parsed.segments.len()
            || (parsed.state == ManifestState::Rotating) != parsed.pending_active_sha256.is_some())
    {
        return Err(ArchiveError::Invalid(
            "invalid sealed segment integrity metadata".into(),
        ));
    }
    if parsed.version == 3
        && parsed.state == ManifestState::Rotating
        && (parsed.segments.is_empty()
            || parsed.segment_sha256.last() != parsed.pending_active_sha256.as_ref())
    {
        return Err(ArchiveError::Invalid(
            "rotation target digest is inconsistent".into(),
        ));
    }
    for hash in parsed
        .segment_sha256
        .iter()
        .chain(parsed.replacement_sha256.iter())
        .chain(parsed.pending_active_sha256.iter())
    {
        if hash.len() != 64
            || !hash
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        {
            return Err(ArchiveError::Invalid("invalid segment digest".into()));
        }
    }
    let (_, prefix) = segment_prefix(path)?;
    let mut previous: Option<&str> = None;
    for name in &parsed.segments {
        if !name.starts_with(&prefix)
            || name.len() != prefix.len() + 20
            || !name[prefix.len()..].bytes().all(|b| b.is_ascii_digit())
            || previous.is_some_and(|p| p >= name.as_str())
        {
            return Err(ArchiveError::Invalid(
                "invalid or unordered segment manifest entry".into(),
            ));
        }
        previous = Some(name);
    }
    Ok(Some(parsed))
}

fn manifest_segments(
    path: &Path,
    manifest: &SegmentManifest,
) -> Result<Vec<PathBuf>, ArchiveError> {
    let (parent, _) = segment_prefix(path)?;
    let paths = manifest
        .segments
        .iter()
        .map(|name| parent.join(name))
        .collect::<Vec<_>>();
    if manifest.state != ManifestState::Consolidating && paths.iter().any(|p| !p.exists()) {
        return Err(ArchiveError::Invalid(
            "archive segment listed in manifest is missing".into(),
        ));
    }
    if manifest.version == 3 {
        for (segment, expected) in paths.iter().zip(&manifest.segment_sha256) {
            if segment.exists() && file_digest(segment)? != *expected {
                return Err(ArchiveError::Invalid(
                    "sealed archive segment digest mismatch".into(),
                ));
            }
        }
    }
    Ok(paths)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
pub(crate) enum LedgerRecord {
    Suppression {
        version: u8,
        namespace: String,
        source_id: String,
        event_id: String,
    },
    Tombstone {
        version: u8,
        namespace: String,
        source_id: String,
        event_id: String,
        revision: u64,
    },
    SourceBinding {
        version: u8,
        namespace: String,
        source_id: String,
        collection: String,
    },
}

fn ledger_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".control");
    PathBuf::from(name)
}

fn initialization_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".initializing");
    PathBuf::from(name)
}

fn publish_marker(path: &Path, contents: &[u8]) -> Result<(), ArchiveError> {
    use std::os::unix::fs::OpenOptionsExt;
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .ok_or_else(|| ArchiveError::Invalid("marker path has no filename".into()))?;
    let mut file_and_temp = None;
    for attempt in 0u32.. {
        let mut temp_name = name.to_os_string();
        temp_name.push(format!(".tmp-{}-{attempt}", std::process::id()));
        let temp = parent.join(temp_name);
        match OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&temp)
        {
            Ok(file) => {
                file_and_temp = Some((file, temp));
                break;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    }
    let (mut file, temp) = file_and_temp
        .ok_or_else(|| ArchiveError::Invalid("could not allocate marker temporary file".into()))?;
    let result = (|| {
        file.write_all(contents)?;
        file.sync_all()?;
        std::fs::hard_link(&temp, path)?;
        sync_parent(path)
    })();
    match std::fs::remove_file(&temp) {
        Ok(()) => {
            if result.is_ok() {
                sync_parent(path)?;
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    result
}

fn write_initialization_marker(path: &Path) -> Result<(), ArchiveError> {
    publish_marker(&initialization_path(path), b"recall-archive-init-v1\n")
}

fn remove_initialization_marker(path: &Path) -> Result<(), ArchiveError> {
    std::fs::remove_file(initialization_path(path))?;
    sync_parent(path)
}
fn ready_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".ready");
    PathBuf::from(name)
}

fn write_ready_marker(path: &Path) -> Result<(), ArchiveError> {
    publish_marker(&ready_path(path), b"recall-archive-ready-v1\n")
}

fn valid_marker(path: &Path, expected: &[u8]) -> Result<bool, ArchiveError> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(bytes == expected),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn valid_initialization_marker(path: &Path) -> Result<bool, ArchiveError> {
    valid_marker(&initialization_path(path), b"recall-archive-init-v1\n")
}

fn valid_ready_marker(path: &Path) -> Result<bool, ArchiveError> {
    valid_marker(&ready_path(path), b"recall-archive-ready-v1\n")
}

fn adoption_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".adopting");
    PathBuf::from(name)
}

fn write_adoption_marker(path: &Path) -> Result<(), ArchiveError> {
    publish_marker(&adoption_path(path), b"recall-archive-adopt-v1\n")
}

fn valid_adoption_marker(path: &Path) -> Result<bool, ArchiveError> {
    valid_marker(&adoption_path(path), b"recall-archive-adopt-v1\n")
}

fn validate_ready(path: &Path) -> Result<(), ArchiveError> {
    if !valid_ready_marker(path)? {
        return Err(ArchiveError::Invalid(
            "invalid or missing archive ready marker".into(),
        ));
    }
    if !ledger_path(path).exists() {
        return Err(ArchiveError::Invalid(
            "control ledger missing; restore the latest control ledger before opening the archive"
                .into(),
        ));
    }
    if read_manifest(path)?.is_none() {
        return Err(ArchiveError::Invalid(
            "archive manifest missing; restore the archive before opening".into(),
        ));
    }
    Ok(())
}

fn segment_prefix(path: &Path) -> Result<(PathBuf, String), ArchiveError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .ok_or_else(|| ArchiveError::Invalid("archive path has no filename".into()))?
        .to_string_lossy();
    Ok((parent.to_path_buf(), format!("{name}.segment-")))
}

fn segment_paths(path: &Path) -> Result<Vec<PathBuf>, ArchiveError> {
    let (parent, prefix) = segment_prefix(path)?;
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(parent)? {
        let entry = entry?;
        if let Some(suffix) = entry.file_name().to_string_lossy().strip_prefix(&prefix) {
            if suffix.len() == 20 && suffix.bytes().all(|b| b.is_ascii_digit()) {
                paths.push(entry.path());
            }
        }
    }
    paths.sort();
    Ok(paths)
}

fn active_new_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".new");
    PathBuf::from(name)
}

fn rotate_if_needed(file: &mut File, path: &Path) -> Result<(), ArchiveError> {
    if file.metadata()?.len() < SEGMENT_BYTES {
        return Ok(());
    }
    file.sync_all()?;
    let segments = read_manifest(path)?
        .map(|m| manifest_segments(path, &m))
        .transpose()?
        .unwrap_or(segment_paths(path)?);
    let next = match segments
        .last()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
    {
        Some(n) => {
            n.strip_prefix(&segment_prefix(path)?.1)
                .and_then(|n| n.parse::<u64>().ok())
                .unwrap_or(0)
                + 1
        }
        None => 1,
    };
    let (_, prefix) = segment_prefix(path)?;
    let target = path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("{prefix}{next:020}"));
    let transition = active_new_path(path);
    let active = open_private(&transition)?;
    active.sync_all()?;
    let mut updated = segments;
    updated.push(target.clone());
    updated.sort();
    write_manifest_state(path, &updated, ManifestState::Rotating)?;
    std::fs::rename(path, &target)?;
    sync_parent(path)?;
    std::fs::rename(&transition, path)?;
    sync_parent(path)?;
    write_manifest(path, &updated)?;
    *file = OpenOptions::new().read(true).write(true).open(path)?;
    Ok(())
}

fn manifest_segments_before_rotation(
    path: &Path,
    manifest: &SegmentManifest,
) -> Result<Vec<PathBuf>, ArchiveError> {
    let (parent, _) = segment_prefix(path)?;
    let segments = manifest.segments[..manifest.segments.len() - 1]
        .iter()
        .map(|name| parent.join(name))
        .collect::<Vec<_>>();
    if segments.iter().any(|segment| !segment.exists()) {
        return Err(ArchiveError::Invalid(
            "archive segment listed in manifest is missing".into(),
        ));
    }
    Ok(segments)
}

fn open_recovered_active(path: &Path) -> Result<File, ArchiveError> {
    let active_new = active_new_path(path);
    let manifest = read_manifest(path)?;
    if ready_path(path).exists() && manifest.is_none() {
        return Err(ArchiveError::Invalid(
            "archive manifest missing; restore the archive before opening".into(),
        ));
    }
    if manifest.is_none()
        && !path.exists()
        && (active_new.exists() || !segment_paths(path)?.is_empty())
    {
        return Err(ArchiveError::Invalid(
            "archive state is incomplete; restore a consistent snapshot".into(),
        ));
    }
    if active_new.exists() && open_existing_private(&active_new)?.metadata()?.len() != 0 {
        return Err(ArchiveError::Invalid(
            "archive rotation transition is not empty; restore a consistent snapshot".into(),
        ));
    }
    if let Some(manifest) = &manifest {
        if manifest.state == ManifestState::Rotating {
            let (parent, _) = segment_prefix(path)?;
            let target = manifest
                .segments
                .last()
                .ok_or_else(|| ArchiveError::Invalid("rotation has no target".into()))?;
            let target = parent.join(target);
            let indexed = segment_paths(path)?;
            let expected = manifest_segments_before_rotation(path, manifest)?;
            if manifest.version == 3 {
                for (segment, digest) in expected.iter().zip(&manifest.segment_sha256) {
                    if file_digest(segment)? != *digest {
                        return Err(ArchiveError::Invalid(
                            "sealed archive segment digest mismatch".into(),
                        ));
                    }
                }
            }
            if indexed
                .iter()
                .any(|segment| !expected.contains(segment) && segment != &target)
            {
                return Err(ArchiveError::Invalid(
                    "archive contains an unmanifested segment".into(),
                ));
            }
            if target.exists() && path.exists() && active_new.exists() {
                return Err(ArchiveError::Invalid("ambiguous rotation contains both active files and sealed target; restore a consistent snapshot".into()));
            }
            if !target.exists() {
                if !path.exists() || !active_new.exists() {
                    return Err(ArchiveError::Invalid(
                        "incomplete rotation is missing files".into(),
                    ));
                }
                if manifest.version == 3 {
                    let expected_digest =
                        manifest.pending_active_sha256.as_ref().ok_or_else(|| {
                            ArchiveError::Invalid("rotation is missing active digest".into())
                        })?;
                    if file_digest(path)? != *expected_digest {
                        return Err(ArchiveError::Invalid(
                            "rotation active digest mismatch".into(),
                        ));
                    }
                }
                std::fs::rename(path, &target)?;
                sync_parent(path)?;
            }
        }
    }
    let segments = manifest
        .as_ref()
        .map(|m| manifest_segments(path, m))
        .transpose()?
        .unwrap_or(segment_paths(path)?);
    if manifest.is_some() && !path.exists() && !active_new.exists() {
        return Err(ArchiveError::Invalid(
            "active archive missing from initialized archive".into(),
        ));
    }
    if manifest
        .as_ref()
        .is_some_and(|m| m.state == ManifestState::Consolidating)
    {
        if manifest
            .as_ref()
            .is_some_and(|m| m.replacement_sha256.is_none())
            && segments.iter().any(|segment| !segment.exists())
        {
            return Err(ArchiveError::Invalid("legacy consolidation is missing segments and has no replacement integrity metadata; restore a consistent snapshot".into()));
        }
        if let Some(expected) = manifest
            .as_ref()
            .and_then(|m| m.replacement_sha256.as_ref())
        {
            let replacement = if path.exists() { path } else { &active_new };
            if file_digest(replacement)? != *expected {
                return Err(ArchiveError::Invalid(
                    "consolidation replacement digest mismatch".into(),
                ));
            }
        }
        let mut replacement =
            open_existing_private(if path.exists() { path } else { &active_new })?;
        ensure_complete_jsonl(&mut replacement)?;
        let mut state = State::default();
        replay_files(std::iter::once(&mut replacement), &mut state, false)?;
        let ledger = ledger_path(path);
        let mut ledger_file = open_existing_private(&ledger)?;
        ensure_complete_jsonl(&mut ledger_file)?;
        let mut controls = State::default();
        load_ledger(&ledger, &mut controls)?;
        let mut retained = State::default();
        if let Some(manifest) = &manifest {
            if manifest.version == 3 {
                for (segment, expected) in segments.iter().zip(&manifest.segment_sha256) {
                    if segment.exists() && file_digest(segment)? != *expected {
                        return Err(ArchiveError::Invalid(
                            "sealed archive segment digest mismatch".into(),
                        ));
                    }
                }
            }
        }
        for segment in &segments {
            if !segment.exists() {
                continue;
            }
            let mut sealed = open_existing_private(segment)?;
            ensure_complete_jsonl(&mut sealed)?;
            replay_files(std::iter::once(&mut sealed), &mut retained, false)?;
        }
        if retained
            .suppressed
            .iter()
            .any(|key| !state.suppressed.contains(key) && !controls.suppressed.contains(key))
            || retained.tombstones.iter().any(|key| {
                !state.tombstones.contains(key)
                    && !controls.tombstones.contains(key)
                    && !controls
                        .suppressed
                        .contains(&(key.0.clone(), key.1.clone(), key.2.clone()))
            })
        {
            return Err(ArchiveError::Invalid(
                "consolidation replacement is missing deletion controls".into(),
            ));
        }
        for (key, original) in &retained.records {
            if controls
                .suppressed
                .contains(&(key.0.clone(), key.1.clone(), key.2.clone()))
                || controls.tombstones.contains(key)
                || retained
                    .suppressed
                    .contains(&(key.0.clone(), key.1.clone(), key.2.clone()))
                || retained.tombstones.contains(key)
            {
                continue;
            }
            if state.records.get(key) != Some(original) {
                return Err(ArchiveError::Invalid(
                    "consolidation replacement is missing retained events".into(),
                ));
            }
        }
        load_ledger(&ledger, &mut state)?;
    }
    if !path.exists() && active_new.exists() {
        std::fs::rename(&active_new, path)?;
        sync_parent(path)?;
    } else if path.exists() && active_new.exists() {
        std::fs::remove_file(active_new)?;
        sync_parent(path)?;
    }
    if let Some(manifest) = manifest {
        let indexed = segment_paths(path)?;
        if indexed.iter().any(|segment| !segments.contains(segment)) {
            return Err(ArchiveError::Invalid(
                "archive contains an unmanifested segment".into(),
            ));
        }
        if manifest.state == ManifestState::Consolidating {
            for segment in &indexed {
                if segments.contains(segment) {
                    std::fs::remove_file(segment)?;
                }
            }
            sync_parent(path)?;
            write_manifest(path, &[])?;
        }
        if manifest.state == ManifestState::Rotating {
            write_manifest(path, &segments)?;
        }
    }
    open_private(path)
}

fn ensure_complete_jsonl(file: &mut File) -> Result<(), ArchiveError> {
    use std::io::Read;
    if file.metadata()?.len() > 0 {
        file.seek(SeekFrom::End(-1))?;
        let mut last = [0];
        file.read_exact(&mut last)?;
        if last[0] != b'\n' {
            return Err(ArchiveError::Invalid(
                "incomplete JSONL during consolidation recovery".into(),
            ));
        }
    }
    Ok(())
}

fn reload_archive(
    file: &mut File,
    path: &Path,
    repair_active: bool,
) -> Result<State, ArchiveError> {
    let mut state = State::default();
    let manifest = read_manifest(path)?;
    let segments = if let Some(manifest) = manifest.as_ref() {
        manifest_segments(path, manifest)?
    } else {
        segment_paths(path)?
    };
    for segment in segments {
        let mut sealed = open_existing_private(&segment)?;
        let mut reader = BufReader::new(sealed.try_clone()?);
        let mut line = Vec::new();
        loop {
            line.clear();
            let n = reader.read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            if line.last() != Some(&b'\n') {
                return Err(ArchiveError::Invalid("torn sealed archive segment".into()));
            }
        }
        replay_files(std::iter::once(&mut sealed), &mut state, false)?;
    }
    replay_files(std::iter::once(&mut *file), &mut state, repair_active)?;
    file.seek(SeekFrom::End(0))?;
    Ok(state)
}

fn append_ledger(path: &Path, record: &LedgerRecord) -> Result<(), ArchiveError> {
    let mut file = open_existing_private(path)?;
    let bytes = serde_json::to_vec(record).map_err(|e| ArchiveError::Invalid(e.to_string()))?;
    file.seek(SeekFrom::End(0))?;
    file.write_all(&bytes)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    Ok(())
}

#[cfg(test)]
thread_local! {
    pub(crate) static FAIL_CONTROL_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_AFTER_CONTROL_APPEND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_EVENT_WRITE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn sync_ledger(path: &Path) -> Result<(), ArchiveError> {
    #[cfg(test)]
    if FAIL_CONTROL_SYNC.with(|fail| fail.get()) {
        return Err(std::io::Error::other("injected control sync failure").into());
    }
    open_existing_private(&ledger_path(path))?.sync_all()?;
    Ok(())
}

fn sync_control_records(path: &Path, active: &File) -> Result<(), ArchiveError> {
    sync_ledger(path)?;
    active.sync_all()?;
    for segment in read_manifest(path)?
        .map(|m| manifest_segments(path, &m))
        .transpose()?
        .unwrap_or(segment_paths(path)?)
    {
        open_existing_private(&segment)?.sync_all()?;
    }
    Ok(())
}

fn load_ledger(path: &Path, state: &mut State) -> Result<(), ArchiveError> {
    let file = open_existing_private(path)?;
    let mut reader = BufReader::new(file);
    let mut line = Vec::new();
    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line)?;
        if n == 0 {
            break;
        }
        if line.last() != Some(&b'\n') {
            return Err(ArchiveError::Invalid(
                "incomplete control ledger record".into(),
            ));
        }
        let record: LedgerRecord = serde_json::from_slice(&line)
            .map_err(|e| ArchiveError::Invalid(format!("invalid control ledger record: {e}")))?;
        match record {
            LedgerRecord::Suppression {
                version,
                namespace,
                source_id,
                event_id,
            } if version == LEDGER_VERSION => {
                state.suppressed.insert((namespace, source_id, event_id));
            }
            LedgerRecord::Tombstone {
                version,
                namespace,
                source_id,
                event_id,
                revision,
            } if version == LEDGER_VERSION => {
                state
                    .tombstones
                    .insert((namespace, source_id, event_id, revision));
            }
            LedgerRecord::SourceBinding {
                version,
                namespace,
                source_id,
                collection,
            } if version == LEDGER_VERSION => {
                let key = (namespace, source_id);
                if state
                    .sources
                    .get(&key)
                    .is_some_and(|owner| owner != &collection)
                {
                    return Err(ArchiveError::Invalid(
                        "conflicting source collection bindings".into(),
                    ));
                }
                state.sources.insert(key, collection);
            }
            _ => {
                return Err(ArchiveError::Invalid(
                    "unsupported control ledger version".into(),
                ))
            }
        }
    }
    if state
        .records
        .keys()
        .any(|(namespace, source, event, revision)| {
            state
                .suppressed
                .contains(&(namespace.clone(), source.clone(), event.clone()))
                || state.tombstones.contains(&(
                    namespace.clone(),
                    source.clone(),
                    event.clone(),
                    *revision,
                ))
        })
    {
        state.cleanup_needed = true;
    }
    for record in state.records.values() {
        if record.scope.kind == crate::contracts::ScopeKind::Collection {
            if let Some(collection) = record
                .scope
                .extensions
                .get("id")
                .and_then(serde_json::Value::as_str)
            {
                if state
                    .sources
                    .get(&(record.namespace.clone(), record.source_id.clone()))
                    .is_some_and(|owner| owner != collection)
                {
                    return Err(ArchiveError::Invalid(
                        "conflicting source collection bindings".into(),
                    ));
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
pub(crate) enum Record {
    Event {
        version: u8,
        event: EventV1,
        payload_hash: String,
    },
    Suppression {
        version: u8,
        namespace: String,
        source_id: String,
        event_id: String,
    },
    Tombstone {
        version: u8,
        namespace: String,
        source_id: String,
        event_id: String,
        revision: u64,
    },
    SourceBinding {
        version: u8,
        namespace: String,
        source_id: String,
        collection: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Receipt {
    pub identity: (String, String, String, u64),
    pub payload_hash: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Appended,
    Duplicate,
    Suppressed,
}

#[derive(Debug)]
pub enum ArchiveError {
    Io(std::io::Error),
    Invalid(String),
    Conflict,
}

impl std::fmt::Display for ArchiveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "archive I/O: {e}"),
            Self::Invalid(e) => write!(f, "invalid archive record: {e}"),
            Self::Conflict => write!(f, "event revision conflicts with retained payload"),
        }
    }
}
impl std::error::Error for ArchiveError {}
impl From<std::io::Error> for ArchiveError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

type EventKey = (String, String, String, u64);
type Identity = (String, String, String);

#[derive(Default)]
struct State {
    events: HashMap<EventKey, String>,
    records: HashMap<EventKey, EventV1>,
    suppressed: HashSet<Identity>,
    tombstones: HashSet<EventKey>,
    sources: HashMap<(String, String), String>,
    cleanup_needed: bool,
}

pub struct EventArchive {
    path: PathBuf,
    state: Mutex<State>,
}

impl EventArchive {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn health_for_collections(
        path: &Path,
        collections: &HashSet<String>,
    ) -> Result<(usize, bool, Option<String>), ArchiveError> {
        let lock = lock_file(path)?;
        let _guard = FileLock::lock(&lock)?;
        validate_ready(path)?;
        let mut file = open_existing_private(path)?;
        let mut current = reload_archive(&mut file, path, false)?;
        load_ledger(&ledger_path(path), &mut current)?;
        let source_count = current
            .sources
            .values()
            .filter(|owner| collections.contains(*owner))
            .count();
        let retained = current.records.keys().any(|key| {
            current
                .sources
                .get(&(key.0.clone(), key.1.clone()))
                .is_some_and(|owner| collections.contains(owner))
                && (current
                    .suppressed
                    .contains(&(key.0.clone(), key.1.clone(), key.2.clone()))
                    || current.tombstones.contains(key))
        });
        let last_ingested_at = current
            .records
            .iter()
            .filter(|(key, _)| {
                current
                    .sources
                    .get(&(key.0.clone(), key.1.clone()))
                    .is_some_and(|owner| collections.contains(owner))
                    && !current
                        .suppressed
                        .contains(&(key.0.clone(), key.1.clone(), key.2.clone()))
                    && !current.tombstones.contains(*key)
            })
            .filter_map(|(_, event)| {
                chrono::DateTime::parse_from_rfc3339(&event.times.ingested_at).ok()
            })
            .max()
            .map(|time| {
                time.with_timezone(&chrono::Utc)
                    .to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true)
            });
        Ok((source_count, retained, last_ingested_at))
    }

    pub(crate) fn export_snapshot(&self) -> Result<(Vec<Record>, Vec<LedgerRecord>), ArchiveError> {
        let mut state = self.state.lock().unwrap();
        let lock = lock_file(&self.path)?;
        let _guard = FileLock::lock(&lock)?;
        validate_ready(&self.path)?;
        let mut file = open_existing_private(&self.path)?;
        let mut current = reload_archive(&mut file, &self.path, false)?;
        load_ledger(&ledger_path(&self.path), &mut current)?;
        let mut records = Vec::new();
        for ((namespace, source_id), collection) in &current.sources {
            records.push(Record::SourceBinding {
                version: ARCHIVE_VERSION,
                namespace: namespace.clone(),
                source_id: source_id.clone(),
                collection: collection.clone(),
            });
        }
        for (key, event) in &current.records {
            if current
                .suppressed
                .contains(&(key.0.clone(), key.1.clone(), key.2.clone()))
                || current.tombstones.contains(key)
            {
                continue;
            }
            let payload_hash = current
                .events
                .get(key)
                .ok_or_else(|| ArchiveError::Invalid("missing event hash during export".into()))?;
            records.push(Record::Event {
                version: ARCHIVE_VERSION,
                event: event.clone(),
                payload_hash: payload_hash.clone(),
            });
        }
        for (namespace, source_id, event_id) in &current.suppressed {
            records.push(Record::Suppression {
                version: ARCHIVE_VERSION,
                namespace: namespace.clone(),
                source_id: source_id.clone(),
                event_id: event_id.clone(),
            });
        }
        for (namespace, source_id, event_id, revision) in &current.tombstones {
            records.push(Record::Tombstone {
                version: ARCHIVE_VERSION,
                namespace: namespace.clone(),
                source_id: source_id.clone(),
                event_id: event_id.clone(),
                revision: *revision,
            });
        }
        let mut ledger = Vec::new();
        for ((namespace, source_id), collection) in &current.sources {
            ledger.push(LedgerRecord::SourceBinding {
                version: LEDGER_VERSION,
                namespace: namespace.clone(),
                source_id: source_id.clone(),
                collection: collection.clone(),
            });
        }
        for (namespace, source_id, event_id) in &current.suppressed {
            ledger.push(LedgerRecord::Suppression {
                version: LEDGER_VERSION,
                namespace: namespace.clone(),
                source_id: source_id.clone(),
                event_id: event_id.clone(),
            });
        }
        for (namespace, source_id, event_id, revision) in &current.tombstones {
            ledger.push(LedgerRecord::Tombstone {
                version: LEDGER_VERSION,
                namespace: namespace.clone(),
                source_id: source_id.clone(),
                event_id: event_id.clone(),
                revision: *revision,
            });
        }
        *state = current;
        Ok((records, ledger))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArchivePage {
    pub events: Vec<EventV1>,
    pub next_cursor: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventContextLimits {
    pub max_events: usize,
    pub max_bytes: usize,
}
impl Default for EventContextLimits {
    fn default() -> Self {
        Self {
            max_events: 20,
            max_bytes: 64 * 1024,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EventContext {
    pub anchor: EventV1,
    pub neighbors: Vec<EventV1>,
    pub truncated: bool,
    pub branch_ambiguous: bool,
    pub next_cursor: Option<String>,
}
impl EventContext {
    pub fn into_output(self) -> serde_json::Value {
        serde_json::json!({"historical":true,"anchor":self.anchor,"neighbors":self.neighbors,"truncated":self.truncated,"branch_ambiguous":self.branch_ambiguous,"next_cursor":self.next_cursor})
    }
}
const ARCHIVE_PAGE_RECORDS: usize = 100;
pub(crate) const ARCHIVE_PAGE_BYTES: usize = 1024 * 1024;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
struct ArchiveCursor(String, String, String, u64);

#[derive(Serialize, Deserialize)]
struct ContextCursor {
    collection: String,
    namespace: String,
    source_id: String,
    event_id: String,
    revision: u64,
    fingerprint: String,
    next: usize,
}

fn finish_adoption(path: &Path) -> Result<(), ArchiveError> {
    let mut validation = State::default();
    let mut active = open_existing_private(path)?;
    for input in [path.to_path_buf(), ledger_path(path)] {
        let mut file = open_existing_private(&input)?;
        if file.metadata()?.len() > 0 {
            use std::io::Read;
            file.seek(SeekFrom::End(-1))?;
            let mut last = [0];
            file.read_exact(&mut last)?;
            if last[0] != b'\n' {
                return Err(ArchiveError::Invalid(
                    "legacy archive contains an incomplete trailing record".into(),
                ));
            }
        }
    }
    replay_files(std::iter::once(&mut active), &mut validation, false)?;
    load_ledger(&ledger_path(path), &mut validation)?;
    active.sync_all()?;
    open_existing_private(&ledger_path(path))?.sync_all()?;
    sync_parent(path)?;
    if manifest_path(path).exists() {
        let manifest = read_manifest(path)?
            .ok_or_else(|| ArchiveError::Invalid("archive manifest missing".into()))?;
        if manifest.state != ManifestState::Ready || !manifest.segments.is_empty() {
            return Err(ArchiveError::Invalid(
                "archive adoption recovery found conflicting manifest".into(),
            ));
        }
    } else {
        write_manifest(path, &[])?;
    }
    if ready_path(path).exists() {
        if !valid_ready_marker(path)? {
            return Err(ArchiveError::Invalid("invalid archive ready marker".into()));
        }
    } else {
        write_ready_marker(path)?;
    }
    std::fs::remove_file(adoption_path(path))?;
    sync_parent(path)
}

impl EventArchive {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ArchiveError> {
        let path = path.as_ref().to_path_buf();
        let lock = lock_file(&path)?;
        let _guard = FileLock::lock(&lock)?;
        let ledger = ledger_path(&path);
        let ledger_existed = ledger.exists();
        let marker = initialization_path(&path);
        let marker_exists = marker.exists();
        let ready_exists = ready_path(&path).exists();
        let segments = segment_paths(&path)?;
        let manifest_exists = manifest_path(&path).exists();
        let adopting = adoption_path(&path).exists();
        if marker_exists && !valid_initialization_marker(&path)? {
            return Err(ArchiveError::Invalid(
                "invalid archive initialization marker".into(),
            ));
        }
        if adopting {
            if !valid_adoption_marker(&path)?
                || marker_exists
                || !ledger_existed
                || !path.exists()
                || active_new_path(&path).exists()
                || !segments.is_empty()
                || (manifest_exists
                    && !read_manifest(&path)?
                        .is_some_and(|m| m.state == ManifestState::Ready && m.segments.is_empty()))
            {
                return Err(ArchiveError::Invalid(
                    "archive adoption recovery found conflicting state".into(),
                ));
            }
            finish_adoption(&path)?;
        } else if !ready_exists && manifest_exists {
            let recoverable = marker_exists
                && ledger_existed
                && path.exists()
                && !active_new_path(&path).exists()
                && segments.is_empty()
                && open_existing_private(&ledger)?.metadata()?.len() == 0
                && open_existing_private(&path)?.metadata()?.len() == 0
                && read_manifest(&path)?
                    .is_some_and(|m| m.state == ManifestState::Ready && m.segments.is_empty());
            if !recoverable {
                return Err(ArchiveError::Invalid(
                    "archive readiness marker missing; restore a consistent snapshot".into(),
                ));
            }
        }
        let ready_exists = ready_path(&path).exists();
        let manifest_exists = manifest_path(&path).exists();
        let active_exists = path.exists() || active_new_path(&path).exists();
        let initialized = active_exists || !segments.is_empty() || manifest_exists;

        if ready_exists {
            if !valid_ready_marker(&path)? {
                return Err(ArchiveError::Invalid("invalid archive ready marker".into()));
            }
            if !ledger_existed {
                return Err(ArchiveError::Invalid("control ledger missing; restore the latest control ledger before opening the archive".into()));
            }
            if !active_exists {
                return Err(ArchiveError::Invalid(
                    "active archive missing; restore the archive before opening".into(),
                ));
            }
            if !manifest_exists {
                return Err(ArchiveError::Invalid(
                    "archive manifest missing; restore the archive before opening".into(),
                ));
            }
            if marker_exists && !valid_initialization_marker(&path)? {
                return Err(ArchiveError::Invalid(
                    "invalid archive initialization marker".into(),
                ));
            }
        } else if !ledger_existed {
            if marker_exists {
                if !valid_initialization_marker(&path)? {
                    return Err(ArchiveError::Invalid(
                        "invalid archive initialization marker".into(),
                    ));
                }
                if path.exists()
                    || !segments.is_empty()
                    || manifest_exists
                    || active_new_path(&path).exists()
                {
                    return Err(ArchiveError::Invalid(
                        "incomplete archive initialization contains unexpected data".into(),
                    ));
                }
            } else if initialized {
                return Err(ArchiveError::Invalid("control ledger missing; restore the latest control ledger before opening the archive".into()));
            } else {
                write_initialization_marker(&path)?;
            }
            let file = open_private(&ledger)?;
            file.sync_all()?;
            sync_parent(&ledger)?;
        } else if !active_exists
            && !manifest_exists
            && marker_exists
            && valid_initialization_marker(&path)?
        {
            if open_existing_private(&ledger)?.metadata()?.len() != 0 {
                return Err(ArchiveError::Invalid(
                    "incomplete initialization has a nonempty ledger".into(),
                ));
            }
            if !segments.is_empty() {
                return Err(ArchiveError::Invalid(
                    "incomplete archive initialization contains unexpected data".into(),
                ));
            }
            if !path.exists() {
                open_private(&path)?.sync_all()?;
            }
        } else if !active_exists && !manifest_exists && !initialized {
            return Err(ArchiveError::Invalid(
                "active archive missing; restore the archive before opening".into(),
            ));
        } else if !manifest_exists
            && (path.exists() || !segments.is_empty() || active_new_path(&path).exists())
        {
            return Err(ArchiveError::Invalid("legacy archive requires explicit adoption; use `recall archive adopt` after verifying this is the intended archive".into()));
        } else if !active_exists || !manifest_exists {
            return Err(ArchiveError::Invalid(
                "active archive or manifest missing; restore the archive before opening".into(),
            ));
        }
        let mut file = open_recovered_active(&path)?;
        file.sync_all()?;
        sync_parent(&path)?;
        if read_manifest(&path)?.is_none() {
            write_manifest(&path, &segment_paths(&path)?)?;
        }
        let mut state = reload_archive(&mut file, &path, true)?;
        load_ledger(&ledger, &mut state)?;
        if let Some(manifest) = read_manifest(&path)? {
            if manifest.version < 3 && manifest.state == ManifestState::Ready {
                write_manifest(&path, &manifest_segments(&path, &manifest)?)?;
            }
        }
        cleanup_rewrite_files(&path)?;
        cleanup_tombstones(&mut file, &path, &state)?;
        if !ready_exists {
            file.sync_all()?;
            open_existing_private(&ledger)?.sync_all()?;
            open_existing_private(&manifest_path(&path))?.sync_all()?;
            write_ready_marker(&path)?;
        }
        if initialization_path(&path).exists() {
            remove_initialization_marker(&path)?;
        }
        if adoption_path(&path).exists() {
            std::fs::remove_file(adoption_path(&path))?;
            sync_parent(&path)?;
        }
        Ok(Self {
            path,
            state: Mutex::new(state),
        })
    }
    pub fn adopt_legacy(path: impl AsRef<Path>) -> Result<(), ArchiveError> {
        let path = path.as_ref();
        let lock = lock_file(path)?;
        let _guard = FileLock::lock(&lock)?;
        if adoption_path(path).exists() {
            if ready_path(path).exists() && !manifest_path(path).exists() {
                return Err(ArchiveError::Invalid(
                    "legacy adoption has readiness without a manifest".into(),
                ));
            }
            if !valid_adoption_marker(path)?
                || initialization_path(path).exists()
                || !ledger_path(path).exists()
                || !path.exists()
                || active_new_path(path).exists()
                || !segment_paths(path)?.is_empty()
                || (manifest_path(path).exists()
                    && !read_manifest(path)?
                        .is_some_and(|m| m.state == ManifestState::Ready && m.segments.is_empty()))
            {
                return Err(ArchiveError::Invalid(
                    "legacy adoption recovery found conflicting state".into(),
                ));
            }
            return finish_adoption(path);
        }
        if !ledger_path(path).exists()
            || !path.exists()
            || manifest_path(path).exists()
            || ready_path(path).exists()
            || active_new_path(path).exists()
            || !segment_paths(path)?.is_empty()
        {
            return Err(ArchiveError::Invalid("legacy adoption requires a control ledger and active JSONL, with no manifest, ready marker, transition file, or sealed segments".into()));
        }
        if initialization_path(path).exists() {
            return Err(ArchiveError::Invalid(
                "legacy adoption refuses an initialization marker".into(),
            ));
        }
        let mut validation = State::default();
        let mut active = open_existing_private(path)?;
        for input in [path.to_path_buf(), ledger_path(path)] {
            let mut file = open_existing_private(&input)?;
            if file.metadata()?.len() > 0 {
                use std::io::Read;
                file.seek(SeekFrom::End(-1))?;
                let mut last = [0];
                file.read_exact(&mut last)?;
                if last[0] != b'\n' {
                    return Err(ArchiveError::Invalid(
                        "legacy archive contains an incomplete trailing record".into(),
                    ));
                }
            }
        }
        replay_files(std::iter::once(&mut active), &mut validation, false)?;
        load_ledger(&ledger_path(path), &mut validation)?;
        write_adoption_marker(path)?;
        finish_adoption(path)
    }

    pub fn event_for_receipt(&self, receipt: &Receipt) -> Result<Option<EventV1>, ArchiveError> {
        let mut state = self.state.lock().unwrap();
        let lock = lock_file(&self.path)?;
        let _guard = FileLock::lock(&lock)?;
        validate_ready(&self.path)?;
        let mut file = open_existing_private(&self.path)?;
        let mut current = reload_archive(&mut file, &self.path, false)?;
        load_ledger(&ledger_path(&self.path), &mut current)?;
        let key = &receipt.identity;
        let event_key = (key.0.clone(), key.1.clone(), key.2.clone(), key.3);
        let suppressed =
            current
                .suppressed
                .contains(&(key.0.clone(), key.1.clone(), key.2.clone()))
                || current.tombstones.contains(&event_key);
        let event = if suppressed {
            None
        } else {
            current
                .records
                .get(&event_key)
                .filter(|_| current.events.get(&event_key) == Some(&receipt.payload_hash))
                .cloned()
        };
        *state = current;
        Ok(event)
    }

    pub fn append(&self, event: EventV1) -> Result<Outcome, ArchiveError> {
        self.append_with_receipt(event).map(|(outcome, _)| outcome)
    }

    pub fn append_with_receipt(
        &self,
        event: EventV1,
    ) -> Result<(Outcome, Option<Receipt>), ArchiveError> {
        if event.schema_version != 1 {
            return Err(ArchiveError::Invalid(
                "unsupported event schema version".into(),
            ));
        }
        if serde_json::to_vec(&event)
            .map_err(|e| ArchiveError::Invalid(e.to_string()))?
            .len()
            > ARCHIVE_PAGE_BYTES
        {
            return Err(ArchiveError::Invalid(
                "event exceeds discovery page limit".into(),
            ));
        }
        let mut state = self.state.lock().unwrap();
        let lock = lock_file(&self.path)?;
        let _guard = FileLock::lock(&lock)?;
        validate_ready(&self.path)?;
        let mut file = open_recovered_active(&self.path)?;
        let mut current = reload_archive(&mut file, &self.path, true)?;
        load_ledger(&ledger_path(&self.path), &mut current)?;
        cleanup_rewrite_files(&self.path)?;
        if event.scope.kind == crate::contracts::ScopeKind::Collection {
            let collection = event
                .scope
                .extensions
                .get("id")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    ArchiveError::Invalid("collection-scoped event lacks collection ID".into())
                })?;
            let source = (event.namespace.clone(), event.source_id.clone());
            match current.sources.get(&source) {
                Some(owner) if owner != collection => {
                    return Err(ArchiveError::Invalid(
                        "source is unavailable for this collection".into(),
                    ))
                }
                None => {
                    append_ledger(
                        &ledger_path(&self.path),
                        &LedgerRecord::SourceBinding {
                            version: LEDGER_VERSION,
                            namespace: source.0.clone(),
                            source_id: source.1.clone(),
                            collection: collection.into(),
                        },
                    )?;
                    #[cfg(test)]
                    if FAIL_AFTER_CONTROL_APPEND.with(|fail| fail.get()) {
                        return Err(
                            std::io::Error::other("injected after source binding ledger").into(),
                        );
                    }
                    append_record(
                        &mut file,
                        &Record::SourceBinding {
                            version: ARCHIVE_VERSION,
                            namespace: source.0.clone(),
                            source_id: source.1.clone(),
                            collection: collection.into(),
                        },
                    )?;
                    rotate_if_needed(&mut file, &self.path)?;
                    current.sources.insert(source, collection.into());
                }
                Some(_) => {
                    sync_ledger(&self.path)?;
                }
            }
        }
        let identity = (
            event.namespace.clone(),
            event.source_id.clone(),
            event.event_id.clone(),
        );
        let hash = payload_hash(&event)?;
        let key = (
            identity.0.clone(),
            identity.1.clone(),
            identity.2.clone(),
            event.revision,
        );
        if current.suppressed.contains(&identity) || current.tombstones.contains(&key) {
            sync_control_records(&self.path, &file)?;
            *state = current;
            return Ok((Outcome::Suppressed, None));
        }
        if let Some(old) = current.events.get(&key) {
            let duplicate = old == &hash;
            if duplicate {
                file.sync_all()?;
                for segment in read_manifest(&self.path)?
                    .map(|m| manifest_segments(&self.path, &m))
                    .transpose()?
                    .unwrap_or(segment_paths(&self.path)?)
                {
                    open_existing_private(&segment)?.sync_all()?;
                }
            }
            *state = current;
            return if duplicate {
                Ok((
                    Outcome::Duplicate,
                    Some(Receipt {
                        identity: key,
                        payload_hash: hash,
                    }),
                ))
            } else {
                Err(ArchiveError::Conflict)
            };
        }
        append_record(
            &mut file,
            &Record::Event {
                version: ARCHIVE_VERSION,
                event: event.clone(),
                payload_hash: hash.clone(),
            },
        )?;
        rotate_if_needed(&mut file, &self.path)?;
        current.events.insert(key.clone(), hash.clone());
        current.records.insert(key.clone(), event);
        let receipt = Receipt {
            identity: key,
            payload_hash: hash,
        };
        *state = current;
        Ok((Outcome::Appended, Some(receipt)))
    }

    /// Suppress an identity and remove every retained revision before returning.
    pub fn erase_event(
        &self,
        namespace: &str,
        source_id: &str,
        event_id: &str,
    ) -> Result<(), ArchiveError> {
        self.erase_event_inner(None, (namespace, source_id, event_id), None, &[], || Ok(()))
            .map(|_| ())
    }

    /// Erase an event only when this collection owns the source binding.
    /// Identity validation and suppression are serialized with archive mutation.
    pub fn erase_event_scoped(
        &self,
        collection: &str,
        namespace: &str,
        source_id: &str,
        event_id: &str,
    ) -> Result<bool, ArchiveError> {
        self.erase_event_scoped_with(collection, namespace, source_id, event_id, || Ok(()))
    }

    /// Suppress an owned event, then run derivative cleanup before releasing the archive lock.
    pub(crate) fn erase_event_scoped_with(
        &self,
        collection: &str,
        namespace: &str,
        source_id: &str,
        event_id: &str,
        cleanup: impl FnOnce() -> Result<(), ArchiveError>,
    ) -> Result<bool, ArchiveError> {
        self.erase_event_reviewed_with(
            collection,
            (namespace, source_id, event_id),
            None,
            &[],
            cleanup,
        )
    }

    pub(crate) fn erase_event_reviewed_with(
        &self,
        collection: &str,
        identity: (&str, &str, &str),
        expected_revision: Option<u64>,
        expected_revisions: &[u64],
        cleanup: impl FnOnce() -> Result<(), ArchiveError>,
    ) -> Result<bool, ArchiveError> {
        self.erase_event_inner(
            Some(collection),
            identity,
            expected_revision,
            expected_revisions,
            cleanup,
        )
    }

    fn erase_event_inner(
        &self,
        collection: Option<&str>,
        (namespace, source_id, event_id): (&str, &str, &str),
        expected_revision: Option<u64>,
        expected_revisions: &[u64],
        cleanup: impl FnOnce() -> Result<(), ArchiveError>,
    ) -> Result<bool, ArchiveError> {
        let mut state = self.state.lock().unwrap();
        let lock = lock_file(&self.path)?;
        let _guard = FileLock::lock(&lock)?;
        validate_ready(&self.path)?;
        let mut file = open_recovered_active(&self.path)?;
        let mut current = reload_archive(&mut file, &self.path, true)?;
        load_ledger(&ledger_path(&self.path), &mut current)?;
        cleanup_rewrite_files(&self.path)?;
        let source_key = (namespace.to_owned(), source_id.to_owned());
        if let Some(collection) = collection {
            if collection.is_empty()
                || current.sources.get(&source_key).map(String::as_str) != Some(collection)
            {
                *state = current;
                return Ok(false);
            }
        }
        let identity = (
            namespace.to_owned(),
            source_id.to_owned(),
            event_id.to_owned(),
        );
        let exists = current.suppressed.contains(&identity)
            || current.records.keys().any(|(ns, source, id, _)| {
                (ns, source, id) == (&identity.0, &identity.1, &identity.2)
            })
            || current.tombstones.iter().any(|(ns, source, id, _)| {
                (ns, source, id) == (&identity.0, &identity.1, &identity.2)
            });
        if !exists && collection.is_some() {
            *state = current;
            return Ok(false);
        }
        if current.suppressed.contains(&identity) {
            sync_control_records(&self.path, &file)?;
        }
        if !current.suppressed.contains(&identity) {
            if expected_revision.is_some() || !expected_revisions.is_empty() {
                let mut revisions: Vec<_> = current
                    .records
                    .keys()
                    .filter(|key| {
                        (&key.0, &key.1, &key.2) == (&identity.0, &identity.1, &identity.2)
                            && !current.tombstones.contains(*key)
                    })
                    .map(|key| key.3)
                    .collect();
                revisions.sort_unstable();
                if expected_revision.is_some() && revisions.last().copied() != expected_revision {
                    return Err(ArchiveError::Invalid(
                        "event revision changed; review the erasure preview again".into(),
                    ));
                }
                if !expected_revisions.is_empty() && revisions != expected_revisions {
                    return Err(ArchiveError::Invalid(
                        "event revisions changed; review the erasure preview again".into(),
                    ));
                }
            }
            append_ledger(
                &ledger_path(&self.path),
                &LedgerRecord::Suppression {
                    version: LEDGER_VERSION,
                    namespace: namespace.into(),
                    source_id: source_id.into(),
                    event_id: event_id.into(),
                },
            )?;
            append_record(
                &mut file,
                &Record::Suppression {
                    version: ARCHIVE_VERSION,
                    namespace: namespace.into(),
                    source_id: source_id.into(),
                    event_id: event_id.into(),
                },
            )?;
            rotate_if_needed(&mut file, &self.path)?;
            current.suppressed.insert(identity.clone());
        }
        current.records.retain(|(ns, source, id, _), _| {
            (ns, source, id) != (&identity.0, &identity.1, &identity.2)
        });
        current.events.retain(|(ns, source, id, _), _| {
            (ns, source, id) != (&identity.0, &identity.1, &identity.2)
        });
        rewrite(&mut file, &self.path, &current)?;
        consolidate_segments(&self.path)?;
        cleanup()?;
        *state = current;
        Ok(true)
    }

    pub fn suppress(
        &self,
        namespace: impl Into<String>,
        source_id: impl Into<String>,
        event_id: impl Into<String>,
    ) -> Result<bool, ArchiveError> {
        let mut state = self.state.lock().unwrap();
        let namespace = namespace.into();
        let source_id = source_id.into();
        let event_id = event_id.into();
        let lock = lock_file(&self.path)?;
        let _guard = FileLock::lock(&lock)?;
        validate_ready(&self.path)?;
        let mut file = open_existing_private(&self.path)?;
        let mut current = reload_archive(&mut file, &self.path, true)?;
        load_ledger(&ledger_path(&self.path), &mut current)?;
        let key = (namespace.clone(), source_id.clone(), event_id.clone());
        if current.suppressed.contains(&key) {
            sync_control_records(&self.path, &file)?;
            *state = current;
            return Ok(false);
        }
        append_ledger(
            &ledger_path(&self.path),
            &LedgerRecord::Suppression {
                version: LEDGER_VERSION,
                namespace: namespace.clone(),
                source_id: source_id.clone(),
                event_id: event_id.clone(),
            },
        )?;
        #[cfg(test)]
        if FAIL_AFTER_CONTROL_APPEND.with(|fail| fail.get()) {
            return Err(std::io::Error::other("injected after suppression ledger").into());
        }
        append_record(
            &mut file,
            &Record::Suppression {
                version: ARCHIVE_VERSION,
                namespace,
                source_id,
                event_id,
            },
        )?;
        rotate_if_needed(&mut file, &self.path)?;
        current.suppressed.insert(key);
        *state = current;
        Ok(true)
    }

    pub fn get(
        &self,
        namespace: &str,
        source_id: &str,
        event_id: &str,
        revision: u64,
    ) -> Result<Option<EventV1>, ArchiveError> {
        let mut state = self.state.lock().unwrap();
        let lock = lock_file(&self.path)?;
        let _guard = FileLock::lock(&lock)?;
        validate_ready(&self.path)?;
        let mut file = open_existing_private(&self.path)?;
        let mut current = reload_archive(&mut file, &self.path, true)?;
        load_ledger(&ledger_path(&self.path), &mut current)?;
        let identity = (
            namespace.to_owned(),
            source_id.to_owned(),
            event_id.to_owned(),
        );
        let result = if current.suppressed.contains(&identity)
            || current.tombstones.contains(&(
                identity.0.clone(),
                identity.1.clone(),
                identity.2.clone(),
                revision,
            )) {
            None
        } else {
            current
                .records
                .get(&(identity.0, identity.1, identity.2, revision))
                .cloned()
        };
        *state = current;
        Ok(result)
    }
    /// Read an exact revision only when its durable source binding and scope match.
    pub fn get_scoped(
        &self,
        collection: &str,
        namespace: &str,
        source_id: &str,
        event_id: &str,
        revision: u64,
    ) -> Result<Option<EventV1>, ArchiveError> {
        self.with_scoped_event(
            collection,
            namespace,
            source_id,
            event_id,
            revision,
            |event| Ok(event.cloned()),
        )
    }

    /// The callback runs while the archive sidecar lock is held and must not re-enter the archive.
    pub(crate) fn with_scoped_events<T>(
        &self,
        collection: &str,
        callback: impl for<'a> FnOnce(
            &'a dyn Fn(&str, &str, &str, u64) -> Option<&'a EventV1>,
            &'a dyn Fn(&str, &str, &str, u64) -> bool,
        ) -> Result<T, ArchiveError>,
    ) -> Result<T, ArchiveError> {
        let mut state = self.state.lock().unwrap();
        let lock = lock_file(&self.path)?;
        let _guard = FileLock::lock(&lock)?;
        validate_ready(&self.path)?;
        let mut file = open_existing_private(&self.path)?;
        let mut current = reload_archive(&mut file, &self.path, true)?;
        load_ledger(&ledger_path(&self.path), &mut current)?;
        let lookup = |namespace: &str, source_id: &str, event_id: &str, revision: u64| {
            let identity = (
                namespace.to_owned(),
                source_id.to_owned(),
                event_id.to_owned(),
            );
            let key = (
                identity.0.clone(),
                identity.1.clone(),
                identity.2.clone(),
                revision,
            );
            (!collection.is_empty()
                && current
                    .sources
                    .get(&(identity.0.clone(), identity.1.clone()))
                    .map(String::as_str)
                    == Some(collection)
                && !current.suppressed.contains(&identity)
                && !current.tombstones.contains(&key))
            .then(|| {
                current
                    .records
                    .get(&key)
                    .filter(|event| collection_event(event, collection))
            })
            .flatten()
        };
        let mut revisions = HashMap::new();
        for (key, event) in &current.records {
            if collection_event(event, collection) && !current.tombstones.contains(key) {
                revisions
                    .entry((key.0.as_str(), key.1.as_str(), key.2.as_str()))
                    .and_modify(|revision| *revision = None)
                    .or_insert(Some(key.3));
            }
        }
        let has_other_revision =
            |namespace: &str, source_id: &str, event_id: &str, revision: u64| {
                lookup(namespace, source_id, event_id, revision).is_some()
                    && revisions.get(&(namespace, source_id, event_id)) == Some(&None)
            };
        let result = callback(&lookup, &has_other_revision);
        *state = current;
        result
    }

    /// The callback runs while the archive sidecar lock is held and must not re-enter the archive.
    pub(crate) fn with_scoped_event<T>(
        &self,
        collection: &str,
        namespace: &str,
        source_id: &str,
        event_id: &str,
        revision: u64,
        callback: impl FnOnce(Option<&EventV1>) -> Result<T, ArchiveError>,
    ) -> Result<T, ArchiveError> {
        self.with_scoped_events(collection, |lookup, _| {
            callback(lookup(namespace, source_id, event_id, revision))
        })
    }

    /// Preview identities whose visible revisions all predate the ingestion cutoff.
    pub fn retention_candidates(
        &self,
        collection: &str,
        cutoff: chrono::DateTime<chrono::FixedOffset>,
    ) -> Result<Vec<EventErasureCandidate>, ArchiveError> {
        self.erasure_candidates(collection, |event| {
            chrono::DateTime::parse_from_rfc3339(&event.times.ingested_at)
                .is_ok_and(|time| time < cutoff)
        })
    }

    /// Preview identities whose visible revisions all belong to the specified session.
    pub fn session_erasure_candidates(
        &self,
        collection: &str,
        namespace: &str,
        source_id: &str,
        session_id: &str,
    ) -> Result<Vec<EventErasureCandidate>, ArchiveError> {
        if [namespace, source_id, session_id]
            .iter()
            .any(|value| value.trim().is_empty())
        {
            return Err(ArchiveError::Invalid(
                "namespace, source ID and session ID are required".into(),
            ));
        }
        self.erasure_candidates(collection, |event| {
            event.namespace == namespace
                && event.source_id == source_id
                && event.session_id.as_ref().and_then(Option::as_deref) == Some(session_id)
        })
    }

    /// Preview all visible event identities owned by this collection.
    pub fn collection_erasure_candidates(
        &self,
        collection: &str,
    ) -> Result<Vec<EventErasureCandidate>, ArchiveError> {
        let collections = HashSet::from([collection.to_owned()]);
        let (_, retained, _) = Self::health_for_collections(&self.path, &collections)?;
        if retained {
            return Err(ArchiveError::Invalid(
                "suppressed event payloads still retained; finish archive erasure before previewing the collection".into(),
            ));
        }
        self.erasure_candidates(collection, |_| true)
    }

    fn erasure_candidates(
        &self,
        collection: &str,
        matches: impl Fn(&EventV1) -> bool,
    ) -> Result<Vec<EventErasureCandidate>, ArchiveError> {
        let mut identities = std::collections::BTreeMap::new();
        self.with_discovery_snapshot(collection, |page| {
            for event in &page.events {
                let eligible_revision = matches(event);
                identities
                    .entry((
                        event.namespace.clone(),
                        event.source_id.clone(),
                        event.event_id.clone(),
                    ))
                    .and_modify(|(eligible, revisions): &mut (bool, Vec<u64>)| {
                        *eligible &= eligible_revision;
                        revisions.push(event.revision);
                    })
                    .or_insert_with(|| (eligible_revision, vec![event.revision]));
            }
            Ok(true)
        })?;
        Ok(identities
            .into_iter()
            .filter(|(_, (eligible, _))| *eligible)
            .map(|((namespace, source_id, event_id), (_, mut revisions))| {
                revisions.sort_unstable();
                EventErasureCandidate {
                    latest: crate::memory::EventReference {
                        namespace,
                        source_id,
                        event_id,
                        revision: *revisions.last().expect("candidate has a visible revision"),
                    },
                    revisions,
                }
            })
            .collect())
    }

    /// Runs a paged discovery scan under one state and sidecar lock.
    /// The callback may stop early; it must not call back into this archive.
    pub(crate) fn with_discovery_snapshot(
        &self,
        authorized_collection_id: &str,
        visit_page: impl FnMut(&ArchivePage) -> Result<bool, ArchiveError>,
    ) -> Result<bool, ArchiveError> {
        self.with_prioritized_discovery_snapshot(authorized_collection_id, None, visit_page)
    }

    pub(crate) fn with_prioritized_discovery_snapshot(
        &self,
        authorized_collection_id: &str,
        preferred_event_id: Option<&str>,
        mut visit_page: impl FnMut(&ArchivePage) -> Result<bool, ArchiveError>,
    ) -> Result<bool, ArchiveError> {
        if authorized_collection_id.is_empty() {
            return Err(ArchiveError::Invalid(
                "authorized collection id is required".into(),
            ));
        }
        let mut state = self.state.lock().unwrap();
        let lock = lock_file(&self.path)?;
        let _guard = FileLock::lock(&lock)?;
        validate_ready(&self.path)?;
        let mut file = open_existing_private(&self.path)?;
        let mut current = reload_archive(&mut file, &self.path, true)?;
        load_ledger(&ledger_path(&self.path), &mut current)?;

        let mut events: Vec<EventV1> = Vec::new();
        let mut bytes = 0;
        let mut records: Vec<_> = current.records.iter().collect();
        let priority =
            |event_id: &str| preferred_event_id.is_some_and(|id| event_id.eq_ignore_ascii_case(id));
        records.sort_unstable_by(|(left, _), (right, _)| {
            priority(&right.2)
                .cmp(&priority(&left.2))
                .then_with(|| left.cmp(right))
        });
        for (key, event) in records {
            if event.scope.kind != crate::contracts::ScopeKind::Collection
                || event
                    .scope
                    .extensions
                    .get("id")
                    .and_then(serde_json::Value::as_str)
                    != Some(authorized_collection_id)
                || current
                    .suppressed
                    .contains(&(key.0.clone(), key.1.clone(), key.2.clone()))
                || current.tombstones.contains(key)
            {
                continue;
            }
            let size = serde_json::to_vec(event)
                .map_err(|e| ArchiveError::Invalid(e.to_string()))?
                .len();
            if size > ARCHIVE_PAGE_BYTES {
                return Err(ArchiveError::Invalid(
                    "event exceeds discovery page limit".into(),
                ));
            }
            if events.len() == ARCHIVE_PAGE_RECORDS || bytes + size > ARCHIVE_PAGE_BYTES {
                let last = events.last().expect("non-empty page before overflow");
                let next_cursor = Some(
                    serde_json::to_string(&ArchiveCursor(
                        last.namespace.clone(),
                        last.source_id.clone(),
                        last.event_id.clone(),
                        last.revision,
                    ))
                    .map_err(|e| ArchiveError::Invalid(e.to_string()))?,
                );
                let page = ArchivePage {
                    events: std::mem::take(&mut events),
                    next_cursor,
                };
                if !visit_page(&page)? {
                    *state = current;
                    return Ok(false);
                }
                bytes = 0;
            }
            bytes += size;
            events.push(event.clone());
        }
        let page = ArchivePage {
            events,
            next_cursor: None,
        };
        let continue_scan = visit_page(&page)?;
        *state = current;
        Ok(continue_scan)
    }

    pub fn discover(
        &self,
        authorized_collection_id: &str,
        namespace: Option<&str>,
        source_id: Option<&str>,
        session_id: Option<&str>,
        cursor: Option<&str>,
    ) -> Result<ArchivePage, ArchiveError> {
        if authorized_collection_id.is_empty() {
            return Err(ArchiveError::Invalid(
                "authorized collection id is required".into(),
            ));
        }
        let cursor = cursor
            .map(|value| {
                serde_json::from_str::<ArchiveCursor>(value)
                    .map_err(|e| ArchiveError::Invalid(format!("invalid archive cursor: {e}")))
            })
            .transpose()?;
        let mut state = self.state.lock().unwrap();
        let lock = lock_file(&self.path)?;
        let _guard = FileLock::lock(&lock)?;
        validate_ready(&self.path)?;
        let mut file = open_existing_private(&self.path)?;
        let mut current = reload_archive(&mut file, &self.path, true)?;
        load_ledger(&ledger_path(&self.path), &mut current)?;

        let mut events: Vec<EventV1> = Vec::new();
        let mut bytes = 0;
        let mut next_cursor = None;
        let mut records: Vec<_> = current.records.iter().collect();
        records.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
        for (key, event) in records {
            if event.scope.kind != crate::contracts::ScopeKind::Collection
                || event
                    .scope
                    .extensions
                    .get("id")
                    .and_then(serde_json::Value::as_str)
                    != Some(authorized_collection_id)
                || namespace.is_some_and(|v| event.namespace != v)
                || source_id.is_some_and(|v| event.source_id != v)
                || session_id.is_some_and(|v| {
                    event.session_id.as_ref().and_then(Option::as_deref) != Some(v)
                })
                || current
                    .suppressed
                    .contains(&(key.0.clone(), key.1.clone(), key.2.clone()))
                || current.tombstones.contains(key)
                || cursor.as_ref().is_some_and(|v| {
                    ArchiveCursor(key.0.clone(), key.1.clone(), key.2.clone(), key.3) <= *v
                })
            {
                continue;
            }
            let size = serde_json::to_vec(event)
                .map_err(|e| ArchiveError::Invalid(e.to_string()))?
                .len();
            if size > ARCHIVE_PAGE_BYTES {
                return Err(ArchiveError::Invalid(
                    "event exceeds discovery page limit".into(),
                ));
            }
            if events.len() == ARCHIVE_PAGE_RECORDS || bytes + size > ARCHIVE_PAGE_BYTES {
                if let Some(last) = events.last() {
                    next_cursor = Some(
                        serde_json::to_string(&ArchiveCursor(
                            last.namespace.clone(),
                            last.source_id.clone(),
                            last.event_id.clone(),
                            last.revision,
                        ))
                        .map_err(|e| ArchiveError::Invalid(e.to_string()))?,
                    );
                }
                break;
            }
            bytes += size;
            events.push(event.clone());
        }
        *state = current;
        Ok(ArchivePage {
            events,
            next_cursor,
        })
    }

    pub fn expand_context(
        &self,
        collection: &str,
        namespace: &str,
        source_id: &str,
        event_id: &str,
        revision: u64,
        limits: EventContextLimits,
    ) -> Result<Option<EventContext>, ArchiveError> {
        self.expand_context_page(
            collection, namespace, source_id, event_id, revision, limits, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn expand_context_page(
        &self,
        collection: &str,
        namespace: &str,
        source_id: &str,
        event_id: &str,
        revision: u64,
        limits: EventContextLimits,
        cursor: Option<&str>,
    ) -> Result<Option<EventContext>, ArchiveError> {
        let cursor: Option<ContextCursor> = cursor
            .map(|value| {
                if value.len() > 8192 {
                    return Err(ArchiveError::Invalid("context cursor too large".into()));
                }
                serde_json::from_str(value)
                    .map_err(|_| ArchiveError::Invalid("invalid context cursor".into()))
            })
            .transpose()?;
        if cursor.as_ref().is_some_and(|c| {
            c.collection != collection
                || c.namespace != namespace
                || c.source_id != source_id
                || c.event_id != event_id
                || c.revision != revision
        }) {
            return Err(ArchiveError::Invalid(
                "context cursor belongs to another anchor".into(),
            ));
        }
        if collection.is_empty()
            || namespace.is_empty()
            || source_id.is_empty()
            || event_id.is_empty()
            || limits.max_events == 0
            || limits.max_bytes == 0
        {
            return Err(ArchiveError::Invalid(
                "context identity and limits must be positive".into(),
            ));
        }
        let mut state = self.state.lock().unwrap();
        let lock = lock_file(&self.path)?;
        let _guard = FileLock::lock(&lock)?;
        validate_ready(&self.path)?;
        let mut file = open_existing_private(&self.path)?;
        let mut current = reload_archive(&mut file, &self.path, true)?;
        load_ledger(&ledger_path(&self.path), &mut current)?;
        if current
            .sources
            .get(&(namespace.into(), source_id.into()))
            .map(String::as_str)
            != Some(collection)
        {
            *state = current;
            return Ok(None);
        }
        let key = (
            namespace.into(),
            source_id.into(),
            event_id.into(),
            revision,
        );
        let identity = (namespace.into(), source_id.into(), event_id.into());
        if current.suppressed.contains(&identity) || current.tombstones.contains(&key) {
            *state = current;
            return Ok(None);
        }
        let Some(anchor) = current.records.get(&key).cloned() else {
            *state = current;
            return Ok(None);
        };
        if !collection_event(&anchor, collection) {
            *state = current;
            return Ok(None);
        }
        let anchor_bytes = serde_json::to_vec(&anchor)
            .map_err(|e| ArchiveError::Invalid(e.to_string()))?
            .len();
        if anchor_bytes > limits.max_bytes {
            return Err(ArchiveError::Invalid(
                "anchor exceeds context byte limit".into(),
            ));
        }
        let Some(session) = anchor.session_id.as_ref().and_then(Option::as_deref) else {
            if cursor.is_some() {
                return Err(ArchiveError::Invalid(
                    "invalid sessionless context cursor".into(),
                ));
            }
            let context = EventContext {
                anchor,
                neighbors: Vec::new(),
                truncated: false,
                branch_ambiguous: false,
                next_cursor: None,
            };
            if serde_json::to_vec(&context.clone().into_output())
                .map_err(|e| ArchiveError::Invalid(e.to_string()))?
                .len()
                > limits.max_bytes
            {
                return Err(ArchiveError::Invalid(
                    "context envelope exceeds byte limit".into(),
                ));
            }
            *state = current;
            return Ok(Some(context));
        };
        let mut candidates: Vec<_> = current
            .records
            .iter()
            .filter(|(k, e)| {
                e.namespace == namespace
                    && e.source_id == source_id
                    && e.session_id.as_ref().and_then(Option::as_deref) == Some(session)
                    && collection_event(e, collection)
                    && !current
                        .suppressed
                        .contains(&(k.0.clone(), k.1.clone(), k.2.clone()))
                    && !current.tombstones.contains(*k)
            })
            .collect();
        let is_branched = candidates.iter().any(|(_, event)| {
            event
                .lineage
                .parent_event_id
                .as_ref()
                .and_then(Option::as_ref)
                .is_some()
        }) || anchor
            .lineage
            .native
            .as_ref()
            .and_then(Option::as_ref)
            .and_then(|native| native.get("adapter"))
            .and_then(serde_json::Value::as_str)
            == Some("omp");
        let mut branch_ambiguous = false;
        if is_branched {
            let mut parents = std::collections::HashMap::new();
            for (_, event) in &candidates {
                parents
                    .entry(event.event_id.as_str())
                    .or_insert_with(std::collections::HashSet::new)
                    .insert(
                        event
                            .lineage
                            .parent_event_id
                            .as_ref()
                            .and_then(Option::as_deref),
                    );
            }
            let mut branch = std::collections::HashSet::new();
            let mut cursor = anchor.event_id.as_str();
            loop {
                if !branch.insert(cursor) {
                    branch_ambiguous = true;
                    break;
                }
                let Some(parent_set) = parents.get(cursor) else {
                    branch_ambiguous = true;
                    break;
                };
                if parent_set.len() != 1 {
                    branch_ambiguous = true;
                    break;
                }
                let Some(parent) = parent_set.iter().next().copied().flatten() else {
                    break;
                };
                cursor = parent;
            }
            cursor = anchor.event_id.as_str();
            loop {
                let children: Vec<_> = parents
                    .iter()
                    .filter(|(_, ps)| ps.contains(&Some(cursor)))
                    .collect();
                if children.len() > 1 || children.first().is_some_and(|child| child.1.len() != 1) {
                    branch_ambiguous = true;
                    break;
                }
                if children.is_empty() {
                    break;
                }
                if !branch.insert(*children[0].0) {
                    branch_ambiguous = true;
                    break;
                }
                cursor = children[0].0;
            }
            candidates.retain(|(candidate_key, event)| {
                branch.contains(event.event_id.as_str())
                    && (event.event_id != anchor.event_id || *candidate_key == &key)
                    && (event.event_id == anchor.event_id
                        || parents
                            .get(event.event_id.as_str())
                            .is_some_and(|set| set.len() == 1))
            });
        }
        let timestamp = |e: &EventV1| {
            e.times
                .occurred_at
                .as_deref()
                .and_then(|v| chrono::DateTime::parse_from_rfc3339(v).ok())
                .map(|v| {
                    v.timestamp_nanos_opt().map(i128::from).unwrap_or_else(|| {
                        i128::from(v.timestamp()) * 1_000_000_000
                            + i128::from(v.timestamp_subsec_nanos())
                    })
                })
        };
        let anchor_time = timestamp(&anchor);
        candidates.sort_unstable_by(|(ka, a), (kb, b)| {
            timestamp(a)
                .is_none()
                .cmp(&timestamp(b).is_none())
                .then_with(|| timestamp(a).cmp(&timestamp(b)))
                .then_with(|| ka.cmp(kb))
        });
        let mut ranked: Vec<_> = candidates
            .into_iter()
            .filter(|(_, event)| event.event_id != anchor.event_id)
            .collect();
        ranked.sort_unstable_by(|(ka, a), (kb, b)| {
            if anchor_time.is_none() {
                return ka.cmp(kb);
            }
            let da = timestamp(a)
                .zip(anchor_time)
                .map(|(t, anchor)| t.abs_diff(anchor))
                .unwrap_or(u128::MAX);
            let db = timestamp(b)
                .zip(anchor_time)
                .map(|(t, anchor)| t.abs_diff(anchor))
                .unwrap_or(u128::MAX);
            da.cmp(&db)
                .then_with(|| timestamp(a).cmp(&timestamp(b)))
                .then_with(|| ka.cmp(kb))
        });
        use sha2::{Digest, Sha256};
        let mut digest = Sha256::new();
        let anchor_snapshot =
            serde_json::to_vec(&anchor).map_err(|e| ArchiveError::Invalid(e.to_string()))?;
        digest.update((anchor_snapshot.len() as u64).to_be_bytes());
        digest.update(anchor_snapshot);
        digest.update([u8::from(branch_ambiguous)]);
        for (candidate_key, event) in &ranked {
            let encoded = serde_json::to_vec(&(candidate_key, event))
                .map_err(|e| ArchiveError::Invalid(e.to_string()))?;
            digest.update((encoded.len() as u64).to_be_bytes());
            digest.update(encoded);
        }
        let fingerprint = format!("{:x}", digest.finalize());
        let start = match cursor {
            Some(cursor)
                if cursor.fingerprint == fingerprint
                    && cursor.next > 0
                    && cursor.next < ranked.len() =>
            {
                cursor.next
            }
            Some(_) => {
                return Err(ArchiveError::Invalid(
                    "stale or invalid context cursor".into(),
                ))
            }
            None => 0,
        };
        let mut chosen = Vec::new();
        let mut bytes = anchor_bytes;
        let mut truncated = false;
        let mut next = start;
        for (candidate_key, event) in ranked.iter().skip(start) {
            if chosen.len() + 1 >= limits.max_events {
                truncated = true;
                break;
            }
            let size = serde_json::to_vec(event)
                .map_err(|e| ArchiveError::Invalid(e.to_string()))?
                .len();
            if size > limits.max_bytes - bytes {
                truncated = true;
                break;
            }
            bytes += size;
            chosen.push((*candidate_key, *event));
            next += 1;
        }
        loop {
            if truncated && next == start {
                return Err(ArchiveError::Invalid(
                    "context page cannot make progress; increase limits".into(),
                ));
            }
            let next_cursor = if truncated {
                Some(
                    serde_json::to_string(&ContextCursor {
                        collection: collection.into(),
                        namespace: namespace.into(),
                        source_id: source_id.into(),
                        event_id: event_id.into(),
                        revision,
                        fingerprint: fingerprint.clone(),
                        next,
                    })
                    .map_err(|e| ArchiveError::Invalid(e.to_string()))?,
                )
            } else {
                None
            };
            let mut display = chosen.clone();
            display.sort_unstable_by(|(ka, a), (kb, b)| {
                timestamp(a)
                    .is_none()
                    .cmp(&timestamp(b).is_none())
                    .then_with(|| timestamp(a).cmp(&timestamp(b)))
                    .then_with(|| ka.cmp(kb))
            });
            let context = EventContext {
                anchor: anchor.clone(),
                neighbors: display.into_iter().map(|(_, e)| e.clone()).collect(),
                truncated,
                branch_ambiguous,
                next_cursor,
            };
            if serde_json::to_vec(&context.clone().into_output())
                .map_err(|e| ArchiveError::Invalid(e.to_string()))?
                .len()
                <= limits.max_bytes
            {
                *state = current;
                return Ok(Some(context));
            }
            if chosen.pop().is_none() {
                return Err(ArchiveError::Invalid(
                    "context envelope exceeds byte limit".into(),
                ));
            }
            next -= 1;
            truncated = true;
        }
    }

    pub fn forget(
        &self,
        namespace: &str,
        source_id: &str,
        event_id: &str,
        revision: u64,
    ) -> Result<bool, ArchiveError> {
        let mut state = self.state.lock().unwrap();
        let lock = lock_file(&self.path)?;
        let _guard = FileLock::lock(&lock)?;
        validate_ready(&self.path)?;
        let mut file = open_existing_private(&self.path)?;
        let mut current = reload_archive(&mut file, &self.path, true)?;
        cleanup_rewrite_files(&self.path)?;
        load_ledger(&ledger_path(&self.path), &mut current)?;
        let key = (
            namespace.to_owned(),
            source_id.to_owned(),
            event_id.to_owned(),
            revision,
        );
        if !current.records.contains_key(&key) && !current.tombstones.contains(&key) {
            *state = current;
            return Ok(false);
        }
        if !current.tombstones.contains(&key) {
            append_ledger(
                &ledger_path(&self.path),
                &LedgerRecord::Tombstone {
                    version: LEDGER_VERSION,
                    namespace: namespace.into(),
                    source_id: source_id.into(),
                    event_id: event_id.into(),
                    revision,
                },
            )?;
            append_record(
                &mut file,
                &Record::Tombstone {
                    version: ARCHIVE_VERSION,
                    namespace: namespace.into(),
                    source_id: source_id.into(),
                    event_id: event_id.into(),
                    revision,
                },
            )?;
            rotate_if_needed(&mut file, &self.path)?;
            current.tombstones.insert(key.clone());
        }
        current.records.remove(&key);
        current.cleanup_needed = true;
        current.events.remove(&key);
        cleanup_tombstones(&mut file, &self.path, &current)?;
        *state = current;
        Ok(true)
    }
}
fn collection_event(event: &EventV1, collection: &str) -> bool {
    event.scope.kind == crate::contracts::ScopeKind::Collection
        && event
            .scope
            .extensions
            .get("id")
            .and_then(serde_json::Value::as_str)
            == Some(collection)
}

pub fn payload_hash(event: &EventV1) -> Result<String, ArchiveError> {
    let mut value =
        serde_json::to_value(event).map_err(|e| ArchiveError::Invalid(e.to_string()))?;
    let object = value
        .as_object_mut()
        .ok_or_else(|| ArchiveError::Invalid("event payload is not an object".into()))?;
    if let Some(times) = object
        .get_mut("times")
        .and_then(serde_json::Value::as_object_mut)
    {
        times.remove("ingested_at");
    }
    let canonical = canonical_json(&value);
    Ok(format!("v1:{:x}", Sha256::digest(canonical.as_bytes())))
}

fn canonical_json(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Object(map) => {
            let mut keys: Vec<_> = map.keys().collect();
            keys.sort();
            format!(
                "{{{}}}",
                keys.into_iter()
                    .map(|k| format!(
                        "{}:{}",
                        serde_json::to_string(k).unwrap(),
                        canonical_json(&map[k])
                    ))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        }
        serde_json::Value::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(canonical_json)
                .collect::<Vec<_>>()
                .join(",")
        ),
        _ => value.to_string(),
    }
}

fn open_private(path: &Path) -> Result<File, ArchiveError> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .mode(0o600)
        .open(path)?;
    ensure_private(&file)?;
    Ok(file)
}

fn open_existing_private(path: &Path) -> Result<File, ArchiveError> {
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    ensure_private(&file)?;
    Ok(file)
}

fn ensure_private(file: &File) -> Result<(), ArchiveError> {
    use std::os::unix::fs::PermissionsExt;
    let mode = file.metadata()?.permissions().mode();
    if mode & 0o077 != 0 {
        return Err(ArchiveError::Invalid(format!(
            "archive file permissions are too permissive ({:04o}); restrict to 0600",
            mode & 0o777
        )));
    }
    Ok(())
}

fn lock_file(path: &Path) -> Result<File, ArchiveError> {
    use std::os::unix::fs::OpenOptionsExt;
    let mut name = path.as_os_str().to_os_string();
    name.push(".lock");
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .mode(0o600)
        .open(PathBuf::from(name))?;
    ensure_private(&file)?;
    Ok(file)
}
#[cfg(test)]
mod permissions_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn creates_private_archive_and_lock_and_rejects_permissive_existing_archive() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        let archive = EventArchive::open(&path).unwrap();
        let lock_path = dir.path().join("events.jsonl.lock");
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            std::fs::metadata(&lock_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        drop(archive);

        let file = OpenOptions::new().write(true).open(&path).unwrap();
        file.set_permissions(std::fs::Permissions::from_mode(0o644))
            .unwrap();
        assert!(
            matches!(EventArchive::open(&path), Err(ArchiveError::Invalid(message)) if message.contains("too permissive"))
        );
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o644
        );
    }
}

struct FileLock(File);
impl FileLock {
    fn lock(file: &File) -> Result<Self, ArchiveError> {
        use std::os::fd::AsRawFd;
        // POSIX advisory lock on a stable sidecar inode coordinates processes.
        if unsafe { flock(file.as_raw_fd(), LOCK_EX) } == -1 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(Self(file.try_clone()?))
    }
}
const LOCK_EX: i32 = 2;
const LOCK_UN: i32 = 8;
unsafe extern "C" {
    fn flock(fd: i32, operation: i32) -> i32;
}
impl Drop for FileLock {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        unsafe {
            flock(self.0.as_raw_fd(), LOCK_UN);
        }
    }
}

#[cfg(test)]
fn reload(file: &mut File, repair_tail: bool) -> Result<State, ArchiveError> {
    let mut state = State::default();
    replay_files(std::iter::once(&mut *file), &mut state, repair_tail)?;
    file.seek(SeekFrom::End(0))?;
    Ok(state)
}

fn replay_files<'a>(
    files: impl IntoIterator<Item = &'a mut File>,
    state: &mut State,
    repair_tail: bool,
) -> Result<(), ArchiveError> {
    for file in files {
        file.seek(SeekFrom::Start(0))?;
        let mut reader = BufReader::new(file.try_clone()?);
        let mut valid_end = 0u64;
        loop {
            let mut line = Vec::new();
            let n = reader.read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            if line.last() != Some(&b'\n') {
                if !repair_tail {
                    return Err(ArchiveError::Invalid("torn archive record".into()));
                }
                break;
            }
            let record: Record = serde_json::from_slice(&line[..line.len() - 1])
                .map_err(|e| ArchiveError::Invalid(e.to_string()))?;
            match record {
                Record::SourceBinding {
                    version,
                    namespace,
                    source_id,
                    collection,
                } if version == ARCHIVE_VERSION => {
                    let key = (namespace, source_id);
                    if state
                        .sources
                        .get(&key)
                        .is_some_and(|owner| owner != &collection)
                    {
                        return Err(ArchiveError::Invalid(
                            "conflicting source collection bindings".into(),
                        ));
                    }
                    state.sources.insert(key, collection);
                }
                Record::Event {
                    version,
                    event,
                    payload_hash: stored,
                } if version == ARCHIVE_VERSION && event.schema_version == 1 => {
                    if event.scope.kind == crate::contracts::ScopeKind::Collection {
                        if let Some(collection) = event
                            .scope
                            .extensions
                            .get("id")
                            .and_then(serde_json::Value::as_str)
                        {
                            let key = (event.namespace.clone(), event.source_id.clone());
                            if state
                                .sources
                                .get(&key)
                                .is_some_and(|owner| owner != collection)
                            {
                                return Err(ArchiveError::Invalid(
                                    "conflicting source collection bindings".into(),
                                ));
                            }
                            state.sources.insert(key, collection.into());
                        }
                    }
                    let key = (
                        event.namespace.clone(),
                        event.source_id.clone(),
                        event.event_id.clone(),
                        event.revision,
                    );
                    let hash = payload_hash(&event)?;
                    if stored != hash {
                        return Err(ArchiveError::Invalid("event payload hash mismatch".into()));
                    }
                    if state.tombstones.contains(&key) {
                        state.cleanup_needed = true;
                    }
                    if state
                        .suppressed
                        .contains(&(key.0.clone(), key.1.clone(), key.2.clone()))
                    {
                        state.cleanup_needed = true;
                    }
                    if !state.tombstones.contains(&key) {
                        if let Some(old) = state.events.insert(key.clone(), hash.clone()) {
                            if old != hash {
                                return Err(ArchiveError::Conflict);
                            }
                        }
                        state.records.insert(key, event);
                    }
                }
                Record::Suppression {
                    version,
                    namespace,
                    source_id,
                    event_id,
                } if version == ARCHIVE_VERSION => {
                    let identity = (namespace, source_id, event_id);
                    if state.records.keys().any(|(ns, source, id, _)| {
                        (ns, source, id) == (&identity.0, &identity.1, &identity.2)
                    }) {
                        state.cleanup_needed = true;
                    }
                    state.suppressed.insert(identity);
                }
                Record::Tombstone {
                    version,
                    namespace,
                    source_id,
                    event_id,
                    revision,
                } if version == ARCHIVE_VERSION => {
                    let key = (namespace, source_id, event_id, revision);
                    if state.records.contains_key(&key) {
                        state.cleanup_needed = true;
                    }
                    state.tombstones.insert(key.clone());
                    state.events.remove(&key);
                    state.records.remove(&key);
                }
                _ => {
                    return Err(ArchiveError::Invalid(
                        "unsupported record version or schema".into(),
                    ))
                }
            }
            valid_end += n as u64;
        }
        if repair_tail && valid_end < file.metadata()?.len() {
            file.set_len(valid_end)?;
            file.sync_all()?;
        }
    }
    Ok(())
}

fn append_record(file: &mut File, record: &Record) -> Result<(), ArchiveError> {
    let bytes = serde_json::to_vec(record).map_err(|e| ArchiveError::Invalid(e.to_string()))?;
    file.seek(SeekFrom::End(0))?;
    #[cfg(test)]
    if matches!(record, Record::Event { .. }) && FAIL_EVENT_WRITE.with(|fail| fail.get()) {
        file.write_all(&bytes[..bytes.len() / 2])?;
        return Err(
            std::io::Error::from_raw_os_error(rustix::io::Errno::NOSPC.raw_os_error()).into(),
        );
    }
    file.write_all(&bytes)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    Ok(())
}
fn rewrite(file: &mut File, path: &Path, state: &State) -> Result<(), ArchiveError> {
    use std::os::unix::fs::OpenOptionsExt;
    let temp_path = rewrite_path(path);
    let mut temp = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(&temp_path)?;
    let result = (|| {
        for ((namespace, source_id), collection) in &state.sources {
            write_record(
                &mut temp,
                &Record::SourceBinding {
                    version: ARCHIVE_VERSION,
                    namespace: namespace.clone(),
                    source_id: source_id.clone(),
                    collection: collection.clone(),
                },
            )?;
        }
        for (key, event) in &state.records {
            if state.tombstones.contains(key)
                || state
                    .suppressed
                    .contains(&(key.0.clone(), key.1.clone(), key.2.clone()))
            {
                continue;
            }
            let hash = state
                .events
                .get(key)
                .ok_or_else(|| ArchiveError::Invalid("missing event hash during rewrite".into()))?;
            write_record(
                &mut temp,
                &Record::Event {
                    version: ARCHIVE_VERSION,
                    event: event.clone(),
                    payload_hash: hash.clone(),
                },
            )?;
        }
        for (namespace, source_id, event_id) in &state.suppressed {
            write_record(
                &mut temp,
                &Record::Suppression {
                    version: ARCHIVE_VERSION,
                    namespace: namespace.clone(),
                    source_id: source_id.clone(),
                    event_id: event_id.clone(),
                },
            )?;
        }
        for (namespace, source_id, event_id, revision) in &state.tombstones {
            write_record(
                &mut temp,
                &Record::Tombstone {
                    version: ARCHIVE_VERSION,
                    namespace: namespace.clone(),
                    source_id: source_id.clone(),
                    event_id: event_id.clone(),
                    revision: *revision,
                },
            )?;
        }
        temp.sync_all()?;
        std::fs::rename(&temp_path, path)?;
        if let Some(parent) = path.parent() {
            File::open(parent)?.sync_all()?;
        }
        *file = OpenOptions::new().read(true).write(true).open(path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp_path);
    }
    result
}

fn rewrite_path(path: &Path) -> PathBuf {
    use std::os::unix::ffi::OsStringExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut name = path.as_os_str().as_encoded_bytes().to_vec();
    name.extend_from_slice(
        format!(
            ".rewrite-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )
        .as_bytes(),
    );
    PathBuf::from(std::ffi::OsString::from_vec(name))
}

fn cleanup_rewrite_files(path: &Path) -> Result<(), ArchiveError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .ok_or_else(|| ArchiveError::Invalid("archive path has no filename".into()))?
        .to_string_lossy();
    let prefix = format!("{name}.rewrite-");
    for entry in std::fs::read_dir(parent)? {
        let entry = entry?;
        if let Some(suffix) = entry.file_name().to_string_lossy().strip_prefix(&prefix) {
            let mut parts = suffix.split('-');
            if parts
                .next()
                .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                && parts
                    .next()
                    .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                && parts.next().is_none()
            {
                std::fs::remove_file(entry.path())?;
            }
        }
    }
    File::open(parent)?.sync_all()?;
    Ok(())
}

fn cleanup_tombstones(file: &mut File, path: &Path, state: &State) -> Result<(), ArchiveError> {
    if state.tombstones.is_empty() && state.suppressed.is_empty() {
        return Ok(());
    }
    let mut cleaned = State {
        events: state.events.clone(),
        records: state.records.clone(),
        suppressed: state.suppressed.clone(),
        tombstones: state.tombstones.clone(),
        sources: state.sources.clone(),
        cleanup_needed: false,
    };
    let previous = cleaned.records.len();
    cleaned.records.retain(|(ns, source, id, _), _| {
        !cleaned
            .suppressed
            .contains(&(ns.clone(), source.clone(), id.clone()))
    });
    cleaned
        .events
        .retain(|key, _| cleaned.records.contains_key(key));
    if previous != cleaned.records.len() || state.cleanup_needed {
        rewrite(file, path, &cleaned)?;
        consolidate_segments(path)?;
    }
    Ok(())
}
fn consolidate_segments(path: &Path) -> Result<(), ArchiveError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let manifest = read_manifest(path)?;
    let segments = manifest
        .as_ref()
        .map(|m| manifest_segments(path, m))
        .transpose()?
        .unwrap_or(segment_paths(path)?);
    write_manifest_state(path, &segments, ManifestState::Consolidating)?;
    for segment in segments {
        std::fs::remove_file(segment)?;
    }
    File::open(parent)?.sync_all()?;
    write_manifest(path, &[])?;
    Ok(())
}

// Tombstones remain in the archive as content-free retry barriers after payload removal.

fn write_record(file: &mut File, record: &Record) -> Result<(), ArchiveError> {
    let bytes = serde_json::to_vec(record).map_err(|e| ArchiveError::Invalid(e.to_string()))?;
    file.write_all(&bytes)?;
    file.write_all(b"\n")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    fn event(id: &str, revision: u64, title: &str) -> EventV1 {
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
        value["namespace"] = "test".into();
        value["source_id"] = "minutes-2026-09-14".into();
        value["event_id"] = id.into();
        value["revision"] = revision.into();
        value["title"] = title.into();
        value["scope"]["id"] = "test".into();
        serde_json::from_value(value).unwrap()
    }
    fn archive() -> (tempfile::TempDir, EventArchive) {
        let dir = tempfile::tempdir().unwrap();
        let a = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        (dir, a)
    }

    #[test]
    fn scoped_exact_read_checks_binding_revision_and_suppression() {
        let (_dir, archive) = archive();
        archive.append(event("item", 1, "retained")).unwrap();
        assert!(archive
            .get_scoped("test", "test", "minutes-2026-09-14", "item", 1)
            .unwrap()
            .is_some());
        assert!(archive
            .get_scoped("other", "test", "minutes-2026-09-14", "item", 1)
            .unwrap()
            .is_none());
        assert!(archive
            .get_scoped("test", "test", "minutes-2026-09-14", "item", 2)
            .unwrap()
            .is_none());
        archive
            .erase_event_scoped("test", "test", "minutes-2026-09-14", "item")
            .unwrap();
        assert!(archive
            .get_scoped("test", "test", "minutes-2026-09-14", "item", 1)
            .unwrap()
            .is_none());
    }

    #[test]
    fn durable_source_binding_survives_interrupted_append() {
        let (dir, archive) = archive();
        let original = event("first", 1, "data");
        FAIL_AFTER_CONTROL_APPEND.with(|flag| flag.set(true));
        assert!(archive.append(original.clone()).is_err());
        FAIL_AFTER_CONTROL_APPEND.with(|flag| flag.set(false));
        drop(archive);
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let mut foreign = original.clone();
        foreign
            .scope
            .extensions
            .insert("id".into(), "foreign".into());
        assert!(archive.append(foreign).is_err());
        assert_eq!(archive.append(original.clone()).unwrap(), Outcome::Appended);
        assert_eq!(archive.append(original).unwrap(), Outcome::Duplicate);
    }

    #[test]
    fn disk_full_during_append_does_not_acknowledge_or_lose_committed_evidence() {
        let (dir, archive) = archive();
        archive.append(event("first", 1, "committed")).unwrap();
        let second = event("second", 1, "retryable");
        FAIL_EVENT_WRITE.with(|flag| flag.set(true));
        let interrupted = archive.append_with_receipt(second.clone());
        FAIL_EVENT_WRITE.with(|flag| flag.set(false));
        assert!(
            matches!(interrupted, Err(ArchiveError::Io(error)) if error.raw_os_error() == Some(rustix::io::Errno::NOSPC.raw_os_error()))
        );
        drop(archive);
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let get = |id| {
            archive
                .get_scoped("test", "test", "minutes-2026-09-14", id, 1)
                .unwrap()
        };
        assert!(get("first").is_some());
        assert!(get("second").is_none());
        let (outcome, receipt) = archive.append_with_receipt(second.clone()).unwrap();
        assert_eq!(outcome, Outcome::Appended);
        assert!(receipt.is_some());
        assert!(get("second").is_some());
        assert_eq!(archive.append(second).unwrap(), Outcome::Duplicate);
    }

    #[test]
    fn durable_suppression_survives_interrupted_archive_write() {
        let (dir, archive) = archive();
        let original = event("first", 1, "data");
        archive.append(original.clone()).unwrap();
        FAIL_AFTER_CONTROL_APPEND.with(|flag| flag.set(true));
        assert!(archive
            .suppress("test", "minutes-2026-09-14", "first")
            .is_err());
        FAIL_AFTER_CONTROL_APPEND.with(|flag| flag.set(false));
        drop(archive);
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        assert!(archive
            .get("test", "minutes-2026-09-14", "first", 1)
            .unwrap()
            .is_none());
        assert_eq!(archive.append(original).unwrap(), Outcome::Suppressed);
    }

    #[test]
    fn legacy_manifest_rejects_unversioned_segment_hashes() {
        let (dir, archive) = archive();
        archive.append(event("durable", 1, "retained")).unwrap();
        let path = dir.path().join("events.jsonl");
        drop(archive);
        let segment = segment_path_for_test(&path, 1);
        std::fs::rename(&path, &segment).unwrap();
        open_private(&path).unwrap();
        let name = segment.file_name().unwrap().to_str().unwrap();
        let manifest = serde_json::json!({"version":1,"state":"ready","segments":[name],"segment_sha256":["0".repeat(64)]});
        std::fs::write(manifest_path(&path), serde_json::to_vec(&manifest).unwrap()).unwrap();
        let before = std::fs::read(&segment).unwrap();
        assert!(EventArchive::open(&path).is_err());
        assert_eq!(std::fs::read(&segment).unwrap(), before);
    }

    #[test]
    fn legacy_ready_segments_are_checked_after_successful_baseline() {
        let (dir, archive) = archive();
        archive.append(event("durable", 1, "retained")).unwrap();
        let path = dir.path().join("events.jsonl");
        drop(archive);
        let segment = segment_path_for_test(&path, 1);
        std::fs::rename(&path, &segment).unwrap();
        open_private(&path).unwrap();
        let name = segment.file_name().unwrap().to_str().unwrap();
        std::fs::write(
            manifest_path(&path),
            serde_json::json!({"version":1,"state":"ready","segments":[name]}).to_string(),
        )
        .unwrap();
        drop(EventArchive::open(&path).unwrap());
        assert_eq!(read_manifest(&path).unwrap().unwrap().version, 3);
        std::fs::write(&segment, b"").unwrap();
        assert!(
            matches!(EventArchive::open(&path), Err(ArchiveError::Invalid(message)) if message.contains("digest mismatch"))
        );
    }

    #[test]
    fn corrupt_prior_segment_blocks_rotation_before_active_rename() {
        let (dir, archive) = archive();
        archive.append(event("one", 1, "first")).unwrap();
        let path = dir.path().join("events.jsonl");
        drop(archive);
        let first = segment_path_for_test(&path, 1);
        std::fs::rename(&path, &first).unwrap();
        open_private(&path).unwrap();
        write_manifest(&path, std::slice::from_ref(&first)).unwrap();
        let target = segment_path_for_test(&path, 2);
        open_private(&active_new_path(&path)).unwrap();
        write_manifest_state(
            &path,
            &[first.clone(), target.clone()],
            ManifestState::Rotating,
        )
        .unwrap();
        std::fs::write(&first, b"").unwrap();
        assert!(EventArchive::open(&path).is_err());
        assert!(path.exists());
        assert!(!target.exists());
        assert!(active_new_path(&path).exists());
    }

    #[test]
    fn rotation_rejects_unmanifested_segment_before_renaming_active() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        let archive = EventArchive::open(&path).unwrap();
        archive.append(event("durable", 1, "retained")).unwrap();
        drop(archive);
        let target = segment_path_for_test(&path, 1);
        let unexpected = segment_path_for_test(&path, 2);
        open_private(&unexpected).unwrap();
        let transition = active_new_path(&path);
        open_private(&transition).unwrap();
        write_manifest_state(
            &path,
            std::slice::from_ref(&target),
            ManifestState::Rotating,
        )
        .unwrap();
        let before = std::fs::read(&path).unwrap();
        assert!(EventArchive::open(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert!(!target.exists());
        assert!(unexpected.exists());
        assert!(transition.exists());
    }

    #[test]
    fn checksummed_consolidation_recovers_after_partial_segment_deletion() {
        for removed in 0..=2 {
            let (dir, archive) = archive();
            let first_event = event("first", 1, "retained first");
            let second_event = event("second", 1, "retained second");
            archive.append(first_event.clone()).unwrap();
            let path = dir.path().join("events.jsonl");
            drop(archive);
            let first = segment_path_for_test(&path, 1);
            let second = segment_path_for_test(&path, 2);
            std::fs::rename(&path, &first).unwrap();
            open_private(&path).unwrap();
            write_manifest(&path, std::slice::from_ref(&first)).unwrap();
            let archive = EventArchive::open(&path).unwrap();
            archive.append(second_event.clone()).unwrap();
            drop(archive);
            std::fs::rename(&path, &second).unwrap();
            open_private(&path).unwrap();
            write_manifest(&path, &[first.clone(), second.clone()]).unwrap();
            let mut active = open_existing_private(&path).unwrap();
            let state = reload_archive(&mut active, &path, false).unwrap();
            rewrite(&mut active, &path, &state).unwrap();
            write_manifest_state(
                &path,
                &[first.clone(), second.clone()],
                ManifestState::Consolidating,
            )
            .unwrap();
            if removed >= 1 {
                std::fs::remove_file(&first).unwrap();
            }
            if removed >= 2 {
                std::fs::remove_file(&second).unwrap();
            }
            let reopened = EventArchive::open(&path).unwrap();
            assert_eq!(reopened.append(first_event).unwrap(), Outcome::Duplicate);
            assert_eq!(reopened.append(second_event).unwrap(), Outcome::Duplicate);
            assert!(!first.exists());
            assert!(!second.exists());
        }
    }

    #[test]
    fn checksummed_rotation_recovers_each_published_rename_stage() {
        for stage in 0..3 {
            let (dir, archive) = archive();
            let item = event("durable", 1, "retained");
            archive.append(item.clone()).unwrap();
            let path = dir.path().join("events.jsonl");
            drop(archive);
            let target = segment_path_for_test(&path, 1);
            let transition = active_new_path(&path);
            open_private(&transition).unwrap().sync_all().unwrap();
            write_manifest_state(
                &path,
                std::slice::from_ref(&target),
                ManifestState::Rotating,
            )
            .unwrap();
            if stage >= 1 {
                std::fs::rename(&path, &target).unwrap();
            }
            if stage >= 2 {
                std::fs::rename(&transition, &path).unwrap();
            }
            let reopened = EventArchive::open(&path).unwrap();
            assert_eq!(reopened.append(item).unwrap(), Outcome::Duplicate);
            assert_eq!(
                reopened.append(event("new", 1, "next")).unwrap(),
                Outcome::Appended
            );
            assert!(reopened
                .get("test", "minutes-2026-09-14", "durable", 1)
                .unwrap()
                .is_some());
        }
    }

    #[test]
    fn corrupted_rotation_target_stops_before_transition_promotion() {
        let (dir, archive) = archive();
        archive.append(event("durable", 1, "retained")).unwrap();
        let path = dir.path().join("events.jsonl");
        drop(archive);
        let target = segment_path_for_test(&path, 1);
        let transition = active_new_path(&path);
        open_private(&transition).unwrap().sync_all().unwrap();
        write_manifest_state(
            &path,
            std::slice::from_ref(&target),
            ManifestState::Rotating,
        )
        .unwrap();
        std::fs::rename(&path, &target).unwrap();
        std::fs::write(&target, b"").unwrap();
        assert!(
            matches!(EventArchive::open(&path), Err(ArchiveError::Invalid(message)) if message.contains("digest mismatch"))
        );
        assert!(!path.exists());
        assert!(transition.exists());
    }

    #[test]
    fn ambiguous_rotation_preserves_all_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        let archive = EventArchive::open(&path).unwrap();
        archive.append(event("durable", 1, "retained")).unwrap();
        drop(archive);
        let segment = segment_path_for_test(&path, 1);
        std::fs::copy(&path, &segment).unwrap();
        let transition = active_new_path(&path);
        open_private(&transition).unwrap().sync_all().unwrap();
        write_manifest_state(
            &path,
            std::slice::from_ref(&segment),
            ManifestState::Rotating,
        )
        .unwrap();
        let active_before = std::fs::read(&path).unwrap();
        let segment_before = std::fs::read(&segment).unwrap();
        assert!(EventArchive::open(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), active_before);
        assert_eq!(std::fs::read(&segment).unwrap(), segment_before);
        assert!(transition.exists());
    }

    #[test]
    fn nonempty_rotation_transition_is_never_discarded() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        drop(EventArchive::open(&path).unwrap());
        let transition = active_new_path(&path);
        let mut file = open_private(&transition).unwrap();
        file.write_all(b"unexpected retained data").unwrap();
        file.sync_all().unwrap();
        assert!(EventArchive::open(&path).is_err());
        assert_eq!(
            std::fs::read(&transition).unwrap(),
            b"unexpected retained data"
        );
    }

    #[test]
    fn consolidation_detects_replacement_loss_after_segment_removal() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        let archive = EventArchive::open(&path).unwrap();
        archive.append(event("durable", 1, "retained")).unwrap();
        drop(archive);
        let segment = segment_path_for_test(&path, 1);
        std::fs::copy(&path, &segment).unwrap();
        write_manifest_state(
            &path,
            std::slice::from_ref(&segment),
            ManifestState::Consolidating,
        )
        .unwrap();
        std::fs::remove_file(&segment).unwrap();
        std::fs::write(&path, b"").unwrap();
        assert!(EventArchive::open(&path).is_err());
        assert!(manifest_path(&path).exists());
    }

    #[test]
    fn legacy_consolidation_with_missing_segment_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        let archive = EventArchive::open(&path).unwrap();
        archive.append(event("durable", 1, "retained")).unwrap();
        drop(archive);
        let segment = segment_path_for_test(&path, 1);
        let name = segment.file_name().unwrap().to_str().unwrap();
        let manifest =
            serde_json::json!({"version": 1, "state": "consolidating", "segments": [name]});
        std::fs::write(manifest_path(&path), serde_json::to_vec(&manifest).unwrap()).unwrap();
        std::fs::write(&path, b"").unwrap();
        assert!(
            matches!(EventArchive::open(&path), Err(ArchiveError::Invalid(message)) if message.contains("legacy consolidation"))
        );
    }

    #[test]
    fn consolidation_manifest_requires_valid_replacement_digest() {
        for digest in [None, Some("invalid")] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("events.jsonl");
            drop(EventArchive::open(&path).unwrap());
            let manifest = serde_json::json!({"version": 2, "state": "consolidating", "segments": [], "replacement_sha256": digest});
            std::fs::write(manifest_path(&path), serde_json::to_vec(&manifest).unwrap()).unwrap();
            assert!(EventArchive::open(&path).is_err());
        }
    }

    #[test]
    fn scoped_callback_blocks_concurrent_scoped_erasure() {
        let (dir, archive) = archive();
        archive
            .append(event_in_collection("locked", "one"))
            .unwrap();
        let eraser = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            archive
                .with_scoped_event("one", "test", "minutes-2026-09-14", "locked", 1, |event| {
                    assert!(event.is_some());
                    entered_tx.send(()).unwrap();
                    release_rx
                        .recv_timeout(std::time::Duration::from_secs(5))
                        .unwrap();
                    Ok(())
                })
                .unwrap();
        });
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
        let writer = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            done_tx
                .send(eraser.erase_event_scoped("one", "test", "minutes-2026-09-14", "locked"))
                .unwrap();
        });
        started_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
        assert!(matches!(
            done_rx.recv_timeout(std::time::Duration::from_millis(100)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ));
        release_tx.send(()).unwrap();
        assert!(done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap()
            .unwrap());
        reader.join().unwrap();
        writer.join().unwrap();
    }

    #[test]
    fn discovery_snapshot_blocks_erase_until_released() {
        let (dir, archive) = archive();
        archive
            .append(event_in_collection("snapshot-lock", "one"))
            .unwrap();
        let path = dir.path().join("events.jsonl");
        let eraser = EventArchive::open(&path).unwrap();
        let (snapshot_started_tx, snapshot_started_rx) = std::sync::mpsc::channel();
        let (release_snapshot_tx, release_snapshot_rx) = std::sync::mpsc::channel();
        let (erase_started_tx, erase_started_rx) = std::sync::mpsc::channel();
        let (erase_done_tx, erase_done_rx) = std::sync::mpsc::channel();

        let snapshot_thread = std::thread::spawn(move || {
            archive
                .with_discovery_snapshot("one", |_| {
                    snapshot_started_tx.send(()).unwrap();
                    release_snapshot_rx
                        .recv_timeout(std::time::Duration::from_secs(5))
                        .expect("snapshot release timed out");
                    Ok(false)
                })
                .unwrap();
        });
        snapshot_started_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("snapshot did not start");

        let erase_thread = std::thread::spawn(move || {
            erase_started_tx.send(()).unwrap();
            let result = eraser.erase_event("test", "minutes-2026-09-14", "snapshot-lock");
            erase_done_tx.send(result.is_ok()).unwrap();
        });
        erase_started_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("erase thread did not start");
        assert!(
            matches!(
                erase_done_rx.recv_timeout(std::time::Duration::from_millis(100)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ),
            "erase completed while the discovery snapshot was held"
        );

        release_snapshot_tx.send(()).unwrap();
        assert!(erase_done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("erase did not complete after snapshot release"));
        snapshot_thread.join().unwrap();
        erase_thread.join().unwrap();
        assert!(EventArchive::open(&path)
            .unwrap()
            .get("test", "minutes-2026-09-14", "snapshot-lock", 1)
            .unwrap()
            .is_none());
    }

    #[test]
    fn receipt_survives_restart_and_is_not_issued_for_suppression() {
        let (dir, archive) = archive();
        let item = event("receipt", 1, "payload");
        let (outcome, receipt) = archive.append_with_receipt(item.clone()).unwrap();
        assert_eq!(outcome, Outcome::Appended);
        let receipt = receipt.unwrap();
        drop(archive);
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        assert_eq!(
            archive.append_with_receipt(item.clone()).unwrap(),
            (Outcome::Duplicate, Some(receipt))
        );
        assert!(matches!(
            archive.append_with_receipt(event("receipt", 1, "different")),
            Err(ArchiveError::Conflict)
        ));
        archive
            .erase_event("test", "minutes-2026-09-14", "receipt")
            .unwrap();
        assert_eq!(
            archive.append_with_receipt(item).unwrap(),
            (Outcome::Suppressed, None)
        );
    }
    #[test]
    fn torn_final_record_preserves_acknowledged_receipt_across_reopens() {
        let (_dir, archive) = archive();
        let path = archive.path.clone();
        let acknowledged = event("acknowledged", 1, "durable payload");
        let (_, receipt) = archive.append_with_receipt(acknowledged.clone()).unwrap();
        let receipt = receipt.unwrap();
        drop(archive);

        OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"{\"record\":\"event\",\"payload_hash\":")
            .unwrap();

        let recovered = EventArchive::open(&path).unwrap();
        assert_eq!(
            recovered.event_for_receipt(&receipt).unwrap(),
            Some(acknowledged.clone())
        );
        assert_eq!(
            recovered.append_with_receipt(acknowledged.clone()).unwrap(),
            (Outcome::Duplicate, Some(receipt.clone()))
        );
        let subsequent = event("subsequent", 1, "after recovery");
        assert_eq!(
            recovered.append(subsequent.clone()).unwrap(),
            Outcome::Appended
        );
        drop(recovered);

        let reopened = EventArchive::open(&path).unwrap();
        assert_eq!(
            reopened.event_for_receipt(&receipt).unwrap(),
            Some(acknowledged)
        );
        assert_eq!(
            reopened
                .get("test", "minutes-2026-09-14", "subsequent", 1)
                .unwrap(),
            Some(subsequent)
        );
    }

    #[test]
    fn flushed_unacknowledged_record_retries_with_stable_receipt_after_restart() {
        let (dir, archive) = archive();
        let item = event("lost-ack", 1, "durable evidence");
        let path = archive.path.clone();
        let record = Record::Event {
            version: ARCHIVE_VERSION,
            payload_hash: payload_hash(&item).unwrap(),
            event: item.clone(),
        };
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        write_record(&mut file, &record).unwrap();
        file.sync_all().unwrap();
        drop(file);
        drop(archive);
        let recovered = EventArchive::open(&path).unwrap();
        let (outcome, receipt) = recovered.append_with_receipt(item.clone()).unwrap();
        assert_eq!(outcome, Outcome::Duplicate);
        let receipt = receipt.unwrap();
        assert_eq!(recovered.event_for_receipt(&receipt).unwrap(), Some(item));
        drop(recovered);
        let reopened = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        assert!(reopened.event_for_receipt(&receipt).unwrap().is_some());
    }

    #[test]
    fn missing_or_torn_control_ledger_fails_closed() {
        let (dir, archive) = archive();
        let path = dir.path().join("events.jsonl");
        let ledger = ledger_path(&path);
        archive.append(event("a", 1, "retained")).unwrap();
        drop(archive);
        let saved = std::fs::read(&ledger).unwrap();
        std::fs::remove_file(&ledger).unwrap();
        assert!(EventArchive::open(&path).is_err());
        std::fs::write(&ledger, &saved).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&ledger, std::fs::Permissions::from_mode(0o600)).unwrap();
        let mut file = OpenOptions::new().append(true).open(&ledger).unwrap();
        file.write_all(b"{\"record\":").unwrap();
        file.sync_all().unwrap();
        drop(file);
        assert!(EventArchive::open(&path).is_err());
        assert!(std::fs::read(&ledger).unwrap().ends_with(b"{\"record\":"));
    }

    #[test]
    fn consolidation_preserves_segment_when_replacement_loses_complete_records() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        let archive = EventArchive::open(&path).unwrap();
        archive
            .append(event("durable", 1, "retained evidence"))
            .unwrap();
        drop(archive);
        let segment = segment_path_for_test(&path, 1);
        std::fs::rename(&path, &segment).unwrap();
        open_private(&path).unwrap().sync_all().unwrap();
        write_manifest_state(
            &path,
            std::slice::from_ref(&segment),
            ManifestState::Consolidating,
        )
        .unwrap();
        let before = std::fs::read(&segment).unwrap();
        assert!(EventArchive::open(&path).is_err());
        assert_eq!(std::fs::read(&segment).unwrap(), before);
    }

    #[test]
    fn consolidation_rejects_untrusted_deletion_and_changed_original() {
        for changed in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("events.jsonl");
            let archive = EventArchive::open(&path).unwrap();
            let original = event("durable", 1, "retained");
            archive.append(original.clone()).unwrap();
            drop(archive);
            let segment = segment_path_for_test(&path, 1);
            std::fs::rename(&path, &segment).unwrap();
            let mut replacement = open_private(&path).unwrap();
            if changed {
                let mut altered = original.clone();
                altered.times.ingested_at = "different".into();
                write_record(
                    &mut replacement,
                    &Record::Event {
                        version: ARCHIVE_VERSION,
                        payload_hash: payload_hash(&altered).unwrap(),
                        event: altered,
                    },
                )
                .unwrap();
            } else {
                write_record(
                    &mut replacement,
                    &Record::Suppression {
                        version: ARCHIVE_VERSION,
                        namespace: original.namespace,
                        source_id: original.source_id,
                        event_id: original.event_id,
                    },
                )
                .unwrap();
            }
            drop(replacement);
            write_manifest_state(
                &path,
                std::slice::from_ref(&segment),
                ManifestState::Consolidating,
            )
            .unwrap();
            assert!(EventArchive::open(&path).is_err());
            assert!(segment.exists());
        }
    }

    #[test]
    fn consolidation_rejects_missing_archive_deletion_barrier() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        let archive = EventArchive::open(&path).unwrap();
        archive.append(event("durable", 1, "retained")).unwrap();
        let mut file = open_existing_private(&path).unwrap();
        append_record(
            &mut file,
            &Record::Tombstone {
                version: ARCHIVE_VERSION,
                namespace: "test".into(),
                source_id: "minutes-2026-09-14".into(),
                event_id: "durable".into(),
                revision: 1,
            },
        )
        .unwrap();
        drop(file);
        drop(archive);
        let segment = segment_path_for_test(&path, 1);
        std::fs::rename(&path, &segment).unwrap();
        open_private(&path).unwrap().sync_all().unwrap();
        write_manifest_state(
            &path,
            std::slice::from_ref(&segment),
            ManifestState::Consolidating,
        )
        .unwrap();
        assert!(EventArchive::open(&path).is_err());
        assert!(segment.exists());
    }

    #[test]
    fn consolidation_allows_removal_of_ledger_suppressed_events() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        let archive = EventArchive::open(&path).unwrap();
        archive
            .append(event("erased", 1, "secret evidence"))
            .unwrap();
        archive
            .suppress("test", "minutes-2026-09-14", "erased")
            .unwrap();
        drop(archive);
        let segment = segment_path_for_test(&path, 1);
        std::fs::rename(&path, &segment).unwrap();
        open_private(&path).unwrap().sync_all().unwrap();
        write_manifest_state(
            &path,
            std::slice::from_ref(&segment),
            ManifestState::Consolidating,
        )
        .unwrap();
        let reopened = EventArchive::open(&path).unwrap();
        assert!(reopened
            .get("test", "minutes-2026-09-14", "erased", 1)
            .unwrap()
            .is_none());
        assert!(!segment.exists());
        assert_eq!(
            reopened
                .append(event("erased", 1, "secret evidence"))
                .unwrap(),
            Outcome::Suppressed
        );
    }

    #[test]
    fn consolidation_rejects_invalid_replacement_before_removing_segments() {
        for replacement in [b"{\"record\":\"event\"}".as_slice(), b"{\"record\":\n"] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("events.jsonl");
            let archive = EventArchive::open(&path).unwrap();
            archive
                .append(event("durable", 1, "sealed payload"))
                .unwrap();
            drop(archive);
            let segment = segment_path_for_test(&path, 1);
            std::fs::rename(&path, &segment).unwrap();
            open_private(&path).unwrap().write_all(replacement).unwrap();
            write_manifest_state(
                &path,
                std::slice::from_ref(&segment),
                ManifestState::Consolidating,
            )
            .unwrap();
            let before = std::fs::read(&segment).unwrap();
            assert!(EventArchive::open(&path).is_err());
            assert_eq!(std::fs::read(&segment).unwrap(), before);
        }
    }

    #[test]
    fn missing_active_archive_fails_closed_when_ledger_exists() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        EventArchive::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(EventArchive::open(&path).is_err());
    }
    fn segment_path_for_test(path: &Path, index: u64) -> PathBuf {
        let (_, prefix) = segment_prefix(path).unwrap();
        path.parent().unwrap().join(format!("{prefix}{index:020}"))
    }

    #[test]
    fn sealed_segment_replays_before_active_and_recovers_missing_active() {
        let (dir, archive) = archive();
        archive
            .append(event("first", 1, "sealed-before-active"))
            .unwrap();
        let path = archive.path.clone();
        drop(archive);
        let segment = segment_path_for_test(&path, 1);
        open_private(&active_new_path(&path))
            .unwrap()
            .sync_all()
            .unwrap();
        write_manifest_state(
            &path,
            std::slice::from_ref(&segment),
            ManifestState::Rotating,
        )
        .unwrap();
        std::fs::rename(&path, &segment).unwrap();
        let archive = EventArchive::open(&path).unwrap();
        archive
            .append(event("second", 1, "active-after-sealed"))
            .unwrap();
        assert!(archive
            .get("test", "minutes-2026-09-14", "first", 1)
            .unwrap()
            .is_some());
        assert!(archive
            .get("test", "minutes-2026-09-14", "second", 1)
            .unwrap()
            .is_some());
        drop(archive);
        assert!(EventArchive::open(&path)
            .unwrap()
            .get("test", "minutes-2026-09-14", "first", 1)
            .unwrap()
            .is_some());
        drop(dir);
    }

    #[test]
    fn manifest_detects_missing_segment_without_losing_active_records() {
        let (dir, archive) = archive();
        let path = archive.path.clone();
        let first = segment_path_for_test(&path, 1);
        std::fs::rename(&path, &first).unwrap();
        write_manifest(&path, std::slice::from_ref(&first)).unwrap();
        open_private(&path).unwrap().sync_all().unwrap();
        archive
            .append(event("active", 1, "active survives"))
            .unwrap();
        std::fs::remove_file(&first).unwrap();
        assert!(
            matches!(EventArchive::open(&path), Err(ArchiveError::Invalid(message)) if message.contains("segment listed in manifest is missing"))
        );
        assert!(std::fs::read_to_string(&path)
            .unwrap()
            .contains("active survives"));
        drop(dir);
    }

    #[test]
    fn consolidation_recovery_does_not_need_deleted_segments() {
        let (_dir, archive) = archive();
        let path = archive.path.clone();
        archive.append(event("keep", 1, "retained")).unwrap();
        let segment = segment_path_for_test(&path, 1);
        std::fs::rename(&path, &segment).unwrap();
        open_private(&path).unwrap().sync_all().unwrap();
        write_manifest(&path, std::slice::from_ref(&segment)).unwrap();
        let mut active = open_existing_private(&path).unwrap();
        let state = reload_archive(&mut active, &path, true).unwrap();
        rewrite(&mut active, &path, &state).unwrap();
        write_manifest(&path, &[]).unwrap();
        drop(active);
        std::fs::remove_file(segment).unwrap();
        let reopened = EventArchive::open(&path).unwrap();
        assert!(reopened
            .get("test", "minutes-2026-09-14", "keep", 1)
            .unwrap()
            .is_some());
    }

    #[test]
    fn manifest_rotation_recovers_intermediate_state_and_missing_active_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        open_private(&ledger_path(&path))
            .unwrap()
            .sync_all()
            .unwrap();
        let segment = segment_path_for_test(&path, 1);
        open_private(&segment).unwrap().sync_all().unwrap();
        std::fs::write(manifest_path(&path), serde_json::json!({"version":1,"state":"rotating","segments":[segment.file_name().unwrap().to_str().unwrap()]}).to_string()).unwrap();
        let active_new = active_new_path(&path);
        open_private(&active_new).unwrap().sync_all().unwrap();
        write_ready_marker(&path).unwrap();
        let recovered = EventArchive::open(&path).unwrap();
        drop(recovered);
        assert!(!active_new.exists());
        assert!(path.exists());
        std::fs::remove_file(&path).unwrap();
        assert!(EventArchive::open(&path).is_err());
    }

    #[test]
    fn missing_manifest_and_active_with_segments_fails_closed() {
        let (dir, archive) = archive();
        archive.append(event("kept", 1, "retained")).unwrap();
        let path = archive.path.clone();
        drop(archive);
        std::fs::remove_file(&path).unwrap();
        std::fs::write(segment_path_for_test(&path, 1), b"lost history\n").unwrap();
        assert!(EventArchive::open(&path).is_err());
        drop(dir);
    }

    #[test]
    fn duplicate_receipt_syncs_replayed_active_records() {
        let (dir, archive) = archive();
        let path = archive.path.clone();
        let item = event("synced", 1, "complete active record");
        let record = Record::Event {
            version: ARCHIVE_VERSION,
            payload_hash: payload_hash(&item).unwrap(),
            event: item.clone(),
        };
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        write_record(&mut file, &record).unwrap();
        drop(file);
        assert_eq!(
            archive.append_with_receipt(item).unwrap().0,
            Outcome::Duplicate
        );
        drop(archive);
        assert!(EventArchive::open(&path)
            .unwrap()
            .get("test", "minutes-2026-09-14", "synced", 1)
            .unwrap()
            .is_some());
        drop(dir);
    }

    #[test]
    fn erase_consolidates_every_segment_and_preserves_live_records() {
        let (dir, archive) = archive();
        let path = archive.path.clone();
        archive.append(event("secret", 1, "FIRSTSECRET")).unwrap();
        archive.append(event("keep", 1, "KEEPTHIS")).unwrap();
        let (_, prefix) = segment_prefix(&path).unwrap();
        let segment = path.parent().unwrap().join(format!("{prefix}{:020}", 1));
        std::fs::rename(&path, &segment).unwrap();
        open_private(&path).unwrap().sync_all().unwrap();
        write_manifest(&path, std::slice::from_ref(&segment)).unwrap();
        archive
            .erase_event("test", "minutes-2026-09-14", "secret")
            .unwrap();
        assert!(segment_paths(&path).unwrap().is_empty());
        let data = std::fs::read_to_string(&path).unwrap();
        assert!(!data.contains("FIRSTSECRET"));
        assert!(data.contains("KEEPTHIS"));
        drop(archive);
        let reopened = EventArchive::open(&path).unwrap();
        assert!(reopened
            .get("test", "minutes-2026-09-14", "keep", 1)
            .unwrap()
            .is_some());
        assert!(reopened
            .get("test", "minutes-2026-09-14", "secret", 1)
            .unwrap()
            .is_none());
        drop(dir);
    }

    #[test]
    fn torn_sealed_segment_and_missing_ledger_fail_closed() {
        let (dir, archive) = archive();
        let path = archive.path.clone();
        archive.append(event("secret", 1, "sealed")).unwrap();
        drop(archive);
        let segment = segment_path_for_test(&path, 1);
        std::fs::rename(&path, &segment).unwrap();
        OpenOptions::new()
            .append(true)
            .open(&segment)
            .unwrap()
            .write_all(b"{torn")
            .unwrap();
        assert!(EventArchive::open(&path).is_err());
        std::fs::remove_file(&segment).unwrap();
        std::fs::remove_file(ledger_path(&path)).unwrap();
        std::fs::write(&segment, b"{}\n").unwrap();
        assert!(EventArchive::open(&path).is_err());
        drop(dir);
    }
    #[test]
    fn suppression_retries_fail_when_control_sync_fails() {
        let (_dir, archive) = archive();
        let path = archive.path.clone();
        append_ledger(
            &ledger_path(&path),
            &LedgerRecord::Suppression {
                version: LEDGER_VERSION,
                namespace: "test".into(),
                source_id: "minutes-2026-09-14".into(),
                event_id: "suppressed".into(),
            },
        )
        .unwrap();
        append_ledger(
            &ledger_path(&path),
            &LedgerRecord::Tombstone {
                version: LEDGER_VERSION,
                namespace: "test".into(),
                source_id: "minutes-2026-09-14".into(),
                event_id: "forgotten".into(),
                revision: 1,
            },
        )
        .unwrap();
        FAIL_CONTROL_SYNC.with(|fail| fail.set(true));
        let suppress = archive.suppress("test", "minutes-2026-09-14", "suppressed");
        let suppression_retry = archive.append(event("suppressed", 1, "payload"));
        let tombstone_retry = archive.append(event("forgotten", 1, "payload"));
        FAIL_CONTROL_SYNC.with(|fail| fail.set(false));
        assert!(suppress.is_err());
        assert!(suppression_retry.is_err());
        assert!(tombstone_retry.is_err());
        assert_eq!(
            archive.append(event("suppressed", 1, "payload")).unwrap(),
            Outcome::Suppressed
        );
        assert_eq!(
            archive.append(event("forgotten", 1, "payload")).unwrap(),
            Outcome::Suppressed
        );
    }

    #[test]
    fn ledger_only_deletion_controls_block_retries_after_reopen() {
        let (dir, archive) = archive();
        let path = archive.path.clone();
        append_ledger(
            &ledger_path(&path),
            &LedgerRecord::Suppression {
                version: LEDGER_VERSION,
                namespace: "test".into(),
                source_id: "minutes-2026-09-14".into(),
                event_id: "suppressed".into(),
            },
        )
        .unwrap();
        append_ledger(
            &ledger_path(&path),
            &LedgerRecord::Tombstone {
                version: LEDGER_VERSION,
                namespace: "test".into(),
                source_id: "minutes-2026-09-14".into(),
                event_id: "forgotten".into(),
                revision: 1,
            },
        )
        .unwrap();
        assert!(!archive
            .suppress("test", "minutes-2026-09-14", "suppressed")
            .unwrap());
        for id in ["suppressed", "forgotten"] {
            assert_eq!(
                archive.append(event(id, 1, "payload")).unwrap(),
                Outcome::Suppressed
            );
        }
        drop(archive);
        let reopened = EventArchive::open(&path).unwrap();
        for id in ["suppressed", "forgotten"] {
            assert_eq!(
                reopened.append(event(id, 1, "payload")).unwrap(),
                Outcome::Suppressed
            );
        }
        drop(dir);
    }

    #[test]
    fn retry_and_distinct_ids() {
        let (_dir, a) = archive();
        assert_eq!(a.append(event("a", 1, "same")).unwrap(), Outcome::Appended);
        assert_eq!(a.append(event("a", 1, "same")).unwrap(), Outcome::Duplicate);
        assert_eq!(a.append(event("b", 1, "same")).unwrap(), Outcome::Appended);
    }
    #[test]
    fn same_revision_different_payload_conflicts() {
        let (_dir, a) = archive();
        a.append(event("a", 1, "first")).unwrap();
        assert!(matches!(
            a.append(event("a", 1, "second")),
            Err(ArchiveError::Conflict)
        ));
    }
    #[test]
    fn torn_tail_is_repaired_without_losing_history() {
        let (dir, a) = archive();
        a.append(event("a", 1, "kept")).unwrap();
        let path = dir.path().join("events.jsonl");
        drop(a);
        OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"{torn")
            .unwrap();
        let a = EventArchive::open(&path).unwrap();
        assert_eq!(
            a.get("test", "minutes-2026-09-14", "a", 1)
                .unwrap()
                .unwrap()
                .revision,
            1
        );
        assert_eq!(a.append(event("b", 1, "next")).unwrap(), Outcome::Appended);
    }
    #[test]
    fn suppression_survives_restart() {
        let (dir, a) = archive();
        assert!(a.suppress("test", "minutes-2026-09-14", "a").unwrap());
        drop(a);
        let a = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        assert_eq!(
            a.append(event("a", 1, "ignored")).unwrap(),
            Outcome::Suppressed
        );
    }

    #[test]
    fn partial_initialization_marker_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        std::fs::write(initialization_path(&path), b"recall-archive-init-").unwrap();
        assert!(
            matches!(EventArchive::open(&path), Err(ArchiveError::Invalid(message)) if message == "invalid archive initialization marker")
        );
        assert_eq!(
            std::fs::read(initialization_path(&path)).unwrap(),
            b"recall-archive-init-"
        );
        assert!(!ledger_path(&path).exists());
    }

    #[test]
    fn invalid_ready_marker_fails_closed() {
        let (dir, archive) = archive();
        let path = dir.path().join("events.jsonl");
        drop(archive);
        std::fs::write(ready_path(&path), b"partial").unwrap();
        assert!(
            matches!(EventArchive::open(&path), Err(ArchiveError::Invalid(message)) if message == "invalid archive ready marker")
        );
        assert_eq!(std::fs::read(ready_path(&path)).unwrap(), b"partial");
    }

    #[test]
    fn erase_event_removes_all_revisions_and_blocks_replay() {
        let (dir, archive) = archive();
        archive.append(event("erase", 1, "FIRSTSECRET")).unwrap();
        archive.append(event("erase", 2, "SECONDSECRET")).unwrap();
        archive.append(event("keep", 1, "KEEPTHIS")).unwrap();
        archive
            .erase_event("test", "minutes-2026-09-14", "erase")
            .unwrap();
        let data = std::fs::read_to_string(dir.path().join("events.jsonl")).unwrap();
        assert!(!data.contains("FIRSTSECRET") && !data.contains("SECONDSECRET"));
        assert!(data.contains("KEEPTHIS"));
        drop(archive);
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        assert_eq!(
            archive.append(event("erase", 3, "offline retry")).unwrap(),
            Outcome::Suppressed
        );
        assert!(archive
            .get("test", "minutes-2026-09-14", "erase", 1)
            .unwrap()
            .is_none());
    }

    #[test]
    fn replay_after_tombstone_does_not_truncate_later_events() {
        let (dir, archive) = archive();
        let erased = event("erased", 1, "old secret");
        archive.append(erased.clone()).unwrap();
        archive
            .forget("test", "minutes-2026-09-14", "erased", 1)
            .unwrap();
        archive.append(event("kept", 1, "later evidence")).unwrap();
        drop(archive);
        let path = dir.path().join("events.jsonl");
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        write_record(
            &mut file,
            &Record::Event {
                version: ARCHIVE_VERSION,
                payload_hash: payload_hash(&erased).unwrap(),
                event: erased,
            },
        )
        .unwrap();
        write_record(
            &mut file,
            &Record::Event {
                version: ARCHIVE_VERSION,
                payload_hash: payload_hash(&event("last", 1, "last evidence")).unwrap(),
                event: event("last", 1, "last evidence"),
            },
        )
        .unwrap();
        file.sync_all().unwrap();
        for _ in 0..2 {
            let reopened = EventArchive::open(&path).unwrap();
            assert!(reopened
                .get("test", "minutes-2026-09-14", "erased", 1)
                .unwrap()
                .is_none());
            assert!(reopened
                .get("test", "minutes-2026-09-14", "last", 1)
                .unwrap()
                .is_some());
        }
    }
    #[test]
    fn replaying_multiple_files_matches_one_ordered_jsonl_stream() {
        let dir = tempfile::tempdir().unwrap();
        let first = dir.path().join("first.jsonl");
        let second = dir.path().join("second.jsonl");
        let combined = dir.path().join("combined.jsonl");
        let duplicate = event("shared", 1, "same payload");
        let removed = event("removed", 1, "removed payload");
        let kept = event("kept", 1, "kept payload");
        let first_records = [
            Record::SourceBinding {
                version: ARCHIVE_VERSION,
                namespace: "test".into(),
                source_id: "source".into(),
                collection: "collection".into(),
            },
            Record::Event {
                version: ARCHIVE_VERSION,
                event: duplicate.clone(),
                payload_hash: payload_hash(&duplicate).unwrap(),
            },
            Record::Event {
                version: ARCHIVE_VERSION,
                event: removed.clone(),
                payload_hash: payload_hash(&removed).unwrap(),
            },
        ];
        let second_records = [
            Record::Event {
                version: ARCHIVE_VERSION,
                event: duplicate.clone(),
                payload_hash: payload_hash(&duplicate).unwrap(),
            },
            Record::Tombstone {
                version: ARCHIVE_VERSION,
                namespace: "test".into(),
                source_id: "minutes-2026-09-14".into(),
                event_id: "removed".into(),
                revision: 1,
            },
            Record::Event {
                version: ARCHIVE_VERSION,
                event: kept.clone(),
                payload_hash: payload_hash(&kept).unwrap(),
            },
        ];
        for (path, records) in [(&first, &first_records[..]), (&second, &second_records[..])] {
            let mut file = File::create(path).unwrap();
            for record in records {
                write_record(&mut file, record).unwrap();
            }
        }
        let mut combined_file = File::create(&combined).unwrap();
        for record in first_records.iter().chain(second_records.iter()) {
            write_record(&mut combined_file, record).unwrap();
        }
        drop(combined_file);

        let mut first_file = File::open(first).unwrap();
        let mut second_file = File::open(second).unwrap();
        let mut multi = State::default();
        replay_files([&mut first_file, &mut second_file], &mut multi, false).unwrap();
        let mut combined_file = File::open(combined).unwrap();
        let combined_state = reload(&mut combined_file, false).unwrap();
        assert_eq!(multi.events, combined_state.events);
        assert_eq!(multi.records, combined_state.records);
        assert_eq!(multi.sources, combined_state.sources);
        assert_eq!(multi.tombstones, combined_state.tombstones);
        assert_eq!(multi.cleanup_needed, combined_state.cleanup_needed);
        assert!(multi.records.contains_key(&(
            "test".into(),
            "minutes-2026-09-14".into(),
            "kept".into(),
            1
        )));
        assert!(!multi.records.contains_key(&(
            "test".into(),
            "minutes-2026-09-14".into(),
            "removed".into(),
            1
        )));
    }

    #[test]
    fn replaying_multiple_files_preserves_duplicate_conflicts_and_source_bindings() {
        let dir = tempfile::tempdir().unwrap();
        let a_path = dir.path().join("a.jsonl");
        let b_path = dir.path().join("b.jsonl");
        let a = event("same", 1, "first");
        let b = event("same", 1, "different");
        let mut a_file = File::create(&a_path).unwrap();
        write_record(
            &mut a_file,
            &Record::Event {
                version: ARCHIVE_VERSION,
                payload_hash: payload_hash(&a).unwrap(),
                event: a,
            },
        )
        .unwrap();
        let mut b_file = File::create(&b_path).unwrap();
        write_record(
            &mut b_file,
            &Record::Event {
                version: ARCHIVE_VERSION,
                payload_hash: payload_hash(&b).unwrap(),
                event: b,
            },
        )
        .unwrap();
        let mut a_file = File::open(a_path).unwrap();
        let mut b_file = File::open(b_path).unwrap();
        let mut state = State::default();
        assert!(matches!(
            replay_files([&mut a_file, &mut b_file], &mut state, false),
            Err(ArchiveError::Conflict)
        ));

        let binding_path = dir.path().join("binding.jsonl");
        let mut binding_file = File::create(&binding_path).unwrap();
        for collection in ["one", "two"] {
            write_record(
                &mut binding_file,
                &Record::SourceBinding {
                    version: ARCHIVE_VERSION,
                    namespace: "test".into(),
                    source_id: "source".into(),
                    collection: collection.into(),
                },
            )
            .unwrap();
        }
        let mut binding_file = File::open(binding_path).unwrap();
        let mut state = State::default();
        assert!(
            matches!(replay_files([&mut binding_file], &mut state, false), Err(ArchiveError::Invalid(message)) if message == "conflicting source collection bindings")
        );
    }
    #[test]
    fn concurrent_instances_do_not_lose_appends() {
        let (dir, _a) = archive();
        let path = dir.path().join("events.jsonl");
        let a = Arc::new(EventArchive::open(&path).unwrap());
        let b = Arc::new(EventArchive::open(&path).unwrap());
        let barrier = Arc::new(Barrier::new(3));
        let x = {
            let a = a.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                a.append(event("x", 1, "x")).unwrap()
            })
        };
        let y = {
            let b = b.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                b.append(event("y", 1, "y")).unwrap()
            })
        };
        barrier.wait();
        x.join().unwrap();
        y.join().unwrap();
        assert!(a
            .get("test", "minutes-2026-09-14", "x", 1)
            .unwrap()
            .is_some());
        assert!(a
            .get("test", "minutes-2026-09-14", "y", 1)
            .unwrap()
            .is_some());
    }
    #[test]
    fn same_instance_concurrent_get_and_append_do_not_deadlock() {
        let (_dir, archive) = archive();
        let archive = Arc::new(archive);
        let barrier = Arc::new(Barrier::new(3));
        let reader = {
            let archive = archive.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                for _ in 0..20 {
                    archive.get("test", "minutes-2026-09-14", "x", 1).unwrap();
                }
            })
        };

        let writer = {
            let archive = archive.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                archive.append(event("x", 1, "x")).unwrap();
            })
        };
        barrier.wait();
        reader.join().unwrap();
        writer.join().unwrap();
    }
    #[test]
    fn scoped_batch_lookup_uses_one_snapshot_and_enforces_collection_scope() {
        let (_dir, archive) = archive();
        archive.append(event_in_collection("batch", "one")).unwrap();
        archive
            .with_scoped_events("one", |lookup, _| {
                assert!(lookup("test", "minutes-2026-09-14", "batch", 1).is_some());
                assert!(lookup("test", "minutes-2026-09-14", "batch", 2).is_none());
                assert!(lookup("test", "foreign", "batch", 1).is_none());
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn scoped_cleanup_failure_is_retryable_after_reopen_and_foreign_scope_skips_it() {
        let (dir, archive) = archive();
        archive
            .append(event_in_collection("cleanup", "one"))
            .unwrap();

        let calls = std::cell::Cell::new(0);
        assert!(!archive
            .erase_event_scoped_with("two", "test", "minutes-2026-09-14", "cleanup", || {
                calls.set(calls.get() + 1);
                Ok(())
            })
            .unwrap());
        assert_eq!(calls.get(), 0);

        assert!(archive
            .erase_event_scoped_with("one", "test", "minutes-2026-09-14", "cleanup", || {
                calls.set(calls.get() + 1);
                Err(ArchiveError::Invalid("cleanup failed".into()))
            })
            .is_err());
        assert_eq!(calls.get(), 1);
        assert_eq!(
            archive
                .append(event_in_collection("cleanup", "one"))
                .unwrap(),
            Outcome::Suppressed
        );

        drop(archive);
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        FAIL_CONTROL_SYNC.with(|fail| fail.set(true));
        let retry_error =
            archive.erase_event_scoped_with("one", "test", "minutes-2026-09-14", "cleanup", || {
                calls.set(calls.get() + 1);
                Ok(())
            });
        FAIL_CONTROL_SYNC.with(|fail| fail.set(false));
        assert!(retry_error.is_err());
        assert_eq!(calls.get(), 1);

        assert!(archive
            .erase_event_scoped_with("one", "test", "minutes-2026-09-14", "cleanup", || {
                calls.set(calls.get() + 1);
                Ok(())
            })
            .unwrap());
        assert_eq!(calls.get(), 2);
        assert!(archive
            .get("test", "minutes-2026-09-14", "cleanup", 1)
            .unwrap()
            .is_none());
        assert_eq!(
            archive
                .append(event_in_collection("cleanup", "one"))
                .unwrap(),
            Outcome::Suppressed
        );
        assert!(!archive
            .erase_event_scoped_with("two", "test", "minutes-2026-09-14", "cleanup", || {
                calls.set(calls.get() + 1);
                Ok(())
            })
            .unwrap());
        assert_eq!(calls.get(), 2);
    }
    #[test]
    fn scoped_erase_requires_owned_existing_identity_and_retries_after_restart() {
        let (dir, archive) = archive();
        assert!(!archive
            .erase_event_scoped("one", "test", "unknown-source", "guess")
            .unwrap());
        assert!(!archive
            .erase_event_scoped("one", "test", "minutes-2026-09-14", "unknown-event")
            .unwrap());
        assert_eq!(
            archive.append(event_in_collection("a", "one")).unwrap(),
            Outcome::Appended
        );
        archive
            .append({
                let mut e = event_in_collection("a", "one");
                e.revision = 2;
                e
            })
            .unwrap();
        assert!(!archive
            .erase_event_scoped("two", "test", "minutes-2026-09-14", "a")
            .unwrap());
        assert!(archive
            .get("test", "minutes-2026-09-14", "a", 1)
            .unwrap()
            .is_some());
        assert!(archive
            .erase_event_scoped("one", "test", "minutes-2026-09-14", "a")
            .unwrap());
        let data = std::fs::read_to_string(&archive.path).unwrap();
        assert!(!data.contains("FIRSTSECRET"));
        drop(archive);
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        assert!(archive
            .erase_event_scoped("one", "test", "minutes-2026-09-14", "a")
            .unwrap());
        assert!(archive
            .get("test", "minutes-2026-09-14", "a", 1)
            .unwrap()
            .is_none());
        assert_eq!(
            archive.append(event_in_collection("a", "one")).unwrap(),
            Outcome::Suppressed
        );
    }
    #[test]
    fn empty_scoped_erase_cannot_bypass_ownership_or_cleanup() {
        let (_dir, archive) = archive();
        archive
            .append(event_in_collection("empty-scope", "one"))
            .unwrap();
        let calls = std::cell::Cell::new(0);
        assert!(!archive
            .erase_event_scoped_with("", "test", "minutes-2026-09-14", "empty-scope", || {
                calls.set(calls.get() + 1);
                Ok(())
            })
            .unwrap());
        assert_eq!(calls.get(), 0);
        assert!(archive
            .get("test", "minutes-2026-09-14", "empty-scope", 1)
            .unwrap()
            .is_some());
    }

    fn event_in_collection(id: &str, collection: &str) -> EventV1 {
        let mut event = event(id, 1, id);
        event
            .scope
            .extensions
            .insert("id".into(), serde_json::json!(collection));
        event
    }

    #[test]
    fn ledger_only_source_binding_remains_authoritative_on_retry() {
        let (dir, archive) = archive();
        let path = dir.path().join("events.jsonl");
        append_ledger(
            &ledger_path(&path),
            &LedgerRecord::SourceBinding {
                version: LEDGER_VERSION,
                namespace: "test".into(),
                source_id: "minutes-2026-09-14".into(),
                collection: "one".into(),
            },
        )
        .unwrap();
        FAIL_CONTROL_SYNC.with(|fail| fail.set(true));
        let failed = archive.append(event_in_collection("retry", "one"));
        FAIL_CONTROL_SYNC.with(|fail| fail.set(false));
        assert!(failed.is_err());
        assert!(archive
            .get("test", "minutes-2026-09-14", "retry", 1)
            .unwrap()
            .is_none());
        assert_eq!(
            archive.append(event_in_collection("retry", "one")).unwrap(),
            Outcome::Appended
        );
        drop(archive);
        let reopened = EventArchive::open(&path).unwrap();
        assert!(matches!(
            reopened.append(event_in_collection("other", "two")),
            Err(ArchiveError::Invalid(_))
        ));
        assert!(reopened
            .get("test", "minutes-2026-09-14", "retry", 1)
            .unwrap()
            .is_some());
    }

    #[test]
    fn discovery_authorizes_collection_and_pages_deterministically() {
        let (_dir, archive) = archive();
        for id in ["c", "a", "b"] {
            archive.append(event_in_collection(id, "one")).unwrap();
        }
        let mut other = event_in_collection("secret", "two");
        other.source_id = "other-source".into();
        archive.append(other).unwrap();
        let first = archive.discover("one", None, None, None, None).unwrap();
        let mut ids = first
            .events
            .iter()
            .map(|e| e.event_id.as_str())
            .collect::<Vec<_>>();
        ids.sort_unstable();
        assert_eq!(ids, ["a", "b", "c"]);
        assert!(first.next_cursor.is_none());
        assert!(archive
            .discover("two", None, None, None, None)
            .unwrap()
            .events
            .iter()
            .all(|e| e.scope.extensions["id"] == "two"));
    }

    #[test]
    fn source_collection_binding_survives_erasure_and_restart() {
        let (dir, archive) = archive();
        archive.append(event_in_collection("a", "one")).unwrap();
        assert!(matches!(
            archive.append(event_in_collection("guess", "two")),
            Err(ArchiveError::Invalid(_))
        ));
        archive
            .forget("test", "minutes-2026-09-14", "a", 1)
            .unwrap();
        drop(archive);
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        assert!(matches!(
            archive.append(event_in_collection("guess", "two")),
            Err(ArchiveError::Invalid(_))
        ));
        assert_eq!(
            archive.append(event_in_collection("b", "one")).unwrap(),
            Outcome::Appended
        );
    }

    #[test]
    fn discovery_cursor_and_filters_work_across_instances() {
        let (dir, archive) = archive();
        for id in ["a", "b", "c"] {
            archive.append(event_in_collection(id, "one")).unwrap();
        }
        let path = dir.path().join("events.jsonl");
        let other = EventArchive::open(path).unwrap();
        let first = other
            .discover(
                "one",
                Some("test"),
                Some("minutes-2026-09-14"),
                Some("session-2026-09-14-001"),
                None,
            )
            .unwrap();
        assert_eq!(first.events.len(), 3);
        let cursor = serde_json::to_string(&ArchiveCursor(
            "test".into(),
            "minutes-2026-09-14".into(),
            "a".into(),
            1,
        ))
        .unwrap();
        let next = other
            .discover("one", None, None, None, Some(&cursor))
            .unwrap();
        assert_eq!(
            next.events
                .iter()
                .map(|e| e.event_id.as_str())
                .collect::<Vec<_>>(),
            ["b", "c"]
        );
        assert_eq!(
            next.events[0].content.value,
            "The Northstar release review is scheduled for 2026-10-02."
        );
    }

    #[test]
    fn discovery_hides_suppressed_and_forgotten_events() {
        let (_dir, archive) = archive();
        archive
            .append(event_in_collection("suppressed", "one"))
            .unwrap();
        archive
            .append(event_in_collection("forgotten", "one"))
            .unwrap();
        archive
            .append(event_in_collection("visible", "one"))
            .unwrap();
        archive
            .suppress("test", "minutes-2026-09-14", "suppressed")
            .unwrap();
        archive
            .forget("test", "minutes-2026-09-14", "forgotten", 1)
            .unwrap();
        let page = archive.discover("one", None, None, None, None).unwrap();
        assert_eq!(
            page.events
                .iter()
                .map(|e| e.event_id.as_str())
                .collect::<Vec<_>>(),
            ["visible"]
        );
    }
    #[test]
    fn discovery_snapshot_matches_paged_discover_and_stops_early() {
        let (_dir, archive) = archive();
        for index in (0..ARCHIVE_PAGE_RECORDS * 2 + 5).rev() {
            archive
                .append(event_in_collection(&format!("event-{index:03}"), "one"))
                .unwrap();
        }
        for id in ["suppressed", "forgotten"] {
            archive.append(event_in_collection(id, "one")).unwrap();
        }
        archive
            .append(EventV1 {
                source_id: "foreign-source".into(),
                ..event_in_collection("other-collection", "two")
            })
            .unwrap();
        archive
            .suppress("test", "minutes-2026-09-14", "suppressed")
            .unwrap();
        archive
            .forget("test", "minutes-2026-09-14", "forgotten", 1)
            .unwrap();

        let mut expected = Vec::new();
        let mut cursor = None;
        loop {
            let page = archive
                .discover("one", None, None, None, cursor.as_deref())
                .unwrap();
            expected.extend(page.events.into_iter().map(|event| event.event_id));
            cursor = page.next_cursor;
            if cursor.is_none() {
                break;
            }
        }

        let mut actual = Vec::new();
        assert!(archive
            .with_discovery_snapshot("one", |page| {
                actual.extend(page.events.iter().map(|event| event.event_id.clone()));
                Ok(true)
            })
            .unwrap());
        assert_eq!(actual, expected);
        assert_eq!(actual.len(), ARCHIVE_PAGE_RECORDS * 2 + 5);

        let mut early = Vec::new();
        assert!(!archive
            .with_discovery_snapshot("one", |page| {
                early.extend(page.events.iter().map(|event| event.event_id.clone()));
                Ok(false)
            })
            .unwrap());
        assert_eq!(early.len(), ARCHIVE_PAGE_RECORDS);
        assert!(!early.iter().any(|id| id == "event-200"));
    }

    #[test]
    fn orphan_rewrite_is_removed_during_recovery() {
        let (_dir, archive) = archive();
        archive.append(event("a", 1, "secret")).unwrap();
        let orphan = rewrite_path(&archive.path);
        std::fs::write(&orphan, b"secret temporary copy").unwrap();
        let path = archive.path.clone();
        drop(archive);
        let recovered = EventArchive::open(&path).unwrap();
        assert!(!orphan.exists());
        assert_eq!(
            recovered
                .get("test", "minutes-2026-09-14", "a", 1)
                .unwrap()
                .unwrap()
                .event_id,
            "a"
        );
    }

    #[test]
    fn rewrite_files_are_scoped_to_archive_stem() {
        let dir = tempfile::tempdir().unwrap();
        let one = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let two = EventArchive::open(dir.path().join("events.jsonl.backup")).unwrap();
        let unrelated = rewrite_path(&two.path);
        std::fs::write(&unrelated, b"keep").unwrap();
        cleanup_rewrite_files(&one.path).unwrap();
        assert!(unrelated.exists());
    }

    #[test]
    fn ordinary_operations_do_not_rewrite_tombstones_perpetually() {
        let (_dir, archive) = archive();
        archive.append(event("a", 1, "secret")).unwrap();
        archive
            .forget("test", "minutes-2026-09-14", "a", 1)
            .unwrap();
        let before = std::fs::metadata(&archive.path)
            .unwrap()
            .modified()
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(archive
            .get("test", "minutes-2026-09-14", "a", 1)
            .unwrap()
            .is_none());
        assert_eq!(
            std::fs::metadata(&archive.path)
                .unwrap()
                .modified()
                .unwrap(),
            before
        );
    }
    #[test]
    fn forget_removes_only_target_revision_and_survives_restart() {
        let (dir, a) = archive();
        a.append(event("a", 1, "secret")).unwrap();
        a.append(event("a", 2, "newer")).unwrap();
        a.append(event("b", 1, "other source")).unwrap();
        assert!(a.forget("test", "minutes-2026-09-14", "a", 1).unwrap());
        assert!(a
            .get("test", "minutes-2026-09-14", "a", 1)
            .unwrap()
            .is_none());
        drop(a);
        let path = dir.path().join("events.jsonl");
        let bytes = std::fs::read(&path).unwrap();
        assert!(!String::from_utf8_lossy(&bytes).contains("secret"));
        let a = EventArchive::open(&path).unwrap();
        assert!(a
            .get("test", "minutes-2026-09-14", "a", 1)
            .unwrap()
            .is_none());
        assert_eq!(
            a.append(event("a", 1, "retry")).unwrap(),
            Outcome::Suppressed
        );
        assert_eq!(
            a.get("test", "minutes-2026-09-14", "a", 2)
                .unwrap()
                .unwrap()
                .revision,
            2
        );
        assert!(a
            .get("test", "minutes-2026-09-14", "b", 1)
            .unwrap()
            .is_some());
    }

    #[test]
    fn pending_tombstone_suppresses_before_restart_cleanup() {
        let (dir, a) = archive();
        let target = event("a", 1, "secret");
        a.append(target.clone()).unwrap();
        let mut file = OpenOptions::new().append(true).open(&a.path).unwrap();
        append_record(
            &mut file,
            &Record::Tombstone {
                version: ARCHIVE_VERSION,
                namespace: target.namespace.clone(),
                source_id: target.source_id.clone(),
                event_id: target.event_id.clone(),
                revision: target.revision,
            },
        )
        .unwrap();
        drop(a);
        let a = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        assert!(a
            .get("test", "minutes-2026-09-14", "a", 1)
            .unwrap()
            .is_none());
        assert_eq!(a.append(target).unwrap(), Outcome::Suppressed);
        assert!(!std::fs::read_to_string(a.path).unwrap().contains("secret"));
    }

    #[test]
    fn restored_archive_cannot_override_control_ledger() {
        let (dir, archive) = archive();
        archive
            .append(event_in_collection("deleted", "one"))
            .unwrap();
        archive
            .append(event_in_collection("forgotten", "one"))
            .unwrap();
        archive
            .suppress("test", "minutes-2026-09-14", "deleted")
            .unwrap();
        archive
            .forget("test", "minutes-2026-09-14", "forgotten", 1)
            .unwrap();
        let backup = dir.path().join("backup.jsonl");
        std::fs::copy(&archive.path, &backup).unwrap();
        drop(archive);
        let path = dir.path().join("events.jsonl");
        std::fs::copy(&backup, &path).unwrap();
        let restored = EventArchive::open(&path).unwrap();
        assert_eq!(
            restored
                .append(event_in_collection("deleted", "one"))
                .unwrap(),
            Outcome::Suppressed
        );
        assert_eq!(
            restored
                .append(event_in_collection("forgotten", "one"))
                .unwrap(),
            Outcome::Suppressed
        );
        assert!(restored
            .get("test", "minutes-2026-09-14", "forgotten", 1)
            .unwrap()
            .is_none());
        assert!(restored
            .discover("one", None, None, None, None)
            .unwrap()
            .events
            .is_empty());
    }

    #[test]
    fn source_bindings_are_persisted_independently_and_source_scoped() {
        let (dir, archive) = archive();
        archive.append(event_in_collection("a", "one")).unwrap();
        let path = dir.path().join("events.jsonl");
        let backup = dir.path().join("backup.jsonl");
        std::fs::copy(&path, &backup).unwrap();
        drop(archive);
        std::fs::copy(&backup, &path).unwrap();
        let restored = EventArchive::open(&path).unwrap();
        assert!(matches!(
            restored.append(event_in_collection("other", "two")),
            Err(ArchiveError::Invalid(_))
        ));
        let mut separate_source = event_in_collection("other", "two");
        separate_source.source_id = "distinct-source".into();
        assert_eq!(restored.append(separate_source).unwrap(), Outcome::Appended);
    }
    #[test]
    fn fresh_open_recovers_only_while_initialization_marker_is_valid() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        write_initialization_marker(&path).unwrap();
        EventArchive::open(&path).unwrap();
        assert!(!initialization_path(&path).exists());
        assert!(ledger_path(&path).exists());
        assert!(manifest_path(&path).exists());
        assert!(path.exists());
    }

    #[test]
    fn malformed_initialization_marker_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        std::fs::write(initialization_path(&path), b"not-a-marker").unwrap();
        assert!(EventArchive::open(&path).is_err());
    }

    #[test]
    fn ready_marker_makes_empty_archive_complete_and_stale_marker_is_removed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        EventArchive::open(&path).unwrap();
        assert!(ready_path(&path).exists());
        write_initialization_marker(&path).unwrap();
        drop(EventArchive::open(&path).unwrap());
        assert!(!initialization_path(&path).exists());
        std::fs::remove_file(&path).unwrap();
        assert!(EventArchive::open(&path).is_err());
    }

    #[test]
    fn initialization_marker_recovers_empty_control_without_active_only_before_ready() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        write_initialization_marker(&path).unwrap();
        let ledger = open_private(&ledger_path(&path)).unwrap();
        ledger.sync_all().unwrap();
        drop(ledger);
        drop(EventArchive::open(&path).unwrap());
        assert!(ready_path(&path).exists());
        assert!(path.exists());
        assert!(manifest_path(&path).exists());
        assert!(!initialization_path(&path).exists());
    }

    #[test]
    fn initialization_recovers_published_empty_manifest_before_ready() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        write_initialization_marker(&path).unwrap();
        open_private(&ledger_path(&path))
            .unwrap()
            .sync_all()
            .unwrap();
        open_private(&path).unwrap().sync_all().unwrap();
        write_manifest(&path, &[]).unwrap();
        drop(EventArchive::open(&path).unwrap());
        assert!(ready_path(&path).exists());
        assert!(!initialization_path(&path).exists());
    }

    #[test]
    fn initialization_with_published_manifest_rejects_nonempty_control() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        write_initialization_marker(&path).unwrap();
        open_private(&ledger_path(&path)).unwrap();
        open_private(&path).unwrap();
        write_manifest(&path, &[]).unwrap();
        append_ledger(
            &ledger_path(&path),
            &LedgerRecord::Suppression {
                version: LEDGER_VERSION,
                namespace: "test".into(),
                source_id: "source".into(),
                event_id: "event".into(),
            },
        )
        .unwrap();
        assert!(EventArchive::open(&path).is_err());
        assert!(!ready_path(&path).exists());
    }

    #[test]
    fn initialization_recovery_rejects_unexpected_archive_data() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        write_initialization_marker(&path).unwrap();
        let ledger = open_private(&ledger_path(&path)).unwrap();
        drop(ledger);
        std::fs::write(&path, b"unexpected\n").unwrap();
        assert!(EventArchive::open(&path).is_err());
    }

    #[test]
    fn valid_control_and_active_archive_are_adopted_only_explicitly() {
        let (dir, archive) = archive();
        archive.append(event("upgrade", 1, "retained")).unwrap();
        let path = dir.path().join("events.jsonl");
        std::fs::remove_file(ready_path(&path)).unwrap();
        std::fs::remove_file(manifest_path(&path)).unwrap();
        drop(archive);
        let before_active = std::fs::read(&path).unwrap();
        let before_control = std::fs::read(ledger_path(&path)).unwrap();
        assert!(EventArchive::open(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before_active);
        assert_eq!(std::fs::read(ledger_path(&path)).unwrap(), before_control);
        EventArchive::adopt_legacy(&path).unwrap();
        let upgraded = EventArchive::open(&path).unwrap();
        assert!(upgraded
            .get("test", "minutes-2026-09-14", "upgrade", 1)
            .unwrap()
            .is_some());
        assert!(ready_path(&path).exists());
    }

    #[test]
    fn ready_marker_requires_manifest_and_control() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        EventArchive::open(&path).unwrap();
        std::fs::remove_file(manifest_path(&path)).unwrap();
        assert!(EventArchive::open(&path).is_err());
        std::fs::remove_file(ledger_path(&path)).unwrap();
        assert!(EventArchive::open(&path).is_err());
    }

    #[test]
    fn interrupted_marker_creation_is_not_treated_as_initialization() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        std::fs::write(initialization_path(&path), b"recall-archive-init-v1\n").unwrap();
        let ledger = open_private(&ledger_path(&path)).unwrap();
        drop(ledger);
        let archive = EventArchive::open(&path).unwrap();
        assert!(ready_path(&path).exists());
        drop(archive);
    }

    #[test]
    fn missing_active_or_ledger_after_completion_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.jsonl");
        EventArchive::open(&path).unwrap();
        let ledger = ledger_path(&path);
        let saved = std::fs::read(&ledger).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(EventArchive::open(&path).is_err());
        std::fs::write(&path, []).unwrap();
        std::fs::remove_file(&ledger).unwrap();
        assert!(EventArchive::open(&path).is_err());
        std::fs::write(&ledger, saved).unwrap();
    }
    #[test]
    fn live_handle_fails_closed_when_ready_marker_is_missing_or_corrupt() {
        for corrupt in [false, true] {
            let (dir, archive) = archive();
            let path = dir.path().join("events.jsonl");
            if corrupt {
                std::fs::write(ready_path(&path), b"corrupt").unwrap();
            } else {
                std::fs::remove_file(ready_path(&path)).unwrap();
            }
            assert!(archive.append(event("blocked", 1, "blocked")).is_err());
            assert!(!ready_path(&path).exists() || corrupt);
        }
    }

    #[test]
    fn live_handle_fails_closed_when_manifest_is_missing_or_corrupt() {
        for corrupt in [false, true] {
            let (dir, archive) = archive();
            let path = dir.path().join("events.jsonl");
            if corrupt {
                std::fs::write(manifest_path(&path), b"not json").unwrap();
            } else {
                std::fs::remove_file(manifest_path(&path)).unwrap();
            }
            assert!(archive.append(event("blocked", 1, "blocked")).is_err());
            assert!(ready_path(&path).exists());
            assert!(if corrupt {
                std::fs::read(manifest_path(&path)).unwrap() == b"not json"
            } else {
                !manifest_path(&path).exists()
            });
        }
    }
    #[test]
    fn context_stops_at_conflicting_parent_revisions() {
        let (_dir, archive) = archive();
        for (id, revision, parent) in [
            ("root", 1, None),
            ("child", 1, Some("root")),
            ("child", 2, None),
        ] {
            let mut value = event(id, revision, id);
            value.session_id = Some(Some("session".into()));
            value.lineage.parent_event_id = Some(parent.map(str::to_owned));
            archive.append(value).unwrap();
        }
        let result = archive
            .expand_context(
                "test",
                "test",
                "minutes-2026-09-14",
                "root",
                1,
                EventContextLimits::default(),
            )
            .unwrap()
            .unwrap();
        assert!(result.neighbors.is_empty());
    }

    #[test]
    fn context_does_not_include_an_alternate_anchor_revision() {
        let (_dir, archive) = archive();
        for (revision, parent) in [(1, Some("root")), (2, Some("other"))] {
            let mut value = event("child", revision, "child");
            value.session_id = Some(Some("session".into()));
            value.lineage.parent_event_id = Some(parent.map(str::to_owned));
            archive.append(value).unwrap();
        }
        let result = archive
            .expand_context(
                "test",
                "test",
                "minutes-2026-09-14",
                "child",
                1,
                EventContextLimits::default(),
            )
            .unwrap()
            .unwrap();
        assert!(result.neighbors.is_empty());
    }

    #[test]
    fn context_marks_missing_parent_as_ambiguous() {
        let (_dir, archive) = archive();
        let mut value = event("child", 1, "evidence");
        value.session_id = Some(Some("session".into()));
        value.lineage.parent_event_id = Some(Some("missing".into()));
        archive.append(value).unwrap();
        let result = archive
            .expand_context(
                "test",
                "test",
                "minutes-2026-09-14",
                "child",
                1,
                EventContextLimits::default(),
            )
            .unwrap()
            .unwrap();
        assert!(result.branch_ambiguous);
        assert!(result.neighbors.is_empty());
    }

    #[test]
    fn context_marks_ancestor_cycle_as_ambiguous() {
        let (_dir, archive) = archive();
        for (id, parent) in [("a", "b"), ("b", "c"), ("c", "b")] {
            let mut value = event(id, 1, "evidence");
            value.session_id = Some(Some("session".into()));
            value.lineage.parent_event_id = Some(Some(parent.into()));
            archive.append(value).unwrap();
        }
        let result = archive
            .expand_context(
                "test",
                "test",
                "minutes-2026-09-14",
                "a",
                1,
                EventContextLimits::default(),
            )
            .unwrap()
            .unwrap();
        assert!(result.branch_ambiguous);
    }

    #[test]
    fn context_without_lineage_excludes_other_anchor_revisions() {
        let (_dir, archive) = archive();
        for revision in [1, 2] {
            let mut value = event("anchor", revision, "evidence");
            value.session_id = Some(Some("session".into()));
            archive.append(value).unwrap();
        }
        let mut neighbor = event("neighbor", 1, "nearby");
        neighbor.session_id = Some(Some("session".into()));
        archive.append(neighbor).unwrap();
        let result = archive
            .expand_context(
                "test",
                "test",
                "minutes-2026-09-14",
                "anchor",
                1,
                EventContextLimits::default(),
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            result
                .neighbors
                .iter()
                .map(|event| event.event_id.as_str())
                .collect::<Vec<_>>(),
            ["neighbor"]
        );
    }

    #[test]
    fn context_suppression_collection_and_count_limits() {
        let (_dir, archive) = archive();
        for id in ["a", "b"] {
            let mut value = event(id, 1, id);
            value.session_id = Some(Some("session".into()));
            archive.append(value).unwrap();
        }
        archive.suppress("test", "minutes-2026-09-14", "b").unwrap();
        let result = archive
            .expand_context(
                "test",
                "test",
                "minutes-2026-09-14",
                "a",
                1,
                EventContextLimits {
                    max_events: 1,
                    max_bytes: 4096,
                },
            )
            .unwrap()
            .unwrap();
        assert!(result.neighbors.is_empty());
        assert!(archive
            .expand_context(
                "elsewhere",
                "test",
                "minutes-2026-09-14",
                "a",
                1,
                EventContextLimits::default()
            )
            .unwrap()
            .is_none());
    }

    #[test]
    fn context_enforces_byte_limit_without_session() {
        let (_dir, archive) = archive();
        let mut value = event("sessionless", 1, "evidence");
        value.session_id = None;
        archive.append(value).unwrap();
        assert!(matches!(
            archive.expand_context(
                "test",
                "test",
                "minutes-2026-09-14",
                "sessionless",
                1,
                EventContextLimits {
                    max_events: 1,
                    max_bytes: 1
                }
            ),
            Err(ArchiveError::Invalid(_))
        ));
    }

    #[test]
    fn context_cursor_pages_and_rejects_stale_snapshot() {
        let (_dir, archive) = archive();
        for id in ["anchor", "a", "b", "c"] {
            let mut value = event(id, 1, id);
            value.session_id = Some(Some("session".into()));
            archive.append(value).unwrap();
        }
        let limits = EventContextLimits {
            max_events: 2,
            max_bytes: usize::MAX,
        };
        let page = |cursor| {
            archive.expand_context_page(
                "test",
                "test",
                "minutes-2026-09-14",
                "anchor",
                1,
                limits,
                cursor,
            )
        };
        let first = page(None).unwrap().unwrap();
        let second = page(first.next_cursor.as_deref()).unwrap().unwrap();
        let third = page(second.next_cursor.as_deref()).unwrap().unwrap();
        assert_eq!(
            [
                &first.neighbors[0].event_id,
                &second.neighbors[0].event_id,
                &third.neighbors[0].event_id
            ],
            ["a", "b", "c"]
        );
        assert!(third.next_cursor.is_none());
        let exact = serde_json::to_vec(&first.clone().into_output())
            .unwrap()
            .len();
        let exact_page = archive
            .expand_context_page(
                "test",
                "test",
                "minutes-2026-09-14",
                "anchor",
                1,
                EventContextLimits {
                    max_events: 2,
                    max_bytes: exact,
                },
                None,
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::to_vec(&exact_page.into_output()).unwrap().len(),
            exact
        );
        assert!(archive
            .expand_context_page(
                "test",
                "test",
                "minutes-2026-09-14",
                "anchor",
                1,
                EventContextLimits {
                    max_events: 2,
                    max_bytes: exact - 1
                },
                None
            )
            .is_err());
        assert!(matches!(
            archive.expand_context_page(
                "test",
                "test",
                "minutes-2026-09-14",
                "a",
                1,
                limits,
                first.next_cursor.as_deref()
            ),
            Err(ArchiveError::Invalid(_))
        ));
        let oversized = "x".repeat(8193);
        assert!(matches!(
            page(Some(&oversized)),
            Err(ArchiveError::Invalid(_))
        ));
        archive.suppress("test", "minutes-2026-09-14", "b").unwrap();
        assert!(matches!(
            page(first.next_cursor.as_deref()),
            Err(ArchiveError::Invalid(_))
        ));
        assert!(matches!(
            page(Some("not-json")),
            Err(ArchiveError::Invalid(_))
        ));
    }

    #[test]
    fn context_with_undated_anchor_uses_identity_order() {
        let (_dir, archive) = archive();
        for (id, time) in [
            ("anchor", None),
            ("a-undated", None),
            ("z-dated", Some("2026-01-01T00:00:00Z")),
        ] {
            let mut value = event(id, 1, id);
            value.session_id = Some(Some("session".into()));
            value.times.occurred_at = time.map(str::to_owned);
            archive.append(value).unwrap();
        }
        let result = archive
            .expand_context(
                "test",
                "test",
                "minutes-2026-09-14",
                "anchor",
                1,
                EventContextLimits {
                    max_events: 2,
                    max_bytes: usize::MAX,
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(result.neighbors[0].event_id, "a-undated");
    }

    #[test]
    fn context_selects_nearest_submillisecond_event() {
        let (_dir, archive) = archive();
        for (id, time) in [
            ("anchor", "2026-01-02T00:00:00.000500Z"),
            ("a-far", "2026-01-02T00:00:00.000100Z"),
            ("z-near", "2026-01-02T00:00:00.000490Z"),
        ] {
            let mut value = event(id, 1, id);
            value.session_id = Some(Some("session".into()));
            value.times.occurred_at = Some(time.into());
            archive.append(value).unwrap();
        }
        let context = archive
            .expand_context(
                "test",
                "test",
                "minutes-2026-09-14",
                "anchor",
                1,
                EventContextLimits {
                    max_events: 2,
                    max_bytes: usize::MAX,
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(context.neighbors[0].event_id, "z-near");
    }

    #[test]
    fn context_rejects_oversized_anchor_and_selects_closest_event() {
        let (_dir, archive) = archive();
        for (id, time) in [
            ("anchor", "2026-01-02T00:00:00Z"),
            ("far", "2026-01-01T00:00:00Z"),
            ("near", "2026-01-02T00:01:00Z"),
        ] {
            let mut value = event(id, 1, id);
            value.session_id = Some(Some("session".into()));
            value.times.occurred_at = Some(time.into());
            archive.append(value).unwrap();
        }
        let limited = archive
            .expand_context(
                "test",
                "test",
                "minutes-2026-09-14",
                "anchor",
                1,
                EventContextLimits {
                    max_events: 2,
                    max_bytes: usize::MAX,
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(limited.neighbors[0].event_id, "near");
        assert!(
            matches!(archive.expand_context("test", "test", "minutes-2026-09-14", "anchor", 1, EventContextLimits { max_events: 2, max_bytes: 1 }), Err(ArchiveError::Invalid(message)) if message.contains("anchor exceeds"))
        );
    }
    #[test]
    fn context_respects_byte_limit_and_sorts_neighbors() {
        let (_dir, archive) = archive();
        for id in ["c", "a", "b"] {
            let mut value = event(id, 1, id);
            value.session_id = Some(Some("session".into()));
            archive.append(value).unwrap();
        }
        let result = archive
            .expand_context(
                "test",
                "test",
                "minutes-2026-09-14",
                "b",
                1,
                EventContextLimits {
                    max_events: 3,
                    max_bytes: usize::MAX,
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            result
                .neighbors
                .iter()
                .map(|e| e.event_id.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "c"]
        );
        assert!(!result.truncated);
        let anchor_bytes = serde_json::to_vec(&result.anchor).unwrap().len();
        assert!(matches!(archive.expand_context(
            "test", "test", "minutes-2026-09-14", "b", 1,
            EventContextLimits { max_events: 3, max_bytes: anchor_bytes },
        ), Err(ArchiveError::Invalid(message)) if message.contains("cannot make progress")));
    }
}
