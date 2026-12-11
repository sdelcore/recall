use crate::archive::{ArchiveError, EventArchive};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const FORMAT: u8 = 1;
const MAX_EXPORT_BYTES: u64 = 1024 * 1024 * 1024;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

#[derive(Serialize, Deserialize)]
struct Bundle {
    format: u8,
    records: Vec<crate::archive::Record>,
    ledger: Vec<crate::archive::LedgerRecord>,
}

fn temp_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(
        ".tmp-{}-{}",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    PathBuf::from(name)
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// Export a complete archive snapshot, including control and suppression records.
pub fn export(archive: &EventArchive, destination: impl AsRef<Path>) -> Result<(), ArchiveError> {
    export_with_limit(archive, destination.as_ref(), MAX_EXPORT_BYTES)
}

/// Export retained event envelopes, without control records, as JSONL.
pub fn export_jsonl(
    archive: &EventArchive,
    destination: impl AsRef<Path>,
) -> Result<(), ArchiveError> {
    let (records, _) = archive.export_snapshot()?;
    publish_export(destination.as_ref(), |file| {
        let mut written = 0;
        for record in records {
            if let crate::archive::Record::Event { event, .. } = record {
                let line =
                    serde_json::to_vec(&event).map_err(|e| ArchiveError::Invalid(e.to_string()))?;
                written += line.len() as u64 + 1;
                if written > MAX_EXPORT_BYTES {
                    return Err(ArchiveError::Invalid(
                        "archive export exceeds size limit".into(),
                    ));
                }
                file.write_all(&line)?;
                file.write_all(b"\n")?;
            }
        }
        Ok(())
    })
}

fn export_with_limit(
    archive: &EventArchive,
    destination: &Path,
    max_bytes: u64,
) -> Result<(), ArchiveError> {
    let (records, ledger) = archive.export_snapshot()?;
    let bytes = serde_json::to_vec(&Bundle {
        format: FORMAT,
        records,
        ledger,
    })
    .map_err(|e| ArchiveError::Invalid(e.to_string()))?;
    if bytes.len() as u64 > max_bytes {
        return Err(ArchiveError::Invalid(
            "archive export exceeds size limit".into(),
        ));
    }
    publish_export(destination, |file| Ok(file.write_all(&bytes)?))
}

fn publish_export(
    destination: &Path,
    write: impl FnOnce(&mut std::fs::File) -> Result<(), ArchiveError>,
) -> Result<(), ArchiveError> {
    let temporary = temp_path(destination);
    use std::os::unix::fs::OpenOptionsExt;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temporary)?;
    let result = (|| {
        write(&mut file)?;
        file.sync_all()?;
        fs::hard_link(&temporary, destination)?;
        fs::remove_file(&temporary)?;
        std::fs::File::open(parent(destination))?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}
/// Restore a bounded export to a new directory using exclusive atomic publication.
pub fn restore(
    source: impl AsRef<Path>,
    destination: impl AsRef<Path>,
) -> Result<EventArchive, ArchiveError> {
    restore_with_controls(source, destination, None)
}

/// Restore a snapshot, optionally applying the ledger from a newer trusted export.
pub fn restore_with_controls(
    source: impl AsRef<Path>,
    destination: impl AsRef<Path>,
    current_controls: Option<&Path>,
) -> Result<EventArchive, ArchiveError> {
    let mut bundle = read_bundle(source.as_ref())?;
    if let Some(current) = current_controls {
        bundle.ledger.extend(read_bundle(current)?.ledger);
    }
    publish_restore(bundle, destination.as_ref())
}

fn read_bundle(source: &Path) -> Result<Bundle, ArchiveError> {
    let mut bytes = Vec::new();
    std::fs::File::open(source)?
        .take(MAX_EXPORT_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_EXPORT_BYTES {
        return Err(ArchiveError::Invalid(
            "archive export exceeds 1 GiB limit".into(),
        ));
    }
    let bundle: Bundle = serde_json::from_slice(&bytes)
        .map_err(|e| ArchiveError::Invalid(format!("invalid archive export: {e}")))?;
    if bundle.format != FORMAT {
        return Err(ArchiveError::Invalid(
            "unsupported archive export version".into(),
        ));
    }
    Ok(bundle)
}

fn publish_restore(bundle: Bundle, destination: &Path) -> Result<EventArchive, ArchiveError> {
    let parent = parent(destination);
    let stage = temp_path(destination);
    use std::os::unix::fs::DirBuilderExt;
    let mut builder = fs::DirBuilder::new();
    builder.mode(0o700).create(&stage)?;
    let staged_archive = stage.join("events.jsonl");
    let result: Result<(), ArchiveError> = (|| {
        use std::os::unix::fs::OpenOptionsExt;
        let mut archive = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&staged_archive)?;
        for record in &bundle.records {
            serde_json::to_writer(&mut archive, record)
                .map_err(|e| ArchiveError::Invalid(e.to_string()))?;
            archive.write_all(b"\n")?;
        }
        archive.sync_all()?;
        let ledger_path = stage.join("events.jsonl.control");
        let mut ledger = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&ledger_path)?;
        for record in &bundle.ledger {
            serde_json::to_writer(&mut ledger, record)
                .map_err(|e| ArchiveError::Invalid(e.to_string()))?;
            ledger.write_all(b"\n")?;
        }
        ledger.sync_all()?;
        std::fs::File::open(&stage)?.sync_all()?;

        let staged_path = stage.join("events.jsonl");
        // The private stage contains only validated JSON records generated above.
        EventArchive::adopt_legacy(&staged_path)?;
        EventArchive::open(&staged_path)?;
        std::fs::File::open(&stage)?.sync_all()?;
        let stage_name = stage
            .file_name()
            .ok_or_else(|| ArchiveError::Invalid("restore stage has no name".into()))?;
        let destination_name = destination
            .file_name()
            .ok_or_else(|| ArchiveError::Invalid("restore destination has no name".into()))?;
        let parent_fd = std::fs::File::open(parent)?;
        rustix::fs::renameat_with(
            &parent_fd,
            stage_name,
            &parent_fd,
            destination_name,
            rustix::fs::RenameFlags::NOREPLACE,
        )
        .map_err(std::io::Error::from)?;
        std::fs::File::open(parent)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&stage);
    }
    result?;
    EventArchive::open(destination.join("events.jsonl"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_never_deletes_an_unowned_temp_collision() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let destination = dir.path().join("backup.json");
        let sequence = NEXT_TEMP.load(Ordering::Relaxed);
        let collision = PathBuf::from(format!(
            "{}.tmp-{}-{sequence}",
            destination.display(),
            std::process::id()
        ));
        fs::write(&collision, "preserve").unwrap();
        assert!(export(&archive, &destination).is_err());
        assert_eq!(fs::read_to_string(collision).unwrap(), "preserve");
    }

    #[test]
    fn oversized_export_is_not_published() {
        let dir = tempfile::tempdir().unwrap();
        let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
        let destination = dir.path().join("backup.json");
        let error = export_with_limit(&archive, &destination, 1).unwrap_err();
        assert!(matches!(error, ArchiveError::Invalid(_)));
        assert!(!destination.exists());
    }
}
