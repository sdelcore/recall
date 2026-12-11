use recall::archive::{ArchiveError, EventArchive, Outcome};
use recall::contracts::EventV1;
use std::path::Path;
use tempfile::TempDir;

fn event(namespace: &str, source_id: &str, id: &str, title: &str) -> EventV1 {
    let mut value: serde_json::Value =
        serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
    value["namespace"] = namespace.into();
    value["source_id"] = source_id.into();
    value["event_id"] = id.into();
    value["content"]["value"] = title.into();
    serde_json::from_value(value).unwrap()
}

fn archive(dir: &TempDir) -> EventArchive {
    EventArchive::open(dir.path().join("events.jsonl")).unwrap()
}

#[test]
fn identities_are_scoped_by_namespace_and_source() {
    let dir = tempfile::tempdir().unwrap();
    let a = archive(&dir);

    assert_eq!(
        a.append(event("source-a", "origin-a", "same-id", "same"))
            .unwrap(),
        Outcome::Appended
    );
    assert_eq!(
        a.append(event("source-b", "origin-a", "same-id", "same"))
            .unwrap(),
        Outcome::Appended
    );
    assert_eq!(
        a.append(event("source-a", "origin-b", "same-id", "same"))
            .unwrap(),
        Outcome::Appended
    );
    assert_eq!(
        a.append(event("source-a", "origin-a", "different-id", "same"))
            .unwrap(),
        Outcome::Appended
    );
    assert_eq!(
        a.get("source-a", "origin-a", "same-id", 1)
            .unwrap()
            .unwrap()
            .source_id,
        "origin-a"
    );
    assert_eq!(
        a.get("source-a", "origin-b", "same-id", 1)
            .unwrap()
            .unwrap()
            .source_id,
        "origin-b"
    );
}

#[test]
fn suppression_blocks_exact_reads_after_restart() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let a = EventArchive::open(&path).unwrap();
    a.append(event("source-a", "origin-a", "event", "payload"))
        .unwrap();
    assert!(a.suppress("source-a", "origin-a", "event").unwrap());
    drop(a);

    let a = EventArchive::open(&path).unwrap();
    assert_eq!(a.get("source-a", "origin-a", "event", 1).unwrap(), None);
    assert_eq!(
        a.append(event("source-a", "origin-a", "event", "payload"))
            .unwrap(),
        Outcome::Suppressed
    );
    assert!(a.get("source-b", "origin-a", "event", 1).unwrap().is_none());
}

#[test]
fn lost_ack_retry_is_duplicate_and_payload_conflict_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let original = event("source-a", "origin-a", "event", "payload");
    let a = EventArchive::open(&path).unwrap();
    assert_eq!(a.append(original.clone()).unwrap(), Outcome::Appended);
    drop(a); // The append persisted, but its acknowledgement was lost.

    let a = EventArchive::open(Path::new(&path)).unwrap();
    assert_eq!(a.append(original).unwrap(), Outcome::Duplicate);
    assert!(matches!(
        a.append(event("source-a", "origin-a", "event", "changed")),
        Err(ArchiveError::Conflict)
    ));
}

#[test]
fn several_durable_events_survive_restart_and_are_discoverable() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let a = EventArchive::open(&path).unwrap();
    for (id, title) in [
        ("event-a", "payload-a"),
        ("event-b", "payload-b"),
        ("event-c", "payload-c"),
    ] {
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
        value["scope"]["id"] = "collection-a".into();
        value["namespace"] = "source-a".into();
        value["source_id"] = "origin-a".into();
        value["event_id"] = id.into();
        value["content"]["value"] = title.into();
        let durable: EventV1 = serde_json::from_value(value).unwrap();
        assert_eq!(a.append(durable).unwrap(), Outcome::Appended);
    }
    drop(a);

    let a = EventArchive::open(&path).unwrap();
    let page = a.discover("collection-a", None, None, None, None).unwrap();
    assert_eq!(
        page.events
            .iter()
            .map(|event| event.event_id.as_str())
            .collect::<Vec<_>>(),
        ["event-a", "event-b", "event-c"]
    );
    assert_eq!(
        page.events
            .iter()
            .map(|event| event.content.value.as_str().unwrap())
            .collect::<Vec<_>>(),
        ["payload-a", "payload-b", "payload-c"]
    );
    assert!(page.next_cursor.is_none());
}

#[test]
fn erase_survives_restart_and_retry_cannot_restore_payload() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let payload = "private-erasure-fixture-7d91e2";
    let original = event("source-a", "origin-a", "event", payload);
    let a = EventArchive::open(&path).unwrap();
    assert_eq!(a.append(original.clone()).unwrap(), Outcome::Appended);
    a.erase_event("source-a", "origin-a", "event").unwrap();
    drop(a);

    let a = EventArchive::open(&path).unwrap();
    assert_eq!(a.get("source-a", "origin-a", "event", 1).unwrap(), None);
    assert_eq!(a.append(original).unwrap(), Outcome::Suppressed);
    drop(a);

    let archive_contents = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| std::fs::read(entry.unwrap().path()).unwrap())
        .collect::<Vec<_>>();
    assert!(archive_contents.iter().all(|contents| !contents
        .windows(payload.len())
        .any(|window| window == payload.as_bytes())));
}

#[test]
fn scoped_erase_preserves_collection_binding_and_suppresses_replay_across_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let payload = "private-scoped-erasure-fixture-4c27";
    let mut original = event("source-a", "origin-a", "event", payload);
    original
        .scope
        .extensions
        .insert("id".into(), "collection-a".into());

    let writer = EventArchive::open(&path).unwrap();
    let eraser = EventArchive::open(&path).unwrap();
    assert_eq!(writer.append(original.clone()).unwrap(), Outcome::Appended);
    assert!(eraser
        .erase_event_scoped("collection-a", "source-a", "origin-a", "event")
        .unwrap());

    // The writer handle predates erasure; reload through its next operation must honor the ledger.
    assert_eq!(writer.append(original).unwrap(), Outcome::Suppressed);
    assert!(writer
        .get("source-a", "origin-a", "event", 1)
        .unwrap()
        .is_none());
    drop(writer);
    drop(eraser);

    let contents = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| std::fs::read(entry.unwrap().path()).unwrap())
        .collect::<Vec<_>>();
    assert!(contents.iter().all(|bytes| !bytes
        .windows(payload.len())
        .any(|window| window == payload.as_bytes())));
}

#[test]
fn interrupted_append_tail_preserves_prior_complete_events() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let a = EventArchive::open(&path).unwrap();
    let mut complete = event("source-a", "origin-a", "complete", "durable payload");
    complete
        .scope
        .extensions
        .insert("id".into(), "collection-a".into());
    a.append(complete).unwrap();
    drop(a);

    use std::io::Write;
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(br#"{"version":1,"event":"interrupted""#)
        .unwrap();

    let a = EventArchive::open(&path).unwrap();
    assert_eq!(
        a.get("source-a", "origin-a", "complete", 1)
            .unwrap()
            .unwrap()
            .content
            .value,
        "durable payload"
    );
    assert!(a
        .get("source-a", "origin-a", "partial", 1)
        .unwrap()
        .is_none());
    drop(a);
    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes.ends_with(b"\n"));
    assert!(!bytes.windows(13).any(|window| window == b"interrupted\""));
}

#[test]
fn missing_control_ledger_refuses_archive_until_restored() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let payload = "suppressed-private-fixture-4b27";
    let a = EventArchive::open(&path).unwrap();
    let mut earlier = event("source-a", "origin-a", "keep", "complete earlier event");
    earlier
        .scope
        .extensions
        .insert("id".into(), "collection-a".into());
    a.append(earlier).unwrap();
    let mut erased = event("source-a", "origin-a", "erase", payload);
    erased
        .scope
        .extensions
        .insert("id".into(), "collection-a".into());
    a.append(erased).unwrap();
    assert!(a
        .erase_event_scoped("collection-a", "source-a", "origin-a", "erase")
        .unwrap());
    drop(a);

    let ledger = dir.path().join("events.jsonl.control");
    let saved_ledger = std::fs::read(&ledger).unwrap();
    std::fs::remove_file(&ledger).unwrap();
    assert!(
        matches!(EventArchive::open(&path), Err(ArchiveError::Invalid(message)) if message.contains("control ledger missing"))
    );

    std::fs::write(&ledger, &saved_ledger).unwrap();
    std::fs::set_permissions(&ledger, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
    let a = EventArchive::open(&path).unwrap();
    assert_eq!(
        a.get("source-a", "origin-a", "keep", 1)
            .unwrap()
            .unwrap()
            .content
            .value,
        "complete earlier event"
    );
    assert!(a.get("source-a", "origin-a", "erase", 1).unwrap().is_none());
    drop(a);
    let contents = std::fs::read(&path).unwrap();
    assert!(!contents
        .windows(payload.len())
        .any(|window| window == payload.as_bytes()));
}

#[test]
fn restored_current_ledger_cleans_stale_archive_on_restart() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let payload = "suppressed-stale-fixture-92c1";
    let a = EventArchive::open(&path).unwrap();
    let mut earlier = event("source-a", "origin-a", "keep", "complete earlier event");
    earlier
        .scope
        .extensions
        .insert("id".into(), "collection-a".into());
    a.append(earlier).unwrap();
    let mut erased = event("source-a", "origin-a", "erase", payload);
    erased
        .scope
        .extensions
        .insert("id".into(), "collection-a".into());
    a.append(erased).unwrap();
    drop(a);
    let stale_archive = std::fs::read(&path).unwrap();

    let a = EventArchive::open(&path).unwrap();
    assert!(a
        .erase_event_scoped("collection-a", "source-a", "origin-a", "erase")
        .unwrap());
    drop(a);
    let current_ledger = std::fs::read(dir.path().join("events.jsonl.control")).unwrap();

    std::fs::write(&path, stale_archive).unwrap();
    std::fs::write(dir.path().join("events.jsonl.control"), current_ledger).unwrap();
    let a = EventArchive::open(&path).unwrap();
    assert_eq!(
        a.get("source-a", "origin-a", "keep", 1)
            .unwrap()
            .unwrap()
            .content
            .value,
        "complete earlier event"
    );
    assert!(a.get("source-a", "origin-a", "erase", 1).unwrap().is_none());
    drop(a);
    let contents = std::fs::read(&path).unwrap();
    assert!(!contents
        .windows(payload.len())
        .any(|window| window == payload.as_bytes()));
}

#[test]
fn stale_valid_marker_cannot_recreate_deleted_control_ledger_after_suppression() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let payload = "suppressed-stale-marker-fixture-31c8";
    let archive = EventArchive::open(&path).unwrap();
    let mut erased = event("source-a", "origin-a", "erase", payload);
    erased
        .scope
        .extensions
        .insert("id".into(), "collection-a".into());
    archive.append(erased).unwrap();
    assert!(archive
        .erase_event_scoped("collection-a", "source-a", "origin-a", "erase")
        .unwrap());
    drop(archive);

    let ledger = dir.path().join("events.jsonl.control");
    std::fs::remove_file(&ledger).unwrap();
    std::fs::write(
        dir.path().join("events.jsonl.initializing"),
        b"recall-archive-init-v1\n",
    )
    .unwrap();

    assert!(
        matches!(EventArchive::open(&path), Err(ArchiveError::Invalid(message)) if message.contains("control ledger missing"))
    );
    assert!(!ledger.exists());
}
#[test]
fn initialized_manifest_with_missing_active_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let archive = EventArchive::open(&path).unwrap();
    archive
        .append(event("source-a", "origin-a", "durable", "durable event"))
        .unwrap();
    drop(archive);

    std::fs::remove_file(&path).unwrap();
    assert!(matches!(
        EventArchive::open(&path),
        Err(ArchiveError::Invalid(message)) if message.contains("active archive missing")
    ));
}

#[test]
fn rotating_manifest_recovers_before_active_rename() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let archive = EventArchive::open(&path).unwrap();
    archive
        .append(event("source-a", "origin-a", "durable", "durable event"))
        .unwrap();
    drop(archive);

    let segment = dir.path().join("events.jsonl.segment-00000000000000000001");
    let active_new = dir.path().join("events.jsonl.new");
    std::fs::write(&active_new, b"").unwrap();
    std::fs::set_permissions(
        &active_new,
        std::os::unix::fs::PermissionsExt::from_mode(0o600),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("events.jsonl.segments"),
        serde_json::json!({
            "version": 1,
            "state": "rotating",
            "segments": [segment.file_name().unwrap().to_string_lossy().into_owned()],
        })
        .to_string()
            + "\n",
    )
    .unwrap();

    let archive = EventArchive::open(&path).unwrap();
    assert_eq!(
        archive
            .get("source-a", "origin-a", "durable", 1)
            .unwrap()
            .unwrap()
            .content
            .value,
        "durable event"
    );
    assert!(path.exists());
    assert!(!active_new.exists());
}

#[test]
fn legacy_consolidation_with_deleted_segment_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let archive = EventArchive::open(&path).unwrap();
    archive
        .append(event("source-a", "origin-a", "durable", "durable event"))
        .unwrap();
    drop(archive);

    let first = dir.path().join("events.jsonl.segment-00000000000000000001");
    let second = dir.path().join("events.jsonl.segment-00000000000000000002");
    std::fs::rename(&path, &first).unwrap();
    std::fs::write(&second, b"").unwrap();
    std::fs::set_permissions(&second, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
    std::fs::write(&path, b"").unwrap();
    std::fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
    std::fs::write(
        dir.path().join("events.jsonl.segments"),
        serde_json::json!({
            "version": 1,
            "state": "consolidating",
            "segments": [first.file_name().unwrap().to_string_lossy().into_owned(), second.file_name().unwrap().to_string_lossy().into_owned()],
        }).to_string() + "\n",
    ).unwrap();
    std::fs::remove_file(&first).unwrap();

    assert!(
        matches!(EventArchive::open(&path), Err(ArchiveError::Invalid(message)) if message.contains("legacy consolidation"))
    );
    assert!(second.exists());
}

#[test]
fn missing_active_and_manifest_rejects_append_on_open_handle() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let archive = EventArchive::open(&path).unwrap();
    archive
        .append(event("source-a", "origin-a", "first", "first event"))
        .unwrap();

    std::fs::remove_file(&path).unwrap();
    std::fs::remove_file(dir.path().join("events.jsonl.segments")).unwrap();

    assert!(archive
        .append(event("source-a", "origin-a", "second", "second event"))
        .is_err());
    assert!(!path.exists());
}

#[test]
fn missing_manifest_rejects_existing_sealed_segment_without_active() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let archive = EventArchive::open(&path).unwrap();
    archive
        .append(event("source-a", "origin-a", "first", "first event"))
        .unwrap();
    drop(archive);

    let segment = dir.path().join("events.jsonl.segment-00000000000000000001");
    std::fs::rename(&path, &segment).unwrap();
    std::fs::remove_file(dir.path().join("events.jsonl.segments")).unwrap();

    assert!(matches!(
        EventArchive::open(&path),
        Err(ArchiveError::Invalid(message)) if message.contains("active archive missing")
    ));
    assert!(!path.exists());
}

#[test]
fn tampered_sealed_segment_is_rejected_on_open_without_mutation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let archive = EventArchive::open(&path).unwrap();
    for index in 0..5 {
        let mut durable = event(
            "source-a",
            "origin-a",
            &format!("sealed-{index}"),
            &"x".repeat(900 * 1024),
        );
        durable
            .scope
            .extensions
            .insert("id".into(), "collection-a".into());
        archive.append(durable).unwrap();
    }
    drop(archive);

    let active = std::fs::read(&path).unwrap();
    assert!(active.is_empty());
    let segment = dir.path().join("events.jsonl.segment-00000000000000000001");
    assert!(segment.exists());
    let mut bytes = std::fs::read(&segment).unwrap();
    assert!(bytes.ends_with(b"\n"));
    let record_end = bytes.iter().rposition(|byte| *byte == b'\n').unwrap();
    let record_start = bytes[..record_end]
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |index| index + 1);
    bytes.truncate(record_start);
    std::fs::write(&segment, &bytes).unwrap();
    let tampered = std::fs::read(&segment).unwrap();
    let manifest = std::fs::read(dir.path().join("events.jsonl.segments")).unwrap();

    assert!(
        matches!(EventArchive::open(&path), Err(ArchiveError::Invalid(message)) if message.contains("segment digest mismatch"))
    );
    assert_eq!(std::fs::read(&segment).unwrap(), tampered);
    assert_eq!(std::fs::read(&path).unwrap(), active);
    assert_eq!(
        std::fs::read(dir.path().join("events.jsonl.segments")).unwrap(),
        manifest
    );
}

#[test]
fn open_handle_rejects_sealed_segment_tampering_before_append() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let archive = EventArchive::open(&path).unwrap();
    for index in 0..5 {
        let mut durable = event(
            "source-a",
            "origin-a",
            &format!("sealed-{index}"),
            &"x".repeat(900 * 1024),
        );
        durable
            .scope
            .extensions
            .insert("id".into(), "collection-a".into());
        archive.append(durable).unwrap();
    }
    let segment = dir.path().join("events.jsonl.segment-00000000000000000001");
    assert!(segment.exists());
    let mut bytes = std::fs::read(&segment).unwrap();
    assert!(bytes.ends_with(b"\n"));
    let record_end = bytes.iter().rposition(|byte| *byte == b'\n').unwrap();
    let record_start = bytes[..record_end]
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |index| index + 1);
    bytes.truncate(record_start);
    std::fs::write(&segment, &bytes).unwrap();
    let tampered = std::fs::read(&segment).unwrap();

    assert!(
        matches!(archive.append(event("source-a", "origin-a", "later", "later event")), Err(ArchiveError::Invalid(message)) if message.contains("segment digest mismatch"))
    );
    assert_eq!(std::fs::read(&segment).unwrap(), tampered);
    assert!(std::fs::read(&path).unwrap().is_empty());
}
