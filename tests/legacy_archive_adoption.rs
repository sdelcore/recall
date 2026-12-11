use assert_cmd::Command;
use serde_json::Value;
use std::fs;
use std::os::unix::fs::PermissionsExt;

fn canonical(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let mut keys = map.keys().collect::<Vec<_>>();
            keys.sort();
            format!(
                "{{{}}}",
                keys.into_iter()
                    .map(|key| format!(
                        "{}:{}",
                        serde_json::to_string(key).unwrap(),
                        canonical(&map[key])
                    ))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        }
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(canonical).collect::<Vec<_>>().join(",")
        ),
        _ => value.to_string(),
    }
}

fn legacy(dir: &tempfile::TempDir) -> (std::path::PathBuf, std::path::PathBuf) {
    let db = dir.path().join("memory.sqlite");
    let archive = dir.path().join("events.jsonl");
    let mut event: Value =
        serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
    event["namespace"] = "test".into();
    event["event_id"] = "kept".into();
    use sha2::{Digest, Sha256};
    let normalized: recall::contracts::EventV1 = serde_json::from_value(event.clone()).unwrap();
    let mut retained = serde_json::to_value(normalized).unwrap();
    retained["times"]
        .as_object_mut()
        .unwrap()
        .remove("ingested_at");
    let hash = format!("v1:{:x}", Sha256::digest(canonical(&retained).as_bytes()));
    let row = serde_json::json!({"record":"event","version":2,"event":event,"payload_hash":hash});
    fs::write(
        &archive,
        [serde_json::to_vec(&row).unwrap(), b"\n".to_vec()].concat(),
    )
    .unwrap();
    let control_path = std::path::PathBuf::from(format!("{}.control", archive.display()));
    fs::write(&control_path, b"{\"record\":\"suppression\",\"version\":1,\"namespace\":\"test\",\"source_id\":\"minutes-2026-09-14\",\"event_id\":\"blocked\"}\n").unwrap();
    fs::set_permissions(&archive, fs::Permissions::from_mode(0o600)).unwrap();
    fs::set_permissions(&control_path, fs::Permissions::from_mode(0o600)).unwrap();
    (db, archive)
}

#[test]
fn legacy_archive_is_untouched_until_explicit_adoption_and_retains_state() {
    let dir = tempfile::tempdir().unwrap();
    let (db, archive) = legacy(&dir);
    let active = fs::read(&archive).unwrap();
    let control = fs::read(format!("{}.control", archive.display())).unwrap();
    let mut cmd = Command::cargo_bin("recall").unwrap();
    cmd.env("RECALL_DB_PATH", &db)
        .args(["archive", "adopt"])
        .assert()
        .success();
    assert_eq!(fs::read(&archive).unwrap(), active);
    assert_eq!(
        fs::read(format!("{}.control", archive.display())).unwrap(),
        control
    );
    let opened = recall::archive::EventArchive::open(&archive).unwrap();
    assert!(opened
        .get("test", "minutes-2026-09-14", "kept", 1)
        .unwrap()
        .is_some());
    let mut duplicate: Value =
        serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
    duplicate["namespace"] = "test".into();
    duplicate["event_id"] = "kept".into();
    duplicate["revision"] = 1.into();
    assert_eq!(
        opened
            .append_with_receipt(serde_json::from_value(duplicate).unwrap())
            .unwrap()
            .0,
        recall::archive::Outcome::Duplicate
    );
}

#[test]
fn malformed_legacy_archive_refuses_adoption_without_modifying_data() {
    let dir = tempfile::tempdir().unwrap();
    let (db, archive) = legacy(&dir);
    fs::write(&archive, b"not json\n").unwrap();
    let active = fs::read(&archive).unwrap();
    let mut cmd = Command::cargo_bin("recall").unwrap();
    cmd.env("RECALL_DB_PATH", &db)
        .args(["archive", "adopt"])
        .assert()
        .failure();
    assert_eq!(fs::read(&archive).unwrap(), active);
    assert!(!std::path::PathBuf::from(format!("{}.ready", archive.display())).exists());
}

#[test]
fn torn_ledger_refuses_adoption_without_mutation() {
    let dir = tempfile::tempdir().unwrap();
    let (_, archive) = legacy(&dir);
    let ledger = std::path::PathBuf::from(format!("{}.control", archive.display()));
    fs::write(
        &ledger,
        b"{\"record\":\"suppression\",\"version\":1,\"namespace\":\"test\"",
    )
    .unwrap();
    let active = fs::read(&archive).unwrap();
    let control = fs::read(&ledger).unwrap();
    assert!(recall::archive::EventArchive::adopt_legacy(&archive).is_err());
    assert_eq!(fs::read(&archive).unwrap(), active);
    assert_eq!(fs::read(&ledger).unwrap(), control);
    assert!(!std::path::PathBuf::from(format!("{}.adopting", archive.display())).exists());
}

#[test]
fn manifest_without_ready_is_refused_by_normal_open() {
    let dir = tempfile::tempdir().unwrap();
    let (_, archive) = legacy(&dir);
    fs::write(
        format!("{}.segments", archive.display()),
        br#"{"version":1,"state":"ready","segments":[]}"#,
    )
    .unwrap();
    let manifest = fs::read(format!("{}.segments", archive.display())).unwrap();
    assert!(recall::archive::EventArchive::open(&archive).is_err());
    assert_eq!(
        fs::read(format!("{}.segments", archive.display())).unwrap(),
        manifest
    );
    assert!(!std::path::PathBuf::from(format!("{}.ready", archive.display())).exists());
}

#[test]
fn interrupted_adoption_retries_and_preserves_payloads() {
    let dir = tempfile::tempdir().unwrap();
    let (_, archive) = legacy(&dir);
    let active = fs::read(&archive).unwrap();
    fs::write(
        format!("{}.adopting", archive.display()),
        b"recall-archive-adopt-v1\n",
    )
    .unwrap();
    assert!(recall::archive::EventArchive::adopt_legacy(&archive).is_ok());
    assert_eq!(fs::read(&archive).unwrap(), active);
    assert!(std::path::PathBuf::from(format!("{}.ready", archive.display())).exists());
    let opened = recall::archive::EventArchive::open(&archive).unwrap();
    assert!(opened
        .get("test", "minutes-2026-09-14", "kept", 1)
        .unwrap()
        .is_some());
}

#[test]
fn adoption_marker_conflicts_are_rejected_without_changes() {
    let dir = tempfile::tempdir().unwrap();
    let (_, archive) = legacy(&dir);
    fs::write(
        format!("{}.adopting", archive.display()),
        b"recall-archive-adopt-v1\n",
    )
    .unwrap();
    fs::write(
        format!("{}.ready", archive.display()),
        b"recall-archive-ready-v1\n",
    )
    .unwrap();
    let active = fs::read(&archive).unwrap();
    let ledger = fs::read(format!("{}.control", archive.display())).unwrap();
    assert!(recall::archive::EventArchive::adopt_legacy(&archive).is_err());
    assert_eq!(fs::read(&archive).unwrap(), active);
    assert_eq!(
        fs::read(format!("{}.control", archive.display())).unwrap(),
        ledger
    );
}
