use recall::archive::{EventArchive, Outcome as ArchiveOutcome};
use recall::contracts::EventV1;
use recall::ingest::{import_jsonl, ImportPolicy, RecordOutcome};
use std::path::Path;

fn event(id: &str, payload: &str) -> EventV1 {
    let mut value: serde_json::Value =
        serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
    value["namespace"] = "org.example".into();
    value["source_id"] = "importer".into();
    value["event_id"] = id.into();
    value["scope"]["id"] = "notes".into();
    value["content"]["value"] = payload.into();
    serde_json::from_value(value).unwrap()
}

fn policy() -> ImportPolicy {
    ImportPolicy {
        namespace: "org.example".into(),
        source_id: "importer".into(),
        collection_id: "notes".into(),
        collection_name: None,
    }
}

fn jsonl(events: impl IntoIterator<Item = EventV1>) -> Vec<u8> {
    events
        .into_iter()
        .map(|event| serde_json::to_string(&event).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        .into_bytes()
        .into_iter()
        .chain(std::iter::once(b'\n'))
        .collect()
}

fn open(path: &Path) -> EventArchive {
    EventArchive::open(path).unwrap()
}

#[test]
fn batch_keeps_partial_outcomes_and_receipts_stable_across_replay_and_restart() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("events.jsonl");
    let archive = open(&path);
    // Suppression is durable before import, so the third record cannot restore it.
    archive
        .suppress("org.example", "importer", "suppressed")
        .unwrap();

    let started = chrono::Utc::now();
    let first = event("accepted", "payload");
    let mut conflict = first.clone();
    conflict.content.value = serde_json::json!("changed");
    let input = jsonl([
        first.clone(),
        first.clone(),
        conflict,
        event("suppressed", "must not return"),
        event("last", "still imported"),
    ]);
    let initial = import_jsonl(input.as_slice(), &archive, &policy()).unwrap();
    assert_eq!(
        initial.iter().map(|line| line.line).collect::<Vec<_>>(),
        [1, 2, 3, 4, 5]
    );
    assert_eq!(initial[0].outcome, RecordOutcome::Accepted);
    assert_eq!(initial[1].outcome, RecordOutcome::Duplicate);
    assert_eq!(initial[2].outcome, RecordOutcome::Conflict);
    assert_eq!(initial[3].outcome, RecordOutcome::Suppressed);
    assert_eq!(initial[4].outcome, RecordOutcome::Accepted);
    let receipt = initial[0].receipt.clone().unwrap();
    let retained = archive.event_for_receipt(&receipt).unwrap().unwrap();
    let ingested = chrono::DateTime::parse_from_rfc3339(&retained.times.ingested_at).unwrap();
    assert!(ingested >= started && ingested <= chrono::Utc::now());
    assert_eq!(retained.times.occurred_at, first.times.occurred_at);
    assert_eq!(initial[1].receipt.as_ref(), Some(&receipt));
    assert!(initial[2].receipt.is_none());
    assert!(initial[3].receipt.is_none());
    assert!(initial[4].receipt.is_some());

    // Re-importing the same batch must yield stable receipts and leave conflicts and
    // suppressions as outcomes, rather than converting them into acknowledgements.
    let replay = import_jsonl(input.as_slice(), &archive, &policy()).unwrap();
    assert_eq!(
        replay.iter().map(|line| &line.outcome).collect::<Vec<_>>(),
        vec![
            &RecordOutcome::Duplicate,
            &RecordOutcome::Duplicate,
            &RecordOutcome::Conflict,
            &RecordOutcome::Suppressed,
            &RecordOutcome::Duplicate,
        ]
    );
    assert_eq!(replay[0].receipt.as_ref(), Some(&receipt));
    assert_eq!(replay[1].receipt.as_ref(), Some(&receipt));
    assert_eq!(replay[4].receipt, initial[4].receipt);
    drop(archive);

    let restarted = open(&path);
    let after_restart = import_jsonl(input.as_slice(), &restarted, &policy()).unwrap();
    assert_eq!(after_restart[0].receipt.as_ref(), Some(&receipt));
    assert_eq!(
        restarted.event_for_receipt(&receipt).unwrap(),
        Some(retained)
    );
    assert_eq!(after_restart[3].outcome, RecordOutcome::Suppressed);
    assert_eq!(after_restart[3].receipt, None);
    assert_eq!(after_restart[2].outcome, RecordOutcome::Conflict);
    assert_eq!(
        restarted
            .get("org.example", "importer", "accepted", 1)
            .unwrap()
            .unwrap()
            .content
            .value,
        "payload"
    );
    assert_eq!(restarted.append(first).unwrap(), ArchiveOutcome::Duplicate);
}
