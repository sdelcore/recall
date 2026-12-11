//! Managed-memory freshness is a review signal, not source-revision validation.

use recall::memory::{MemoryFreshness, MemoryStore, RecallNamespace, SourceReference};
use std::collections::HashMap;
use tempfile::tempdir;

fn recall_namespace() -> RecallNamespace {
    RecallNamespace {
        namespace: "project".into(),
        attributes: HashMap::new(),
    }
}

fn source(revision: u64) -> SourceReference {
    SourceReference {
        source: format!("event-archive@revision-{revision}"),
        locator: Some("event-1".into()),
        event: None,
        document: None,
    }
}

#[test]
fn typed_event_provenance_is_rejected_until_erasure_coordination_exists() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::new(dir.path());
    let event_source = SourceReference {
        source: "event-archive".into(),
        locator: Some("event-1".into()),
        event: Some(recall::memory::EventReference {
            namespace: "project".into(),
            source_id: "source-1".into(),
            event_id: "event-1".into(),
            revision: 1,
        }),
        document: None,
    };

    let result = store.create(
        "derived",
        "Keep the cache",
        vec![event_source],
        recall_namespace(),
        "create",
    );

    assert!(matches!(
        result,
        Err(recall::memory::MemoryError::Invalid(message))
            if message.contains("typed event references are unavailable")
    ));
    assert!(matches!(
        store.read("derived"),
        Err(recall::memory::MemoryError::NotFound)
    ));
}

#[test]
fn changed_source_revision_does_not_change_managed_memory_or_clear_review_signal() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::new(dir.path());
    let original = store
        .create(
            "decision",
            "Keep the cache",
            vec![source(1)],
            recall_namespace(),
            "create",
        )
        .unwrap();

    // The archive may advance independently; managed memory is unchanged until explicitly updated.
    let current = store.read("decision").unwrap();
    assert_eq!(current, original);
    assert_eq!(current.sources, vec![source(1)]);

    let listed = store.list_current(10, 4096).unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].revision, original.revision);
    assert_eq!(listed[0].sources, vec![source(1)]);
    assert_eq!(listed[0].freshness, MemoryFreshness::NeedsReview);

    let searched = store.search_current("cache", 10, 4096).unwrap();
    assert_eq!(searched.len(), 1);
    assert_eq!(searched[0].freshness, MemoryFreshness::NeedsReview);
    assert_eq!(searched[0].sources, vec![source(1)]);

    // A new source revision is adopted only through an explicit managed-memory update.
    let updated = store
        .update(
            "decision",
            &original.revision,
            "Keep the cache",
            vec![source(2)],
            recall_namespace(),
            "update",
        )
        .unwrap();
    assert_ne!(updated.revision, original.revision);
    assert_eq!(updated.sources, vec![source(2)]);
}

#[test]
fn another_retained_event_revision_flags_review_without_rewriting_the_memory() {
    use recall::{archive::EventArchive, contracts::EventV1, memory::EventReference};
    let dir = tempdir().unwrap();
    let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
    let mut raw: serde_json::Value =
        serde_json::from_str(include_str!("../schemas/event-v1.example.json")).unwrap();
    raw["scope"]["id"] = "project".into();
    let mut event: EventV1 = serde_json::from_value(raw).unwrap();
    archive.append(event.clone()).unwrap();
    let citation = SourceReference {
        source: "archive".into(),
        locator: None,
        event: Some(EventReference {
            namespace: event.namespace.clone(),
            source_id: event.source_id.clone(),
            event_id: event.event_id.clone(),
            revision: event.revision,
        }),
        document: None,
    };
    let original = MemoryStore::with_event_archive(&archive, "project", |store| {
        let memory = store.create(
            "decision",
            "Keep the cache",
            vec![citation],
            recall_namespace(),
            "create",
        )?;
        assert!(!store.list_current(10, 4096)?[0].source_revision_changed);
        Ok(memory)
    })
    .unwrap();
    event.revision += 1;
    archive.append(event).unwrap();
    MemoryStore::with_event_archive(&archive, "project", |store| {
        let current = store.search_current("cache", 10, 4096)?;
        assert!(current[0].source_revision_changed);
        assert_eq!(current[0].freshness, MemoryFreshness::NeedsReview);
        assert_eq!(store.read("decision")?, original);
        Ok(())
    })
    .unwrap();
}

#[test]
fn ordinary_memory_cannot_be_recreated_after_forget() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::new(dir.path());
    store
        .create(
            "decision",
            "Keep the cache",
            vec![source(1)],
            recall_namespace(),
            "create",
        )
        .unwrap();
    store.forget("decision").unwrap();

    assert!(matches!(
        store.create(
            "decision",
            "Replayed content",
            vec![source(1)],
            recall_namespace(),
            "replay"
        ),
        Err(recall::memory::MemoryError::Forgotten)
    ));
    assert!(matches!(
        store.read("decision"),
        Err(recall::memory::MemoryError::Forgotten)
    ));
}
