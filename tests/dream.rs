mod common;

use anyhow::Result;
use async_trait::async_trait;
use recall::archive::{EventArchive, Outcome};
use recall::contracts::EventV1;
use recall::dream::{
    apply, propose, DreamProposal, DreamProvider, Suggestion, MAX_EVIDENCE_BYTES,
    MAX_PROPOSAL_BYTES,
};
use recall::memory::EventReference;
use std::sync::Mutex;
use tempfile::TempDir;

struct Fixture {
    _dir: TempDir,
    archive: EventArchive,
    reference: EventReference,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let archive = EventArchive::open(dir.path().join("events.jsonl")).unwrap();
    let event = event();
    let reference = EventReference {
        namespace: event.namespace.clone(),
        source_id: event.source_id.clone(),
        event_id: event.event_id.clone(),
        revision: event.revision,
    };
    assert_eq!(archive.append(event).unwrap(), Outcome::Appended);
    Fixture {
        _dir: dir,
        archive,
        reference,
    }
}

fn event() -> EventV1 {
    let mut value: serde_json::Value =
        serde_json::from_slice(include_bytes!("fixtures/http-event.jsonl")).unwrap();
    value["scope"]["id"] = "notes".into();
    value["scope"]["project"] = "fixture-project".into();
    value["scope"]["environment"] = "fixture-env".into();
    value["scope"]["branch"] = "main".into();
    serde_json::from_value(value).unwrap()
}

struct FakeProvider {
    seen: Mutex<Option<String>>,
    suggestion: Suggestion,
}

#[async_trait]
impl DreamProvider for FakeProvider {
    async fn propose(&self, evidence: &str) -> Result<Suggestion> {
        assert!(evidence.len() <= MAX_EVIDENCE_BYTES);
        *self.seen.lock().unwrap() = Some(evidence.into());
        Ok(self.suggestion.clone())
    }
}

fn provider() -> FakeProvider {
    FakeProvider {
        seen: Mutex::new(None),
        suggestion: Suggestion {
            content: "A concise synthetic memory.".into(),
            rationale: "Supported by the fixture event.".into(),
            usage: Some(recall::dream::ProviderUsage {
                model: "fixture/model-v1".into(),
                prompt_version: "fixture-prompt-v2".into(),
                input_tokens: 42,
                output_tokens: 12,
                cost_microusd: Some(25),
            }),
        },
    }
}

#[tokio::test]
async fn proposal_is_serializable_bounded_and_apply_replays_same_memory() {
    let f = fixture();
    let provider = provider();
    let proposal = propose(&f.archive, "notes", f.reference.clone(), &provider)
        .await
        .unwrap();
    let serialized = serde_json::to_vec(&proposal).unwrap();
    assert!(serialized.len() <= MAX_PROPOSAL_BYTES);
    assert_eq!(
        serde_json::from_slice::<DreamProposal>(&serialized).unwrap(),
        proposal
    );
    assert!(provider
        .seen
        .lock()
        .unwrap()
        .as_deref()
        .unwrap()
        .contains("secret fixture evidence payload"));
    let search = || {
        recall::memory::MemoryStore::with_event_archive(&f.archive, "notes", |store| {
            store.search_current("concise synthetic", 5, 4096)
        })
        .unwrap()
    };
    assert!(search().is_empty(), "dry-run must not publish a memory");
    let first = apply(&f.archive, "notes", proposal.clone()).unwrap();
    let reopened = EventArchive::open(f.archive.path()).unwrap();
    let replay = apply(&reopened, "notes", proposal).unwrap();
    assert_eq!(first, replay);
    let unused_provider = self::provider();
    let error = propose(&reopened, "notes", f.reference.clone(), &unused_provider)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("already applied or forgotten"));
    assert!(unused_provider.seen.lock().unwrap().is_none());
    assert_eq!(first.content, "A concise synthetic memory.");
    assert_eq!(first.sources[0].event.as_ref(), Some(&f.reference));
    assert_eq!(first.recall.attributes["dream_model"], "fixture/model-v1");
    assert_eq!(
        first.recall.attributes["dream_prompt_version"],
        "fixture-prompt-v2"
    );
    assert_eq!(first.recall.attributes["dream_input_tokens"], "42");
    assert_eq!(first.recall.attributes["dream_output_tokens"], "12");
    assert_eq!(first.recall.attributes["dream_cost_microusd"], "25");
    let path = f
        ._dir
        .path()
        .join("managed/notes")
        .join(format!("{}.md", first.id));
    let body = std::fs::read_to_string(path).unwrap();
    let metadata: serde_json::Value = serde_json::from_str(
        body.lines()
            .nth(1)
            .unwrap()
            .strip_prefix("recall: ")
            .unwrap(),
    )
    .unwrap();
    assert_eq!(metadata["evidence"][0]["kind"], "derived");
    assert_eq!(metadata["evidence"][0]["derivation"], "dream-v1");
    let results = search();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].id, first.id);
    assert_eq!(results[0].sources[0].event.as_ref(), Some(&f.reference));
    assert_eq!(results[0].recall.attributes["project"], "fixture-project");
    assert_eq!(results[0].recall.attributes["environment"], "fixture-env");
    assert_eq!(results[0].recall.attributes["branch"], "main");
    assert_eq!(
        results[0].freshness,
        recall::memory::MemoryFreshness::NeedsReview
    );
}

#[tokio::test]
async fn malformed_source_scope_never_reaches_the_provider() {
    let f = fixture();
    let mut input = event();
    input.event_id = "invalid-scope".into();
    input
        .scope
        .extensions
        .insert("project".into(), serde_json::json!([]));
    let reference = EventReference {
        event_id: input.event_id.clone(),
        ..f.reference
    };
    f.archive.append(input).unwrap();
    let provider = provider();
    let error = propose(&f.archive, "notes", reference, &provider)
        .await
        .unwrap_err();
    assert!(provider.seen.lock().unwrap().is_none());
    assert!(error
        .to_string()
        .contains("invalid source project scope label"));
}

#[tokio::test]
async fn invalid_usage_cannot_be_proposed_or_applied() {
    let f = fixture();
    let mut fake = provider();
    let mut proposal = propose(&f.archive, "notes", f.reference.clone(), &fake)
        .await
        .unwrap();
    fake.suggestion.usage.as_mut().unwrap().model = "invalid\nmodel".into();
    assert!(propose(&f.archive, "notes", f.reference, &fake)
        .await
        .is_err());
    proposal.suggestion.usage = fake.suggestion.usage;
    assert!(apply(&f.archive, "notes", proposal).is_err());
}

#[tokio::test]
async fn proposal_refuses_suppressed_source_and_wrong_collection() {
    let f = fixture();
    let provider = provider();
    assert!(propose(&f.archive, "other", f.reference.clone(), &provider)
        .await
        .is_err());
    assert!(f
        .archive
        .erase_event_scoped(
            "notes",
            &f.reference.namespace,
            &f.reference.source_id,
            &f.reference.event_id
        )
        .unwrap());
    assert!(propose(&f.archive, "notes", f.reference, &provider)
        .await
        .is_err());
}

#[tokio::test]
async fn summaries_derivatives_and_copied_recall_results_never_reach_the_provider() {
    use recall::contracts::FidelityLevel;

    let f = fixture();
    let provider = provider();
    for (id, level, transformation) in [
        ("summary", FidelityLevel::Summarized, None),
        ("derived", FidelityLevel::Derived, None),
        (
            "copied",
            FidelityLevel::Verbatim,
            Some("recall_result_copy"),
        ),
    ] {
        let mut input = event();
        input.event_id = id.into();
        input.fidelity.level = level;
        input.provenance.transformations = transformation.map(|tag| vec![tag.into()]);
        let reference = EventReference {
            event_id: input.event_id.clone(),
            ..f.reference.clone()
        };
        assert_eq!(f.archive.append(input).unwrap(), Outcome::Appended);
        let error = propose(&f.archive, "notes", reference, &provider)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("original evidence"));
        assert!(provider.seen.lock().unwrap().is_none());
    }
}

#[tokio::test]
async fn hermes_compression_summary_is_retained_but_never_sent_for_dreaming() {
    use recall::adapters::{hermes, hermes_events};
    use recall::contracts::FidelityLevel;

    let f = fixture();
    let db = f._dir.path().join("state.db");
    let connection = rusqlite::Connection::open(&db).unwrap();
    // Storage columns and defaults from Hermes v0.23.6, schema 34.
    connection.execute_batch("CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT NOT NULL, title TEXT, parent_session_id TEXT, started_at REAL NOT NULL);
        CREATE TABLE messages(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL REFERENCES sessions(id), role TEXT NOT NULL, content TEXT, timestamp REAL NOT NULL, _compressed_summary INTEGER NOT NULL DEFAULT 0, active INTEGER NOT NULL DEFAULT 1, compacted INTEGER NOT NULL DEFAULT 0);
        INSERT INTO sessions(id,source,started_at) VALUES('generation','cli',1);
        INSERT INTO messages(session_id,role,content,timestamp,active,compacted) VALUES('generation','assistant','original',2,0,1);
        INSERT INTO messages(session_id,role,content,timestamp,_compressed_summary) VALUES('generation','assistant','summary',3,1);").unwrap();
    drop(connection);
    let sessions = hermes::read_sessions(db).unwrap();
    let mut events = hermes_events::to_events(
        &sessions[0],
        &f.reference.namespace,
        &f.reference.source_id,
        "notes",
        "2026-12-02T00:00:00Z",
    );
    assert_eq!(events[0].fidelity.level, FidelityLevel::Verbatim);
    let summary = events.pop().unwrap();
    assert_eq!(summary.fidelity.level, FidelityLevel::Summarized);
    for (revision, fidelity) in [
        (summary.revision, FidelityLevel::Summarized),
        (1, FidelityLevel::Verbatim),
    ] {
        let mut stored = summary.clone();
        stored.fidelity.level = fidelity;
        stored.revision = revision;
        let reference = EventReference {
            event_id: stored.event_id.clone(),
            revision,
            ..f.reference.clone()
        };
        assert_eq!(f.archive.append(stored).unwrap(), Outcome::Appended);
        let provider = provider();
        let error = propose(&f.archive, "notes", reference, &provider)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("original evidence"));
        assert!(provider.seen.lock().unwrap().is_none());
    }
}

#[tokio::test]
async fn apply_rejects_wrong_scope_and_inconsistent_key() {
    let f = fixture();
    let proposal = propose(&f.archive, "notes", f.reference.clone(), &provider())
        .await
        .unwrap();
    let mut tampered = proposal.clone();
    tampered.idempotency_key = "changed".into();
    assert!(apply(&f.archive, "notes", tampered).is_err());
    let mut bad_collection = proposal;
    bad_collection.collection_id = "other".into();
    assert!(apply(&f.archive, "notes", bad_collection).is_err());
}

#[tokio::test]
async fn apply_refuses_a_newer_source_revision() {
    let f = fixture();
    let proposal = propose(&f.archive, "notes", f.reference.clone(), &provider())
        .await
        .unwrap();
    let mut revised = event();
    revised.revision += 1;
    assert_eq!(f.archive.append(revised).unwrap(), Outcome::Appended);
    assert!(apply(&f.archive, "notes", proposal)
        .unwrap_err()
        .to_string()
        .contains("another retained revision"));
    let provider = provider();
    let error = propose(&f.archive, "notes", f.reference.clone(), &provider)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("another retained revision"));
    assert!(provider.seen.lock().unwrap().is_none());
}

#[tokio::test]
async fn context_omits_dream_after_source_revision_changes() {
    let f = fixture();
    let proposal = propose(&f.archive, "notes", f.reference.clone(), &provider())
        .await
        .unwrap();
    let dream = apply(&f.archive, "notes", proposal).unwrap();
    let context = || {
        recall::memory::MemoryStore::with_event_archive(&f.archive, "notes", |store| {
            store.list_current(5, 4096)
        })
        .unwrap()
    };
    assert_eq!(context()[0].id, dream.id);

    let mut revised = event();
    revised.revision += 1;
    assert_eq!(f.archive.append(revised).unwrap(), Outcome::Appended);
    assert!(context().is_empty());
    let hits = recall::memory::MemoryStore::with_event_archive(&f.archive, "notes", |store| {
        store.search(
            "concise synthetic",
            5,
            4096,
            recall::memory::MemoryView::All,
        )
    })
    .unwrap();
    assert_eq!(hits[0].id, dream.id);
    assert!(hits[0].source_revision_changed);
}

#[tokio::test]
async fn replaying_an_applied_proposal_cannot_overwrite_a_human_correction() {
    use recall::memory::MemoryStore;

    let f = fixture();
    let proposal = propose(&f.archive, "notes", f.reference.clone(), &provider())
        .await
        .unwrap();
    let original = apply(&f.archive, "notes", proposal.clone()).unwrap();
    let correction_scope = recall::memory::RecallNamespace::with_scope(
        "dream".into(),
        None,
        Some("fixture-project".into()),
        Some("fixture-env".into()),
        Some("main".into()),
    )
    .unwrap()
    .with_revision_author("cli-local");
    let corrected = MemoryStore::with_event_archive(&f.archive, "notes", |store| {
        store.update(
            &original.id,
            &original.revision,
            "Manually corrected memory.",
            original.sources.clone(),
            correction_scope,
            "review-correction",
        )
    })
    .unwrap();
    assert_eq!(corrected.recall.attributes["revision_author"], "cli-local");
    assert_eq!(corrected.recall.attributes["derived_by"], "dream-v1");
    assert_eq!(
        corrected.recall.attributes["dream_model"],
        "fixture/model-v1"
    );

    let reopened = EventArchive::open(f.archive.path()).unwrap();
    assert_eq!(apply(&reopened, "notes", proposal).unwrap(), original);
    let current =
        MemoryStore::with_event_archive(&reopened, "notes", |store| store.read(&original.id))
            .unwrap();
    assert_eq!(current, corrected);
}

#[tokio::test]
async fn forgetting_the_source_erases_the_draft_and_blocks_replay() {
    let f = fixture();
    let proposal = propose(&f.archive, "notes", f.reference.clone(), &provider())
        .await
        .unwrap();
    let memory = apply(&f.archive, "notes", proposal.clone()).unwrap();
    assert!(recall::memory::erase_event_and_derivatives(
        &f.archive,
        "notes",
        &f.reference.namespace,
        &f.reference.source_id,
        &f.reference.event_id,
    )
    .unwrap());
    assert!(!f
        ._dir
        .path()
        .join("managed/notes")
        .join(format!("{}.md", memory.id))
        .exists());
    let reopened = EventArchive::open(f.archive.path()).unwrap();
    assert!(apply(&reopened, "notes", proposal).is_err());
}

#[test]
fn reviewed_proposal_can_be_applied_using_the_registered_collection() {
    let sandbox = common::RecallSandbox::new();
    let vault = tempfile::tempdir().unwrap();
    sandbox
        .cmd()
        .args(["collection", "add"])
        .arg(vault.path())
        .args(["--name", "notes"])
        .assert()
        .success();
    let manifest = recall::manifest::Manifest::load(recall::manifest::Manifest::path_for_database(
        sandbox.db_path(),
    ))
    .unwrap();
    let id = &manifest.collections[0].id;
    let archive = EventArchive::open(sandbox.home.path().join("events.jsonl")).unwrap();
    let mut event = event();
    event
        .scope
        .extensions
        .insert("id".into(), serde_json::json!(id));
    let reference = EventReference {
        namespace: event.namespace.clone(),
        source_id: event.source_id.clone(),
        event_id: event.event_id.clone(),
        revision: event.revision,
    };
    assert_eq!(archive.append(event).unwrap(), Outcome::Appended);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let proposal = runtime
        .block_on(propose(&archive, id, reference.clone(), &provider()))
        .unwrap();
    let path = sandbox.home.path().join("proposal.json");
    std::fs::write(&path, serde_json::to_vec(&proposal).unwrap()).unwrap();
    let output = sandbox
        .cmd()
        .args(["dream", "--collection", "notes", "apply"])
        .arg(path)
        .assert()
        .success();
    let memory: recall::memory::Memory =
        serde_json::from_slice(&output.get_output().stdout).unwrap();
    assert_eq!(memory.sources[0].event.as_ref(), Some(&reference));
    assert_eq!(memory.content, "A concise synthetic memory.");

    #[cfg(unix)]
    {
        let fifo = sandbox.home.path().join("proposal.fifo");
        rustix::fs::mknodat(
            rustix::fs::CWD,
            &fifo,
            rustix::fs::FileType::Fifo,
            rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
            0,
        )
        .unwrap();
        sandbox
            .cmd()
            .args(["dream", "--collection", "notes", "apply"])
            .arg(fifo)
            .timeout(std::time::Duration::from_secs(5))
            .assert()
            .failure()
            .stderr(predicates::str::contains("must be a regular file"));
    }
}

#[tokio::test]
async fn proposal_is_not_returned_if_source_is_forgotten_during_generation() {
    struct ErasingProvider<'a>(&'a Fixture);
    #[async_trait]
    impl DreamProvider for ErasingProvider<'_> {
        async fn propose(&self, _: &str) -> Result<Suggestion> {
            let f = self.0;
            assert!(recall::memory::erase_event_and_derivatives(
                &f.archive,
                "notes",
                &f.reference.namespace,
                &f.reference.source_id,
                &f.reference.event_id,
            )?);
            Ok(provider().suggestion)
        }
    }

    let f = fixture();
    let error = propose(
        &f.archive,
        "notes",
        f.reference.clone(),
        &ErasingProvider(&f),
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("became unavailable"));
}
