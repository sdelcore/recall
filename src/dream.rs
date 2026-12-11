use crate::archive::{payload_hash, EventArchive};
use crate::contracts::{EventV1, FidelityLevel};
use crate::memory::{EventReference, Memory, MemoryStore, RecallNamespace, SourceReference};
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const MAX_EVIDENCE_BYTES: usize = 64 * 1024;
pub const MAX_SUGGESTION_BYTES: usize = 16 * 1024;
pub const MAX_PROPOSAL_BYTES: usize = 32 * 1024;
const MEMORY_CONTENT_BYTES: usize = 8 * 1024;
const MEMORY_ID_PREFIX: &str = "dream-";
const REQUEST_KEY_PREFIX: &str = "dream-";

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Suggestion {
    pub content: String,
    pub rationale: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<ProviderUsage>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderUsage {
    pub model: String,
    pub prompt_version: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_microusd: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DreamProposal {
    pub collection_id: String,
    pub source: EventReference,
    pub source_payload_hash: String,
    pub suggestion: Suggestion,
    pub idempotency_key: String,
}

#[async_trait]
pub trait DreamProvider: Send + Sync {
    async fn propose(&self, evidence: &str) -> Result<Suggestion>;
}

/// Builds a bounded, local dry-run proposal. Provider output is untrusted and
/// is constrained to the explicit suggestion fields; raw evidence is never
/// copied into the proposal. This does not establish factual correctness.
pub async fn propose(
    archive: &EventArchive,
    collection_id: &str,
    source: EventReference,
    provider: &dyn DreamProvider,
) -> Result<DreamProposal> {
    validate_component(collection_id, "collection id")?;
    let (event, source_payload_hash, idempotency_key) =
        dream_source(archive, collection_id, &source)?;
    let evidence = bounded_evidence(&event)?;
    let suggestion = provider.propose(&evidence).await?;
    let (_, current_hash, _) = dream_source(archive, collection_id, &source)
        .context("source event became unavailable during proposal generation")?;
    if current_hash != source_payload_hash {
        bail!("source event changed during proposal generation");
    }
    validate_suggestion(&suggestion)?;
    let proposal = DreamProposal {
        collection_id: collection_id.into(),
        source,
        source_payload_hash,
        suggestion,
        idempotency_key,
    };
    if serde_json::to_vec(&proposal)?.len() > MAX_PROPOSAL_BYTES {
        bail!("dream proposal exceeds size limit");
    }
    Ok(proposal)
}

/// Applies a proposal only while its scoped event and retained-revision state
/// remain unchanged. This uses the managed-memory mutation API and deterministic
/// request key for replay; it cannot prove operator review or suggestion truth.
pub fn apply(
    archive: &EventArchive,
    collection_id: &str,
    proposal: DreamProposal,
) -> Result<Memory> {
    validate_component(collection_id, "collection id")?;
    if proposal.collection_id != collection_id {
        bail!("proposal collection does not match requested collection");
    }
    validate_suggestion(&proposal.suggestion)?;
    if serde_json::to_vec(&proposal)?.len() > MAX_PROPOSAL_BYTES {
        bail!("dream proposal exceeds size limit");
    }
    let expected_key = derive_key(
        collection_id,
        &proposal.source,
        &proposal.source_payload_hash,
    )?;
    if proposal.idempotency_key != expected_key {
        bail!("proposal idempotency key is invalid");
    }
    let id = format!("{MEMORY_ID_PREFIX}{}", proposal.idempotency_key);
    let key = format!("{REQUEST_KEY_PREFIX}{}", proposal.idempotency_key);
    let source = SourceReference {
        source: format!(
            "event:{}/{}/{}",
            proposal.source.namespace, proposal.source.source_id, proposal.source.event_id
        ),
        locator: Some(format!("revision:{}", proposal.source.revision)),
        event: Some(proposal.source.clone()),
        document: None,
    };
    let mut attributes =
        std::collections::HashMap::from([("derived_by".into(), "dream-v1".into())]);
    if let Some(usage) = &proposal.suggestion.usage {
        attributes.extend([
            ("dream_model".into(), usage.model.clone()),
            ("dream_prompt_version".into(), usage.prompt_version.clone()),
            ("dream_input_tokens".into(), usage.input_tokens.to_string()),
            (
                "dream_output_tokens".into(),
                usage.output_tokens.to_string(),
            ),
        ]);
        if let Some(cost) = usage.cost_microusd {
            attributes.insert("dream_cost_microusd".into(), cost.to_string());
        }
    }
    let content = proposal.suggestion.content.clone();
    let expected_hash = proposal.source_payload_hash.clone();
    let event_ref = proposal.source.clone();
    let memory = archive.with_scoped_events(collection_id, |lookup, has_other_revision| {
        let event = lookup(
            &event_ref.namespace,
            &event_ref.source_id,
            &event_ref.event_id,
            event_ref.revision,
        )
        .ok_or_else(|| {
            crate::archive::ArchiveError::Invalid(
                "source event is missing, suppressed, or outside the collection".into(),
            )
        })?;
        validate_source_fidelity(event)?;
        if payload_hash(event)? != expected_hash {
            return Err(crate::archive::ArchiveError::Invalid(
                "source event payload changed since proposal".into(),
            ));
        }
        if has_other_revision(
            &event_ref.namespace,
            &event_ref.source_id,
            &event_ref.event_id,
            event_ref.revision,
        ) {
            return Err(crate::archive::ArchiveError::Invalid(
                "source has another retained revision".into(),
            ));
        }
        let mut recall = dream_scope(event)?;
        recall.attributes.extend(attributes);
        let store = MemoryStore::for_scoped_events(
            archive.path(),
            collection_id,
            lookup,
            has_other_revision,
        );
        store
            .create(&id, &content, vec![source], recall, &key)
            .map_err(|error| crate::archive::ArchiveError::Invalid(error.to_string()))
    })?;
    Ok(memory)
}

fn validate_component(value: &str, label: &str) -> Result<()> {
    if value.is_empty()
        || value.len() > 128
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
    {
        bail!("invalid {label}");
    }
    Ok(())
}

fn validate_suggestion(suggestion: &Suggestion) -> Result<()> {
    let content_size = suggestion.content.len();
    let rationale_size = suggestion.rationale.len();
    if content_size == 0 || content_size > MEMORY_CONTENT_BYTES {
        bail!("suggested content must be non-empty and at most {MEMORY_CONTENT_BYTES} bytes");
    }
    if rationale_size == 0 || rationale_size > 4096 {
        bail!("suggestion rationale must be non-empty and at most 4096 bytes");
    }
    if content_size + rationale_size > MAX_SUGGESTION_BYTES {
        bail!("suggestion exceeds size limit");
    }
    if let Some(usage) = &suggestion.usage {
        for label in [&usage.model, &usage.prompt_version] {
            if label.is_empty()
                || label.len() > 128
                || !label
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.:/@".contains(&b))
            {
                bail!("invalid provider model or prompt version label");
            }
        }
    }
    Ok(())
}

fn dream_source(
    archive: &EventArchive,
    collection: &str,
    source: &EventReference,
) -> Result<(EventV1, String, String)> {
    use crate::{archive::ArchiveError, memory::MemoryError};
    Ok(
        archive.with_scoped_events(collection, |lookup, has_other_revision| {
            let args = (
                &source.namespace,
                &source.source_id,
                &source.event_id,
                source.revision,
            );
            let event = lookup(args.0, args.1, args.2, args.3).ok_or_else(|| {
                ArchiveError::Invalid(
                    "source event is missing, suppressed, or outside the collection".into(),
                )
            })?;
            validate_source_fidelity(event)?;
            dream_scope(event)?;
            if has_other_revision(args.0, args.1, args.2, args.3) {
                return Err(ArchiveError::Invalid(
                    "source has another retained revision".into(),
                ));
            }
            let hash = payload_hash(event)?;
            let key = derive_key(collection, source, &hash)
                .map_err(|error| ArchiveError::Invalid(error.to_string()))?;
            let store = MemoryStore::for_scoped_events(
                archive.path(),
                collection,
                lookup,
                has_other_revision,
            );
            match store.read(&format!("{MEMORY_ID_PREFIX}{key}")) {
                Err(MemoryError::NotFound) => Ok((event.clone(), hash, key)),
                Ok(_) | Err(MemoryError::Forgotten) => Err(ArchiveError::Invalid(
                    "a dream for this source revision was already applied or forgotten".into(),
                )),
                Err(error) => Err(ArchiveError::Invalid(error.to_string())),
            }
        })?,
    )
}

fn dream_scope(event: &EventV1) -> Result<RecallNamespace, crate::archive::ArchiveError> {
    use crate::archive::ArchiveError;
    let label = |key| {
        event
            .scope
            .extensions
            .get(key)
            .map(|value| {
                value.as_str().map(str::to_owned).ok_or_else(|| {
                    ArchiveError::Invalid(format!("invalid source {key} scope label"))
                })
            })
            .transpose()
    };
    RecallNamespace::with_scope(
        "dream".into(),
        None,
        label("project")?,
        label("environment")?,
        label("branch")?,
    )
    .map_err(|error| ArchiveError::Invalid(error.to_string()))
}

fn validate_source_fidelity(event: &EventV1) -> Result<(), crate::archive::ArchiveError> {
    if matches!(
        event.fidelity.level,
        FidelityLevel::Summarized | FidelityLevel::Derived
    ) || (event.provenance.source == "hermes"
        && event
            .lineage
            .native
            .as_ref()
            .and_then(Option::as_ref)
            .and_then(|native| native.get("session"))
            .and_then(|session| session.pointer("/message_fields/_compressed_summary"))
            .is_some_and(crate::adapters::hermes_events::is_compression_summary))
        || event
            .provenance
            .transformations
            .as_ref()
            .is_some_and(|steps| steps.iter().any(|step| step == "recall_result_copy"))
    {
        return Err(crate::archive::ArchiveError::Invalid(
            "dreaming requires original evidence, not summaries, derivatives, or copied Recall results".into(),
        ));
    }
    Ok(())
}

fn bounded_evidence(event: &EventV1) -> Result<String> {
    let evidence = serde_json::to_vec(event).context("serializing event evidence")?;
    if evidence.len() > MAX_EVIDENCE_BYTES {
        bail!("source evidence exceeds size limit");
    }
    String::from_utf8(evidence).context("event evidence was not UTF-8")
}

fn derive_key(collection: &str, source: &EventReference, payload_hash: &str) -> Result<String> {
    let bytes = serde_json::to_vec(&(collection, source, payload_hash))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}
