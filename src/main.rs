use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use recall::{
    collector, embedder, expand_home, harness_import, lint, mcp, search, source_checkpoint, store,
    watcher,
};

fn collection_manifest_id(store: &store::Store, name: &str) -> Result<String> {
    let collection = store
        .get_collection(name)?
        .with_context(|| format!("Collection {:?} not found", name))?;
    let manifest = recall::manifest::Manifest::load(
        recall::manifest::Manifest::path_for_database(store.path()),
    )?;
    manifest
        .collections
        .iter()
        .find(|entry| entry.name == collection.name)
        .map(|entry| entry.id.clone())
        .with_context(|| {
            format!(
                "Collection {:?} is missing from the identity manifest",
                name
            )
        })
}

#[derive(Parser)]
#[command(name = "recall")]
#[command(about = "Semantic memory search with token-efficient retrieval")]
#[command(version)]
#[command(arg_required_else_help = true)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum DreamAction {
    /// Send one retained event to an explicitly selected local provider
    DryRun {
        #[arg(long)]
        endpoint: String,
        #[command(flatten)]
        budget: recall::dream_provider::ProposalBudget,
        #[arg(long)]
        namespace: String,
        #[arg(long)]
        source_id: String,
        #[arg(long)]
        event_id: String,
        #[arg(long)]
        revision: u64,
    },
    /// Apply a reviewed proposal without calling the provider
    Apply { proposal: std::path::PathBuf },
}

#[derive(Subcommand)]
enum EventAction {
    /// Search historical session evidence
    Search {
        query: String,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        source_id: Option<String>,
        #[arg(long)]
        session_id: Option<String>,
        /// Exact project label recorded in the event scope
        #[arg(long)]
        project: Option<String>,
        /// Exact source name recorded in event provenance
        #[arg(long)]
        harness: Option<String>,
        #[arg(long)]
        after: Option<String>,
        #[arg(long)]
        before: Option<String>,
    },
    /// Read an exact retained event revision
    Get {
        #[arg(long)]
        namespace: String,
        #[arg(long)]
        source_id: String,
        #[arg(long)]
        event_id: String,
        #[arg(long)]
        revision: u64,
        /// Byte offset in the compact event JSON; pass 0 to start a paged read
        #[arg(long)]
        cursor: Option<u64>,
    },
    /// Expand a retained event with branch-aware neighbors
    Context {
        #[arg(long)]
        namespace: String,
        #[arg(long)]
        source_id: String,
        #[arg(long)]
        event_id: String,
        #[arg(long)]
        revision: u64,
        #[arg(long, default_value_t = 20)]
        max_events: usize,
        #[arg(long, default_value_t = 65536)]
        max_bytes: usize,
        #[arg(long)]
        cursor: Option<String>,
    },
    /// List retained sessions with historical event counts
    Sessions {
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long)]
        source_id: Option<String>,
        /// Exact project label recorded in the event scope
        #[arg(long)]
        project: Option<String>,
        /// Exact source name recorded in event provenance
        #[arg(long)]
        harness: Option<String>,
        #[arg(long)]
        after: Option<String>,
        #[arg(long)]
        before: Option<String>,
        #[arg(long)]
        outcome: Option<String>,
        /// Continue with the next cursor using the same filters
        #[arg(long)]
        cursor: Option<u64>,
    },
}

#[derive(Subcommand)]
enum Commands {
    /// Export or restore a bounded archive snapshot; restore creates a new directory only
    #[command(
        long_about = "Export a complete snapshot of the current event archive, or restore one into a new directory. Exports are limited to the format's current version and 1 GiB on restore. Restore never overwrites an existing destination; it restores events only, not the Recall database or collections."
    )]
    Archive {
        #[command(subcommand)]
        action: ArchiveAction,
    },
    /// Preview or explicitly apply one evidence-backed memory proposal
    Dream {
        #[arg(long)]
        collection: String,
        #[command(subcommand)]
        action: DreamAction,
    },
    /// Search or read retained session evidence as JSON
    Events {
        #[arg(long)]
        collection: String,
        #[command(subcommand)]
        action: EventAction,
    },
    /// Read a bounded page of a note by stable ID and revision
    NoteGet {
        #[arg(long)]
        collection: String,
        #[arg(long)]
        document_id: String,
        #[arg(long)]
        revision: String,
        #[arg(long, default_value_t = 0)]
        cursor: u64,
    },
    /// Search memory for relevant information
    Search {
        /// The search query
        query: String,

        /// Maximum number of results
        #[arg(short, long, default_value_t = 5)]
        limit: usize,

        /// Output format: compact, json
        #[arg(short, long, default_value = "compact")]
        format: String,

        /// Maximum stdout bytes for JSON output, including the trailing newline
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..=262144))]
        max_bytes: Option<u32>,

        /// Only include results after this date (YYYY-MM-DD)
        #[arg(long)]
        after: Option<String>,

        /// Only include results before this date (YYYY-MM-DD)
        #[arg(long)]
        before: Option<String>,

        /// Restrict to a single collection by name
        #[arg(long)]
        collection: Option<String>,

        /// Filter indexed notes by declared lifecycle status
        #[arg(long, value_enum, default_value = "all")]
        view: store::NoteView,

        #[command(flatten)]
        selection: search::SourceSelection,

        /// Rerank results using an LLM. Costs seconds; fails loudly if the
        /// model is unreachable rather than returning unreranked results.
        #[arg(long)]
        rerank: bool,

        /// Emit per-result diagnostic info (BM25 rank, vec rank, RRF score,
        /// reranker score). Forces JSON output.
        #[arg(long)]
        trace: bool,
    },

    /// Queue normalized or harness events and deliver locally or to a remote server
    Capture {
        /// Authorized source identity
        #[arg(long)]
        source_id: String,
        /// Event namespace
        #[arg(long)]
        namespace: String,
        /// Authorized collection name
        #[arg(long)]
        collection: String,
        /// Tool identity checked against the capture policy
        #[arg(long)]
        tool: String,
        /// Required JSON capture policy (allowed_sources, allowed_tools, optional redacted_fields)
        #[arg(long)]
        policy: std::path::PathBuf,
        /// Explicit durable spool path
        #[arg(long)]
        spool: std::path::PathBuf,
        /// Input format: normalized, omp, claude, claude-hook, or hermes
        #[arg(long, default_value = "normalized", value_parser = ["normalized", "omp", "claude", "claude-hook", "hermes"])]
        format: String,
        /// Required for claude-hook: authorized directory containing agent transcripts
        #[arg(long, required_if_eq("format", "claude-hook"))]
        transcript_root: Option<std::path::PathBuf>,
        /// Durable checkpoint for reconciling this complete source snapshot
        #[arg(long)]
        checkpoint: Option<std::path::PathBuf>,
        /// Remote Recall base URL (HTTPS, or HTTP on a loopback address)
        #[arg(long, requires = "token_file")]
        remote_url: Option<String>,
        /// Private file containing the remote bearer token
        #[arg(long, requires = "remote_url")]
        token_file: Option<std::path::PathBuf>,
        /// Read-only input file, or a directory with --directory
        path: std::path::PathBuf,
        /// Reconcile direct .jsonl children as one OMP or Claude source snapshot
        #[arg(long, requires = "checkpoint")]
        directory: bool,
    },

    /// Show checkpoint status and optional explicitly selected spool status
    CaptureStatus {
        /// Durable checkpoint path
        #[arg(long)]
        checkpoint: std::path::PathBuf,
        /// Event namespace
        #[arg(long)]
        namespace: String,
        /// Authorized source identity
        #[arg(long)]
        source_id: String,
        /// Authorized collection name
        #[arg(long)]
        collection: String,
        /// Existing durable spool path (read-only inspection)
        #[arg(long)]
        spool: Option<std::path::PathBuf>,
    },

    /// Import authorized JSONL events into the durable managed archive
    Ingest {
        /// Source identity authorized for this import
        #[arg(long)]
        source_id: String,

        /// Event namespace
        #[arg(long)]
        namespace: String,

        /// Collection identity authorized for this import
        #[arg(long)]
        collection: String,

        /// Input path (normalized JSONL, or a selected harness transcript/database)
        path: std::path::PathBuf,

        /// Input format: normalized, omp, claude, or hermes
        #[arg(long, default_value = "normalized", value_parser = ["normalized", "omp", "claude", "hermes"])]
        format: String,
        /// Apply an explicit source/tool capture policy and redact retained fields
        #[arg(long, requires = "tool")]
        capture_policy: Option<std::path::PathBuf>,

        /// Tool identity checked against the capture policy
        #[arg(long, requires = "capture_policy")]
        tool: Option<String>,

        /// Atomically stage a complete input in this durable spool before delivery (requires capture policy)
        #[arg(long, requires = "capture_policy")]
        spool: Option<std::path::PathBuf>,
    },

    /// Erase one event and its tracked managed memory derivatives
    EraseEvent {
        /// Owning collection identity
        #[arg(long)]
        collection: String,
        /// Event namespace
        #[arg(long)]
        namespace: String,
        /// Authorized source identity
        #[arg(long)]
        source_id: String,
        /// Event identity
        #[arg(long)]
        event_id: String,
        /// Require the latest retained revision to match the reviewed preview
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
        expected_revision: Option<u64>,
        /// Require exactly the visible revisions listed in the preview (comma separated)
        #[arg(long, conflicts_with = "expected_revision", value_delimiter = ',', value_parser = clap::value_parser!(u64).range(1..))]
        expected_revisions: Vec<u64>,
    },

    /// Manage explicitly scoped local memories
    Memory {
        /// Use the registered collection's managed memories and retained evidence
        #[arg(long, global = true)]
        collection: Option<String>,
        #[command(subcommand)]
        action: MemoryAction,
    },

    /// Generate embeddings for indexed chunks that don't have one yet
    Embed,

    /// Index files into the memory database
    Index {
        /// Collection name. If omitted, indexes every collection at its
        /// registered root_path.
        #[arg(long)]
        collection: Option<String>,
    },

    /// Manage named collections (one root_path per collection)
    Collection {
        #[command(subcommand)]
        action: CollectionAction,
    },

    /// Database maintenance: VACUUM, FTS rebuild
    Maintenance {
        #[command(subcommand)]
        action: MaintenanceAction,
    },

    /// Check vault links: dangling wikilinks and orphaned notes
    #[command(
        long_about = "Check vault links: dangling wikilinks and orphaned notes.\n\n\
        A link resolves when ANY registered collection holds the target, so a \
        cross-project link is not a finding. Only an UNRESOLVED link — target found \
        nowhere — is reported.\n\n\
        An ORPHAN is a note with zero incoming AND zero outgoing wikilinks. Notes \
        that are daily notes or session logs are never reported as orphans.\n\n\
        Links inside fenced code blocks, inline code, and %%Obsidian comments%% are \
        ignored. Resolution matches note basenames and frontmatter `aliases:`.\n\n\
        Warn-only: lint reads the filesystem, changes nothing, and never runs as part \
        of indexing. Findings never change the exit code; only a usage error does. The \
        report goes to stdout; redirect it somewhere outside the vault if you want to \
        keep it."
    )]
    Lint {
        /// Restrict findings to a single collection by name
        #[arg(long)]
        collection: Option<String>,

        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Show index status, statistics, and health
    Status {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Watch for file changes and auto-index
    Watch,

    /// Start MCP server on stdio or authenticated HTTP.
    Serve {
        #[arg(long, requires = "credentials")]
        http: Option<std::net::SocketAddr>,
        #[arg(long, requires = "http")]
        credentials: Option<std::path::PathBuf>,
    },
}

#[derive(Subcommand)]
enum MemoryAction {
    Create {
        #[arg(long)]
        root: Option<std::path::PathBuf>,
        id: String,
        #[arg(long)]
        namespace: String,
        /// Shared identifier for alternative statements about the same claim
        #[arg(long)]
        claim_key: Option<String>,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        environment: Option<String>,
        #[arg(long)]
        branch: Option<String>,
        #[arg(long)]
        content: String,
        #[arg(long = "source", value_parser = parse_source_reference, action = clap::ArgAction::Append)]
        sources: Vec<recall::memory::SourceReference>,
        /// Typed source reference as JSON (repeatable; requires --collection)
        #[arg(long = "source-json", value_parser = parse_typed_source)]
        typed_sources: Vec<recall::memory::SourceReference>,
        #[arg(long)]
        valid_from: Option<chrono::DateTime<chrono::FixedOffset>>,
        #[arg(long)]
        valid_until: Option<chrono::DateTime<chrono::FixedOffset>>,
        #[arg(long)]
        idempotency_key: String,
    },
    Read {
        #[arg(long)]
        root: Option<std::path::PathBuf>,
        id: String,
    },
    History {
        #[arg(long)]
        root: Option<std::path::PathBuf>,
        id: String,
    },
    ReadHistory {
        #[arg(long)]
        root: Option<std::path::PathBuf>,
        id: String,
        revision: String,
    },
    Update {
        #[arg(long)]
        root: Option<std::path::PathBuf>,
        id: String,
        #[arg(long)]
        namespace: String,
        /// Shared claim identifier; omit to keep the existing identifier
        #[arg(long)]
        claim_key: Option<String>,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        environment: Option<String>,
        #[arg(long)]
        branch: Option<String>,
        #[arg(long)]
        content: String,
        #[arg(long = "source", value_parser = parse_source_reference, action = clap::ArgAction::Append)]
        sources: Vec<recall::memory::SourceReference>,
        /// Typed source reference as JSON (repeatable; requires --collection)
        #[arg(long = "source-json", value_parser = parse_typed_source)]
        typed_sources: Vec<recall::memory::SourceReference>,
        /// Remove all existing source references
        #[arg(long, conflicts_with_all = ["sources", "typed_sources"])]
        clear_sources: bool,
        #[arg(long, conflicts_with = "clear_validity")]
        valid_from: Option<chrono::DateTime<chrono::FixedOffset>>,
        #[arg(long, conflicts_with = "clear_validity")]
        valid_until: Option<chrono::DateTime<chrono::FixedOffset>>,
        #[arg(long)]
        clear_validity: bool,
        #[arg(long)]
        expected_revision: String,
        #[arg(long)]
        idempotency_key: String,
    },
    Withdraw {
        #[arg(long)]
        root: Option<std::path::PathBuf>,
        id: String,
        #[arg(long)]
        expected_revision: String,
        #[arg(long)]
        reason: String,
        #[arg(long, requires = "replacement_revision")]
        replacement_id: Option<String>,
        #[arg(long, requires = "replacement_id")]
        replacement_revision: Option<String>,
        #[arg(long)]
        idempotency_key: String,
    },
    Forget {
        #[arg(long)]
        root: Option<std::path::PathBuf>,
        id: String,
        /// Require the current revision to match the reviewed preview
        #[arg(long)]
        expected_revision: Option<String>,
    },
    Search {
        #[arg(long)]
        root: Option<std::path::PathBuf>,
        query: String,
        #[arg(long, default_value_t = 5)]
        limit: usize,
        #[arg(long, value_enum, default_value = "current")]
        view: recall::memory::MemoryView,
    },
    ListCurrent {
        #[arg(long)]
        root: Option<std::path::PathBuf>,
        #[arg(long, default_value_t = 100)]
        limit: usize,
    },
    Context {
        #[arg(long)]
        root: Option<std::path::PathBuf>,
        #[arg(long, default_value_t = 100)]
        limit: usize,
        /// Restrict context to an exact managed project label
        #[arg(long, value_parser = clap::builder::NonEmptyStringValueParser::new())]
        project: Option<String>,
        /// Maximum serialized result bytes
        #[arg(long, default_value_t = 262144, value_parser = clap::value_parser!(u64).range(1..=262144))]
        max_bytes: u64,
    },
}

#[derive(Subcommand)]
enum MaintenanceAction {
    /// VACUUM the database (reclaims space after deletes)
    Vacuum,
    /// Drop and rebuild the FTS5 index from chunks
    RebuildFts,
}

#[derive(Subcommand)]
enum CollectionAction {
    /// Register a new collection rooted at <path>
    Add {
        /// Root directory the collection indexes
        path: String,
        /// Name for the collection (must be unique)
        #[arg(long)]
        name: String,
    },
    /// Set or clear a collection's recency half-life (days)
    HalfLife {
        /// Collection name
        collection: String,
        /// Half-life in days. Omit to clear it.
        days: Option<f64>,
    },
    /// Set or clear the description returned alongside this collection's hits
    Describe {
        /// Collection name
        collection: String,
        /// Description text. Omit to clear it.
        description: Option<String>,
    },
    /// List all collections
    List {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Remove a collection (drops its files, chunks, and embeddings)
    Remove {
        /// Name of the collection to remove
        name: String,
    },
}
#[derive(Subcommand)]
enum ArchiveAction {
    /// Adopt an existing legacy event archive beside the database
    Adopt,
    /// Export an archive backup, or retained event envelopes with --jsonl
    Export {
        destination: std::path::PathBuf,
        #[arg(long)]
        jsonl: bool,
    },
    /// Restore a snapshot into a new directory; existing destinations are never overwritten
    Restore {
        source: std::path::PathBuf,
        destination: std::path::PathBuf,
        /// Apply the control ledger from a newer trusted archive export before publishing
        #[arg(long)]
        current_controls: Option<std::path::PathBuf>,
    },
    /// List retention candidates without erasing anything
    RetentionPreview {
        #[arg(long)]
        collection: String,
        /// Exclusive RFC3339 cutoff for recorded ingestion time
        #[arg(long)]
        before: chrono::DateTime<chrono::FixedOffset>,
    },
    /// List event identities eligible for reviewed session erasure without erasing anything
    SessionErasurePreview {
        #[arg(long)]
        collection: String,
        #[arg(long)]
        namespace: String,
        #[arg(long)]
        source_id: String,
        #[arg(long)]
        session_id: String,
    },
    /// List archived event identities eligible for reviewed collection erasure
    CollectionErasurePreview {
        #[arg(long)]
        collection: String,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .init();

    let _writer = match &cli.command {
        Commands::Ingest { .. }
        | Commands::EraseEvent { .. }
        | Commands::Capture {
            remote_url: None, ..
        }
        | Commands::Archive {
            action: ArchiveAction::Adopt,
        }
        | Commands::Dream {
            action: DreamAction::Apply { .. },
            ..
        }
        | Commands::Memory {
            collection: Some(_),
            action:
                MemoryAction::Create { .. }
                | MemoryAction::Update { .. }
                | MemoryAction::Withdraw { .. }
                | MemoryAction::Forget { .. },
        }
        | Commands::Collection {
            action:
                CollectionAction::Add { .. }
                | CollectionAction::Remove { .. }
                | CollectionAction::HalfLife { .. }
                | CollectionAction::Describe { .. },
        }
        | Commands::Watch
        | Commands::Index { .. }
        | Commands::Embed
        | Commands::Maintenance { .. } => Some(store::Store::writer_lease(false)?),
        _ => None,
    };

    match cli.command {
        Commands::Search {
            query,
            limit,
            format,
            max_bytes,
            after,
            before,
            collection,
            view,
            selection,
            rerank,
            trace,
        } => {
            let request = search::SearchRequest {
                query,
                limit,
                collection,
                after,
                before,
                rerank,
                view,
            };
            selection.validate()?;
            if !selection.selects_notes() {
                anyhow::ensure!(!trace, "--trace is only available for notes");
                let budget = max_bytes.unwrap_or(65536) as usize;
                let store = store::Store::open()?;
                let output =
                    search::search_selected_source(&store, &request, &selection, None, budget - 1)?;
                println!("{output}");
                return Ok(());
            }
            if let Some(cursor) = selection.cursor {
                anyhow::ensure!(
                    !trace && !rerank,
                    "paged search does not support --trace or --rerank"
                );
                let store = store::Store::open()?;
                let outcome = search::search_with_store(
                    &store,
                    search::SearchRequest {
                        limit: 100,
                        ..request
                    },
                )
                .await?;
                let page = mcp::render_note_page(
                    &store,
                    outcome,
                    cursor,
                    limit.min(100),
                    max_bytes.unwrap_or(65536) as usize - 1,
                )?;
                println!("{page}");
                return Ok(());
            }
            let format = if trace { "json" } else { format.as_str() };
            anyhow::ensure!(
                max_bytes.is_none() || format == "json",
                "--max-bytes requires --format json or --trace"
            );
            run_search(request, format, trace, max_bytes.map(|n| n as usize)).await
        }
        Commands::Capture {
            source_id,
            namespace,
            collection,
            tool,
            policy,
            spool,
            format,
            transcript_root,
            checkpoint,
            remote_url,
            token_file,
            path,
            directory,
        } => {
            tokio::task::spawn_blocking(move || {
                run_capture(
                    source_id,
                    namespace,
                    collection,
                    tool,
                    policy,
                    spool,
                    path,
                    &format,
                    checkpoint,
                    remote_url.zip(token_file),
                    directory,
                    transcript_root.as_deref(),
                )
            })
            .await?
        }
        Commands::CaptureStatus {
            checkpoint,
            namespace,
            source_id,
            collection,
            spool,
        } => run_capture_status(checkpoint, namespace, source_id, collection, spool),
        Commands::EraseEvent {
            collection,
            namespace,
            source_id,
            event_id,
            expected_revision,
            expected_revisions,
        } => run_erase_event(
            collection,
            namespace,
            source_id,
            event_id,
            expected_revision,
            expected_revisions,
        ),
        Commands::Ingest {
            source_id,
            namespace,
            collection,
            path,
            format,
            capture_policy,
            tool,
            spool,
        } => {
            if let Some(spool) = spool {
                let policy = capture_policy.expect("clap requires capture policy");
                let tool = tool.expect("clap requires tool");
                tokio::task::spawn_blocking(move || {
                    run_capture(
                        source_id, namespace, collection, tool, policy, spool, path, &format, None,
                        None, false, None,
                    )
                })
                .await?
            } else {
                run_ingest(
                    source_id,
                    namespace,
                    collection,
                    path,
                    &format,
                    capture_policy,
                    tool.as_deref(),
                )
            }
        }

        Commands::Archive { action } => match action {
            ArchiveAction::Adopt => run_archive_adopt(),
            ArchiveAction::Export { destination, jsonl } => run_archive_export(destination, jsonl),
            ArchiveAction::Restore {
                source,
                destination,
                current_controls,
            } => run_archive_restore(source, destination, current_controls),
            ArchiveAction::RetentionPreview { collection, before } => {
                let store = store::Store::open()?;
                let id = collection_manifest_id(&store, &collection)?;
                let archive = recall::archive::EventArchive::open(current_archive_path()?)?;
                let candidates = archive.retention_candidates(&id, before)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(
                        &serde_json::json!({"collection":collection,"before":before,"candidates":candidates})
                    )?
                );
                Ok(())
            }
            ArchiveAction::SessionErasurePreview {
                collection,
                namespace,
                source_id,
                session_id,
            } => {
                let store = store::Store::open()?;
                let id = collection_manifest_id(&store, &collection)?;
                let archive = recall::archive::EventArchive::open(current_archive_path()?)?;
                let candidates =
                    archive.session_erasure_candidates(&id, &namespace, &source_id, &session_id)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(
                        &serde_json::json!({"collection":collection,"namespace":namespace,"source_id":source_id,"session_id":session_id,"candidates":candidates})
                    )?
                );
                Ok(())
            }
            ArchiveAction::CollectionErasurePreview { collection } => {
                let store = store::Store::open()?;
                let id = collection_manifest_id(&store, &collection)?;
                let archive = recall::archive::EventArchive::open(current_archive_path()?)?;
                let candidates = archive.collection_erasure_candidates(&id)?;
                let memories = recall::memory::MemoryStore::collection_erasure_candidates(
                    archive.path(),
                    &id,
                )?;
                println!(
                    "{}",
                    serde_json::json!({"collection": collection, "candidates": candidates, "memories": memories})
                );
                Ok(())
            }
        },
        Commands::Dream { collection, action } => run_dream(collection, action).await,
        Commands::Events { collection, action } => run_events(collection, action),
        Commands::NoteGet {
            collection,
            document_id,
            revision,
            cursor,
        } => {
            let store = store::Store::open()?;
            let principal = recall::auth::Principal::new(
                "cli-local",
                [recall::auth::Capability::Search],
                [collection.clone()],
            );
            let note = recall::evidence::read_note(
                &store,
                &principal,
                &collection,
                &document_id,
                &revision,
                cursor,
            )
            .map_err(|error| anyhow::anyhow!("Note read failed: {error:?}"))?;
            println!("{}", serde_json::to_string_pretty(&note)?);
            Ok(())
        }
        Commands::Memory { collection, action } => run_memory(collection, action),
        Commands::Index { collection } => run_index(collection).await,
        Commands::Collection { action } => run_collection(action),
        Commands::Maintenance { action } => run_maintenance(action),
        Commands::Lint { collection, json } => run_lint(collection, json),
        Commands::Embed => run_embed(),
        Commands::Status { json } => run_status(json).await,
        Commands::Watch => run_watch(),
        Commands::Serve { http, credentials } => match (http, credentials) {
            (Some(addr), Some(path)) => recall::http::serve(addr, &path).await,
            (None, None) => mcp::serve_mcp().await,
            _ => unreachable!("clap enforces paired arguments"),
        },
    }
}

fn run_archive_adopt() -> Result<()> {
    let db_path = if let Ok(path) = std::env::var("RECALL_DB_PATH") {
        std::path::PathBuf::from(path)
    } else {
        dirs::data_local_dir()
            .context("Could not determine local data directory")?
            .join("recall")
            .join("memory.sqlite")
    };
    let archive_path = db_path.with_file_name("events.jsonl");
    recall::archive::EventArchive::adopt_legacy(&archive_path)
        .with_context(|| format!("adopting legacy archive {}", archive_path.display()))?;
    println!("Adopted legacy archive {}", archive_path.display());
    Ok(())
}
fn current_archive_path() -> Result<std::path::PathBuf> {
    let db_path = if let Ok(path) = std::env::var("RECALL_DB_PATH") {
        std::path::PathBuf::from(path)
    } else {
        dirs::data_local_dir()
            .context("Could not determine local data directory")?
            .join("recall")
            .join("memory.sqlite")
    };
    Ok(db_path.with_file_name("events.jsonl"))
}

fn run_events(collection: String, action: EventAction) -> Result<()> {
    use recall::{
        archive::EventArchive,
        auth::{Capability, Principal},
        event_search, evidence,
    };

    let store = store::Store::open()?;
    let collection_id = collection_manifest_id(&store, &collection)?;
    let archive =
        EventArchive::open(std::path::Path::new(&store.path()).with_file_name("events.jsonl"))?;
    let principal = Principal::new("cli-local", [Capability::Search], [collection.clone()]);
    let value = match action {
        EventAction::Search {
            query,
            limit,
            source_id,
            session_id,
            project,
            harness,
            after,
            before,
        } => {
            anyhow::ensure!(
                (1..=event_search::MAX_SEARCH_RESULTS).contains(&limit),
                "limit must be between 1 and 50"
            );
            let filters = event_search::EventSearchFilters {
                source_id: source_id.as_deref(),
                session_id: session_id.as_deref(),
                project: project.as_deref(),
                harness: harness.as_deref(),
                after: after.as_deref(),
                before: before.as_deref(),
            };
            let hits = event_search::search_events_filtered(
                &archive,
                &principal,
                &collection,
                &collection_id,
                &query,
                limit,
                filters,
            )
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
            serde_json::to_value(hits)?
        }
        EventAction::Get {
            namespace,
            source_id,
            event_id,
            revision,
            cursor,
        } => {
            anyhow::ensure!(revision > 0, "revision must be positive");
            let reference = evidence::EventRevisionRef {
                collection,
                collection_id: Some(collection_id),
                namespace,
                source_id,
                event_id,
                revision,
            };
            evidence::event_revision_output(&archive, &principal, &reference, cursor).map_err(
                |error| match error {
                    evidence::EvidenceError::OverLimit => anyhow::anyhow!(
                        "Event exceeds the single response limit; start with --cursor 0"
                    ),
                    _ => anyhow::anyhow!("Evidence unavailable: {error:?}"),
                },
            )?
        }
        EventAction::Context {
            namespace,
            source_id,
            event_id,
            revision,
            max_events,
            max_bytes,
            cursor,
        } => {
            anyhow::ensure!(revision > 0, "revision must be positive");
            anyhow::ensure!(
                (1..=50).contains(&max_events),
                "max-events must be between 1 and 50"
            );
            anyhow::ensure!(
                (1..=262144).contains(&max_bytes),
                "max-bytes must be between 1 and 262144"
            );
            archive
                .expand_context_page(
                    &collection_id,
                    &namespace,
                    &source_id,
                    &event_id,
                    revision,
                    recall::archive::EventContextLimits {
                        max_events,
                        max_bytes,
                    },
                    cursor.as_deref(),
                )?
                .context("Evidence unavailable")?
                .into_output()
        }
        EventAction::Sessions {
            namespace,
            source_id,
            project,
            harness,
            after,
            before,
            outcome,
            cursor,
        } => {
            use recall::session_discovery::{discover_sessions, SessionFilters};
            let filters = SessionFilters {
                namespace: namespace.as_deref(),
                source_id: source_id.as_deref(),
                project: project.as_deref(),
                harness: harness.as_deref(),
                after: after.as_deref(),
                before: before.as_deref(),
                outcome: outcome.as_deref(),
                cursor,
            };
            discover_sessions(&archive, &collection_id, filters)?.into_output(&collection)
        }
    };
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}

async fn run_dream(collection: String, action: DreamAction) -> Result<()> {
    use recall::{
        archive::EventArchive, dream, dream_provider::LocalProvider, memory::EventReference,
    };
    use std::io::Read;

    let store = store::Store::open()?;
    let collection_id = collection_manifest_id(&store, &collection)?;
    let path = current_archive_path()?;
    anyhow::ensure!(path.is_file(), "no retained event archive");
    let archive = EventArchive::open(path)?;
    match action {
        DreamAction::DryRun {
            endpoint,
            budget,
            namespace,
            source_id,
            event_id,
            revision,
        } => {
            let provider = LocalProvider::new(&endpoint, budget)?;
            let source = EventReference {
                namespace,
                source_id,
                event_id,
                revision,
            };
            let proposal = dream::propose(&archive, &collection_id, source, &provider).await?;
            println!("{}", serde_json::to_string(&proposal)?);
        }
        DreamAction::Apply { proposal } => {
            const LIMIT: u64 = dream::MAX_PROPOSAL_BYTES as u64 + 1;
            let file = open_capture_file(&proposal).context("opening reviewed dream proposal")?;
            let mut bytes = Vec::new();
            file.take(LIMIT + 1).read_to_end(&mut bytes)?;
            anyhow::ensure!(bytes.len() as u64 <= LIMIT, "proposal exceeds size limit");
            let memory = dream::apply(&archive, &collection_id, serde_json::from_slice(&bytes)?)?;
            println!("{}", serde_json::to_string_pretty(&memory)?);
        }
    }
    Ok(())
}

fn run_archive_export(destination: std::path::PathBuf, jsonl: bool) -> Result<()> {
    let archive_path = current_archive_path()?;
    let archive = recall::archive::EventArchive::open(&archive_path)
        .with_context(|| format!("opening current archive {}", archive_path.display()))?;
    let result = if jsonl {
        recall::archive_export::export_jsonl(&archive, &destination)
    } else {
        recall::archive_export::export(&archive, &destination)
    };
    result.with_context(|| format!("exporting archive to {}", destination.display()))?;
    println!("Exported archive to {}", destination.display());
    Ok(())
}

fn run_archive_restore(
    source: std::path::PathBuf,
    destination: std::path::PathBuf,
    current_controls: Option<std::path::PathBuf>,
) -> Result<()> {
    recall::archive_export::restore_with_controls(
        &source,
        &destination,
        current_controls.as_deref(),
    )
    .with_context(|| {
        format!(
            "restoring archive from {} to {}",
            source.display(),
            destination.display()
        )
    })?;
    println!("Restored archive to {}", destination.display());
    Ok(())
}
async fn run_search(
    request: search::SearchRequest,
    format: &str,
    trace: bool,
    max_bytes: Option<usize>,
) -> Result<()> {
    let envelope_bytes = serde_json::json!({"query":request.query,"results":[],"truncated":false})
        .to_string()
        .len()
        + 1;
    anyhow::ensure!(
        max_bytes.is_none_or(|budget| envelope_bytes <= budget),
        "--max-bytes is too small for the search response envelope"
    );
    let outcome = search::search(request).await?;

    match format {
        "json" => {
            let identity_store = store::Store::open()?;
            let mut output = serde_json::json!({"query":outcome.query,"results":[]});
            let mut bytes = envelope_bytes;
            let mut results = Vec::new();
            let mut truncated = false;
            for (r, t) in &outcome.results {
                let identity = identity_store.search_result_identity(r)?;
                let mut obj = serde_json::json!({
                    "id": identity.as_ref().map(|doc| &doc.id),
                    "revision": identity.as_ref().map(|doc| &doc.revision),
                    "file": r.file_path,
                    "lines": format!("{}-{}", r.start_line, r.end_line),
                    "score": r.score,
                    "snippet": r.content,
                    "date": r.date,
                    "date_source": r.date_source,
                    "section": r.section,
                    "status": r.status,
                    "collection": {
                        "name": r.collection_name,
                        "description": r.collection_description,
                    },
                });
                if trace {
                    obj["trace"] = serde_json::json!({
                        "bm25_rank": t.bm25_rank,
                        "vec_rank": t.vec_rank,
                        "rrf_score": t.rrf_score,
                        "rerank_score": t.rerank_score,
                        "decay_factor": t.decay_factor,
                        "pre_decay_score": t.pre_decay_score,
                    });
                }
                if let Some(budget) = max_bytes {
                    bytes += obj.to_string().len() + usize::from(!results.is_empty());
                    if bytes > budget {
                        truncated = true;
                        break;
                    }
                }
                results.push(obj);
            }
            output["results"] = serde_json::Value::Array(results);
            if max_bytes.is_some() {
                output["truncated"] = truncated.into();
            }
            let pretty = serde_json::to_string_pretty(&output)?;
            if max_bytes.is_some_and(|budget| pretty.len() >= budget) {
                println!("{output}");
            } else {
                println!("{pretty}");
            }
        }
        _ => {
            // Compact format (default)
            let results = outcome.results.iter().map(|(r, _)| r);
            println!(
                "Found {} results for \"{}\":\n",
                results.len(),
                outcome.query
            );
            for (i, result) in results.enumerate() {
                println!(
                    "[{}] {}:{}-{} (score: {:.2})",
                    i + 1,
                    result.file_path,
                    result.start_line,
                    result.end_line,
                    result.score
                );
                let snippet: String = result.content.chars().take(200).collect();
                let snippet = if result.content.len() > 200 {
                    format!("{}...", snippet.trim())
                } else {
                    snippet.trim().to_string()
                };
                println!("{}\n", snippet);
            }
        }
    }

    Ok(())
}

fn open_capture_file(path: &std::path::Path) -> Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(rustix::fs::OFlags::NONBLOCK.bits() as i32);
    }
    let file = options
        .open(path)
        .with_context(|| format!("opening capture input {}", path.display()))?;
    if !file.metadata()?.is_file() {
        anyhow::bail!("capture input must be a regular file");
    }
    Ok(file)
}
fn read_capture_policy(path: &std::path::Path) -> Result<recall::capture::CapturePolicy> {
    use std::io::Read;
    const MAX_POLICY_BYTES: u64 = 1024 * 1024;
    let file = open_capture_file(path)
        .with_context(|| format!("opening capture policy {}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_POLICY_BYTES + 1).read_to_end(&mut bytes)?;
    anyhow::ensure!(
        bytes.len() as u64 <= MAX_POLICY_BYTES,
        "capture policy exceeds size limit"
    );
    serde_json::from_slice(&bytes).context("parsing capture policy JSON")
}

#[cfg(unix)]
fn same_capture_file(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    (
        a.dev(),
        a.ino(),
        a.size(),
        a.mtime(),
        a.mtime_nsec(),
        a.ctime(),
        a.ctime_nsec(),
    ) == (
        b.dev(),
        b.ino(),
        b.size(),
        b.mtime(),
        b.mtime_nsec(),
        b.ctime(),
        b.ctime_nsec(),
    )
}

#[cfg(not(unix))]
fn same_capture_file(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    a.len() == b.len() && a.modified().ok() == b.modified().ok()
}

fn verify_capture_snapshot(
    path: &std::path::Path,
    file: &std::fs::File,
    before: &std::fs::Metadata,
) -> Result<()> {
    if !same_capture_file(before, &file.metadata()?)
        || !same_capture_file(before, &std::fs::metadata(path)?)
    {
        anyhow::bail!("capture source changed during read; retry with a stable snapshot");
    }
    Ok(())
}

#[cfg(unix)]
fn capture_directory(path: &std::path::Path) -> Result<Vec<Vec<u8>>> {
    use rustix::fs::{open, openat, Dir, Mode, OFlags};
    use std::{ffi::OsStr, io::Read, os::unix::ffi::OsStrExt, path::Path};

    let root = std::fs::File::from(open(
        path,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )?);
    let before = root.metadata()?;
    let mut names = Vec::new();
    for (index, entry) in Dir::read_from(&root)?.enumerate() {
        anyhow::ensure!(index < 4096, "capture directory exceeds 4096 entries");
        let name = OsStr::from_bytes(entry?.file_name().to_bytes()).to_owned();
        if Path::new(&name).extension() == Some(OsStr::new("jsonl")) {
            anyhow::ensure!(
                names.len() < 128,
                "capture directory exceeds 128 transcripts"
            );
            names.push(name);
        }
    }
    names.sort_unstable();
    let mut remaining = recall::ingest::MAX_BATCH_BYTES;
    let mut snapshots = Vec::new();
    let mut opened = Vec::new();
    for name in names {
        let mut file = std::fs::File::from(
            openat(
                &root,
                &name,
                OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .context(CaptureFailure("source_unavailable"))?,
        );
        let metadata = file.metadata()?;
        anyhow::ensure!(
            metadata.is_file(),
            "capture transcript must be a regular file"
        );
        let mut bytes = Vec::new();
        (&mut file)
            .take((remaining + 1) as u64)
            .read_to_end(&mut bytes)?;
        anyhow::ensure!(
            bytes.len() <= remaining,
            "capture directory exceeds batch byte limit"
        );
        opened.push((file, metadata));
        remaining -= bytes.len();
        snapshots.push(bytes);
    }
    for (file, metadata) in opened {
        anyhow::ensure!(
            same_capture_file(&metadata, &file.metadata()?),
            "capture source changed during read; retry with a stable snapshot"
        );
    }
    verify_capture_snapshot(path, &root, &before)?;
    Ok(snapshots)
}

#[cfg(not(unix))]
fn capture_directory(_: &std::path::Path) -> Result<Vec<Vec<u8>>> {
    anyhow::bail!("directory capture is supported on Unix only")
}

#[cfg(unix)]
fn open_hook_transcript(root: &std::path::Path, path: &std::path::Path) -> Result<std::fs::File> {
    use rustix::fs::{open, openat, Mode, OFlags};
    use std::path::Component;

    anyhow::ensure!(root.is_absolute(), "transcript root must be absolute");
    let relative = path
        .strip_prefix(root)
        .context("hook transcript is outside the configured transcript root")?;
    let mut parts = relative.components().peekable();
    anyhow::ensure!(
        parts.peek().is_some(),
        "hook transcript must name a file within the transcript root"
    );
    let flags = OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let mut fd = open(root, flags | OFlags::DIRECTORY, Mode::empty())
        .context("opening configured transcript root")?;
    // Resolve each component relative to its open parent without following symlinks.
    while let Some(part) = parts.next() {
        let Component::Normal(name) = part else {
            anyhow::bail!("hook transcript must stay within the configured transcript root");
        };
        let flags = if parts.peek().is_some() {
            flags | OFlags::DIRECTORY
        } else {
            flags
        };
        fd = openat(&fd, name, flags, Mode::empty())
            .context("opening transcript within the configured transcript root")?;
    }
    let file = std::fs::File::from(fd);
    anyhow::ensure!(
        file.metadata()?.is_file(),
        "hook transcript must be a regular file"
    );
    Ok(file)
}

#[cfg(not(unix))]
fn open_hook_transcript(_: &std::path::Path, _: &std::path::Path) -> Result<std::fs::File> {
    anyhow::bail!("Claude hook capture is supported on Unix only")
}

#[derive(Clone, Copy, Debug)]
struct CaptureFailure(&'static str);

impl std::fmt::Display for CaptureFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_capture(
    source_id: String,
    namespace: String,
    collection: String,
    tool: String,
    policy_path: std::path::PathBuf,
    spool_path: std::path::PathBuf,
    input_path: std::path::PathBuf,
    format: &str,
    checkpoint_path: Option<std::path::PathBuf>,
    remote: Option<(String, std::path::PathBuf)>,
    directory: bool,
    transcript_root: Option<&std::path::Path>,
) -> Result<()> {
    let checkpoint_path_for_failure = checkpoint_path.clone();
    let identity = serde_json::to_string(&(&namespace, &source_id, &collection))?;
    let checkpoint = checkpoint_path
        .map(|path| {
            source_checkpoint::SourceCheckpoint::open(path, identity.clone())
                .context("opening source checkpoint")
        })
        .transpose()?;
    match run_capture_inner(
        source_id,
        namespace,
        collection,
        tool,
        policy_path,
        spool_path,
        input_path,
        format,
        checkpoint,
        remote,
        directory,
        transcript_root,
    ) {
        Ok(()) => Ok(()),
        Err(error) => {
            if let Some(path) = checkpoint_path_for_failure {
                let checkpoint = source_checkpoint::SourceCheckpoint::open(path, identity)
                    .context("opening source checkpoint for failure status");
                let reason = error.downcast_ref::<CaptureFailure>().map_or_else(
                    || match error.downcast_ref::<collector::SpoolError>() {
                        Some(collector::SpoolError::Full) => "spool_full",
                        Some(collector::SpoolError::Ingest(_)) => "delivery_failed",
                        _ => "capture_failed",
                    },
                    |failure| failure.0,
                );
                let result =
                    checkpoint.and_then(|checkpoint| Ok(checkpoint.record_failure(reason)?));
                if let Err(record_error) = result {
                    return Err(anyhow::anyhow!(
                        "{error:#}; additionally failed to record capture health: {record_error}"
                    ));
                }
            }
            Err(error)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_capture_inner(
    source_id: String,
    namespace: String,
    collection: String,
    tool: String,
    policy_path: std::path::PathBuf,
    spool_path: std::path::PathBuf,
    input_path: std::path::PathBuf,
    format: &str,
    checkpoint: Option<source_checkpoint::SourceCheckpoint>,
    remote: Option<(String, std::path::PathBuf)>,
    directory: bool,
    transcript_root: Option<&std::path::Path>,
) -> Result<()> {
    if directory && !matches!(format, "omp" | "claude") {
        anyhow::bail!("directory capture requires --format omp or claude");
    }
    anyhow::ensure!(
        (format == "claude-hook") == transcript_root.is_some(),
        "--transcript-root is required for claude-hook and only valid with that format"
    );
    let policy =
        read_capture_policy(&policy_path).context(CaptureFailure("invalid_capture_policy"))?;
    if directory
        && (!policy.allowed_sources.contains(format) || !policy.allowed_tools.contains(&tool))
    {
        return Err(anyhow::anyhow!("capture denied by the required policy")
            .context(CaptureFailure("policy_denied")));
    }
    let token = remote
        .as_ref()
        .map(|(_, path)| -> Result<String> {
            use std::io::Read;
            let file = open_capture_file(path).context("opening remote token file")?;
            let metadata = file.metadata()?;
            anyhow::ensure!(
                metadata.is_file() && metadata.len() <= 4096,
                "remote token must be a small regular file"
            );
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                anyhow::ensure!(
                    metadata.permissions().mode() & 0o077 == 0,
                    "remote token file must be private"
                );
            }
            let mut token = String::new();
            file.take(4097).read_to_string(&mut token)?;
            anyhow::ensure!(token.len() <= 4096, "remote token exceeds size limit");
            let token = token.trim_end_matches(['\r', '\n']).to_owned();
            anyhow::ensure!(
                !token.is_empty() && !token.bytes().any(|b| b.is_ascii_whitespace()),
                "invalid remote token"
            );
            Ok(token)
        })
        .transpose()
        .context(CaptureFailure("invalid_remote_token_file"))?;
    let (collection_id, archive) = if remote.is_some() {
        (collection.clone(), None)
    } else {
        let store = store::Store::open()?;
        let id = collection_manifest_id(&store, &collection)?;
        let db_path = if let Ok(path) = std::env::var("RECALL_DB_PATH") {
            std::path::PathBuf::from(path)
        } else {
            dirs::data_local_dir()
                .context("Could not determine local data directory")?
                .join("recall")
                .join("memory.sqlite")
        };
        (
            id,
            Some(recall::archive::EventArchive::open(
                db_path.with_file_name("events.jsonl"),
            )?),
        )
    };
    let import_policy = recall::ingest::ImportPolicy {
        namespace: namespace.clone(),
        source_id: source_id.clone(),
        collection_id: collection_id.clone(),
        collection_name: Some(collection.clone()),
    };
    let endpoint = if let Some((url, _)) = &remote {
        let mut url = reqwest::Url::parse(url)?;
        anyhow::ensure!(
            (url.scheme() == "https"
                || (url.scheme() == "http"
                    && url.host_str().is_some_and(|host| host == "localhost"
                        || host
                            .parse::<std::net::IpAddr>()
                            .is_ok_and(|ip| ip.is_loopback()))))
                && url.host_str().is_some()
                && url.username().is_empty()
                && url.password().is_none()
                && url.query().is_none()
                && url.fragment().is_none()
                && (url.path() == "/" || url.path() == "/api/v1/ingest"),
            "invalid remote URL"
        );
        url.set_path("/api/v1/ingest");
        url.to_string()
    } else {
        archive
            .as_ref()
            .expect("local archive")
            .path()
            .canonicalize()?
            .to_string_lossy()
            .into_owned()
    };
    let target = collector::SpoolTarget {
        endpoint,
        collection: collection_id.clone(),
        namespace: namespace.clone(),
        source_id: source_id.clone(),
    };
    let deliver = |spool: &collector::CollectorSpool| -> Result<Vec<(String, collector::Ack, Option<recall::archive::Receipt>)>> {
        if let Some((url, _)) = &remote {
            Ok(spool.deliver_remote(url, token.as_deref().expect("remote token"), &import_policy, std::time::Duration::from_secs(30), &policy, &tool)?)
        } else {
            Ok(spool.deliver_pending_with_capture_policy(archive.as_ref().expect("local archive"), &import_policy, &policy, &tool)?)
        }
    };
    let mut outcomes = if spool_path.exists() {
        let spool = collector::CollectorSpool::open(&spool_path, 100_000)?;
        spool.bind_target(&target)?;
        deliver(&spool)?
    } else {
        Vec::new()
    };
    let checkpoint_generation = checkpoint
        .as_ref()
        .map(source_checkpoint::SourceCheckpoint::generation)
        .transpose()?;
    let events: Vec<recall::contracts::EventV1> = if format == "normalized" {
        let input = open_capture_file(&input_path).context(CaptureFailure("source_unavailable"))?;
        let before = input.metadata()?;
        let mut input = std::io::BufReader::new(input);
        let mut events = Vec::new();
        let mut total = 0usize;
        let mut line = Vec::new();
        let mut index = 0usize;
        loop {
            line.clear();
            let limit =
                recall::ingest::MAX_LINE_BYTES.min(recall::ingest::MAX_BATCH_BYTES - total) + 1;
            let read = std::io::BufRead::read_until(
                &mut std::io::Read::take(&mut input, limit as u64),
                b'\n',
                &mut line,
            )?;
            if read == 0 {
                break;
            }
            index += 1;
            total = total
                .checked_add(read)
                .context("capture input batch size overflow")?;
            if total > recall::ingest::MAX_BATCH_BYTES {
                anyhow::bail!(
                    "capture input exceeds maximum batch size of {} bytes",
                    recall::ingest::MAX_BATCH_BYTES
                );
            }
            if read > recall::ingest::MAX_LINE_BYTES {
                anyhow::bail!(
                    "capture input line {} exceeds maximum size of {} bytes",
                    index,
                    recall::ingest::MAX_LINE_BYTES
                );
            }
            if line.last() != Some(&b'\n') {
                return Err(anyhow::anyhow!(
                    "capture input is incomplete: final JSONL record lacks newline"
                )
                .context(CaptureFailure("incomplete_source")));
            }
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            if line.iter().all(u8::is_ascii_whitespace) {
                anyhow::bail!("input line {} is empty", index);
            }
            let event: recall::contracts::EventV1 = serde_json::from_slice(&line)
                .context(CaptureFailure("invalid_source_record"))
                .with_context(|| format!("parsing EventV1 on input line {}", index))?;
            let scope_id = event
                .scope
                .extensions
                .get("id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            if event.schema_version != 1 {
                return Err(
                    anyhow::anyhow!("unsupported event schema on input line {index}")
                        .context(CaptureFailure("unsupported_source_format")),
                );
            }
            if event.source_id != source_id
                || event.namespace != namespace
                || event.scope.kind != recall::contracts::ScopeKind::Collection
                || ![
                    Some(collection.as_str()),
                    Some(import_policy.collection_id.as_str()),
                ]
                .contains(&scope_id.as_deref())
            {
                anyhow::bail!(
                    "input line {} source, namespace or collection does not match authorization",
                    index
                );
            }
            let mut event = event;
            if scope_id.as_deref() == Some(collection.as_str()) {
                event.scope.extensions.insert(
                    "id".into(),
                    serde_json::Value::String(import_policy.collection_id.clone()),
                );
            }
            let event = match policy.apply(&event, &tool) {
                recall::capture::CaptureDecision::Captured(event) => event,
                _ => {
                    return Err(anyhow::anyhow!(
                        "capture denied on input line {} by the required policy",
                        index
                    )
                    .context(CaptureFailure("policy_denied")))
                }
            };
            if serde_json::to_vec(&event)?.len() + 1 > recall::ingest::MAX_LINE_BYTES {
                anyhow::bail!(
                    "redacted event record {} exceeds maximum serialized size of {} bytes",
                    index,
                    recall::ingest::MAX_LINE_BYTES
                );
            }
            events.push(event);
        }
        verify_capture_snapshot(&input_path, input.get_ref(), &before)?;
        events
    } else {
        use std::io::Read;
        let hook_source = format == "claude-hook";
        let format = if hook_source {
            harness_import::SourceFormat::Claude
        } else {
            format
                .parse::<harness_import::SourceFormat>()
                .map_err(anyhow::Error::msg)
                .context(CaptureFailure("unsupported_source_format"))?
        };
        let inputs = if directory {
            capture_directory(&input_path).context(CaptureFailure("source_unavailable"))?
        } else if format != harness_import::SourceFormat::Hermes {
            let mut source =
                open_capture_file(&input_path).context(CaptureFailure("source_unavailable"))?;
            let before = source.metadata()?;
            let mut bytes = Vec::new();
            (&mut source)
                .take((recall::ingest::MAX_BATCH_BYTES + 1) as u64)
                .read_to_end(&mut bytes)
                .with_context(|| format!("reading capture input {}", input_path.display()))?;
            verify_capture_snapshot(&input_path, &source, &before)?;
            vec![bytes]
        } else {
            vec![Vec::new()]
        };
        let mut all_events = Vec::new();
        let mut retained_bytes = 0usize;
        for bytes in inputs {
            if bytes.len() > recall::ingest::MAX_BATCH_BYTES {
                anyhow::bail!(
                    "capture input exceeds maximum batch size of {} bytes",
                    recall::ingest::MAX_BATCH_BYTES
                );
            }
            for (index, line) in bytes.split(|byte| *byte == b'\n').enumerate() {
                if !line.is_empty() && line.len() + 1 > recall::ingest::MAX_LINE_BYTES {
                    anyhow::bail!(
                        "capture input line {} exceeds maximum size of {} bytes",
                        index + 1,
                        recall::ingest::MAX_LINE_BYTES
                    );
                }
            }

            if format != harness_import::SourceFormat::Hermes
                && !hook_source
                && !bytes.is_empty()
                && !bytes.ends_with(b"\n")
            {
                return Err(anyhow::anyhow!(
                    "capture input is incomplete: final source record lacks newline"
                )
                .context(CaptureFailure("incomplete_source")));
            }
            let events = match format {
                harness_import::SourceFormat::Omp => {
                    let session =
                        recall::adapters::omp::parse(bytes.as_slice()).map_err(|error| {
                            let code = if matches!(
                                error,
                                recall::adapters::omp::ParseError::UnsupportedVersion(_)
                            ) {
                                "unsupported_source_format"
                            } else {
                                "invalid_source_record"
                            };
                            anyhow::Error::new(error).context(CaptureFailure(code))
                        })?;
                    recall::adapters::omp::to_events(
                        &session,
                        &namespace,
                        &source_id,
                        &collection_id,
                        &chrono::Utc::now().to_rfc3339(),
                    )?
                }
                harness_import::SourceFormat::Claude => {
                    let session = if hook_source {
                        let (path, agent_id, session_id) = recall::adapters::claude::parse_subagent_hook(bytes.as_slice()).map_err(anyhow::Error::msg)?
                        .ok_or_else(|| anyhow::anyhow!("Claude hook input must describe a SubagentStart or SubagentStop with session_id, agent_id and agent_transcript_path"))?;
                        let transcript_path = std::path::PathBuf::from(&path);
                        let mut transcript = open_hook_transcript(
                            transcript_root.expect("validated hook transcript root"),
                            &transcript_path,
                        )?;
                        let transcript_before = transcript.metadata()?;
                        let mut transcript_bytes = Vec::new();
                        (&mut transcript)
                            .take((recall::ingest::MAX_BATCH_BYTES + 1) as u64)
                            .read_to_end(&mut transcript_bytes)
                            .with_context(|| {
                                format!("reading subagent transcript {}", transcript_path.display())
                            })?;
                        verify_capture_snapshot(&transcript_path, &transcript, &transcript_before)?;
                        anyhow::ensure!(
                            transcript_bytes.len() <= recall::ingest::MAX_BATCH_BYTES,
                            "subagent transcript exceeds maximum batch size of {} bytes",
                            recall::ingest::MAX_BATCH_BYTES
                        );
                        for (index, line) in
                            transcript_bytes.split(|byte| *byte == b'\n').enumerate()
                        {
                            if !line.is_empty() && line.len() + 1 > recall::ingest::MAX_LINE_BYTES {
                                anyhow::bail!(
                                    "subagent transcript line {} exceeds maximum size",
                                    index + 1
                                );
                            }
                        }
                        if !transcript_bytes.is_empty() && !transcript_bytes.ends_with(b"\n") {
                            return Err(anyhow::anyhow!(
                            "subagent transcript is incomplete: final source record lacks newline"
                        )
                            .context(CaptureFailure("incomplete_source")));
                        }
                        let mut session =
                            recall::adapters::claude::parse(transcript_bytes.as_slice())
                                .context(CaptureFailure("invalid_source_record"))?;
                        anyhow::ensure!(
                            session.session_id.as_deref() == Some(session_id.as_str()),
                            "subagent transcript session identity does not match hook"
                        );
                        anyhow::ensure!(
                            session.agent_id.as_deref().is_none_or(|id| id == agent_id),
                            "subagent transcript agent identity does not match hook"
                        );
                        session.agent_id = Some(agent_id);
                        session
                    } else {
                        recall::adapters::claude::parse(bytes.as_slice())
                            .context(CaptureFailure("invalid_source_record"))?
                    };
                    recall::adapters::claude_events::to_events(
                        &session,
                        &namespace,
                        &source_id,
                        &collection_id,
                        &chrono::Utc::now().to_rfc3339(),
                    )
                    .map_err(|error| {
                        use recall::adapters::claude_events::ConversionError;
                        let reason = match &error {
                            ConversionError::UnsupportedEntry(_)
                            | ConversionError::UnsupportedRecord(_) => "unsupported_source_format",
                            ConversionError::IncompleteTail => "incomplete_source",
                            _ => "invalid_source_record",
                        };
                        anyhow::Error::new(error).context(CaptureFailure(reason))
                    })?
                }
                harness_import::SourceFormat::Hermes => {
                    let sessions = recall::adapters::hermes::read_sessions(&input_path)?;
                    sessions
                        .iter()
                        .flat_map(|session| {
                            recall::adapters::hermes_events::to_events(
                                session,
                                &namespace,
                                &source_id,
                                &collection_id,
                                &chrono::Utc::now().to_rfc3339(),
                            )
                        })
                        .collect()
                }
            };
            all_events.extend(
                events
                    .into_iter()
                    .enumerate()
                    .map(|(index, event)| {
                        let event = match policy.apply(&event, &tool) {
                            recall::capture::CaptureDecision::Captured(event) => event,
                            _ => {
                                return Err(anyhow::anyhow!(
                                    "capture denied on input record {} by the required policy",
                                    index + 1
                                )
                                .context(CaptureFailure("policy_denied")))
                            }
                        };
                        let serialized = serde_json::to_vec(&event)?;
                        if serialized.len() + 1 > recall::ingest::MAX_LINE_BYTES {
                            anyhow::bail!(
                        "redacted event record {} exceeds maximum serialized size of {} bytes",
                        index + 1,
                        recall::ingest::MAX_LINE_BYTES
                    );
                        }
                        retained_bytes += serialized.len() + 1;
                        anyhow::ensure!(
                            !directory || retained_bytes <= recall::ingest::MAX_BATCH_BYTES,
                            "retained directory evidence exceeds batch byte limit"
                        );
                        Ok(event)
                    })
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        all_events
    };
    if events.is_empty() && !directory {
        anyhow::bail!("capture input contains no events");
    }
    let snapshot = if checkpoint.is_some() {
        let mut grouped = std::collections::BTreeMap::<String, Vec<String>>::new();
        for event in &events {
            let id = serde_json::to_string(&(&namespace, &source_id, &event.event_id))?;
            let revision = serde_json::to_string(&(
                event.revision,
                &event.content_hash,
                &event.retained_payload_hash,
            ))?;
            grouped.entry(id).or_default().push(revision);
        }
        Some(
            grouped
                .into_iter()
                .map(|(id, mut revisions)| {
                    revisions.sort_unstable();
                    revisions.dedup();
                    use sha2::{Digest, Sha256};
                    Ok::<_, anyhow::Error>((
                        id,
                        format!(
                            "sha256:{:x}",
                            Sha256::digest(serde_json::to_vec(&revisions)?)
                        ),
                    ))
                })
                .collect::<Result<Vec<_>>>()?,
        )
    } else {
        None
    };
    if let (Some(checkpoint), Some(snapshot)) = (&checkpoint, &snapshot) {
        checkpoint
            .validate_snapshot(
                checkpoint_generation.expect("generation captured"),
                snapshot,
            )
            .context("validating source checkpoint snapshot")?;
    }
    let spool = collector::CollectorSpool::open(&spool_path, 100_000)?;
    spool.bind_target(&target)?;
    spool.enqueue_events_atomically(&events, &tool, &policy)?;
    let queued = events.len();
    outcomes.extend(deliver(&spool)?);
    let accepted = outcomes
        .iter()
        .filter(|(_, ack, _)| matches!(ack, collector::Ack::Accepted))
        .count();
    let duplicate = outcomes
        .iter()
        .filter(|(_, ack, _)| matches!(ack, collector::Ack::Duplicate))
        .count();
    let pending = spool.pending()?.len();
    let checkpoint_report = if pending == 0
        && outcomes.iter().all(|(_, ack, _)| {
            matches!(
                ack,
                collector::Ack::Accepted | collector::Ack::Duplicate | collector::Ack::Suppressed
            )
        }) {
        checkpoint
            .as_ref()
            .map(|checkpoint| {
                checkpoint
                    .reconcile_snapshot(
                        checkpoint_generation.expect("generation captured"),
                        snapshot.as_ref().expect("snapshot prepared"),
                    )
                    .context("reconciling source checkpoint")
            })
            .transpose()?
    } else {
        None
    };
    let delivery_by_id: std::collections::HashMap<_, _> = outcomes
        .iter()
        .map(|(id, ack, receipt)| (id.as_str(), (ack, receipt)))
        .collect();
    let input_outcomes = events.iter().enumerate().map(|(index, event)| -> Result<serde_json::Value> {
        let id = serde_json::to_string(&(&namespace, &source_id, &event.event_id, event.revision))?;
        let (status, error, receipt) = match delivery_by_id.get(id.as_str()) {
            Some((collector::Ack::Accepted, receipt)) => ("accepted", None, *receipt),
            Some((collector::Ack::Duplicate, receipt)) => ("duplicate", None, *receipt),
            Some((collector::Ack::Suppressed, receipt)) => ("suppressed", None, *receipt),
            Some((collector::Ack::Conflict(reason), receipt)) => ("conflict", Some(reason.as_str()), *receipt),
            Some((collector::Ack::Rejected(reason), receipt)) => ("rejected", Some(reason.as_str()), *receipt),
            None => ("queued", None, &None),
        };
        Ok(serde_json::json!({"record": index + 1, "line": (format == "normalized").then_some(index + 1), "operation_id": id, "outcome": status, "error": error, "receipt": receipt}))
    }).collect::<Result<Vec<_>>>()?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "queued": queued,
            "accepted": accepted,
            "duplicate": duplicate,
            "pending": pending,
            "archive": if remote.is_some() { "remote" } else { "durable" },
            "event_search": {"storage": "archive", "scan": "bounded", "separate_index": false, "watermark": false},
            "input_outcomes": input_outcomes,
            "checkpoint": checkpoint_report.as_ref().map(|r| serde_json::json!({"generation": r.generation, "added": r.added, "changed": r.changed, "missing": r.missing})),
            "delivery": outcomes.iter().map(|(id, ack, receipt)| {
                let (status, error) = match ack {
                    collector::Ack::Accepted => ("accepted", None),
                    collector::Ack::Duplicate => ("duplicate", None),
                    collector::Ack::Suppressed => ("suppressed", None),
                    collector::Ack::Rejected(reason) => ("rejected", Some(reason.as_str())),
                    collector::Ack::Conflict(reason) => ("conflict", Some(reason.as_str())),
                };
                serde_json::json!({"operation_id": id, "outcome": status, "error": error, "receipt": receipt})
            }).collect::<Vec<_>>()
        }))?
    );
    if pending != 0 {
        let code = if outcomes.iter().any(|(_, ack, _)| {
            matches!(
                ack,
                collector::Ack::Rejected(_) | collector::Ack::Conflict(_)
            )
        }) {
            "delivery_rejected"
        } else {
            "delivery_pending"
        };
        return Err(
            anyhow::anyhow!("{} queued event(s) remain pending delivery", pending)
                .context(CaptureFailure(code)),
        );
    }
    Ok(())
}

fn run_capture_status(
    checkpoint_path: std::path::PathBuf,
    namespace: String,
    source_id: String,
    collection: String,
    spool_path: Option<std::path::PathBuf>,
) -> Result<()> {
    let spool = if let Some(path) = spool_path {
        Some(
            collector::CollectorSpool::inspect_read_only_status(path)
                .context("inspecting spool read-only")?,
        )
    } else {
        None
    };
    let identity = serde_json::to_string(&(&namespace, &source_id, &collection))?;
    let status = source_checkpoint::SourceCheckpoint::open(checkpoint_path, identity)
        .context("opening source checkpoint")?
        .status()
        .context("reading source checkpoint status")?;
    let now = chrono::Utc::now();
    let age_seconds = |timestamp: Option<&str>| {
        let at = chrono::DateTime::parse_from_rfc3339(timestamp?).ok()?;
        (at <= now).then(|| now.signed_duration_since(at).num_seconds())
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "generation": status.generation,
            "record_count": status.count,
            "known_record_count": status.known_count,
            "last_success_at": status.last_success_at,
            "last_success_age_seconds": age_seconds(status.last_success_at.as_deref()),
            "last_attempt_at": status.last_attempt_at,
            "last_attempt_succeeded": status.last_attempt_succeeded,
            "last_failure_at": status.last_failure_at,
            "last_failure_reason": status.last_failure_reason,
            "spool": spool.map(|stats| match stats {
                Some(status) => {
                    let mut value = serde_json::json!(status);
                    value["oldest_pending_age_seconds"] = serde_json::json!(age_seconds(status.oldest_pending_at.as_deref()));
                    value
                }
                None => serde_json::json!({"pending": null, "bytes": null, "oldest_pending_at": null, "oldest_pending_age_seconds": null, "earliest_retry_at": null, "max_attempts": null}),
            }),
        }))?
    );
    Ok(())
}

fn run_ingest(
    source_id: String,
    namespace: String,
    collection: String,
    path: std::path::PathBuf,
    format: &str,
    capture_policy_path: Option<std::path::PathBuf>,
    tool: Option<&str>,
) -> Result<()> {
    let store = store::Store::open()?;
    let collection_id = collection_manifest_id(&store, &collection)?;
    let archive = recall::archive::EventArchive::open(
        std::path::Path::new(&store.path()).with_file_name("events.jsonl"),
    )?;
    let policy = recall::ingest::ImportPolicy {
        namespace,
        source_id,
        collection_id,
        collection_name: Some(collection),
    };
    let capture = capture_policy_path
        .map(|path| read_capture_policy(&path))
        .transpose()?;
    let rejected;
    let output;
    let mut import_error = None;
    if format == "normalized" {
        let input = std::io::BufReader::new(
            open_capture_file(&path)
                .with_context(|| format!("opening ingest input {}", path.display()))?,
        );
        let result = if let (Some(capture), Some(tool)) = (&capture, tool) {
            recall::ingest::import_jsonl_with_capture_outcome(
                input, &archive, &policy, capture, tool,
            )
        } else {
            recall::ingest::import_jsonl_with_outcome(input, &archive, &policy)
        };
        import_error = result.error.map(|error| error.to_string());
        let outcomes = result.outcomes;
        rejected = outcomes.iter().any(|line| {
            matches!(
                line.outcome,
                recall::ingest::RecordOutcome::Rejected(_)
                    | recall::ingest::RecordOutcome::Conflict
            )
        });
        output = serde_json::json!({"outcomes": outcomes.iter().map(|line| {
            let (status, error) = match &line.outcome {
                recall::ingest::RecordOutcome::Accepted => ("accepted", None),
                recall::ingest::RecordOutcome::Duplicate => ("duplicate", None),
                recall::ingest::RecordOutcome::Conflict => ("conflict", None),
                recall::ingest::RecordOutcome::Suppressed => ("suppressed", None),
                recall::ingest::RecordOutcome::Rejected(message) => ("rejected", Some(message.as_str())),
            };
            serde_json::json!({"line": line.line, "outcome": status, "error": error, "receipt": line.receipt})
        }).collect::<Vec<_>>(), "archive": "durable", "complete": import_error.is_none(), "error": import_error, "event_search": {"storage": "archive", "scan": "bounded", "separate_index": false, "watermark": false}});
    } else {
        let format = format
            .parse::<harness_import::SourceFormat>()
            .map_err(anyhow::Error::msg)?;
        let ingested_at = chrono::Utc::now().to_rfc3339();
        let result = if let (Some(capture), Some(tool)) = (&capture, tool) {
            harness_import::import_path_with_capture(
                path,
                format,
                &archive,
                &policy,
                &ingested_at,
                capture,
                tool,
            )
        } else {
            harness_import::import_path(path, format, &archive, &policy, &ingested_at)
        };
        let outcomes = match result {
            Ok(outcomes) => outcomes,
            Err(harness_import::ImportError::ArchivePartial { error, outcomes }) => {
                import_error = Some(format!(
                    "archive append failed; earlier records may have committed: {error}"
                ));
                outcomes
            }
            Err(error) => return Err(error.into()),
        };
        rejected = outcomes
            .iter()
            .any(|line| line.outcome == "rejected" || line.outcome == "conflict");
        output = serde_json::json!({"outcomes": outcomes, "archive": "durable", "complete": import_error.is_none(), "error": import_error, "event_search": {"storage": "archive", "scan": "bounded", "separate_index": false, "watermark": false}});
    }
    println!("{}", serde_json::to_string_pretty(&output)?);
    if let Some(error) = import_error {
        anyhow::bail!("{error}");
    }
    if rejected {
        anyhow::bail!("ingest rejected one or more records");
    }
    Ok(())
}

fn run_erase_event(
    collection: String,
    namespace: String,
    source_id: String,
    event_id: String,
    expected_revision: Option<u64>,
    mut expected_revisions: Vec<u64>,
) -> Result<()> {
    let store = store::Store::open()?;
    let collection_id = collection_manifest_id(&store, &collection)?;
    let archive = recall::archive::EventArchive::open(
        std::path::Path::new(&store.path()).with_file_name("events.jsonl"),
    )?;
    expected_revisions.sort_unstable();
    if !recall::memory::erase_reviewed_event_and_derivatives(
        &archive,
        &collection_id,
        (&namespace, &source_id, &event_id),
        expected_revision,
        &expected_revisions,
    )? {
        anyhow::bail!("event not found or source is not bound to collection");
    }
    println!("Event erased from the managed archive and tracked managed derivatives. Previously exported or copied data is not cleaned up.");
    Ok(())
}

async fn run_index(collection: Option<String>) -> Result<()> {
    let store = store::Store::open()?;

    // Resolve target collections.
    let targets: Vec<store::Collection> = if let Some(name) = collection.as_deref() {
        let c = store.get_collection(name)?.ok_or_else(|| {
            anyhow::anyhow!(
                "Collection {:?} not found. Add one with `recall collection add <path> --name <name>`.",
                name
            )
        })?;
        vec![c]
    } else {
        let cs = store.list_collections()?;
        if cs.is_empty() {
            anyhow::bail!(
                "No collections registered. Add one with \
                 `recall collection add <path> --name <name>` and re-run."
            );
        }
        cs
    };

    for target in &targets {
        let index_path = target.root_path.clone();
        if index_path.is_empty() {
            anyhow::bail!("Collection {:?} has no root_path to index.", target.name);
        }
        println!("Indexing collection {:?}: {}", target.name, index_path);
        store.index(target.id, &index_path)?;
    }

    let stats = store.get_stats()?;
    println!(
        "Indexed {} files, {} chunks",
        stats.file_count, stats.chunk_count
    );
    Ok(())
}

fn run_collection(action: CollectionAction) -> Result<()> {
    let store = store::Store::open()?;
    match action {
        CollectionAction::Add { path, name } => {
            let abs = expand_home(&path);
            // A root that does not resolve is a typo, not a value to store.
            // `recall collection add ~/Obsidan` used to succeed; the root then
            // matched no file on disk, so indexing and the watcher both did
            // nothing forever and said nothing about it.
            let canon = std::path::Path::new(&abs)
                .canonicalize()
                .with_context(|| format!("Collection root does not exist: {}", abs))?
                .to_string_lossy()
                .to_string();
            let c = store.create_collection(&name, &canon)?;
            println!("Added collection {:?} → {}", c.name, c.root_path);
        }
        CollectionAction::HalfLife { collection, days } => {
            if let Some(d) = days {
                if d <= 0.0 {
                    anyhow::bail!("Half-life must be positive (got {})", d);
                }
            }
            if !store.set_collection_half_life(&collection, days)? {
                anyhow::bail!("Collection {:?} not found", collection);
            }
            match days {
                Some(d) => println!("Set half-life for {:?} to {} days", collection, d),
                None => println!("Cleared half-life for {:?}", collection),
            }
        }
        CollectionAction::Describe {
            collection,
            description,
        } => {
            if !store.set_collection_description(&collection, description.as_deref())? {
                anyhow::bail!("Collection {:?} not found", collection);
            }
            match description {
                Some(_) => println!("Set description for {:?}", collection),
                None => println!("Cleared description for {:?}", collection),
            }
        }
        CollectionAction::List { json } => {
            let cs = store.list_collections()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&cs)?);
            } else if cs.is_empty() {
                println!(
                    "No collections. Add one with `recall collection add <path> --name <name>`."
                );
            } else {
                for c in cs {
                    let half_life = match c.half_life_days {
                        Some(d) => format!("{}d", d),
                        None => "-".to_string(),
                    };
                    let description = c.description.as_deref().unwrap_or("-");
                    println!(
                        "{:<20} {:<8} {:<40} {}",
                        c.name, half_life, c.root_path, description
                    );
                }
            }
        }
        CollectionAction::Remove { name } => {
            if store.remove_collection(&name)? {
                println!("Removed collection {:?}", name);
            } else {
                anyhow::bail!("Collection {:?} not found", name);
            }
        }
    }
    Ok(())
}

fn run_maintenance(action: MaintenanceAction) -> Result<()> {
    let store = store::Store::open()?;
    match action {
        MaintenanceAction::Vacuum => {
            store.vacuum()?;
            println!("VACUUM complete.");
        }
        MaintenanceAction::RebuildFts => {
            store.rebuild_fts()?;
            println!("FTS5 index rebuilt.");
        }
    }
    Ok(())
}

/// Warn-only vault link check. Every collection is scanned so a link can be
/// resolved across collections; `collection` only narrows what is reported.
fn run_lint(collection: Option<String>, json: bool) -> Result<()> {
    let store = store::Store::open()?;
    let collections = store.list_collections()?;
    if collections.is_empty() {
        anyhow::bail!(
            "No collections registered. Add one with \
             `recall collection add <path> --name <name>` and re-run."
        );
    }
    if let Some(name) = collection.as_deref() {
        if !collections.iter().any(|c| c.name == name) {
            anyhow::bail!("Collection {:?} not found", name);
        }
    }

    let report = lint::lint(&collections, collection.as_deref())?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", render_lint(&report));
    }
    Ok(())
}

fn render_lint(report: &lint::LintReport) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(s, "Recall Lint");
    let _ = writeln!(s, "===========");
    let _ = writeln!(s, "Notes scanned:       {}", report.notes_scanned);
    let _ = writeln!(s, "Links:               {}", report.links_total);
    let _ = writeln!(s, "  resolved:          {}", report.resolved);
    let _ = writeln!(s, "  unresolved:        {}", report.unresolved.len());
    let _ = writeln!(s, "Orphans:             {}", report.orphans.len());

    if !report.unresolved.is_empty() {
        let _ = writeln!(s, "\nUnresolved links:");
        for link in &report.unresolved {
            let _ = writeln!(s, "  {}:{}  [[{}]]", link.file, link.line, link.target);
        }
    }
    if !report.orphans.is_empty() {
        let _ = writeln!(s, "\nOrphans (no incoming and no outgoing links):");
        for path in &report.orphans {
            let _ = writeln!(s, "  {}", path);
        }
    }
    s
}

/// Index status plus the read-only health checks. Both answer "is the index
/// usable?", so they are one command: a caller that reads the counts is
/// exactly the caller that needs to know the counts are trustworthy.
async fn run_status(json: bool) -> Result<()> {
    let store = store::Store::open()?;
    let stats = store.get_stats()?;
    let (embedded, _) = store.get_embedding_stats()?;
    let integrity = store.integrity_check()?;
    let orphans = store.orphan_counts()?;
    let collections = store.list_collections()?;
    let healthy =
        integrity == "ok" && orphans.chunks == 0 && orphans.files == 0 && orphans.embeddings == 0;

    if json {
        let output = serde_json::json!({
            "file_count": stats.file_count,
            "chunk_count": stats.chunk_count,
            "embedded_count": embedded,
            "last_indexed": stats.last_indexed,
            "database_path": store.path(),
            "collection_roots": collections.iter()
                .map(|c| c.root_path.as_str())
                .collect::<Vec<_>>(),
            "integrity": integrity,
            "orphans": {
                "chunks": orphans.chunks,
                "files": orphans.files,
                "embeddings": orphans.embeddings,
            },
            "healthy": healthy,
        });
        println!("{}", serde_json::to_string_pretty(&output)?);
    } else {
        println!("Recall Status");
        println!("=============");
        println!("Database: {}", store.path());
        println!();
        println!("Collections:");
        if collections.is_empty() {
            println!("  (none)");
        }
        for c in &collections {
            println!("  {:<20} {}", c.name, c.root_path);
        }
        println!();
        println!("Files indexed: {}", stats.file_count);
        println!("Chunks stored: {}", stats.chunk_count);
        println!(
            "Embeddings: {}/{} ({:.1}%)",
            embedded,
            stats.chunk_count,
            if stats.chunk_count > 0 {
                (embedded as f64 / stats.chunk_count as f64) * 100.0
            } else {
                0.0
            }
        );
        if let Some(last) = stats.last_indexed {
            println!("Last indexed: {}", last);
        }
        println!();
        println!("Integrity: {}", integrity);
        println!("Orphan chunks: {}", orphans.chunks);
        println!("Orphan files: {}", orphans.files);
        println!("Orphan embeddings: {}", orphans.embeddings);
        println!(
            "Health: {}",
            if healthy {
                "healthy"
            } else {
                "needs attention"
            }
        );
    }

    Ok(())
}

fn run_watch() -> Result<()> {
    println!("Recall File Watcher");
    println!("===================");
    watcher::watch_directories()
}

fn run_embed() -> Result<()> {
    let store = store::Store::open()?;

    // Embedding is always incremental: a chunk's vector cannot go stale
    // without the chunk itself being rewritten, and a rewrite drops the old
    // row. Counted before the model loads, so an index that needs nothing
    // costs nothing.
    let (embedded, total_chunks) = store.get_embedding_stats()?;
    let pending = total_chunks - embedded;

    if pending == 0 {
        println!("All chunks already have embeddings.");
        return Ok(());
    }

    // Loading the model costs about 0.6s, so it happens once, here, and never
    // inside the loop.
    let embedder = embedder::Embedder::load()?;
    println!(
        "Generating embeddings for {} chunks using {} from {}...\n",
        pending,
        embedder::EMBEDDING_MODEL,
        embedder.source()
    );

    let progress = embedder::embed_pending(
        &store,
        &|texts| embedder.embed_batch(texts),
        None,
        |done, total| {
            print!("\r[{done}/{total}] Embedding...");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        },
    )?;

    println!("\n\nEmbedding complete:");
    println!("  Success: {}", progress.embedded);
    if progress.failed > 0 {
        println!("  Errors: {}", progress.failed);
    }

    let (embedded_now, total_now) = store.get_embedding_stats()?;
    println!(
        "  Total embedded: {}/{} chunks ({:.1}%)",
        embedded_now,
        total_now,
        (embedded_now as f64 / total_now as f64) * 100.0
    );

    Ok(())
}
fn run_memory(collection: Option<String>, action: MemoryAction) -> Result<()> {
    let root = match &action {
        MemoryAction::Create { root, .. }
        | MemoryAction::Read { root, .. }
        | MemoryAction::History { root, .. }
        | MemoryAction::ReadHistory { root, .. }
        | MemoryAction::Update { root, .. }
        | MemoryAction::Withdraw { root, .. }
        | MemoryAction::Forget { root, .. }
        | MemoryAction::Search { root, .. }
        | MemoryAction::ListCurrent { root, .. }
        | MemoryAction::Context { root, .. } => root,
    };
    match (collection, root) {
        (Some(collection), None) => {
            let store = store::Store::open()?;
            let collection_id = collection_manifest_id(&store, &collection)?;
            let archive = recall::archive::EventArchive::open(
                std::path::Path::new(&store.path()).with_file_name("events.jsonl"),
            )?;
            let principal = recall::auth::Principal::new(
                "cli-local",
                [recall::auth::Capability::Search],
                [collection.clone()],
            );
            let output = recall::memory::MemoryStore::with_collection_evidence(
                &archive,
                &collection_id,
                &store,
                &principal,
                &collection,
                |memory| Ok(run_memory_action(memory, action, true)),
            )??;
            println!("{output}");
        }
        (None, Some(root)) => {
            let output = run_memory_action(&recall::memory::MemoryStore::new(root), action, false)?;
            println!("{output}");
        }
        _ => anyhow::bail!("specify exactly one of --root or --collection"),
    }
    Ok(())
}

fn run_memory_action(
    memory: &recall::memory::MemoryStore<'_>,
    action: MemoryAction,
    scoped: bool,
) -> Result<String> {
    match action {
        MemoryAction::Create {
            root: _,
            id,
            namespace,
            claim_key,
            project,
            environment,
            branch,
            content,
            mut sources,
            typed_sources,
            valid_from,
            valid_until,
            idempotency_key,
        } => {
            anyhow::ensure!(
                scoped || typed_sources.is_empty(),
                "--source-json requires --collection"
            );
            sources.extend(typed_sources);
            let m = memory.create_with_validity(
                &id,
                &content,
                sources,
                recall::memory::RecallNamespace::with_scope(
                    namespace,
                    claim_key,
                    project,
                    environment,
                    branch,
                )?
                .with_revision_author("cli-local"),
                recall::memory::Validity {
                    from: valid_from,
                    until: valid_until,
                },
                &idempotency_key,
            )?;
            Ok(serde_json::to_string(&m)?)
        }
        MemoryAction::Read { id, .. } => Ok(serde_json::to_string(&memory.read(&id)?)?),
        MemoryAction::History { id, .. } => Ok(serde_json::to_string(&memory.list_history(&id)?)?),
        MemoryAction::ReadHistory { id, revision, .. } => Ok(serde_json::to_string(
            &memory.read_history(&id, &revision)?,
        )?),
        MemoryAction::Update {
            root: _,
            id,
            namespace,
            claim_key,
            project,
            environment,
            branch,
            content,
            mut sources,
            typed_sources,
            clear_sources,
            valid_from,
            valid_until,
            clear_validity,
            expected_revision,
            idempotency_key,
        } => {
            let validity = (clear_validity || valid_from.is_some() || valid_until.is_some())
                .then_some(recall::memory::Validity {
                    from: valid_from,
                    until: valid_until,
                });
            anyhow::ensure!(
                scoped || typed_sources.is_empty(),
                "--source-json requires --collection"
            );
            sources.extend(typed_sources);
            let m = memory.update_with_validity(
                &id,
                &expected_revision,
                &content,
                (!scoped || clear_sources || !sources.is_empty()).then_some(sources),
                recall::memory::RecallNamespace::with_scope(
                    namespace,
                    claim_key,
                    project,
                    environment,
                    branch,
                )?
                .with_revision_author("cli-local"),
                validity,
                &idempotency_key,
            )?;
            Ok(serde_json::to_string(&m)?)
        }
        MemoryAction::Withdraw {
            root: _,
            id,
            expected_revision,
            reason,
            replacement_id,
            replacement_revision,
            idempotency_key,
        } => {
            let target = replacement_id
                .zip(replacement_revision)
                .map(|(id, revision)| recall::memory::MemoryReference { id, revision });
            let result = memory.withdraw_with_replacement(
                &id,
                &expected_revision,
                &reason,
                &idempotency_key,
                target.as_ref(),
            )?;
            Ok(serde_json::to_string(&result)?)
        }
        MemoryAction::Forget {
            id,
            expected_revision,
            ..
        } => {
            match expected_revision {
                Some(revision) => memory.forget_if_revision(&id, &revision)?,
                None => memory.forget(&id)?,
            }
            Ok(format!(
                "Forgot {id} from managed storage; derived copies are unchanged."
            ))
        }
        MemoryAction::Search {
            query, limit, view, ..
        } => Ok(serde_json::to_string(&memory.search(
            &query,
            limit,
            256 * 1024,
            view,
        )?)?),
        MemoryAction::ListCurrent { limit, .. } => Ok(serde_json::to_string(
            &memory.list_current(limit, 256 * 1024)?,
        )?),
        MemoryAction::Context {
            limit,
            project,
            max_bytes,
            ..
        } => {
            anyhow::ensure!(
                project.as_deref().is_none_or(|p| !p.trim().is_empty()),
                "project filter must be nonempty"
            );
            let (hits, _) = memory.list_current_with_omissions(
                limit,
                max_bytes as usize,
                project.as_deref(),
            )?;
            Ok(serde_json::to_string(&hits)?)
        }
    }
}
fn parse_typed_source(value: &str) -> Result<recall::memory::SourceReference, String> {
    let source: recall::memory::SourceReference =
        serde_json::from_str(value).map_err(|e| e.to_string())?;
    if source.event.is_some() == source.document.is_some() {
        return Err("provide exactly one event or document reference".into());
    }
    Ok(source)
}

fn parse_source_reference(value: &str) -> Result<recall::memory::SourceReference, String> {
    let (source, locator) = value.split_once('|').unwrap_or((value, ""));
    Ok(recall::memory::SourceReference {
        source: source.to_owned(),
        locator: (!locator.is_empty()).then(|| locator.to_owned()),
        event: None,
        document: None,
    })
}

#[cfg(test)]
mod capture_snapshot_tests {
    use super::*;

    #[test]
    fn snapshot_guard_rejects_replacement_and_in_place_write() {
        for replace in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("source");
            std::fs::write(&path, b"original").unwrap();
            let file = std::fs::File::open(&path).unwrap();
            let before = file.metadata().unwrap();
            if replace {
                let replacement = dir.path().join("replacement");
                std::fs::write(&replacement, b"different").unwrap();
                std::fs::rename(replacement, &path).unwrap();
            } else {
                std::fs::write(&path, b"changed length").unwrap();
            }
            assert!(verify_capture_snapshot(&path, &file, &before).is_err());
        }
    }
}
