# recall

A semantic memory search CLI that indexes markdown files (primarily Obsidian vaults) and provides token-efficient retrieval for LLM consumption.

## Features

- **SQLite + FTS5** - BM25 keyword search with full-text indexing
- **Vector Embeddings** - `BAAI/bge-small-en-v1.5`, 384 dimensions, computed in-process on the CPU. No service, no network at runtime
- **Hybrid Search** - Combine BM25 + vector with Reciprocal Rank Fusion. Works on any host; nothing to install or run alongside it
- **Recency Decay** - Per-collection half-life on the final score, always on
- **LLM Reranking** - Opt-in with `--rerank`; errors out rather than degrading
- **Vault Linting** - Dangling wikilinks and orphaned notes, warn-only
- **File Watching** - Auto-index on file changes
- **MCP and authenticated HTTP** - stdio tools plus scoped event archive access
- **Local memories** - Explicitly scoped, revisioned notes with idempotent writes
- **CLI harness import** - Manually import selected OMP, Claude, or Hermes transcripts into the event archive
## Quick Start

```bash
# Enter development environment
nix develop

# Build
cargo build

# Register a collection, index it, then embed it
recall collection add ~/Obsidian --name vault
recall index
recall embed

# Search
recall search "what are the user's preferences"

# Check status
recall status
```

`recall embed` needs nothing running: the model is loaded into the process and
runs on the CPU. Search works after `recall index` alone, but it is keyword-only
until `recall embed` has filled in the vectors.

## CLI Commands

### Search

Search fuses BM25 and vector candidates when embeddings are available and
uses BM25 alone otherwise. Fusion can increase coverage without improving
every result's rank. A query naming a year sets `--after` from it automatically.

The vector half has no external dependency — the query is embedded in-process,
so hybrid search behaves the same on every host. BM25-only means one thing:
`recall embed` has not run on this index yet.

```bash
recall search "project deadlines" --limit 10

# LLM reranking. Errors out if the model is unreachable — it never
# quietly returns unreranked results. Nothing else turns it on.
recall search "query" --rerank

# Output formats
recall search "query" --format compact   # Default; snippets truncated
recall search "query" --format json      # Full text plus every field

# Per-result diagnostics: BM25 rank, vector rank, RRF score, reranker score,
# decay factor, and pre-decay score. Forces JSON output.
recall search "query" --trace

# Filters
recall search "query" --after 2024-01-01    # Lower date bound, inclusive
recall search "query" --before 2024-12-31   # Upper date bound, inclusive
recall search "query" --collection vault
recall search "query" --view current
```

For CLI JSON search (including `--trace`), `--max-bytes` caps stdout,
including its trailing newline, up to 256 KiB. Results remain in ranked
order; `truncated: true` means the next hit did not fit.

`--view` (also `view` in `recall_search`) defaults to `all`. `current`
excludes notes explicitly marked draft, archived, superseded, withdrawn,
retracted, or expired; `history` selects those notes. Unmarked notes can
appear in `current` but are not verified facts.

Use CLI `--source-kind event` or `--source-kind memory` (MCP `source_kind`)
with a named collection to search those records through the same command.
The default source remains `note`. Archived events appear in `all` and
`history`, never in `current`. Only event search accepts source, session, or
harness filters. The exact project filter applies to event and managed memory
search. Date bounds use inclusive RFC3339 timestamps for events and managed
memories. They filter event occurrence time or the managed revision's update
time, respectively, without changing lifecycle or freshness.
Non-note CLI results are JSON.

### Capture and Import

`capture` reads an explicitly selected input, normalizes it, applies an
explicit capture policy, queues permitted events in the durable local spool,
and delivers them to the archive. It runs once per invocation. `ingest`
imports a selected file directly into the archive. Neither supports Pi.

Both commands accept `--format normalized|omp|claude|hermes`; the default is
`normalized`. On Unix, `capture --directory --checkpoint PATH --format claude`
(or `--format omp`) reconciles the direct `.jsonl` children of an explicitly
selected transcript directory as one snapshot. It does not follow symlinks
at the root or for transcript entries, or recurse into subdirectories. Use a
dedicated directory containing only transcripts you intend to retain. Scans
are limited to 4,096 directory entries, 128 transcripts, and 16 MiB of source
and normalized data each. A partial or oversized snapshot does not advance
the checkpoint. Periodic invocations pick up new and renamed files.

Capture requires `--source-id`, `--namespace`, `--collection`, `--tool`,
`--policy`, and `--spool`, followed by the input path. The JSON policy
authorizes sources and tools and may specify fields to redact. Treat transcript
files and the durable spool as sensitive: capture is local, but retained event
content can include private conversation data. Review the source, policy,
spool location, and resulting archive before importing material.

`ingest` accepts the same formats and can apply policy with `--capture-policy`
and `--tool`; without those options, use it only for data already authorized
for import. These commands process only the path you provide and do not imply
ongoing or background collection.
Ingest stdout includes per-record outcomes, durable receipts, `complete`, and
`error`. `complete` means processing reached the end, not that every record was
accepted: rejected or conflicting records also make the command exit nonzero.
A read or archive failure can occur after earlier records committed; the JSON
retains their outcomes and the command exits nonzero. Retrying accepted records
reports duplicates. An incomplete JSONL record is not acknowledged.
`capture` validates and redacts the complete bounded snapshot before publishing
its batch atomically to the spool. A failed staging attempt requires retrying
the source; after staging succeeds, pending events survive restart and are
delivered before the source is read again. `ingest --spool PATH` uses the same
staging and delivery path and requires `--capture-policy` and `--tool`; its JSON
report includes `input_outcomes` in normalized record order, with source line
numbers for normalized JSONL (null for harness sources), and separate `delivery`
outcomes, which may include previously queued records. Without `--spool`, `ingest` writes directly to the
archive and does not provide whole-input staging.


```bash
recall capture --source-id my-session --namespace local --collection archive \\
  --tool claude --policy ./capture-policy.json --spool ./capture.jsonl \\
  --format claude ./selected-transcript.jsonl
recall ingest --source-id my-session --namespace local --collection archive \\
  --format normalized ./events.jsonl
```
For a distinct Claude subagent transcript, configure a `SubagentStop` command
hook to write its JSON input to a private file, then pass that hook file with
`--format claude-hook --transcript-root /absolute/path/to/transcripts` on Unix.
The hook's `agent_transcript_path` must identify a regular file under that
root, without symlinks within the root. Capture checks that the file stays
stable and rejects an incomplete tail without advancing the checkpoint. Retry capture
after Claude flushes the transcript. The hook file and transcript remain
untouched. This mode does not discover sessions or install hooks.

For a hosted archive, add `--remote-url https://recall.example` and
`--token-file /path/to/private-token`. The token file must be a regular file
readable only by its owner and must contain only the bearer token. Plain HTTP
is allowed only for loopback addresses; use HTTPS for remote hosts. Configure
the server credential with ingest permission for the exact collection,
namespace, and source ID. The local spool retains unacknowledged records for
retry; do not share a spool between destinations. Remote capture does not
require a local collection registration.
Transient connection failures, HTTP 429, and server errors defer the affected
record with durable exponential backoff from 5 seconds up to 1 hour. Other
HTTP failures retain the record without a backoff; correct credentials or
configuration before retrying. A deferred first record pauses delivery of
later records on that run. No unacknowledged record is discarded.
An existing nonempty spool without its destination binding cannot be delivered:
Recall leaves its records intact rather than guessing an archive or endpoint.
Keep the spool and its `.target` sidecar together when backing up or moving it.
If the sidecar is missing, retain the files for operator investigation; do not
invent a destination or delete queued evidence to bypass the check.

#### Unattended periodic capture

The one-shot `capture` command can be scheduled by an operator for periodic
reconciliation of a source snapshot. Only the explicit input path is scanned;
scheduling does not watch the harness or guarantee that the source retains
every session. Upstream applications can rotate or
truncate it. Choose a source whose complete snapshot is available when the
job runs, and verify its format against the adapter support described below.
Do not point a recurring job at a changing or partial file unless its format
and capture behavior support safe retries. Incomplete or denied captures fail
without advancing the checkpoint; fix the source or policy and rerun.

Run the command as a dedicated, unprivileged account. Keep the policy,
checkpoint, and spool in private persistent directories owned by that account;
do not use temporary storage, and do not share a spool between sources or
destinations. Keep the exact `--source-id`, `--namespace`, `--collection`,
`--tool`, policy, format, input path, spool, and checkpoint stable across runs.
Use a systemd timer and `flock` (or equivalent) so runs cannot overlap.
Monotonic timers do not catch up missed runs while the user manager is stopped;
the next run occurs after the user manager starts. For example, adapt these
unit files and paths to your service account and source:

```ini
# ~/.config/systemd/user/recall-capture.service
[Unit]
Description=Reconcile the selected transcript into Recall

[Service]
Type=oneshot
WorkingDirectory=%h/recall-capture
ExecStart=/usr/bin/flock -n %h/.local/state/recall-capture/source.lock /usr/bin/recall capture --source-id my-session --namespace local --collection archive --tool claude --policy %h/.config/recall/capture-policy.json --spool %h/.local/state/recall-capture/source.jsonl --checkpoint %h/.local/state/recall-capture/source-checkpoint.json --format claude %h/.local/state/recall-capture/current-transcript.jsonl
UMask=0077
NoNewPrivileges=yes
PrivateTmp=yes

# ~/.config/systemd/user/recall-capture.timer
[Unit]
Description=Periodically reconcile the selected transcript

[Timer]
OnStartupSec=2min
OnUnitInactiveSec=15min

[Install]
WantedBy=timers.target
```

`flock -n` prevents overlap by skipping a tick while the prior capture holds
the lock. Install and enable the timer with `systemctl --user daemon-reload`
and `systemctl --user enable --now recall-capture.timer`; inspect executions
with `systemctl --user status recall-capture.timer recall-capture.service` and
`journalctl --user -u recall-capture.service`. Ensure the input path is
actually refreshed by its producer; the example does not create or discover
transcripts. A nonzero service result needs operator attention: inspect the
content-free failure status and spool state with `recall capture-status`,
correct the source, policy, permissions, or remote configuration, then let a
later run retry. Do not delete or replace the spool/checkpoint as a retry
shortcut. Pending records remain durable; transient remote errors use
backoff, while other HTTP failures require correcting the cause. A checkpoint
advances only after a complete permitted snapshot is delivered with no pending
spool entries; `missing` is informational and never deletes archive events.

For a remote archive, use `--remote-url https://…` and a private
`--token-file` containing only the bearer token, readable only by the service
account. Never put credentials in unit arguments, environment variables,
logs, or a world-readable file. Use HTTPS for remote hosts; plain HTTP is
limited to loopback. Grant the credential only ingest access to the intended
source, namespace, and collection. Protect and back up the spool/checkpoint
according to your retention needs: they and the input can contain sensitive
conversation data. Periodic invocation is an operator-managed schedule, not
source retention or complete collection assurance.




An optional `--checkpoint PATH` records a complete delivered snapshot for the
`namespace`/`source-id`/`collection` identity at that path. Capture groups all
revisions of an event under its stable event ID, so a snapshot may include
multiple revisions of the same event. The JSON output includes `checkpoint`
as either `null` (no checkpoint was advanced) or an object with `generation`,
`added`, `changed`, and `missing` counts. `missing` counts event IDs absent from
the current snapshot; it is informational only. A missing event is never
deleted from the archive, and historical delivery evidence is retained. To
erase an archived event, use the explicit `recall erase-event` command.

The checkpoint advances only after the whole input parses and passes policy,
and all queued events have terminal outcomes (`accepted`, `duplicate`, or
`suppressed`) with no pending spool entries. Invalid or incomplete input,
denied records, or incomplete delivery leave the previous snapshot and
generation unchanged, but record a content-free failure status. Single-file
capture rejects empty input. An empty directory snapshot can report all known
events missing; this never erases previously accepted evidence. Keep the
checkpoint private and durable alongside the spool if reconciliation history
matters.
`recall capture-status` reports checkpoint state without reading the source or
changing the archive. Select the checkpoint and its identity explicitly:

```bash
recall capture-status --checkpoint ./source.json --namespace org.example \
  --source-id my-session --collection archive --spool ./capture.jsonl
```

The report's `generation`, `record_count`, and `last_success_at` describe the
last fully delivered snapshot; they remain at their prior values after a
retryable denial or incomplete delivery. `spool.pending` can therefore be
nonzero while the checkpoint is still fresh only through its previous
successful generation. Checkpoint and spool inspection are read-only.
`last_failure_at` and `last_failure_reason` report the latest failed capture;
the next successful reconciliation clears them. Reasons distinguish unavailable,
incomplete, invalid, or unsupported source data from policy denial, local token
file errors, a full spool, and rejected or pending delivery when known.
`capture_failed` means a more specific reason was not recorded.
`last_attempt_at` and `last_attempt_succeeded` identify the latest recorded
attempt; older checkpoints without that information report null. A successful
attempt clears the prior failure even if both occur within the same second.
The reason intentionally excludes source content and detailed error messages.


When `--spool PATH` is supplied, status also reports `spool.pending` and
`spool.bytes` from that existing spool. Inspection fails if the spool is busy
or contains an incomplete/corrupt record; it never creates, truncates, or
compacts spool files. A missing spool is reported with null counts, not guessed
as an empty queue. Spool payloads are never included.
The spool status also reports `earliest_retry_at` and `max_attempts` for pending
records with a retry deadline; neither field includes event content.
`spool.oldest_pending_age_seconds` measures the age of the oldest timestamped
pending item; `last_success_age_seconds` measures time since the last successful
checkpoint. Missing or future timestamps yield `null`. Neither field measures
uncollected source changes or server indexing lag.


```bash
recall capture-status --checkpoint ./source-checkpoint.json \
  --namespace local --source-id my-session --collection archive
```

The identity is the exact `namespace`/`source-id`/`collection` tuple used by
`capture`; a checkpoint opened for a different tuple is not that source's
status. The JSON fields are:

- `generation`: number of successfully committed snapshots for this identity;
- `record_count`: event IDs in the latest successful snapshot (revisions of
  one event share an ID), or `null` for older checkpoints that did not track it;
- `known_record_count`: event IDs seen across successful snapshots, including
  IDs no longer present in the source;
- `last_success_at`: timestamp of the latest successful checkpoint commit.

If the checkpoint is missing, it has never recorded a successful snapshot for
that identity. These fields describe checkpoint success only: they do not
measure source changes or queue/spool lag, and no queue lag can be inferred.

### Event Archive Export and Restore

The archive commands operate on the local event archive (`events.jsonl`)
alongside the database selected by `RECALL_DB_PATH` (or the default recall
database path). Export writes a JSON snapshot to the destination you provide;
it includes archive event records and the control/suppression ledger. Restore
reads such a snapshot and creates an archive in a new destination directory.

```bash
recall archive export ./archive-export.json
recall archive restore ./archive-export.json ./restored-archive
```

Export does not overwrite an existing destination. Restore likewise refuses an
existing destination; it publishes a new directory containing `events.jsonl`
and its current control/suppression ledger. Export and restore support bundles
up to 1 GiB.
Keep exports private: event content may contain sensitive conversation data.
The generated export file is owner-readable/writable only, and restored archive
files are also created with owner-only permissions.

Use `recall archive export --jsonl ./events-export.jsonl` to export retained
event envelopes for inspection or external processing. It omits suppressed
events and control records, preserves recorded collection IDs, and is not a
backup or input for `recall archive restore`.

For an offline backup, stop automated writers and take a consistent copy of
the source Markdown, the collection manifest (`<database-path>.manifest.json`),
document identity metadata, and the complete managed memory roots, including
their state and history. Keep credentials separately. The archive export
includes event records together with the current ledger, including erasure and
suppression controls; do not substitute copying a live SQLite database or
copying only `events.jsonl`. The SQLite index is derived state, not a backup
source.

Restore the archive export into a fresh directory, and restore the manifest and
managed memory files separately into their intended locations. The index is
not restored from a database copy; rebuild it from the registered note roots
with `recall index` (then `recall embed` if vector search is desired). A restored
archive is standalone and is not automatically installed as the current archive.

An older snapshot cannot establish which events were erased after it was taken.
With writers stopped, export the latest trusted snapshot of the same archive and
apply its control ledger before publishing the old restore:

```bash
recall archive restore ./archive-export.json ./restored-archive --current-controls ./latest-export.json
```

This removes suppressed event payloads from the restored archive and prevents
their re-ingestion. It does not import newer events. Reconcile managed memory
deletion controls separately before exposing the restore. These commands do not
restore capture spools or checkpoints, or erase external copies.

### Harness format compatibility

The adapters are checked against repository fixtures, not certified against
every release or export produced by these harnesses. OMP means the OMP session
JSONL source format: the parser accepts an optional v1 title slot followed by a
`type: "session"` record with numeric `version: 3`, and rejects other source
format versions. `tests/fixtures/omp-branch.jsonl` exercises user and assistant
messages, tool calls/results, branching parent IDs, and compaction. External
`blob:sha256:` references are retained as references and marked unavailable;
Recall does not import their content. The fixtures cover the v3 record shapes
and physical title slot documented in [OMP v19.4.0](https://github.com/can1357/oh-my-pi/blob/b28a3d938dfc2dc51a94c4e068e7f5041f77379a/docs/session.md),
not every feature of that release.

Claude JSONL support is limited to schema shapes represented by
`tests/fixtures/claude-subagent.jsonl` and recognized record types. The adapter
captures `user`/`assistant` messages with UUIDs and independently identified
`tool_use`/`tool_result` parts. A `SubagentStop` hook JSON input can identify the
separate agent transcript through `agent_id` and `agent_transcript_path`; pass
that hook input as the capture source to collect the subagent transcript as a
separate source. Agent event IDs are namespaced under the parent session and
agent ID. Incomplete transcripts remain retryable and are not captured until
the source ends at a newline. Messages lacking a native UUID and unrecognized
record types are surfaced as unsupported; they are not assigned synthetic IDs.
Recall does not install Claude hooks. A transcript may lag the final turn
until Claude Code flushes it. The fixture is not an upstream compatibility
guarantee or exhaustive coverage.
`tests/fixtures/hermes-generations.jsonl` covers active and compacted messages.
`tests/dream.rs` also exercises the compression marker from the
[Hermes v0.23.6 SQLite schema](https://github.com/NousResearch/hermes-agent/blob/a6d60eda2aa6d0bf59189a79647ca8e35600a141/persistence/sqlite/_schema_ddl.py):
compression summaries remain searchable history but are not sent to a dream
provider. These fixtures are representative examples,
not exhaustive schema coverage or guarantees across upstream releases.
Unsupported record shapes may be reported or rejected rather than imported;
successful fixture parsing must not be read as upstream compatibility
certification. Pi is unsupported; there is no Pi adapter or fixture.

### Managed Memories

`recall memory` stores explicitly supplied, revisioned markdown memories under
a managed root. These files are separate from the indexed markdown
collections: creating or updating one does not make it searchable through
`recall search` or `recall_search`.

```bash
recall memory create --root ./managed --namespace project \
  --content "The service uses PostgreSQL." --source 'design-doc|docs/storage.md#database' \
  --idempotency-key create-storage storage
recall memory read --root ./managed storage
recall memory history --root ./managed storage
recall memory read-history --root ./managed storage <revision>
recall memory update --root ./managed --namespace project \
  --content "The service uses PostgreSQL 17." --source 'design-doc|docs/storage.md#database' \
  --expected-revision <current-revision> --idempotency-key update-storage storage
recall memory withdraw --root ./managed --expected-revision <current-revision> \
  --reason "The decision was retracted." --idempotency-key withdraw-storage storage
recall memory forget --root ./managed storage
```

Create and update return JSON containing the memory ID, SHA-256 revision,
content, source references, and recall namespace. Repeat `--source` to record
multiple sources; its value is `source` or `source|locator` (the first `|`
separates them). A locator is optional and can identify a file, section, or
other supporting location. These are caller-provided provenance claims, not
verified links. A create/update requires a non-empty `--idempotency-key`:
repeating the same request with the same key returns the original result;
reusing that key for different request data conflicts. Updates also require
`--expected-revision` to match the current revision, preventing a stale writer
from overwriting a newer version.

`memory create` and `memory update` accept RFC3339 `--valid-from` (inclusive)
and `--valid-until` (exclusive). Supplying either bound replaces the window;
omitting both on update preserves it. Use `--clear-validity` on update to
remove both bounds. Out-of-window memories remain readable by exact revision
but do not appear in current search.

Each successful update preserves the prior content as a historical revision.
`history` lists available revision digests, and `read-history` retrieves one
as JSON. The revision includes the memory ID, content, sources, namespace, and
parent revision, so changed provenance also produces a new revision. History
is available until the memory is forgotten. Current memory search and context
include `parent_revision`, and historical search includes `superseded_by_revision`
when a later revision replaced that result. In this format the memory ID is
the stable correction target: sections in one Markdown body do not have
independently revisionable IDs.
Withdrawal records a reason and a new revision without erasing history. It
removes the memory from current search and context; direct reads retain the
withdrawal state. It requires the current revision and an idempotency key.
`recall_withdraw` provides the same operation over stdio and HTTP;
HTTP requires the `remember` capability and access to the collection.
To supersede one memory with another, add `--replacement-id` and
`--replacement-revision` to `memory withdraw`, or pass `replacement` with
`id` and `revision` to `recall_withdraw`. Both revisions are checked and the
replacement must be active, within its validity window, and in the same
collection and scope. The obsolete memory keeps a `replaced_by` citation in
history; forgetting the replacement does not make the obsolete memory current
again. In-place corrections also cannot change the memory's namespace, project,
environment, or branch.


Choose exactly one of `--root` or `--collection` for CLI memory commands.
`--root` uses that directory directly and supports plain `--source` references.
`--collection` uses the same managed storage as MCP, at
`<database-directory>/managed/<collection-id>`. The collection must already
be registered; its stable ID comes from the durable collection manifest.
Legacy directories named after collections are not automatically migrated.
Hosted tools require collection authorization and do not accept a filesystem path.

With `--collection`, repeat `--source-json` to pass typed evidence, for example
`--source-json '{"source":"decision","document":{"document_id":"<id>","revision":"<revision>"}}'`.
Use the same `event` or `document` object as in MCP. An update without source
flags preserves citations in collection mode; use `--clear-sources` to remove
them. In `--root` mode, an update without source flags still clears sources.

`recall_memory_get` reads current or
historical revisions, and `recall_remember` creates or updates memories.
`recall_remember` requires `collection`, `id`, `content`, `namespace`, and
`idempotency_key`; optionally pass `expected_revision` to update only if it
matches the current revision. Without it, the operation creates a memory.
Each create or update records a `revision_author` in the memory metadata:
the authenticated principal ID for HTTP, or `stdio-local` or `cli-local`
for local writes. It is not a caller-supplied identity or a grant.
Its returned revision is a SHA-256 digest; repeat the same request with the
same idempotency key to get the original result. Both MCP transports accept an
optional `sources` array of objects with `source` and optional `locator` fields.
Omitting `sources` on update preserves the existing references; passing an
array replaces them. A plain `source`/`locator` is a caller assertion. Add an
`event` reference or a `document` object with `document_id` and `revision`
to cite exact evidence from the same collection. Hosted callers need search
access to that collection to write typed citations. Recall checks document
revisions on write and reports `source_revision_changed` or `source_unavailable`
in memory search and context without substituting the latest document text.

Both MCP transports accept an optional `validity` object with RFC3339 `from`
and `until` bounds. Omit it to preserve the window on update, or send `{}`
to clear it. Validity windows are part of the memory revision.

`recall_memory_search` searches managed memories separately from indexed notes.
Use `view` (CLI: `recall memory search --view`) to select `current` (default),
`history` (prior revisions and non-current heads), or `all`. Results label
historical revisions explicitly; context remains current-only. Pass `collection`
and `query`, optionally `limit`
(default 10, range 1-50). Matching is deterministic, case-insensitive lexical
substring matching over content, ordered by match count and then content; it
is not semantic search. Results include the stable memory `id`, content
`revision`, content, caller-supplied `sources`, and recall namespace, but no
storage paths. Use `recall_memory_get` with the collection and ID for a full
current memory, or supply a revision to read history. The search returns at
most 50 results and 64 KiB of serialized result data; oversized entries are
skipped. It does not validate source references or whether their claims are
still fresh.

`recall_memory_history` lists available revisions for one managed memory; pass
`collection` and `id`, with optional `limit` (default 50, range 1-100). It
returns `collection`, `id`, `result_count`, `total_revisions`, `revisions`, and
`truncated`. This is a bounded revision listing only: it does not claim
chronological ordering. Use `recall_memory_get` with a revision to read a
specific historical version. The tool requires the HTTP `search` capability
and access to the requested collection.

For the authenticated HTTP tools, configure the independent `search` capability
for `recall_memory_search` / `recall_memory_get` and `remember` for
`recall_remember`. Grant only the collections each principal should access.
Forgetting removes current and historical managed-memory files, but does not
erase copies already derived or indexed elsewhere; it is not a guarantee that
all derivatives or backups are erased.
`recall_context` loads current managed memories without a query in both MCP
transports. Hosted callers need the `search` capability and a grant for the
requested collection. Optional `project` matches the managed project label
before applying the result limit. It returns up to `limit` entries (default 20, range 1-100) and
`max_bytes` of serialized result data (default 64 KiB, range 1-256 KiB).
The CLI equivalent is `recall memory --collection notes context --project work`;
it returns a JSON array and accepts `--max-bytes`.
Current memory listings and searches exclude memories outside their optional
RFC3339 validity window (`valid_from` inclusive, `valid_until` exclusive).
Explicit reads remain available outside that window.
Results carry the stable memory ID and revision, content, sources, recall
namespace, and `freshness: "needs_review"`. That freshness label is a reminder
to verify before relying on a memory; it does not establish whether the
content is current or true. `source_revision_changed` is true when a cited
event identity has another visible revision or a cited document no longer
matches the recorded content revision. `source_unavailable` flags a cited
document that cannot be read. Neither flag verifies untyped citations.
Context omits generated memories whose cited evidence changed or became
unavailable. Explicit search still exposes retained revisions for review
unless the memory or its source was erased.
If the bounded discovery scan cannot complete,
the tool returns an error with `omissions.scan_bounds_exceeded: true` and no
results, not a partial context set. On success `omissions.scan_bounds_exceeded`
is false. Both MCP transports report `truncated: true` if the result or byte
budget omitted memories. An empty result does not establish that no relevant
information exists elsewhere.
Set `--claim-key storage-engine` on `memory create` or `memory update` (MCP:
`claim_key`) to identify alternative statements about the same claim. Search
and context set `possible_claim_conflict: true` when active, in-window memories
in the same scope share a key but have different text, even if the peer falls
outside the query or output budget. This flags alternatives without choosing a
winner; it does not infer contradictions from unlabeled prose.
Use `--project`, `--environment`, and `--branch` (same names without `--` in
MCP) to distinguish scopes within a namespace. Repeat the original scope
labels on update; an update or replacement cannot move a claim between scopes.
These labels do not grant access.

### Optional dreaming

Dreaming is disabled by default. The local CLI `dry-run` sends one
retained event from a registered collection to a trusted loopback HTTP
provider and prints a JSON proposal without creating a memory. The provider
receives `{"version":1,"untrusted_evidence":"<event JSON>"}` and returns
`{"content":"<proposed memory>","rationale":"<reason>"}`. No provider is
bundled. Requests time out after 30 seconds and do not follow redirects or
use proxies. A failed connection gets one retry after 250 ms; once connected,
Recall does not retry a request that might already have incurred model cost.
Providers may also return `usage` with `model`, `prompt_version`,
`input_tokens`, `output_tokens`, and optional `cost_microusd`. The proposal
and committed memory preserve supplied usage as provider-reported metadata;
missing usage is unknown, not zero. Optional CLI limits `--max-tokens` (input
plus output) and `--max-cost-microusd` are sent as `max_tokens` and
`max_cost_microusd` in the provider request. Recall rejects a proposal when
the corresponding usage is missing or over budget. The trusted provider must
enforce the caps before and during its upstream call; rejection by Recall
cannot undo tokens or cost already incurred.
The provider can still log or forward data; use one you trust with the event.
Records marked summarized or derived, such as OMP compaction summaries,
remain searchable as history but cannot be used as dreaming inputs. Mark
copied Recall results with `recall_result_copy` in `provenance.transformations`
to exclude them too. Recall cannot detect an unmarked copy in transcript text.

```bash
(umask 077; recall dream --collection notes dry-run \
  --endpoint http://127.0.0.1:9000/propose --namespace local \
  --source-id my-agent --event-id event-42 --revision 1 > proposal.json)
recall dream --collection notes apply proposal.json
```

Review the content, rationale, and source revision before applying. Apply
does not call the provider or overwrite an existing memory. It creates a
derived memory with an exact event citation and rejects a missing, forgotten,
or revised source. Recall can erase the stored derivative, not the proposal
file or provider copies. No automatic apply or measured quality gain is
claimed.
Once a proposal has been applied, later dry-runs do not send that event
revision back to the provider, even after restarting Recall.

On NixOS, `services.recall-http.dreamPreview` optionally runs a periodic
dry-run for one explicitly selected event. Set `collection`, `endpoint`,
`namespace`, `sourceId`, `eventId`, and `revision`; `interval` defaults to
`1d`. The timer replaces the private `/var/lib/recall-dream-preview/proposal.json`
on success and never applies it. Stop the timer and remove that operator
copy separately when erasing its source.
Optional `maxTokens` and `maxCostMicrousd` set the same per-proposal limits.

### Home Manager capture timers

Home Manager can opt into unattended capture with `programs.recall.captureSources`.
Each source gets a oneshot service and a monotonic user timer. It uses an
external JSON policy, durable spool and checkpoint. Set `directory = true`
for an explicitly selected OMP or Claude transcript directory. The timer does
not install hooks or replay missed intervals. For `claude-hook`, set
`transcriptRoot` to the absolute directory authorized to hold subagent
transcripts. Register the destination collection for local delivery,
or set `remoteUrl` and a private, external `tokenFile` for remote delivery.

```nix
{ config, ... }:
{
  programs.recall = {
    enable = true;
    collections.archive.path = "${config.home.homeDirectory}/recall-archive";
    captureSources.daily = {
      path = "${config.home.homeDirectory}/.local/share/sessions/latest.jsonl";
      format = "claude";
      sourceId = "my-claude-session";
      namespace = "local";
      collection = "archive";
      tool = "claude";
      policyPath = "${config.home.homeDirectory}/.config/recall/capture-policy.json";
      spoolPath = "${config.home.homeDirectory}/.local/share/recall/private-spool/events.jsonl";
      checkpointPath = "${config.home.homeDirectory}/.local/state/recall/daily.checkpoint";
      interval = "15min";
    };
  };
}
```

Keep the policy and spool in private locations: the spool durably retains permitted event content. `format` must be `normalized`, `omp`, `claude`, `claude-hook`, or `hermes`; Pi is unsupported. Text inputs are limited to 16 MiB per batch and 1 MiB per line. Capture rejects text files changed during a read; Hermes uses a SQLite read transaction. Timers retry pending delivery on their next run.
Date bounds apply to `chunks.date` — whichever rung of the date cascade
(frontmatter → filename → mtime) supplied it. They are applied to the
candidate lists, so they behave identically in BM25 and hybrid mode.

`search` is a required subcommand. The bare `recall "query"` shorthand is gone:
it took the rest of the command line as part of the query, so `recall "q"
--limit 10` searched for the literal string `q --limit 10`.

### Indexing

Indexing writes into a collection, so register one first (see below).

```bash
recall index                    # Every collection, at its root_path
recall index --collection vault # One collection
```

`index` reconciles notes by their chunk content and metadata, even when a file's
mtime stays equal or moves backward. It removes indexed files that disappeared
after a successful scan; an unavailable root is an error, not a deletion.
`recall watch` handles changes and deletions and periodically reconciles roots
to repair missed events.

A schema, chunker, or embedding change invalidates the index — the model name
and the vector width are both in the fingerprint. There is no migration code:
recall drops the indexed rows and the next `recall index` **plus**
`recall embed` rebuilds them. Re-embedding is the slow half. Registered
collections survive the rebuild.

Collection definitions are stored in a JSON manifest beside the database:
`<database path>.manifest.json` (for the default database,
`~/.local/share/recall/memory.sqlite.manifest.json`). Back up and restore this
file along with the database to preserve collection names, roots, descriptions,
and half-lives; restoring only the database does not restore those definitions.
On first open, if no manifest exists, recall imports collections from the
legacy SQLite `collections` table and writes the manifest. This import is
covered by a regression test. Concurrent collection changes are serialized by
a lock file; a mutation writes the manifest atomically before reconciling the
database. Index fingerprint rebuilds discard indexed rows but preserve
collections in the manifest.
### Collections

A collection is a named root path. Indexing, search, and lint can all be
scoped to one.

```bash
recall collection add ~/Obsidian --name vault
recall collection list
recall collection half-life work 30   # Set or replace the recency half-life
recall collection half-life work      # Clear it; falls back to 90 days
recall collection describe work "Client work notes"  # Context shown with hits
recall collection describe work       # Clear the description
recall collection remove work         # Drops its files, chunks, and embeddings
```

`half-life` and `describe` are the only writers of their columns, so each
validates in one place: a half-life must be positive, and a missing value
clears rather than guesses. `add` resolves the root and fails if it does not
exist — a typo is a typo, not a collection that silently indexes nothing.

### Embeddings

```bash
recall embed                  # Embed every chunk that has no vector yet
```

Embeddings run **in-process on the CPU** — `BAAI/bge-small-en-v1.5`, 384
dimensions, through candle. There is no service to start and no network call at
runtime. The model loads once per run (~0.6s) and then embeds roughly 9
chunks/sec, in batches of 32 — so a 10,000-chunk vault takes about 20 minutes,
once.

Weights come from `RECALL_MODEL_PATH` if it is set, otherwise from the Hugging
Face cache — which downloads them on first use. The Nix package pins them into
the store and sets the variable, so a packaged binary never reaches the network.

Embedding is always incremental. A vector cannot go stale without its chunk
being rewritten, and a rewrite drops the old row. Changing the model or its
dimension changes the index fingerprint, which drops every chunk and vector: a
full `recall index` plus a full `recall embed`.

### File Watching

```bash
recall watch                  # Watch, auto-index, and embed
```

The watcher indexes a changed note within `DEBOUNCE_MS` and embeds it on the
next sweep — every 300s, up to 128 chunks per sweep, more sweeps back to back
while a backlog remains. So a note is keyword-searchable in seconds and
vector-searchable within a few minutes, and neither `recall embed` nor a timer
has to be run by hand.

The two are separated on purpose. Indexing a note costs milliseconds and
embedding its chunks costs a model load plus ~110ms each, so embedding inline
would put a sync that rewrote a hundred notes in front of the next save.
Keyword search is what decides whether a note is findable at all; it goes
first, and the vectors catch up.

A sweep reads the pending count before anything else, so an idle vault never
loads the model, and the weights are dropped once the backlog is empty. If the
model cannot load at all, the watcher says so once and keeps indexing —
losing vector search is bad, losing both is worse. `recall status` reports the
coverage gap.

The watcher reconciles deletions and renames and rescans registered roots
every five minutes to catch missed notifications. An unavailable root is
skipped, not treated as an empty collection.

### Linting

```bash
recall lint                        # Warn-only report on stdout
recall lint --collection notes     # Report findings for one collection
recall lint --json                 # Machine-readable report
```

A link is **resolved** when any registered collection holds the target, and
**unresolved** when none does. Only unresolved is a finding — a cross-project
link is deliberate, not a mistake.

All collections are always scanned, so a link into another vault resolves;
`--collection` only narrows what gets reported. Targets match note basenames
and frontmatter `aliases:`. Links inside fenced code blocks, inline code, raw
HTML, frontmatter, and `%%Obsidian comments%%` are ignored — link extraction
walks the markdown AST rather than the raw text.

An **orphan** is a note with zero incoming *and* zero outgoing wikilinks.

Lint never runs as part of indexing and never writes anything. Findings never
change the exit code — there is no `--fail-on-unresolved`, and lint warns
rather than gates. Only a usage error (no collections registered, or an
unknown `--collection`) exits nonzero.

The report goes to stdout; there is no `--out`, so redirect it yourself, and
redirect it somewhere **outside** every collection root if you want to keep
it, because a report written into an indexed vault gets indexed.

### Status & Maintenance

```bash
recall status                 # Collections, statistics, integrity, orphan counts
recall status --json          # JSON output

recall maintenance vacuum     # Reclaim space after deletes
recall maintenance rebuild-fts # Drop and rebuild the FTS5 index from chunks
```

`status` answers "is the index usable?" in one place: the counts and the
`PRAGMA integrity_check` / orphan-row checks that say whether to trust them.
There is no `maintenance check` — it opened the same store, ran the same
`get_stats()`, and printed the same counts. `maintenance` now holds only the
two commands that change the database.

## Recency Ranking

**Always on.** The final score of every dated result is multiplied by a
half-life curve:

```
score *= 0.5 + 0.5 * exp(-ln2 * age_days / half_life_days)
```

The factor never drops below 0.5, so age costs a result at most half its
score. It can change which candidates fit the result limit, but is not a
freshness check or a rule for resolving contradictions. The ranking runs
before the result limit on a bounded candidate set.

Set a half-life per collection:

```bash
recall collection half-life work 30    # This corpus goes stale in a month
recall collection half-life reference  # Clear: fall back to 90 days
```

**Half-life is a property of the collection.** It lives
in the database because one machine covers several corpora that go stale at
different rates — a daily-notes vault and a reference vault should not share
a number. A collection with none of its own falls back to the 90-day
`DEFAULT_HALF_LIFE_DAYS` const in `search.rs`.

Two cases are left alone:

- **Undated chunks.** No evidence of age is not evidence of staleness, so
  they keep their score untouched.
- **Temporal queries** — "notes from 2023", "when did we switch to Postgres".
  They ask for old material on purpose; demoting age would answer the
  opposite question. A year or a relative time word in the query detects
  these.

Dates are deliberately withheld from the reranker prompt, so this arithmetic
is the only thing in the pipeline that acts on recency. `recall search
--trace` reports `decay_factor` and `pre_decay_score` for every result.

## MCP Server

```bash
recall serve
```

`recall serve` starts the stdio MCP server. For authenticated hosted access,
use `recall serve --http` with an external credentials file as described below.
The obsolete `--mode mcp` argument is not accepted.

The server exposes note search and indexing, archived-event search and reads,
session discovery, and managed-memory operations. Use `tools/list` for the
current schemas. Event results are historical evidence, and managed-memory
freshness is reported as `needs_review`. Hosted operations enforce configured
capabilities and collection grants; local stdio uses OS permissions.

Both MCP transports return a stable note `id` and content `revision` when
available. Pass them as `document_id` and `revision` to `recall_note_get`,
along with the collection, to read a bounded page. An edited note cannot be
read under its old revision; Recall does not retain ordinary note history.
Each compact JSON page is capped at 256 KiB. Pass `next_cursor` with the
same collection, ID, and revision to continue.
The same page is available locally as JSON with `recall note-get --collection
notes --document-id <id> --revision <revision>`.

A note can declare a stable `id` in top-level frontmatter before its first
index. Keep it unique across collections. A full index preserves that ID
when the note is moved and edited together. If a declared ID conflicts with
another note or an existing identity, indexing reports the conflict rather
than rebinding citations. Run a full index after a move across watched folders.

`initialize` returns instructions built from live index state: file and chunk
counts, collection names, and capability gaps (for example "No vector
embeddings; BM25-only").

Search results are dated evidence, not live state; assess dates and metadata by
their source. If evidence conflicts or is inconclusive, report the conflict or
uncertainty rather than assuming the newer date is correct. Verify volatile
facts such as versions, ports, hostnames, and current status live.

`recall_search` and `recall_status` emit their payload on both
`content[].text` and `structuredContent`, because the Claude Code CLI forwards
only the second and other clients only the first. `recall_index` and every
error are text-only. `recall_search` declares an `outputSchema`; for it the
text channel carries the same JSON as the structured channel, except that
stdio may return a vocabulary hint for an empty search. Each hit carries
`path`, `line` (1-indexed), `date`, `date_source`, `status`, `collection`,
`section`, `score`, and `content`, with explicit `null` for unknowns. `max_bytes`
caps each serialized payload (default 64 KiB, maximum 256 KiB, excluding MCP
framing). Stdio uses compact JSON if pretty-printed JSON would exceed the budget.
If the next ranked hit does not fit, the response returns `truncated: true`.
Pass `cursor: 0` (CLI: `--cursor 0`) to page results as JSON. Continue with
`next_cursor` and the same query and filters. Paging scans a bounded ranked
window (up to 100 note hits or 50 event or memory hits); `truncated` with no
cursor means the result budget or candidate window prevented further results.
Ranking can change between requests as the data or date changes. Paged note
paths are collection-relative on all transports; reranking is unavailable in paged mode.

`rerank: true` that cannot reach the model returns `isError: true`. It does
not fall back to unreranked results — a caller cannot tell the difference, and
over MCP the warning on stderr never reaches the model.

Registered in ARIA's Claude Code config at `~/.config/claude/settings.local.json`.
#### Tested compatibility

| Surface | Tested compatibility |
|---|---|
| Rust SDK | `rmcp` 3.12.0 (pinned) |
| stdio MCP | MCP protocol `2024-11-05`, exercised by `tests/mcp.rs` |
| HTTP MCP | Streamable HTTP MCP protocol `2025-03-26`, exercised by `tests/http_mcp.rs` |
| HTTP authentication | Static bearer credentials with per-principal capabilities and collection grants; OAuth clients/flows are not tested or provided |
| HTTP origins | Explicit allowed origins and requests without an `Origin` header are tested; empty origin grants do not permit arbitrary browser origins |
| TLS | Tests use plaintext HTTP on loopback. The server has no TLS listener; remote access requires an external TLS-terminating proxy and a loopback-bound server |

Smoke tests use an actual `rmcp` 3.12.0 client to search a fixture over stdio
and bearer-authenticated loopback HTTP. Claude Code 2.1.319 also passed a
stdio connection health check; that check did not invoke a tool.

Hosted `recall_status` reports the caller's granted capabilities, plus root
availability, last indexed time, and embedded chunk counts for granted
collections. It does not expose storage paths.
`archive.source_count` counts source bindings for those collections; it is
`null` when the archive is unavailable. `archive.suppressed_payloads_retained`
flags scoped records still present in the readable archive despite suppression
or a tombstone. A false value does not certify physical erasure, including of
managed derivatives or leftover rewrite files. `archive.latest_retained_ingested_at`
reports the latest valid ingestion timestamp recorded on a visible retained
event, normalized to UTC, or `null` if none is available. It is not a
collector lag measurement and older records may carry importer-supplied times.
`managed_erasure_pending` reports staged forgetting or pending managed-memory
cleanup in granted collections. `null` means no pending work was confirmed and
at least one collection's state could not be read. A false result does not
certify physical erasure.

### Event Ingest (Local and HTTP)

The `ingest` command imports normalized version-1 JSONL or one explicitly
selected harness transcript/database into the durable event archive:

```bash
recall ingest --source-id <source> --namespace <namespace> --collection <collection> events.jsonl
recall ingest --format omp --source-id <source> --namespace <namespace> --collection <collection> session.jsonl
recall ingest --format claude --source-id <source> --namespace <namespace> --collection <collection> transcript.jsonl
recall ingest --format hermes --source-id <source> --namespace <namespace> --collection <collection> ~/.hermes/
```

Formats are `normalized` (the default), `omp`, `claude`, and `hermes`. Harness
input is read-only: select the source path yourself; it is normalized into the
requested namespace, source, and collection scope before import. Hermes accepts
the profile directory containing `state.db` or the database path itself; the
other adapters parse their selected transcript file.
Records are appended in bounded batches (up to 128 events or 8 MiB each), with
per-record accepted/duplicate/conflict/suppressed/rejected outcomes. This is an
importer, not an automatic collector: it does not discover sources, run
continuously, or make archive events searchable as markdown.

Each accepted event and identical duplicate has a receipt containing the event
identity `(namespace, source_id, event_id, revision)` and SHA-256
`payload_hash`. Both normalized and harness CLI imports include a `receipt`
field on each outcome (null when no receipt exists). The archive's append
operation durably records accepted events before returning their receipts;
identical retries return the same receipt. Conflicts (same identity and
revision, different payload hash), rejected records, and suppressed
identities/revisions have no receipt. Normalized input reports outcomes per
line; harness imports report them per source record. Invalid input or archive
errors can stop processing before outcomes are produced for the rest of the
input, so the output is not necessarily a complete per-input accounting.

Normalized JSONL lines must be complete version-1 events matching the supplied
namespace, source ID, and collection scope. They are stored in `events.jsonl`
beside the database, not added to the searchable markdown index. Input is
limited to 1 MiB per line and 16 MiB per batch. Rejected records make the
command exit with an error.
Normalized imports, including hosted ingest and spool delivery, stamp ingestion
time on acceptance. Identical retries retain the original timestamp and receipt.
The archive receipt is durable event-delivery evidence, not an index watermark:
event search scans the archive directly and no separate event index or
watermark is currently maintained.
The authenticated HTTP endpoint `POST /api/v1/ingest` accepts a JSON object
with `collection`, `namespace`, `source_id`, and a `records` JSONL string.
Its bounded response includes ordered line outcomes, `complete`, `error`, and
`last_acknowledged_line` (null when no line was processed). This field marks the
last line with an outcome, including a rejection or conflict; it is not a
delivery checkpoint. If `complete` is false, retry the unprocessed suffix
starting after that line, and separately resolve any rejected or conflicting
records. Line numbers are relative to each request.
`last_contiguous_successful_delivery_line` is the last uninterrupted prefix of
accepted, duplicate, or suppressed outcomes, or null if the first line failed.
It is request-relative delivery progress, not a persistent index watermark.
An incomplete trailing line is never imported. The endpoint reserves response
space before each write, so it may stop before processing the whole batch.
For transport or server errors without outcomes, retry using the same event
identities; accepted duplicates return their original receipt.

When importing without `--capture-policy`, the normalized or harness-adapted
event content is retained as provided; import alone does not redact it. To
apply the capture allowlists and named-field redaction during import, provide
both `--capture-policy <file>` and `--tool <identity>`:

```bash
recall ingest --source-id my-agent --namespace agent-events \
  --collection notes --format claude \
  --capture-policy ./capture-policy.json --tool transcript-review transcript.jsonl
```

The policy is the same JSON object shown for local capture above: non-empty
`allowed_sources` and `allowed_tools` lists, and optional `redacted_fields`.
The event's provenance source and the `--tool` value must be allowed; events
outside the allowlists are not imported. Redaction is best effort, not general
secret detection: values are replaced only where their keys match configured
field names in supported payload locations. Review and minimize source input
before import. The file and spool permission guidance for `capture` does not
make imported source files or their other copies safe.

#### Local one-shot capture

`capture` is an explicit, local one-shot path for already-normalized `EventV1`
JSONL. It is not a collector: recall does not discover applications or
transcripts, subscribe to activity, or run capture in the background. Choose
the input, source identity, namespace, collection, tool identity, policy, and
durable spool path yourself. The command validates the entire input, queues
allowed events, and attempts local delivery to the managed event archive:

```bash
recall capture --source-id my-agent --namespace agent-events \
  --collection notes --tool transcript-review \
  --policy ./capture-policy.json --spool ./capture.spool events.jsonl
```

The required policy is JSON. Both allowlists must be non-empty; unknown
properties are rejected. `redacted_fields` is optional:

```json
{
  "allowed_sources": ["assistant-transcript"],
  "allowed_tools": ["transcript-review"],
  "redacted_fields": ["email", "access_token"]
}
```

`allowed_sources` matches each event's `provenance.source`; `allowed_tools`
matches the `--tool` argument. Each event's `source_id` and `namespace` must
also match the command arguments. Named redaction replaces matching keys with
`[REDACTED]` in supported payload locations, including content values and
flattened extension fields at the event root, within envelope sections, and
within fidelity records; it is not general secret detection. Choose fields and sources
carefully: content that does not use a listed field name can remain verbatim.
Inspect and minimize the input before capturing; policy is not a substitute
for reviewing what is retained.

On Unix, spool and archive files are created with private permissions and
existing files with broader permissions are rejected. This does not protect
against other access on non-Unix platforms, privileged users, or copies and
backups you make. The spool is durable, may contain event payloads while
pending, and is not automatically removed after delivery. The event archive
(`events.jsonl`, beside the database) is separate from the markdown search
index.

Use `recall erase-event --collection <collection> --namespace <namespace>
--source-id <source> --event-id <event>` to erase all revisions of an event
from the managed archive when that collection owns the source. Erasure
suppresses that identity against re-import and removes archived payloads, but
does not clean exported/copied data, backups, or an independently retained
spool or input file; manage those copies separately.

For manual retention cleanup, stop writers, then run
`recall archive retention-preview --collection notes --before 2026-01-01T00:00:00Z`.
The preview returns event references, not payloads. An identity qualifies only
when every visible revision has a valid recorded ingestion timestamp strictly
before the cutoff. Review the list and use `recall erase-event` for each approved
identity before restarting writers. Erasure removes all revisions and tracked
managed derivatives; the preview itself does not erase anything.

For session-scoped forgetting, stop writers and use `recall archive
session-erasure-preview --collection notes --namespace local --source-id
my-agent --session-id session-42`. This previews IDs only. An event identity
with visible revisions in different sessions is not listed, because erasing
it would remove revisions outside the selected session. Review the results
and use `recall erase-event` for each approved identity before restarting writers.

`recall archive collection-erasure-preview --collection notes` lists visible
archived event IDs and registered managed-memory IDs with their revisions,
without payloads. Stop writers before reviewing. Use `recall erase-event`
for approved events and `recall memory forget --collection notes <id>` for
remaining approved memories. Ordinary Markdown notes are not included.
The preview refuses to list an incomplete inventory while managed recovery or
physical archive erasure is pending. Finish recovery before retrying.
For events, pass the preview's full `revisions` list as
`--expected-revisions 1,2` so a late older revision also invalidates the
review. `--expected-revision` checks only the latest visible event revision.
For managed memories, use `memory forget --expected-revision <revision>`.
The stdio and HTTP MCP tools accept the same checks: `expected_revisions`
(a nonempty array of revision numbers) on `recall_forget_event`, or
`expected_revision` on `recall_forget_memory`.
Keep writers stopped throughout review and application; these checks do not
make the full collection preview an atomic transaction.

The archive uses a segment manifest at `events.jsonl.segments`, sealed segment
files named `events.jsonl.segment-<20-digit-sequence>`, and the active
`events.jsonl`; its independent control ledger is `events.jsonl.control` and
the permanent readiness marker is `events.jsonl.ready`. A complete backup must
include the manifest, every sealed segment it lists, the active file, the
control ledger, and the readiness marker. The snapshot must be consistent
across the control ledger and all archive data files, including the marker.
Do not copy these files while a writer is active unless the backup mechanism
provides that coordinated, consistent snapshot. Otherwise stop the writer
before copying.

Treat the data files and ledger as one archive for ordinary backups. When
restoring an older archive snapshot, restore its matching segment manifest,
sealed segments, and active file, but restore the current control ledger rather
than the older snapshot's ledger. The older archive may contain payloads that
were later erased; the current ledger is what prevents those records from being
exposed or re-imported.


Do not substitute a ledger copied from the same older snapshot. A stale
matched backup cannot prove that no later erasure or other control change
occurred. A missing ledger or a malformed complete record prevents opening the
archive; an incomplete final record is removed during recovery. Truncation at
a complete-record boundary cannot be detected. If the latest ledger is missing
or damaged, stop using that archive; do not delete, truncate, or recreate either
file, and do not try to recover by opening it with an empty or older ledger. Preserve the
files unchanged and restore a known-good latest ledger from a separate trusted
backup before reopening. If no such ledger exists, keep the data untouched and
resolve the incident from independently verified copies; this version provides
no automatic ledger repair or reconciliation command.

An external backup that contains only the archive data, or only an archive and
ledger from an old matching point in time, cannot preserve later deletion
state. Keep protected, independently versioned copies of the control ledger
and ensure their ordering/recency can be established; ordinary backup copies
cannot establish that a matched ledger is the latest one. Erasure does not
remove payloads from exported copies or backups, so handle those separately.
#### Adopting a legacy archive

`recall archive adopt` explicitly adopts the archive selected by
`RECALL_DB_PATH` (or the default Recall data directory). Use it only for a
verified, unsegmented legacy archive: an active `events.jsonl` and its
`events.jsonl.control` ledger, with no segment manifest, sealed segments,
readiness marker, or transition file. The command validates the records it
can see and creates the manifest and readiness marker; it does not migrate
event scope or reconcile archive ownership.

Adoption cannot prove that the active file is a complete snapshot. In
particular, truncation at a complete-record boundary is undetectable, and a
matching ledger does not prove that it is the latest ledger. Before running
the command, stop archive writers and make a coordinated backup of the active
file and control ledger; keep the backup unchanged. Verify independently that
the archive is the intended complete snapshot and that its control ledger is
the latest one. Do not adopt if either cannot be established. Because adoption
creates the manifest and readiness marker, it cannot simply be retried after
those files have been created; preserve the original backup for recovery.

Collection event scopes use the stable collection ID from the durable manifest;
older event records may instead be scoped by collection name. Legacy records
are not automatically reassigned to a manifest ID, and existing source
bindings in the control ledger can conflict with the new ID and block ingest
for that source. Before changing collection identity or upgrading an archive
with legacy name-scoped events, make a coordinated backup of the archive files
and ledger described above, and preserve it unchanged. Plan any required
recovery explicitly: this version provides no automatic event migration or
ownership guessing.

### Local Memories

The `memory` commands manage explicitly scoped local memories under a
caller-selected root, separate from indexed collections and the archive:

```bash
recall memory create --root ./memory-store note-1 --namespace work --content "Decision" --idempotency-key create-1
recall memory read --root ./memory-store note-1
recall memory update --root ./memory-store note-1 --namespace work --content "Revised decision" --expected-revision <revision> --idempotency-key update-1
recall memory forget --root ./memory-store note-1
```

Create/update require non-empty idempotency keys; reusing a key for different
request content conflicts. Updates require the current revision, preventing
stale writes, and record their parent revision. Forget erases the memory and
its receipts; a forgotten ID cannot be recreated. These are local CLI
operations, not HTTP/MCP endpoints, and are not synchronized with search or
the event archive.

An authenticated HTTP ingest route is also available from `recall serve`:

```bash
recall serve --http 127.0.0.1:8765 --credentials ./recall-credentials.json
```

The plaintext listener is restricted to a loopback address, and on Unix the
credentials file must be private (mode `0600`). For example, the credentials
file has this shape:

```json
{
  "principals": [
    {
      "principal": "local-importer",
      "token": "replace-with-a-secret-token",
      "capabilities": ["ingest"],
      "collections": ["notes"],
      "ingest_grants": [
        {"namespace": "agent-events", "source_id": "my-agent"}
      ],
      "origins": []
    }
  ]
}
```

For HTTP ingest, a principal may additionally have a `capture` object. Its
shape matches the local policy and tool options: `policy` contains the capture
policy, while `tool` identifies the tool applied to incoming events:

```json
"capture": {
  "policy": {
    "allowed_sources": ["assistant-transcript"],
    "allowed_tools": ["transcript-review"],
    "redacted_fields": ["email", "access_token"]
  },
  "tool": "transcript-review"
}
```

This object is optional; without it, HTTP ingest retains raw event content.
When configured, the policy must allow each event's provenance source and the
configured tool. Redaction is best effort based on named fields and supported
payload locations, not general secret detection; review and minimize input
before sending it.


Send `POST /api/v1/ingest` with a bearer token and a JSON body containing the
granted `namespace`, `source_id`, and `collection`, plus `records` as a string
of newline-delimited event JSON. The principal needs the `ingest` capability
and an explicit `ingest_grants` entry for that namespace/source pair; each
event must also target the request's granted collection. `collections` grants
are separate and do not replace ingest grants. A namespace/source pair is
bound to one collection; use a separate source ID for another collection. The
endpoint limits the whole request body to 1 MiB. HTTP errors can report
`partial_commits_possible`, so check per-record outcomes before retrying a
failed batch.
Accepted and duplicate HTTP outcomes include `input_payload_hash` for the
submitted event and `stored_event` for the normalized, possibly redacted archive
record. The receipt's `payload_hash` covers that stored record. Suppressed
outcomes include only the submitted-event hash, not a stored event or receipt.
Remote capture validates the applicable hashes before removing a spool entry;
older servers without these fields cannot acknowledge a current collector.
Responses can contain retained event content and must be handled as sensitive.


The credentials configuration also supports `search` and `status` capability
names for the MCP endpoint at `/mcp`. `search` grants event search, session
discovery, event retrieval, and note search; `status` grants status reporting.
Collection grants scope those reads. `origins` lists permitted browser origins.
An empty list permits requests without an `Origin` header, not arbitrary
cross-origin browser requests. MCP session IDs are associated with their
authenticated principal; another principal cannot reuse a known session ID.

To revoke a token or change grants, update the credentials file and restart
the HTTP service. Credentials are loaded at startup; editing the file alone
does not revoke access. Clients must initialize a new session after restart.

Hosted `recall_index` requires `admin` and a grant for the named collection.
It reconciles that collection's registered Markdown root. It accepts no
filesystem path and does not generate embeddings.

Hosted `recall_search` returns collection-relative citation paths when an
indexed revision is available; use `recall_note_get` rather than opening a
server-local file.

Both stdio and HTTP MCP expose `recall_event_search`, `recall_sessions`, and
`recall_get` for archived event retrieval. Stdio uses the registered collection
name and grants access to that collection; HTTP additionally enforces the
principal's `search` capability and collection grants.

`recall_event_search` searches authorized archived event content and names.
All whitespace-separated query terms must match, or the entire query can be
an exact event ID. Matching is case-insensitive. `limit` defaults to 10; valid
values are 1-50. The search scans archive pages linearly, at most 100 pages,
and returns no more than 256 KiB of results; results report whether they were
truncated. Unscoped searches prioritize one event per session, then fill spare
result slots with additional matches from those sessions. Specifying
`session_id` searches that session without diversification. Results are
historical evidence, not live state. Optional `source_id` and `session_id`
match exact IDs. `after` and `before` are inclusive
RFC3339 occurrence timestamps; events with unknown or invalid occurrence times
are excluded when either bound is present. These bounds filter historical
evidence, not the validity of a claim.
Large matched content can be returned as a bounded text preview with
`content_truncated: true`. Use its event ID and revision to read the original.
If the citation metadata itself exceeds the result limit, the hit is omitted
and the response is marked `truncated`.

Event search and session summaries also accept exact `project` and `harness`
filters (`--project` and `--harness` on the CLI). They match retained
`scope.project` and `provenance.source` metadata. Missing metadata does not
match a filter. These labels narrow authorized results; they do not grant access.

The local CLI uses the same archive search and exact-read services:

```bash
recall events --collection notes search 'storage decision' --source-id my-agent
recall events --collection notes get --namespace local --source-id my-agent \
  --event-id event-42 --revision 1
recall events --collection notes context --namespace local --source-id my-agent \
  --event-id event-42 --revision 1
recall events --collection notes sessions --source-id my-agent
```


`recall_sessions` is a paginated event listing, not a session-summary API. It
returns archived event records (with an optional next cursor), narrowed by
collection and optionally by namespace, source ID, and session ID. It does not
summarize a session, and it has no outcome or date filters. Each result is
labeled as historical evidence, not live state. `recall_get` retrieves one
authorized event revision identified by collection, namespace, source ID,
event ID, and revision. These tools read the event archive, not the markdown
hybrid/vector index.
Pass `cursor: 0` (CLI: `--cursor 0`) to read an event in pages, including
events too large for a single result. Use each `next_cursor` with the same
event reference until it is null. Concatenate the `content` strings, then
parse the resulting JSON as one event. No cursor preserves the event-object
response for events that fit. Each page rechecks access and suppression.
`recall_event_context` expands an authorized event with same-session neighbors.
`max_bytes` bounds the compact structured payload, including the cursor; MCP
transport framing and pretty-printed text are separate. `truncated` reports
omissions from the count or byte limit. `branch_ambiguous`
reports a fork, conflicting parent revisions, or missing parent during branch
traversal; it does not establish completeness when lineage is unavailable.
Use `next_cursor` with the same anchor and limits to continue; a changed session
invalidates the cursor. If the limits cannot fit another event, increase them.


`recall_session_summary` lists session IDs and event counts for one authorized
collection without event content. Optional namespace and source ID filters match
exactly; `after` is inclusive and `before` is exclusive, using RFC3339
occurrence timestamps. Events with unknown or invalid timestamps are excluded
when either bound is set. The scan visits at most 100 archive pages or 10,000
events and returns at most 1,000 sessions within a 256 KiB result budget.
Optional `outcome` (`success` or `failure`) counts events with that explicit
`metadata.outcome` value or a matching retained OMP or Claude tool result.
Missing outcome evidence is not inferred, and a successful tool result does
not establish that the entire session succeeded. Continue with `next_cursor`
(CLI: `--cursor`) and the same collection and filters. Counts are per page;
sum repeated session IDs across pages only while the archive is unchanged.
`counts_partial` marks incomplete coverage, and `truncated` also marks a
session identifier too large to return. Pagination reads the live archive;
restart from the first page if events were added or erased during the scan.


### NixOS HTTP Service

The flake exports `nixosModules.default`, defining `services.recall-http`:

```nix
{ inputs, ... }:
{
  imports = [ inputs.recall.nixosModules.default ];
  services.recall-http = {
    enable = true;
    credentialsFile = "/run/secrets/recall-credentials.json";
    address = "127.0.0.1:8080"; # default; loopback only
  };
}
```

The module runs as the dedicated `recall-http` user and stores the database
under `/var/lib/recall-http` in a private state directory. Both the HTTP
service and collector load credentials through systemd; keep the original
files private and outside the Nix store.
The service sandbox hides home directories. Put registered collection roots
outside `/home`, `/root`, and `/run/user`, and grant the service user read and
directory-traversal access. Existing cached index results do not replace access
to the underlying notes for evidence reads.
Provision the credentials file outside the Nix store. The address assertion
allows loopback IPv4 or IPv6 only; valid private credentials are still required
at runtime. There is no TLS listener: use an external TLS proxy for remote
access while keeping Recall bound to loopback.

Register collections and build the initial index as `recall-http` with the
service stopped. While the service owns the data directory, local CLI and
stdio mutations are rejected. Use authorized HTTP tools and remote ingest,
or stop the service for local maintenance. Local reads remain available.
The service reconciles registered Markdown roots at startup and every five
minutes. Use `recall_index` with an admin grant to reconcile sooner. When
`RECALL_MODEL_PATH` is set (the Nix package sets it), the service also runs
a bounded embedding sweep after each scan. Otherwise it does not fetch
weights for background embedding.

**Limitations:** search selects one source kind per request. Use `recall
search --source-kind event`, `recall events`, or the authenticated MCP event
tools for archived evidence. There is no REST search route.
The HTTP service does not automatically prune events, discover harness
sources, or terminate TLS. Configured collectors run separately. Historical
results are not live state; verify volatile facts independently.

### NixOS remote collectors

The same module exposes `services.recall-collector`, independent of the HTTP
service. Each entry in `sources` gets a dedicated user, private spool and
checkpoint, and a systemd timer.

```nix
services.recall-collector = {
  enable = true;
  sources.work = {
    path = "/var/lib/session-exports/work.jsonl";
    format = "normalized";
    sourceId = "work-host";
    namespace = "agent-events";
    collection = "notes";
    tool = "transcript-review";
    policyPath = "/etc/recall/work-capture.json";
    interval = "15min";
    remoteUrl = "https://recall.example/api/v1/ingest";
    tokenFile = "/run/secrets/recall-work-token";
  };
};
```

Grant `recall-capture-work` read and traversal access to the configured input
and policy. Keep the token outside the Nix store; systemd passes it as a
credential. On the server, register `notes` and grant the token only `ingest`
for the corresponding collection and namespace/source pair. Inspect capture
failures with `journalctl -u recall-capture-work.service`; failed deliveries
stay in the spool for a later run.

For an OMP or Claude transcript directory, set `directory = true`, use the
matching `format`, and point `path` at the dedicated directory. The timer
rescans the configured source, not the user's harness home.

### Upgrade and sync

Before upgrading, stop the hosted service, watcher, and capture timers and
take the coordinated backup described under Event Archive Export and Restore.
Keep the manifest beside the index; it owns collection identities. Start the
new version against a private restore first. Check a known note and event by
stable ID, confirm a previously forgotten ID is still denied, then resume
collection. Upgrade the server before remote collectors that require the
current acknowledgement format. Keep the original backup private and unchanged.

On x86-64 Linux, `nix build .#checks.x86_64-linux.hosted` runs an isolated
NixOS rehearsal. It starts the packaged HTTP service and collector, checks
authenticated search and ingestion, and rebuilds from restored canonical data
to verify stable citations, managed revision history, and durable forgetting.

Use one automated writer per dataset. Do not sync live SQLite files, active
JSONL, or checkpoint/spool files between writers. Sync ordinary Markdown as
needed, resolve conflict copies before relying on their contents, and transfer
canonical archive/control data as a coordinated offline snapshot. Home Manager
reapplies settings for declared collections on activation; manual changes to
those settings do not take precedence. Unregistering a collection does not
erase its archive or managed memory.

Indexing and watching skip `.sync-conflict-` Markdown copies and warn with
the path to resolve. Recall does not edit or delete the conflict copy.

Capture allowlists and redaction limit what is collected, not how long it is
retained. There is no automatic expiry of retained events: use explicit
forgetting for Recall's copies and apply a separate retention policy to
upstream transcripts, exports, and backups.


## Configuration

Recall has no general-purpose config file or `RECALL_CONFIG_PATH`. Deployment
settings are flags, environment variables, the durable collection manifest,
or explicit credential and capture-policy files.

| Was a config key | Now |
|---|---|
| `[index] paths`, `[watch] paths` | `collections.root_path` — `recall collection add` |
| `[index] exclude`, `[watch] exclude` | `EXCLUDE_GLOBS` in `store.rs`, one list for the indexer, the linter, and the watcher |
| `[search] default_limit` | `--limit`, default 5 |
| `[search] rrf_k` | `RRF_K` in `store.rs` — the constant from the RRF paper |
| `[embeddings] model` | `EMBEDDING_MODEL` / `EMBEDDING_DIM` in `embedder.rs` — both are in the index fingerprint, so changing either rebuilds the index |
| `[reranking] candidates` | `RERANK_CANDIDATES` in `search.rs` |
| `[reranking] enabled`, `provider`, `top_k` | `--rerank`, and one adapter |
| `[reranking.claude_code] model` | `RERANK_MODEL` in `reranker.rs` |
| `[watch] debounce_ms` | `DEBOUNCE_MS` in `watcher.rs` |
| `[decay] enabled`, `default_half_life_days` | always on; `recall collection half-life` |
| `[lint] orphan_exclude` | `ORPHAN_EXCLUDE` in `lint.rs` |

The file never existed on the machine this tool runs on, so every one of those
keys had only ever held its compiled-in default. A knob nobody turns is not
flexibility; it is a second place for the answer to live.

## Environment

| Variable | Purpose |
|---|---|
| `RECALL_DB_PATH` | Database location. Default `~/.local/share/recall/memory.sqlite` |
| `RECALL_MODEL_PATH` | Directory holding `config.json`, `tokenizer.json`, `model.safetensors`. Set it and the binary never touches the network; unset, the weights come from the hf-hub cache. The Nix package sets it for you |
| `RUST_LOG` | Tracing filter. Default `warn`, to stderr |

## Storage

| Location | Purpose |
|----------|---------|
| `~/.local/share/recall/memory.sqlite` | SQLite database |

## Running as Service

On AriaOS, recall runs as a systemd user service for auto-indexing:

```bash
# Status
systemctl --user status recall

# Logs
journalctl --user -u recall -f

# Restart
systemctl --user restart recall
```

## Architecture

```
        ┌─────────────┐          ┌─────────────┐
        │ CLI (clap)  │          │ MCP server  │
        └──────┬──────┘          └──────┬──────┘
               └───────────┬────────────┘
                           ▼
   ┌──────────┬────────────┬────────────┬──────────┐
   │  search  │   index    │   watch    │   lint   │
   │  BM25 +  │  comrak    │  notify    │  comrak  │
   │  vector  │  chunker   │            │   AST    │
   │  → RRF   │            │            │          │
   │ → rerank │            │            │          │
   │ → decay  │            │            │          │
   └─────┬────┴─────┬──────┴─────┬──────┴──────────┘
         │          │            │
         ▼          ▼            ▼
   ┌─────────────────────────┐       ┌──────────┐
   │          store          │◄──────┤ embedder │
   │  SQLite + FTS5 + vec0   │       │ (candle) │
   └─────────────────────────┘       └──────────┘
```

The CLI and the MCP server are two front ends over one pipeline. Both build the
same `SearchRequest`, so an identical query ranks identically in either.

`embedder` is a library, not a client: candle runs the BERT weights inside the
recall process, so the box has no arrow leaving the diagram. Once the weights
are on disk, every part of the system except `--rerank` (which calls an LLM)
works offline.

`lint` is the exception: it reads the filesystem rather than the index, and
asks the store only for the collection roots.

## Building

```bash
# With Nix
nix build

# With Cargo
cargo build --release
```

The Nix package pins the model weights into the store (`nix/model.nix`, at a
fixed Hugging Face revision) and wraps the binary so `RECALL_MODEL_PATH` points
at them. That adds ~128 MiB to the closure and buys a binary that embeds on a
host with no network. The wrapper uses `--set-default`, so exporting
`RECALL_MODEL_PATH` yourself still wins.

A Cargo build has no such default: it downloads the weights into the hf-hub
cache on first embed unless you set `RECALL_MODEL_PATH` yourself.

## Testing

```bash
cargo test
```

The suite is hermetic — every test drives the CLI with `RECALL_DB_PATH`
pointed at a temp dir, so it never reads your real
index or vault. Nothing downloads model weights; retrieval tests are BM25-only.

`tests/ranking.rs` guards ranking itself. It indexes a fixed 14-note fixture
vault and runs 24 queries, comparing the ranked results against
`tests/snapshots/ranking.json`. A change to retrieval, fusion, or decay shows
up as a diff of that file. When the change is intended, regenerate the
baseline and commit the diff:

```bash
RECALL_UPDATE_SNAPSHOTS=1 cargo test --test ranking
```

Sixteen of those queries also carry a known-correct top result. The hit rate
is 16/16 as ranked and 14/16 in pre-decay order — the two queries decay fixes
are the ones where a superseded note is denser in the query's keywords than
the note that replaced it. Because decay is unconditional there is no second
profile to run: `--trace` reports `pre_decay_score`, so sorting the same
result set on it reconstructs the ranking decay changed.

### Session Evidence Baseline

Run `cargo test --locked --test evaluation -- --nocapture` to reproduce the
BM25-only baseline on six Markdown notes, three labeled note queries, and
one retained event. To compare offline hybrid retrieval on the same notes,
set `RECALL_MODEL_PATH` to the pinned model directory and run
`cargo test --locked --test evaluation compares_fts_only_and_offline_hybrid -- --ignored --nocapture`.
Recency uses the test runner's clock.

| Note ranking | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| Shipped ranking | 0.722 | 1.000 | 0.902 |
| Same candidates in pre-decay order | 0.722 | 1.000 | 0.902 |
| Hybrid (FTS + vectors) | 0.833 | 0.833 | 0.840 |

Hybrid retrieved more labeled evidence in the top five, but ranked the
first relevant hit lower on average. Run on an AMD Ryzen 9 7900X CPU with
BAAI/bge-small-en-v1.5 at revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
and 18/18 chunks embedded.

For the archive query, the retained decision ranked first and Markdown search
also surfaced the October decision. The temporal fixture checks that November
speculation remains searchable without replacing the explicit October decision,
and that the September proposal stays retrievable as a superseded revision.
These fixtures test evidence retrieval, not answer quality. They are not held
out and do not measure task gains or dreaming quality.

The cutoff fixture compares five configurations on three chronological
queries with a five-result budget. The dream arm uses a deterministic
provider and shares the managed-memory slot with explicit memory. It gives
no extra credit for a second memory citing the same event. Each case uses a
fresh index and archive containing only evidence available by its cutoff.

| Evidence available | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| None | 0.000 | 0.000 | 0.000 |
| Markdown | 0.778 | 1.000 | 0.823 |
| Markdown + events | 0.889 | 1.000 | 0.922 |
| Markdown + events + explicit memory | 1.000 | 1.000 | 1.000 |
| Markdown + events + explicit memory + dreaming | 1.000 | 1.000 | 1.000 |

These scores count labeled artifacts, not independent corroboration or correct
agent answers. The fixture does not measure production latency or cost.

`cargo test --locked --test dream` compares the same fixture archive before
and after applying one proposal. Dry-run leaves current memory search empty;
applying the proposal adds a result with an exact event citation and a
`needs_review` label. The fixture uses a fake provider: this measures what
becomes retrievable, not whether model-generated memories improve answers.
It also checks that another collection cannot apply the proposal and that
erasing the source removes the derived memory and prevents replay.

#### Live LiteLLM pilot

Run `python3 tests/fixtures/evaluation/live.py /path/to/recall` with
`LITELLM_BASE_URL` and `LITELLM_API_KEY` set. The opt-in runner sends only
synthetic fixtures. It uses `opencode-go/claude-haiku-5-5` for both proposal
generation and answers, with a 320-token output limit per call. Each of two
October decision questions was run twice per arm, reversing arm order on the
second trial. The questions were not passed to the proposal generator. The
pilot performed 20 answer calls and two maintenance calls. The table records
that original run, in which the dream arm could use an extra memory. The
current runner uses five frozen October questions (`held-out.json`), excludes
future notes and events before loading them, gives both memory arms one
ranked managed-memory slot, and applies the same 4 KiB evidence cap to all arms. Append `--offline`
to exercise the five arms with a deterministic fixture reader and no external
model calls. Offline scores verify evidence flow and citation grading, not
agent answer quality.
Malformed model answers count as failed trials. If the provider returns an
invalid proposal, the dreaming arm keeps the explicit-memory context for that
case and still accounts for the failed proposal call. Neither path retries.

To compare on a directly hosted OpenAI-compatible Qwen model without the
LiteLLM proxy or its credentials, use `--base-url http://<host>:<port>/v1
--model <served-model-id> --disable-thinking`. The same token and evidence
budgets apply. If the server does not report a price, cost is unknown.

The offline run found and cited the approval in 10/10 trials each for the
archive, explicit-memory, and dream arms. The no-memory and Markdown-only
arms abstained in all 10 trials each; the proposal did not contain approval.

On the P150, `Qwen/Qwen3.8-27B` with thinking disabled completed 50 answer
calls and five proposal calls on the frozen cases. All five proposals were
applied and retrieved in the dreaming arm. No reply was malformed.

| Evidence available | Correctly cited / 10 | Stale answers | Answer p50 / p95 (ms) | Input / output tokens, including maintenance |
|---|---:|---:|---:|---:|
| None | 0 | 0 | 520 / 607 | 756 / 90 |
| Markdown | 0 | 2 | 513 / 585 | 1,036 / 92 |
| Markdown + events | 10 | 0 | 508 / 514 | 1,196 / 110 |
| Markdown + events + explicit memory | 10 | 0 | 577 / 582 | 1,356 / 110 |
| Markdown + events + explicit memory + dreaming | 10 | 0 | 578 / 590 | 4,051 / 368 |

The archive alone was sufficient on these five cases. Dreaming consumed more
tokens without improving correctness or citations. The direct endpoint
reported no price; these figures do not measure energy or hardware cost.

The following table records the earlier, separate LiteLLM pilot:

| Evidence available | Correct / 4 | Correctly cited / 4 | Answer p50 / p95 (ms) | Answer input / output tokens | Answer cost (USD) |
|---|---:|---:|---:|---:|---:|
| None | 0 | 0 | 539 / 657 | 402 / 68 | 0.0000742 |
| Markdown | 0 | 0 | 686 / 784 | 476 / 220 | 0.0001576 |
| Markdown + events | 4 | 4 | 720 / 814 | 584 / 277 | 0.0001969 |
| Markdown + events + explicit memory | 4 | 4 | 920 / 979 | 700 / 326 | 0.0002330 |
| Markdown + events + explicit memory + dreaming | 4 | 4 | 1052 / 1152 | 1018 / 477 | 0.0003403 |

There were no stale or unsupported answers by the pilot rubric; the first
two arms abstained. Dreaming added no correct answers and used another
1,010 input and 486 output tokens in maintenance calls. LiteLLM reported
$0.0006843 total for the dream arm including maintenance, or about
$0.000171 per evaluated answer versus $0.000058 without dreaming. These
are proxy-reported model costs, not an invoice or whole-system costs.
Latencies cover answer calls only; with four samples per arm p95 is the
maximum. The runner reports per-arm counts, cases missed in both trials,
and cases where the two trials disagreed on correctness. That measures
repeatability on this fixture, not uncertainty on unseen tasks. It also
reports answer latency and proxy-reported cost per answer including dreaming
maintenance, plus note indexing time, acceptance-to-first-search time,
exact-read latency, and archive growth. The fixture checks the durable receipt
and requires the first search after acceptance to find the event. Citation
grading requires the cited text to state the October approval in the fixture's
wording; mentioning the right product is not enough. Timings include CLI
startup. Event search reads the archive directly, so there is no background
event index lag to measure. This small synthetic corpus does not establish
production performance. Dreaming stays disabled by default.

#### Long-horizon replay

`tests/fixtures/evaluation/long_horizon.py` compares raw events, raw events
plus neutral session summaries, and raw events plus Recall dream notes. For
the public comparison, download `questions.jsonl`,
`haystacks/lme_v2_small.json` (save as `lme_v2_small.json`), and
`trajectories.jsonl` from a single pinned [LongMemEval-V2 dataset revision](https://huggingface.co/datasets/xiaowu0162/longmemeval-v2/tree/f152293e235517d504809563c833d7190b8c713b)
into one directory and record the revision in a file named `revision`.

```bash
python3 -B tests/fixtures/evaluation/long_horizon.py target/debug/recall \
  --dataset /path/to/v2-data --model p150/qwen3.8-27b --disable-thinking \
  --journal ./long-horizon-run.jsonl
```

Use a new path for each run. The owner-only journal saves completed maintenance
and paired answers before the suite finishes. Checkpoint progress goes to
stderr; final reports also go to stdout. Use `--reuse-maintenance OLD.jsonl`
with the same `--dataset` and a new `--journal` to rerun only the public
answers from a completed run. The replay reuses both sets of notes and counts
their original maintenance tokens in the totals. Reader calls request JSON
mode and save raw outputs and finish reasons for diagnosis.

This sends benchmark text, not local Recall data, to the configured LiteLLM
endpoint. Use `--base-url` for a direct OpenAI-compatible endpoint. Omit
`--dataset` to run just the three synthetic project replays. The public run
uses 33 text-only multiple-choice workflow and state questions over a shared
100-trajectory haystack. Ingest follows the published order; public dates
are synthetic sequence markers. The projection omits screenshots and full
accessibility trees. Maintenance runs before questions are sent and processes
one session at a time; this does not test cross-session dream synthesis.

All arms share the benchmark's lexical ranker and an 8 KiB evidence cap.
Recall ingests and reads the original events and applies dream proposals;
the benchmark does not use Recall's production ranker. The public score
checks answer choices and tracks whether cited IDs were retrieved; it does
not validate that a citation entails an answer. The synthetic project cases
check an ordered plan, required source IDs, and repeated dead ends without
executing actions in a live environment. The output includes paired wins
and losses and token totals that include maintenance. This is an ablation,
not an official LongMemEval-V2 leaderboard run.

The initial public run with an unconstrained 320-token reader produced 18 to
22 invalid replies per arm. Three reproduced failures hit the length limit
while writing prose instead of JSON, so those scores are not evidence of
memory quality. All arms passed the three synthetic project replays with the
required source IDs and no repeated dead ends.

The answer-only rerun with `p150/qwen3.8-27b`, JSON mode, and a 768-token
reader cap reused all 200 maintenance results. All 99 replies were valid.

| Evidence | Correct / 33 | Total model tokens including maintenance |
|---|---:|---:|
| Raw archive | 8 | 71,479 |
| Archive + neutral summaries | 8 | 277,095 |
| Archive + dreams | 8 | 280,613 |

Dreams gained one answer and lost one against the raw archive, and gained
three and lost three against neutral summaries. This run showed no net
accuracy benefit from single-session dreaming at this retrieval budget.

#### Cross-session dreaming experiment

Run `python3 -B tests/fixtures/evaluation/autoresearch_dream.py --journal NEW.jsonl`
with the same LiteLLM configuration. This synthetic replay compares runbooks
and decision rules with raw sessions and neutral summaries. Every arm receives
the original sessions under the same 1 KiB cap. Note generation never sees the
test question. A plan passes only if its ordered actions are exact and it cites
all required original session IDs.

Decision rules led on the three development cases (2/3 versus 1/3 for neutral
summaries and 0/3 for raw sessions). On the three confirmation cases, all arms
got the plans right, but rules omitted a required citation twice (1/3 versus
3/3 for both baselines). Neither candidate was retained. This tests synthesis
prompts, not Recall's production dream worker or retrieval.

`python3 -B tests/fixtures/evaluation/autoresearch_pressure.py --journal NEW.jsonl`
replays 24 weekly sessions per project under the same 1 KiB reader cap. A
maintenance pass can prioritize original source IDs, omit sessions it judges
superseded from the reader packet, and add a short hint. Omission is local to
the experiment; it does not erase or hide records in Recall. An answer must
give the exact ordered plan and cite the required originals from its packet.

| Reader evidence | Development | Confirmation |
|---|---:|---:|
| Keyword-only archive | 0/3 | 0/3 |
| Neutral summary prompt, source IDs only | 1/3 | 1/3 |
| Supersession-aware source selection | 1/3 | 2/3 |
| Supersession-aware selection plus hint | 1/3 | Not advanced |

The first round's runbook and source-map prompts retrieved all required
sources but did not improve grounded accuracy over neutral source selection.
In the second round, supersession-aware selection beat the neutral control on
fresh confirmation cases but tied it on development, so it did not meet the
keep rule. Follow-up development probes with chronological packing and
step-level citations did not improve the score. The synthetic distractors
are repetitive and the keyword baseline is not Recall's production ranker;
these results do not establish a production gain.

Pass `--recall /path/to/recall --weights /path/to/bge-small-en-v1.5` to use
Recall's production hybrid Markdown ranker. The runner projects every session
into a dated note in an isolated index, verifies full embedding coverage and
vector-ranked hits, and gives every arm the same ranked fallback and 1 KiB
reader cap. It tests Markdown ranking on session projections, not native
event search. The journal records the ranking used for each case.

The installed Recall release embedded all 288 chunks with the pinned
`BAAI/bge-small-en-v1.5` weights. With Qwen as the reader, the raw hybrid
ranker scored 0/3 on development and 0/3 on confirmation for exact plans with
all required citations. Neutral source selection scored 1/3 on each split;
supersession-aware selection scored 1/3 and 2/3. Adding a short hint or a
dependency-focused prompt did not beat the neutral control on development.
Deduplication and time-spread packing each recovered one additional complete
source set on development, but neither produced a passing plan. No candidate
met the keep rule. The comparison used the installed release, not a new
build of the working tree.
