# Ingestion contract (proposed; not shipped)

This document describes a proposed durable event-ingestion contract, not current runtime behavior. The event and source-policy schemas describe data; they do not imply that an ingestor, journal, query view, or recovery implementation is deployed.

## Acceptance and identity

An event is **accepted** only after the complete validated record is durably appended to the ingestion journal and the append is synchronized to durable storage. A response indicating acceptance must not precede that point. Invalid, unauthorized, out-of-policy, or over-limit input is rejected without acceptance. The producer retains responsibility for retrying an event that did not receive an acceptance response, using the same identity and revision.

The stable identity is `(namespace, source_id, event_id)`; `revision` identifies a revision within that exact identity. The retained-payload hash covers a canonical encoding of retained content, not an authentication mechanism. Repeating the same identity, revision, and hash is an idempotent duplicate and does not create another logical event. The same identity and revision with a different hash is a conflict and must be reported, never silently overwritten. Different sources may reuse native event IDs. Hash canonicalization must be specified and shared by producers and consumers before implementation ships.

## Suppression and indexing

Policy-denied or redacted input is not accepted as if it were intact: the source must either reject it or produce an explicitly transformed event whose provenance/fidelity reflects the transformation. Suppression decisions must be observable as rejected/suppressed outcomes and must not masquerade as accepted events.

Acceptance is independent of search indexing. A durably accepted event may be temporarily absent from query results while the derived index lags; indexing is rebuildable from the durable journal and must not be the acceptance boundary. Any future API must expose this distinction rather than implying that acceptance means immediate search visibility.

## Restart and recovery

Journal records must be framed so an incomplete final record (a torn tail) is distinguishable from a complete record. On restart, recovery may discard or truncate only an incomplete final append; it must preserve every complete validated record and must not treat malformed data in the middle of the journal as a harmless tail. Recovery then replays complete records idempotently to rebuild derived indexes, preserving conflict rules and event ordering by identity/revision rather than arrival-time assumptions. Durable acceptance must survive process restart and index reconstruction.

## Query views

The proposed query views have these meanings:

- **current**: the highest accepted non-conflicting revision for each event identity, subject to authorization and query filters.
- **history**: all accepted revisions for matching identities, including superseded revisions; conflicts are reported rather than resolved by arrival order.
- **all**: all matching accepted event records across identities and revisions, subject to authorization and query filters.

These names and semantics are proposed contracts only. No claim is made that ingestion, durable journaling, recovery, or these query views are currently shipped.
