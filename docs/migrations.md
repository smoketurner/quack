# Schema and migrations

Two databases carry schema, each versioned on its own side of the classification boundary
(design doc section 5).

## `control.db` (SQLite, server mode)

`sqlx::migrate!` embeds the SQL files under `crates/quack-core/migrations/` at compile
time, and `ControlPlane::open()` applies them. `_sqlx_migrations` records each applied
version with a SHA-384 checksum of its file.

- One file per version, named `NNNN_description.sql`. Add a version by adding a file;
  never edit a shipped one. sqlx compares checksums on open and, by design, refuses a
  database whose recorded checksum no longer matches.
- A migration file is frozen history, never regenerated from the `Iden` enums in
  `storage::queries`. Those track the *current* schema: renaming a column there would
  silently change an old version's output, and a fresh database and one migrated by an
  older binary would disagree while reporting the same version.
- Each file runs in one transaction (SQLite has transactional DDL), so a failed migration
  leaves nothing half-applied.
- UUID v7 primary keys, client-generated with `uuid::Uuid::now_v7()`; no `SERIAL`.
- Only DDL lives in files. Runtime queries use sea-query (`Iden` enums per table,
  `SqliteQueryBuilder`) run through sqlx wrapped in `AssertSqlSafe`, since sea-query emits
  dynamic SQL strings. Handlers call typed store methods and never see SQL.
- Nothing that reveals workspace content. The database holds users, workspaces (name and
  label), membership, tokens (API token hashes; signed-in users' and model providers' OAuth
  tokens in `user_tokens` and `provider_tokens`), each OAuth client's `private_key_jwt`
  signing key in `client_keys` (version 7), the clients quack registered itself (RFC 7591)
  with their registration access tokens in `client_registrations` (version 8), each user's
  lifecycle columns (`disabled_at`, `password_changed_at`, `failed_logins`, `locked_until`;
  version 9), the roles an identity provider's groups carry in `group_roles` and which
  memberships that provider granted (`members.granted_by`; version 10), the secret a saved
  import refreshes with, sealed, keyed by the import's id, and deleted with its workspace
  (`import_credentials`; version 11), and the access
  `audit_log`. The vault seals every token and key. The audit log is append-only; no code
  path may `UPDATE` or `DELETE` it.

### Databases created before the switch

Versions 1 to 3 were applied by sea-query DDL builders that recorded progress in a
`schema_version` table. `ControlPlane::open()` adopts such a database: it reads
`MAX(version)` from `schema_version` and calls `Migrator::skip` for those versions, which
records them in `_sqlx_migrations` without running them. A replay would not be idempotent:
version 2 drops and recreates `audit_log`, destroying the access record. The inert
`schema_version` table stays, which keeps an older binary from re-running those migrations
on the same file.

## Workspace DuckDB files

Each workspace's `data.duckdb` holds the `_quack_` tables beside the user's tables and
views: documents, chunks, terms, ontology, graph, provenance, merges, sessions, messages,
saved questions and their runs, the terminal's input history, context, the jobs that ran
(`_quack_jobs`, design doc 4.1), and audit detail (design doc section 5.4). `WorkspaceDb::open()` creates what is
missing and records `_quack_meta.schema_version`. A version bump can trigger a rebuild on
open:

- **6**: Rebuilt the term index when stemming arrived.
- **7**: Rebuilt it again to add the joined identifier term (`pol8841` alongside `pol` and
  `8841` for `POL-8841`; issue #77).
- **8**: Tagged every stored vector with the embedding profile it was made under (the model
  the workspace had recorded, no prefixes).
- **9**: Marks documents still carrying the old `pending` default (or no status) as `error`:
  a status is now one of `queued`, `processing`, `ready`, or `error`, and those rows were
  never processed.
- **10**: Adds `_quack_ontology_versions.acceptance` (`reviewed` or `auto`) and marks
  versions whose note starts `auto-accepted` as `auto`, the only earlier record of an
  auto-accept.
- **11**: Collapses opposing-orientation rows in `_quack_graph_merges`. Before the dedup
  matched a node pair in either orientation, a pair whose provenance flipped between
  resolution passes could land twice (`(keep, drop)` and `(drop, keep)`). Each pair keeps
  one row, the more-decided one, so a reviewer's rejection survives.
- **12**: Profiles every user table (`_quack_table_profiles`, issue #403), so the prompt, the
  Tables page, and the agent's tools carry column warnings for tables loaded before profiles.
  The same release adds `_quack_table_notes`, `_quack_table_cards`, `_quack_ontology_measures`,
  and `description`, `unit`, and `synonyms` on `_quack_ontology_properties`, which need no
  backfill, and the graph's `graph_` views (issue #406), which every open makes to match the
  ontology.
- **13**: Detects each document's language (`_quack_documents.language`, an ISO 639-3
  code) from its first chunks under `[retrieval].languages`, records the workspace's
  stemmings in `_quack_meta.languages`, and rebuilds the term index: each chunk stemmed
  under its document's language, runs of Chinese, Japanese, and Korean as character
  bigrams (issue #395).
- **14**: Adds `_quack_imports`, the imports saved under a name for `quack import refresh`
  (issue #402). The table starts empty and needs no backfill.
- **15**: Adds `_quack_classifications`, the runs that label a table's text with a decision
  model (issue #472), and the document source `classify`, which an older quack's reader
  refuses. The table starts empty and needs no backfill.
- **16**: Profiles every user table again, so each text column with at most 50 distinct values
  lists them all (`ColumnProfile::values`); a question's words are matched to those values
  before the agent's queries run (design doc 7.7).
- **17**: Profiles every user table again, so each number and date column records its
  smallest and largest value (`ColumnProfile::range`), which the prompt's column line shows.
- **18**: Reindexes every chunk, because `rust-stemmers` 2.0 (Snowball 3) reduces some words
  to other stems than 1.2 did, most of all in Dutch. Without it a query would miss terms
  stored under the old stems.

A column that needs no backfill needs no bump: `ADD COLUMN IF NOT EXISTS` on open adds it,
and rows written earlier read as `NULL`. `_quack_documents.page_count`, `pages_unreadable`,
`pages_empty`, `superseded_by` (the id of the document replacing this one; the status
`superseded` joined the four above with it), and `source_root` with `source_path` (the
canonical path of the folder `quack ingest DIR` read the file from, and the file's path
under it) arrived this way, as did `author`, `authored_at`, `modified_at`, `tags`, and
`metadata` (what a file says about itself) and `_quack_chunks.kind` and `locator` (a chunk
stored before them reads as body text with no locator).

Phrase search (`"..."` in a keyword query) needed no bump: it post-filters candidates by
substring instead of adding term positions to `_quack_terms`.

This side is *not* a numbered migration list. It stays in Rust because the DDL is
parameterized by the embedding width (`FLOAT[{dim}]`, `graph::ddl(dim)`) and the
version-keyed steps are data rebuilds (the term reindex), not SQL. It converges instead:
every open replays `CREATE TABLE IF NOT EXISTS` plus `ADD COLUMN IF NOT EXISTS`.

- Internal statements are constant strings with `duckdb::params!` bindings. The only
  interpolated values are identifiers through `quote_ident` and the validated `FLOAT[N]`
  embedding width. sea-query is not used here: its SQLite backend cannot express DuckDB's
  arrays or recursive CTEs.
- The `_quack_` prefix hides every internal table from the agent's table listing, and user
  and agent SQL referencing one is refused.
- The embedding dimension is fixed per workspace and recorded in `_quack_meta`; no schema
  version changes it. A new embedding model, width, or input prefix leaves vectors stale,
  never dropped on open; `quack embeddings refresh` updates them, retyping the vector
  columns first when the width changed.
- The ontology and the workspace context are versioned as data
  (`_quack_ontology_versions`, `_quack_context`), not by schema versions.
- A workspace directory is portable: every version must open a file an older binary created
  on another machine. User tables and views are never touched; the one exception is the
  `graph_` views quack itself makes and marks with a comment (`graph::views`), which it
  replaces and drops to match the ontology.

### Upgrading and rolling back

Upgrades run on open. A newer quack opens an older workspace file, runs the steps above,
and records three values in `_quack_meta`: `schema_version`, `written_by_quack` (its own
version), and `written_by_duckdb` (the DuckDB library it was built with). `quack doctor`
prints all three for the workspace it checks.

Rolling back is refused. An older quack that opens a file whose `schema_version` is above
its own stops with `Error::WorkspaceTooNew` before it runs any statement that changes the
file: no table definition, no rebuild, no version write. The message names the file, both
schema versions, and the quack that wrote it:

```
workspace file .../data.duckdb has schema version 13, written by quack 2026.11.0; this quack
(2026.10.3) reads up to version 12: run quack 2026.11.0 or newer, or restore the copy of the
workspace made before the upgrade
```

The CLI prints it and exits 1, the server answers 503, and `quack doctor` fails the
workspace check with that advice as its fix. Two ways out:

1. Run the quack version the message names, or a newer one.
2. Restore the copy of the workspace directory made before the upgrade.

So copy the data directory before upgrading quack if rolling back must stay possible. A
file last written before `written_by_quack` existed names no version; the message then
asks for "a newer quack". A `schema_version` that is not a number is refused the same way,
before any statement runs (`Error::WorkspaceSchemaUnreadable`): quack does not guess which
schema such a file holds.

`control.db` has the same guard from sqlx: the migrator refuses a database that holds a
migration the binary lacks.

### DuckDB's storage format

DuckDB versions its file format separately from quack's schema. Facts checked against the
bundled DuckDB 1.5.6, and again against 2.0.0:

- DuckDB picks the format when it creates a file, from `storage_compatibility_version`.
  Through 1.5 the default was `v0.10.2`; `duckdb_databases()` reports such a file as storage
  version `v1.0.0+`. **DuckDB 2.0 changed the default to `latest`**, a format no DuckDB
  before 2.0 reads.
- An existing file keeps its format. Files created as `v1.0.0+`, `v1.2.0+`, `v1.4.0+`, and
  `v1.5.0+` each reported the same storage version after a `SET` to `v1.5.0` or `latest`,
  a write, and a checkpoint. A `v1.0.0+` file kept its version when opened with the setting
  at `v0.10.2`, `v1.5.0`, or `latest`, and a file in the newest format keeps it when quack
  opens it (the test below).

Since the DuckDB 2.0 upgrade (2026-11) quack names no storage version: a new workspace file
is created in the newest format the bundled DuckDB writes (`v2.0.0+`,
`NEWEST_STORAGE_FORMAT`), and the test `a_new_workspace_file_is_in_the_newest_storage_format`
fails when a `duckdb` upgrade changes it, until the constant follows.

A file in an older format still opens as it is. Upgrading it is one-way, since no quack built
on an older DuckDB opens the new format, so it happens only when a person agrees:

- At a terminal, before opening such a workspace, quack asks: "Workspace 'NAME' is stored in
  DuckDB format v1.0.0+. Upgrade it to v2.0.0+? This can't be undone: a quack built on an
  older DuckDB won't open it afterwards. [y/N]". A no opens it as it is, and quack asks again
  the next time.
- Without a terminal (`quack serve`, `quack mcp`, a script) it opens as it is and the open logs
  a warning. `quack doctor` reports it, and `quack workspace list` shows every file's format.
- `quack workspace upgrade NAME [-y]` upgrades on purpose.

The format is read from the file itself (`duckdb_databases().tags['storage_version']`,
`WorkspaceDb::storage_format`, a read-only open) and kept nowhere else, so a copied, restored,
or upgraded file always answers for itself.

`WorkspaceDb::upgrade_storage` does the upgrade. DuckDB never changes a file's format in place,
so the database is copied into a new file in the newest format (`ATTACH ... (STORAGE_VERSION
'latest')`, `COPY FROM DATABASE`: tables with their keys, views with their comments, sequences,
macros) on a connection of its own, before the workspace connection is confined, since a
confined one may not `ATTACH`. Every table's row count is checked against the original, the new
file takes the old one's place, and the old file stays beside it as
`data.before-upgrade.duckdb` until the new one reopens in the newest format; then it is
removed. A failure at any step leaves the original as it was. The copy needs free disk equal to
the file's size while it runs.
