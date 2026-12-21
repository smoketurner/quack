# Continuous Improvement

Project-specific instructions for the continuous improvement cycle.
This file is read by the `rust-ci-analyst` agent and the `/rust-agents:continuous-improvement` skill.
Customize the sections below as the project grows.

## Test Configuration

Run with a temporary data directory:

```bash
QUACK_DATA_DIR=/tmp/quack-dev cargo run --bin quack -- -q "SELECT 1"
```

For debug output:

```bash
RUST_LOG=debug QUACK_DATA_DIR=/tmp/quack-dev cargo run --bin quack -- -q "SELECT 1" 2>/tmp/quack-debug.log
```

## Project Subsystems

Workspace members are auto-detected from `Cargo.toml`. Track these logical subsystems in
`coverage-status.md` as crates are added:

- **access control** — `control.db`: users, workspaces, membership, tokens, access audit
  (SQL-file migrations, sea-query for queries)
- **workspace storage** — DuckDB per-workspace files: user tables, `_quack_` tables, query
  execution, read/write classification, limits
- **ingestion and retrieval** — parsers, chunking, embedding, hybrid vector + FTS search,
  citations
- **ontology and graph** — ontology tables and induction, extraction, resolution,
  traversal
- **agent** — rig-based tool loop, permissions, prompt, chat modes, event stream
- **interfaces** — CLI/print, TUI, web UI, REST, MCP, desktop
- **crypto and auth** — aws-lc-rs default provider installation, OAuth token manager

## Interfaces

- Print mode: `cargo run --bin quack -- -p "question" [-f text|json]`; SQL: `-q "..." [-f ...]`
- Ingest: `cargo run --bin quack -- ingest FILE`
- Sessions: `cargo run --bin quack -- sessions [--format json]`, `export ID [--sql|--markdown]`,
  `-p ... -c` / `-r ID`
- TUI: `cargo run --bin quack -- -w <workspace>` (no arguments, needs a TTY)
- Server: `cargo run --bin quack -- serve [--bind ADDR] [--local]`; MCP: `cargo run --bin quack -- mcp [-w ws]`
- Planned (design doc section 11.6): `quack desktop`

## Critical Paths

Features prone to silent breakage — live-test before any PR that touches them:

- `control.db` migrations and the append-only `audit_log`
- sea-query query generation (correct SQLite dialect)
- Classification boundary: nothing workspace-revealing written outside the workspace file
- Agent SQL read/write classification and the terminal permission prompt (y/n/a)
- Event stream ordering: every tool call emits started then finished; `-p` steps on stderr only
- Session recording: user, one tool message per step, assistant, in that order; a failed
  first turn leaves no empty session behind, and one killed mid-turn is removed when the
  workspace is next opened (`sessions::delete_empty_sessions`)
- Term index (`_quack_terms`) written on every chunk insert; no runtime DuckDB extension
  is installed or loaded anywhere (static musl cannot dlopen)
- Workspace connection confinement: a read-classified `SELECT` over `read_text`,
  `read_csv`, or `FROM 'file'` outside the workspace directory fails, `SET` fails after
  open, and CSV ingestion from `files/` still works
- Citation validation: `[n]` markers (also `【n】` and `[^n]`) not registered this turn are
  stripped; the rest are renumbered from 1 and listed as sources
- Print mode must never hold the stdout or stderr lock across an await: the tracing
  subscriber writes to stderr from the agent's threads, so holding the lock deadlocks
- Pinned documents injected in full within `[retrieval].pinned_token_budget`
- Chart spec (`analysis::chart::ChartSpec`, design doc section 9) is the only chart
  format: bar, line, scatter, pie; at most 200 points; rendered by ratatui and stored on
  the assistant message
- System prompt order (design doc 7.2): role and mode, tool guidance, tables, documents and
  pinned text, workspace context, permission rules; context truncated at
  `[context].max_tokens` with a visible note
- Citation validation (every `[n]` maps to a chunk retrieved in that turn)
- Embedding profile (model, width, role prefixes) recorded on every stored vector; vector
  search, label matching, and merges use only the current profile's vectors; a width change
  never drops vectors on open, only `quack embeddings refresh` does
- DuckDB workspace isolation (each workspace gets its own database file)
- aws-lc-rs default crypto provider installed exactly once at startup

The implementation rules behind these paths are the review gates in
[`code-standards.md`](code-standards.md); the full stack patterns are the `docs/` guides
listed under "Where to read more" in `CLAUDE.md`. Read them before changing the code behind any path above.

## Environment Setup

- **SQLite**: no setup; control plane DB lives at `{data_dir}/control.db`
- **DuckDB**: no setup; workspace DBs live at `{data_dir}/workspaces/{id}/data.duckdb`

## Testing Notes

- Tests use in-memory databases where possible.
- DuckDB workspace isolation is verified by creating tables in one workspace and confirming
  they don't appear in another.
- Tests wait on a signal, never on a clock. A job's end is `JobQueue::wait`; what jobs leave
  behind (lane slots given back, `when_ended` records run) is `JobQueue::settled`; a row some
  background work writes is `ControlPlane::audited` (access rows) or `AuditLog::recorded`
  (detail rows), which the server tests' `Changes::until` combines with the job broadcast;
  a test's own fake says what it saw through a channel or a `Notify`; and a waiter takes its
  place in a line at its first poll, so a test that needs an order polls each one once. A
  loop that sleeps and looks again is a review finding. The sleeps that remain either give
  something that must *not* happen the time to happen (a closure running on a lent
  connection, a second holder of a file lock), stand in for a slow peer, or sit where the
  thing waited on has no signal (a statement running inside `DuckDB`, a request blocked on
  SQLite's lock, MCP's `tasks/get`, which is polling by protocol).
