# Development Discipline

How agents carry out work in this repo, including how they keep a build within the disk
they have. Read by `rust-team`, `rust-code-reviewer`,
and `/rust-agents:solve-issue` before design, implementation, or review. These
complement [`code-standards.md`](code-standards.md): that file covers *what* the code
must be, this one covers *how* the work is done.

## Design decisions

1. **Operator-facing workflow models are user decisions.** When a design chooses
   between automated and operator-driven behavior (schedules, cleanup, approvals),
   present every viable model — including the fully-manual one — before
   implementation. An architect or critic may recommend and rank; it may not silently
   eliminate a model the user would recognize from other products.
2. **Lead with prior art.** Before proposing a novel operational design, survey how
   established systems solve it (AWS KMS, Auth0, Vault, ACME, DNSSEC rollover) and
   name the model being followed. A design anchored as "this is Auth0's rotate/revoke
   model" settles in one round; an unanchored one churns.
3. **Explain with artifacts, not abstractions.** Proposals for UI or operational
   behavior must show the concrete experience: button labels, exact warning text,
   timelines with real hours. If the user asks "what do you mean by X" twice, stop
   describing and draw the screen.
4. **State the cost before building.** Before implementation starts, give the expected
   size (files, rough line count) and the slimmest viable alternative. A one-question
   scope checkpoint is cheaper than a rework.

## Implementation

5. **The design's type plan is part of the contract.** If the approved design names
   shared types or helpers (one enum, one ID function), the implementation ships them.
   Three functions differing only in a constant, or two enums encoding the same fact,
   is a rewrite — not a review nit.
6. **Fix the class, not the instance.** When a bug reveals an invariant ("every key
   mutation must invalidate the cache"), enumerate every code path that touches the
   invariant and fix them all in one pass. Piecemeal fixes invite N more review rounds
   finding the same bug's siblings.
7. **Scripted bulk edits must prove they landed.** Text replacement that no-ops on a
   missed anchor (`str.replace`, `sed`) silently drops changes. After any scripted
   edit, grep for the new text AND the absence of the old; an edit that changed
   nothing is a failure, not a success. Prefer edit tools that error on a missed match.
8. **Completion reports need evidence.** "Done, all tests pass" is accepted only with
   the commands run and their actual counts. The recipient greps the diff for the
   claimed artifacts (new tests, new functions) before advancing the pipeline.

## Diagnostics and retries

9. **Diagnostics are read-only.** Never inspect config with positional arguments —
   `git config <key> <value>` is the WRITE syntax, and one such "read" can break commit
   signing for the whole repo. Use `git config --get` / `--list --show-origin`. The
   same caution applies to any tool where read and write share a verb.
10. **Three strikes, then re-diagnose.** If the same command fails three times, stop
    retrying and re-verify the diagnosis from scratch (traces, logs, changed state).
    The failure cause can change *while* retrying.

## Agent teams

11. **Judge liveness by evidence, not silence.** Before declaring a teammate stuck,
    check the filesystem: source mtimes, `target/` fingerprints, new handoff files. A
    quiet agent may be mid-compaction; a "running" one may have produced nothing.
12. **Stand down before reassigning.** Never let two writers share a working tree: send
    an explicit stand-down, snapshot the diff to a patch file, and only then hand the
    work to a replacement.

## Disk space

A build of this workspace is large because every test binary, example, and bench links
DuckDB statically with debug info. Measured on a dev-profile tree: each test binary or
example is 2.5 to 2.9 GB, a `libduckdb-sys` build is about 8 GB while it compiles (half of
it object files that are dead weight once `libduckdb.a` exists), and testing five crates in
one `cargo test` wrote about 20 GB. A cloud session has a fixed writable allowance (about
70 GB), and a full disk loses tool output and corrupts whatever was being written.

13. **Read `Avail`, before and after.** Run `df -h /` before any command that compiles
    (a first build, a new profile, tests of a crate not yet tested this session) and after
    it. `Size` and `Use%` describe the volume, not the allowance; only `Avail` counts. Under
    15 GB free, clean first (rule 16), then build.
14. **Build the least that proves the change.** Test one crate per command and name the
    targets: `cargo test -p <crate> --lib`, `--test <name>`, or a name filter. A bare
    `cargo test -p <crate>` also builds every example (`dump_prompt` alone is 2.5 GB), and
    `-p a -p b -p c` in one command builds all their binaries before running any. The
    whole-workspace run belongs to CI; run it locally only when asked and with 30 GB free.
15. **One target directory, one profile at a time.** A second checkout or worktree gets a
    second `target/` and a second DuckDB build: point it at the first with
    `CARGO_TARGET_DIR` or do the work in one tree. A release or bench build is a full second
    tree under `target/release`; delete it as soon as its numbers are read. Do not start a
    build in one profile while another profile is compiling.
16. **Clean by target, in this order, never wholesale.** `cargo clean` costs a quarter of
    an hour of DuckDB and AWS-LC rebuilds, so free space from the cheapest thing first:
    `target/release` after a bench; `*.o` under `target/debug/build/libduckdb-sys/*/out`
    where `libduckdb.a` exists; hash directories under `target/debug/build/<crate>/` older
    than that crate's newest; test binaries of crates already tested this session. Delete
    only under `target/` (and the scratchpad), only while no `cargo` or `rustc` process is
    running, and with absolute paths in a command that does not `cd`.
17. **When the disk is full, stop before you free.** Stop your own builds first (by process
    or task id; they are still writing), then free space, then confirm with `df` and re-run.
    Deletes succeed on a full disk and the space is usable at once, so it is recoverable:
    do not ask for a new session until cleaning has failed. Treat the output of any command
    that ran while the disk was full as lost, and anything it wrote as suspect.
18. **Logs and scratch files share the volume.** Redirected build logs, downloaded
    archives, and eval caches (`target/eval-cache`) count against the same allowance; remove
    them when they have been read.
