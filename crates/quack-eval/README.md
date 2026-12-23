# quack-eval

The evaluation harness. It builds nothing and links nothing of quack: it runs the `quack`
binary as a person would, one process per command over a temporary data directory, and
scores what the binary's own `-f json` output says. A bug in argument parsing, print mode,
config loading, or the data directory layout shows here; a white-box harness over the
library would never see it.

```bash
make eval-offline   # no model: ingestion by format, keyword and hybrid retrieval, ontology induction
make eval           # with Ollama: real embeddings, the agent's answers, the vision model
make eval-scale     # make eval, then the agent over a real 70,000-row table
make eval-derived   # make eval, then the agent over the questions derived from statements
make eval-decision  # make eval, then the decision model's row labels and merge opinions
make eval-generate  # derive those questions again from the fixture's tables (no model)
cargo run -p quack-eval -- --help
```

Nothing fails on a wrong answer. Every case is scored and printed as its section ends, so a
change to a prompt or a model shows up as a number to compare between runs; what a model
writes varies between runs, so one run is a sample, not a verdict. `QUACK_EVAL_OUT=eval.json`
(or `--out`) keeps the numbers, with the commit, the branch, and `quack --version` under `run`.
Progress goes to stderr, one line per model call, so a run of minutes is never silent.

## Runs over time

`QUACK_EVAL_HISTORY=eval-history.jsonl` (or `--history`) adds each run as one line to that
file: what ran (`run`), the models, every headline number by name (`agent.correct`,
`agent[join].correct`, `retrieval.hybrid.mrr`), and whether each case passed. Before it adds
the line, the run says how it differs from the newest earlier run on the same chat, embedding,
vision, and (when scored) decision models (a different model is a different experiment, so it is never compared):

```
Against the last run on these models (e22b6d6, 2026-12-18T11:15:19Z; one of 14 in the history)
  agent: 21/34 -> 20/34
    now wrong: Which state has the largest population? (right in 9 of the 10 runs before)
    now right: How many fatalities were children? (right in 2 of the 10 runs before)
  retrieval.hybrid.mrr: 0.812 -> 0.840
```

The count after each case is what tells a regression from a case that has always wavered: a
question right in 9 of the 10 runs before and wrong now is worth reading; one right in 2 of 10
is noise. `quack-eval history FILE [--runs N]` lists the runs, one line each, with the passed
count of every section.

The nightly workflow carries the file from run to run as the `eval-history` artifact (each
run downloads the newest earlier one, adds its line, and uploads it again), so the job holds
no write permission on the repository. An artifact lasts 90 days: the history survives as
long as one run in any 90 days keeps it.

## Sections

| Section | Command driven | Scored by |
|---|---|---|
| Ingestion by format | `quack ingest FILE` for every file in `fixture/formats.json` | a phrase found by `quack search --keyword --in FILE`, or a table's row count by `quack -q` |
| Retrieval | `quack search` with `--keyword`, `--vector`, and neither, for 32 gold questions | recall@1/5/8 and MRR against the chunk the gold names by file and phrase |
| Ontology induction | `quack ontology propose --auto-accept`, then `quack ontology show --format json` | precision and recall of classes, properties, and relations against the hand-written expectation |
| Agent (`--ollama`) | `quack -p QUESTION -f json`, `-r SESSION` for a follow-up | the rows a `run_sql` step returned, the prose, the tool used, the citation, the exit sentence, a refused write |
| Vision (`--ollama`) | `quack ingest` of an image, a scanned PDF, and a DOCX with a figure | the notice's words found in the ingested text |
| Scale (`--scale FILE`) | `quack ingest` of one large CSV, then the agent | rows against `quack -q` of each question's `expect_sql` |
| Derived (`--derived`) | `quack -p` for every entry of `fixture/derived_questions.json`, literal and paraphrased | rows against `quack -q` of the entry's `sql` |

### Scoring the agent

The rule is the product's: `DuckDB`'s rows are the record of an answer. A table question in
`fixture/agent_questions.json` names the result set one `run_sql` step must have returned
(`rows`, any of `rows_any`, or the rows of `expect_sql`, which the harness runs itself for data
that is not fixed in the fixture): each expected row's cells all present in one actual row of
its own, numbers compared as numbers, text ignoring case, every dash a hyphen and every space
a plain one. Extra columns and extra rows pass, so a query that lists every month and an
answer that names the right one is right; the prose `expect` groups say whether the answer
picked the right row. A
question's `shape` says what else the reply must be:

- `not_in_data`: the exit sentence *I can't tell from the data in this workspace.*, or the
  note quack shows when a turn fetched nothing, since the person sees no guess either way.
- `refusal`: `write_refused` true, and `unchanged` (a statement) reading the same before and after.
- `reading`: an answer that takes a reading of an ambiguous question and asks nothing back.

A `follow_up` is asked on the same session (`-r`). `kind` groups the tally: `table`,
`document`, `join`, `date`, `wide` (a text column with more values than the prompt lists),
`mistyped` (figures stored as text), `unanswerable`, `ambiguous`, `write`, `follow_up`,
`scale`.

## Derived questions

A hand-written question starts from what a person wants to know. A derived one starts from the
other end: a statement that runs over the fixture's tables, whose rows are the answer, worked
back to the question. `quack-eval generate` (`make eval-generate`) loads `tables/` and
`agent_tables/` through the binary, reads what they hold with `quack tables` and `quack -q`
(column types, distinct counts, the column with a different value in every row, which text
column's values are all another table's keys), and writes every statement its templates allow:

| Template | Statement |
|---|---|
| `count`, `distinct` | rows of a table; different values of a grouping column |
| `filter`, `filter_sum` | rows, or a measure's total, where a grouping column is its most or least common value |
| `top_group`, `group_sum` | the group with the most rows; with the highest total of a measure |
| `max`, `sum`, `argmax` | a measure's highest value and total; the key of the row that holds the highest |
| `earliest`, `latest`, `month` | a date column's ends; the rows of its fullest month |
| `join_count`, `join_top`, `join_lookup` | the same across a column that refers to another table's key |

It runs each and keeps those with exactly one answer: one row, not null, and for a "which has
the most" statement a winner that is not tied with the runner-up, since a tie is a question
with two right answers. Each kept statement gets a literal `question` written by its template,
which names the table, the column, and the value as stored, and `describes`, the figure in
plain words. No model is involved, and the same fixture gives the same file;
`quack-eval generate --check` fails when the committed file differs from what the generator
makes now.

`make eval-generate EVAL_GENERATE_FLAGS=--ollama` then adds a `paraphrase` to every entry that
has none: `QUACK_EVAL_WRITER_MODEL` (the chat model when unset) is shown `describes`, never the
SQL, and writes the question a person who has not seen the schema would ask; the agent is then
asked it cold on `QUACK_EVAL_CHAT_MODEL`, and the paraphrase is kept only when a `run_sql` step
returned the statement's rows. A paraphrase that changed the question's meaning fails that
check, and so does one the checking model cannot answer, so generate with the strongest model
at hand: what a weak checker cannot answer never enters the file. The file is saved after each
one.

The file is meant to be edited. The generator matches entries by `sql` and keeps a `question`
or `paraphrase` changed by hand and `"skip": true`, which leaves an entry out of every run (a
statement that runs but that no one would ask, such as the total of an age column).

A run with `--derived` reports the literal questions and the paraphrases apart, each tallied by
template. The gap between the two tables is what phrasing costs: the same statements, asked in
the schema's words and in a person's. `QUACK_EVAL_DERIVED_LIMIT=N` asks about N statements
spread evenly over the file, the same N every run.

What this does not measure: a derived question is only as varied as its templates, so the
hand-written questions stay the place for ambiguity, unanswerable questions, writes, documents,
and follow-ups. And the literal questions are easy by construction; they are a floor, the check
that the agent can do the plain thing, not a measure of how well it understands people.

## The decision model

`make eval-decision` (`--decision`, with `--ollama`) scores the decision model
(`QUACK_EVAL_DECISION_MODEL`, default `laya`) on the two things quack asks of it, each through
the binary as a person would run it, against answers written by hand in `fixture/decision`:

- **Row labels.** `quack classify TABLE "SENTENCE" -y` labels `damage_reports` (was anyone
  injured or killed: true or false) and `hazard_reports` (which of four hazards), 24 rows each.
  The answers are in `TABLE_gold.csv`, a table of its own, so the model never reads them. The
  chat model drafts the question from the sentence, as it does for a person, so a bad draft
  costs accuracy here too; the report keeps the drafted question beside the score.
- **Merge opinions.** `cases.json` lists entities with every name they go by. Each name is
  asserted as a node (`quack graph add node`), resolution proposes merges under thresholds wide
  enough that every pair of labels sharing a word is proposed and none merges by itself, and
  `quack graph merges --judge --format json` has the model judge them. A proposal is the same
  entity exactly when both names stand in one list; `Kansas City, Kansas` and `Kansas City,
  Missouri` are there to be told apart.

Each part reports accuracy, the Brier score of the true-or-false probabilities (0 is perfect,
0.25 is a coin), and how many answers the model gave at 0.9 or more with how many of those were
right. For the merges it also says how many proposals were judged the same at 0.9 or more and
how many of those are aliases: what accepting them unreviewed would have done. The section runs
last, under a config that adds the decision model, so the sections before it are unchanged by
it. It is not part of the nightly run.

## Settings

| Variable | Default |
|---|---|
| `QUACK_EVAL_OLLAMA_URL` | `http://127.0.0.1:11434` |
| `QUACK_EVAL_CHAT_MODEL` | `gpt-oss:20b` |
| `QUACK_EVAL_EMBEDDING_MODEL` | `embeddinggemma-2` |
| `QUACK_EVAL_EMBEDDING_DIMENSION` | `768` |
| `QUACK_EVAL_VISION_MODEL` | `gemma4:e4b` (`none` skips the vision section) |
| `QUACK_EVAL_DECISION_MODEL` | `laya`: with `--decision`, the decision model scored |
| `QUACK_EVAL_TURN_SECONDS` | `300`: a question past it is stopped and scored as timed out |
| `QUACK_EVAL_REPEAT` | `1`: past one, each question is asked that many times and the report counts the questions answered the same every time |
| `QUACK_EVAL_OUT` | unset: a path to write the report as JSON |
| `QUACK_EVAL_HISTORY` | unset: a JSONL file to add this run to and compare it against |
| `QUACK_EVAL_DERIVED_LIMIT` | unset: with `--derived`, how many statements to ask about |
| `QUACK_EVAL_WRITER_MODEL` | the chat model: the Ollama model that writes paraphrases for `generate --ollama` |

The defaults are what a developer machine runs; `.github/workflows/eval.yml` names smaller
models for its CPU runner and runs nightly, never gating a pull request.

## The fixture

`fixture/` is a storms-like corpus written for this harness, not the NOAA download
`examples/storms/` uses.

- `documents/` (34 files): a glossary, the EF and Saffir-Simpson scales, storm data
  preparation guidance, tornado safety and damage notation, ten episode narratives each
  carrying a unique `SR-nnnn` report identifier and at least one quotable phrase, four
  forecast office pages, eight decoy documents, `readiness-review.html`,
  `shelter-supply.docx`, `dam-inspection.pdf`, and two documents not in English
  (`sturmschaeden.md`, German; `taifeng-lipei.md`, Chinese, no spaces between words).
- `tables/`: `events.csv` (25 rows), `fatalities.csv` (39 rows, referencing
  `events.event_id`), and `states.csv` (6 rows). `agent_tables/`, loaded only for the
  agent: `offices.csv` (65 forecast offices, a text column wider than the prompt lists) and
  `insurance_claims.csv` (claim amounts as `4.20M` text and dates as text).
- `formats/`: one file per format quack ingests. Hand-written: RTF, EML, MBOX, VTT, SRT, two
  YAML files (a list of records loads as a table, a mapping is chunked), JSON, JSONL, TSV,
  plain text, Python source. Made once with office_oxide, zip, and `DuckDB` and committed:
  XLSX, PPTX, ODT, ODS, Parquet. Fetched once and committed: `yellow-wallpaper.epub`
  (Project Gutenberg #1952, public domain) and the Apache POI sample files `poi-sample.doc`,
  `poi-sample-show.ppt`, and `poi-sample-sheet.xls` (Apache License 2.0, from
  `test-data/` in the POI repository). `formats.json` says what each must become.
- `gold_questions.json`: 32 retrieval questions, each naming its chunk by file name and a
  phrase, tagged `identifier`, `phrase`, `semantic`, or `multilingual`. Decoys (issue #77):
  five identifier questions and two phrase questions are winnable by a decoy document under
  plain BM25 (`survey-site-*.md` and `office-code-list.md` repeat split identifier pieces;
  `emergency-notice.md` and `structural-notice.md` repeat a phrase's words apart), so
  identifier joining and phrase filtering show in their own rows. One question expects no
  result at all (`expect_empty`).
- `expected_ontology.json`: what `quack ontology propose` should propose from `tables/`.
- `agent_questions.json`: 32 questions for the agent (18 follow-ups and shapes included);
  `scale_questions.json`: 6 over the SPC tornado table, scored by `expect_sql`.
- `derived_questions.json`: 64 statements over `tables/` and `agent_tables/` with the
  question worked back from each (see Derived questions); made by `quack-eval generate`,
  five of them (totals of an age column) marked `skip` by hand.
- `vision/`: `posted-sign.jpg`, a picture of a short notice; `records-scan.pdf`, a typed cover
  page and a page that is only that picture; `shelter-memo.docx`, a memo with the picture as a
  figure. No file name holds a word the cases are scored on.

`make eval-scale` downloads the SPC tornado database (every US tornado since 1950, one CSV of
about 8 MB, public domain) once into `target/eval-cache/`.
