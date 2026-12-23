//! The record of runs over time. One run is a sample; a line per run in a
//! JSONL file (`--history FILE`, `QUACK_EVAL_HISTORY`) is what turns the
//! samples into a trend: each line names the commit, the binary, and the
//! models, and holds every headline number and whether each case passed.
//!
//! A run is compared only with earlier runs on the same models, since a
//! different model is a different experiment. The comparison names every
//! case that changed sides and says how often it passed in the runs before,
//! which is what tells a regression from a case that has always wavered.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};

use crate::agent::AgentReport;
use crate::config::Models;
use crate::quack::{Quack, Run, progress};
use crate::retrieval::Legs;
use crate::vision::{NOTICE_WORDS, VisionCase};
use crate::{Report, share};

/// Earlier comparable runs a changed case's pass rate is counted over.
const LOOK_BACK: usize = 10;
/// Runs `quack-eval history` lists unless told otherwise.
pub(crate) const TREND_RUNS: usize = 20;
/// The longest stretch of a question shown in a comparison.
const QUESTION_SHOWN: usize = 90;

/// What ran: when, which commit of the repository, and which binary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct RunInfo {
    /// When the run started, UTC.
    pub(crate) at: String,
    /// The commit the working tree is on, `-dirty` appended when it holds
    /// uncommitted changes; `None` outside a checkout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) branch: Option<String>,
    /// The first line `quack --version` printed.
    pub(crate) quack: String,
}

impl RunInfo {
    /// Read the commit from the Actions environment or from git, and the
    /// version from the binary itself.
    pub(crate) fn gather(quack: &Quack) -> Self {
        let env = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let commit = env("GITHUB_SHA").or_else(|| {
            let head = git(&["rev-parse", "HEAD"])?;
            let dirty = git(&["status", "--porcelain"]).is_some_and(|s| !s.is_empty());
            Some(if dirty { format!("{head}-dirty") } else { head })
        });
        let version = quack.run(&["--version"]).ok().filter(Run::ok).map_or_else(
            || String::from("unknown"),
            |run| {
                run.stdout
                    .lines()
                    .next()
                    .unwrap_or_default()
                    .trim()
                    .to_owned()
            },
        );
        Self {
            at: Timestamp::now().strftime("%Y-%m-%dT%H:%M:%SZ").to_string(),
            commit,
            branch: env("GITHUB_REF_NAME").or_else(|| git(&["rev-parse", "--abbrev-ref", "HEAD"])),
            quack: version,
        }
    }

    /// `e22b6d6, 2026-12-18T11:15:19Z`.
    fn label(&self) -> String {
        let commit = self
            .commit
            .as_deref()
            .map_or_else(|| String::from("no commit"), short);
        format!("{commit}, {}", self.at)
    }
}

/// The first seven characters of a commit id, keeping a `-dirty` mark.
fn short(commit: &str) -> String {
    let (id, dirty) = commit
        .strip_suffix("-dirty")
        .map_or((commit, ""), |id| (id, "-dirty"));
    format!("{}{dirty}", id.get(..7).unwrap_or(id))
}

/// `part / whole`, 0 when there is nothing to take a share of.
fn rate(part: usize, whole: usize) -> f64 {
    share(part, whole.max(1))
}

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// The models as two runs must share them to be compared: not the URL, the
/// timeout, or the repeat count, which change no answer's meaning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ModelsKey {
    chat: String,
    embedding: String,
    dimension: u32,
    #[serde(default)]
    vision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decision: Option<String>,
}

impl ModelsKey {
    fn of(models: &Models) -> Self {
        Self {
            chat: models.chat.clone(),
            embedding: models.embedding.clone(),
            dimension: models.dimension,
            vision: models.vision.clone(),
            decision: models.decision.clone(),
        }
    }
}

/// One run's line in the history file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Record {
    pub(crate) run: RunInfo,
    /// `None` for an offline run.
    #[serde(default)]
    models: Option<ModelsKey>,
    /// Every headline number by name (`agent.correct`,
    /// `retrieval.hybrid.mrr`), each between 0 and 1.
    scores: BTreeMap<String, f64>,
    /// Whether each case passed, by section and then by the case's name.
    cases: BTreeMap<String, BTreeMap<String, bool>>,
}

impl Record {
    pub(crate) fn of(report: &Report) -> Self {
        let mut record = Self {
            run: report.run.clone(),
            models: report.models.as_ref().map(ModelsKey::of),
            scores: BTreeMap::new(),
            cases: BTreeMap::new(),
        };
        record.score("formats.ok", rate(report.formats.ok, report.formats.n));
        record.section(
            "formats",
            report.formats.cases.iter().map(|c| (c.file.clone(), c.ok)),
        );
        record.legs("retrieval", &report.retrieval.all);
        for (kind, legs) in &report.retrieval.by_kind {
            record.legs(&format!("retrieval[{kind}]"), legs);
        }
        for (name, pr) in [
            ("classes", &report.induction.classes),
            ("properties", &report.induction.properties),
            ("relations", &report.induction.relations),
        ] {
            record.score(&format!("induction.{name}.precision"), pr.precision);
            record.score(&format!("induction.{name}.recall"), pr.recall);
        }
        if let Some(agent) = &report.agent {
            record.agent("agent", agent);
        }
        if let Some(scale) = &report.scale {
            record.agent("scale", &scale.agent);
        }
        if let Some(derived) = &report.derived {
            record.agent("derived", &derived.literal);
            if let Some(paraphrased) = &derived.paraphrased {
                record.agent("paraphrased", paraphrased);
            }
        }
        if let Some(decision) = &report.decision {
            for case in &decision.labelling {
                let name = format!("decision.classify[{}]", case.name);
                record.score(&format!("{name}.accuracy"), case.tally.accuracy);
                record.section(&name, case.rows.iter().map(|(id, ok)| (id.clone(), *ok)));
            }
            record.score("decision.merges.accuracy", decision.merges.tally.accuracy);
            record.section(
                "decision.merges",
                decision
                    .merges
                    .pairs
                    .iter()
                    .map(|(pair, ok)| (pair.clone(), *ok)),
            );
        }
        if let Some(vision) = &report.vision {
            let read = |c: &VisionCase| c.found.len() == NOTICE_WORDS.len();
            let n = vision.cases.iter().filter(|c| read(c)).count();
            record.score("vision.read", rate(n, vision.cases.len()));
            record.section(
                "vision",
                vision.cases.iter().map(|c| (c.name.clone(), read(c))),
            );
        }
        record
    }

    fn score(&mut self, name: &str, value: f64) {
        self.scores.insert(name.to_owned(), value);
    }

    fn section(&mut self, name: &str, cases: impl Iterator<Item = (String, bool)>) {
        self.cases.insert(name.to_owned(), cases.collect());
    }

    fn legs(&mut self, prefix: &str, legs: &Legs) {
        let similar = legs.similar.as_ref().map(|m| ("similar", m));
        let named = [("keyword", &legs.keyword), ("hybrid", &legs.hybrid)];
        for (name, m) in named.into_iter().chain(similar) {
            self.score(&format!("{prefix}.{name}.recall_at_1"), m.recall_at_1);
            self.score(&format!("{prefix}.{name}.recall_at_5"), m.recall_at_5);
            self.score(&format!("{prefix}.{name}.mrr"), m.mrr);
        }
    }

    fn agent(&mut self, section: &str, agent: &AgentReport) {
        let all = &agent.all;
        self.score(&format!("{section}.correct"), rate(all.correct, all.n));
        for (name, part, whole) in [
            ("right_tool", all.right_tool, all.tooled),
            ("cited", all.cited, all.citing),
            ("same_answer", all.consistent, all.repeated),
        ] {
            if whole > 0 {
                self.score(&format!("{section}.{name}"), rate(part, whole));
            }
        }
        for (kind, tally) in &agent.by_kind {
            self.score(
                &format!("{section}[{kind}].correct"),
                rate(tally.correct, tally.n),
            );
        }
        self.section(
            section,
            agent.cases.iter().map(|c| (c.question.clone(), c.correct)),
        );
    }

    /// Passed and asked, over every section's cases.
    fn passed(&self, section: &str) -> Option<(usize, usize)> {
        let cases = self.cases.get(section)?;
        Some((cases.values().filter(|ok| **ok).count(), cases.len()))
    }
}

/// The history file's runs, oldest first.
#[derive(Debug, Default)]
pub(crate) struct History {
    records: Vec<Record>,
}

impl History {
    /// Read `path`; a file that does not exist yet is an empty history. A
    /// line that does not parse is skipped with a note, so one bad line
    /// (a run killed mid-write, an older layout) never loses the rest.
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        let mut records = Vec::new();
        for (n, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            match serde_json::from_str(line) {
                Ok(record) => records.push(record),
                Err(e) => progress(&format!(
                    "{}: skipping line {}: {e}",
                    path.display(),
                    n.saturating_add(1)
                )),
            }
        }
        Ok(Self { records })
    }

    /// Add `record` as the file's last line.
    pub(crate) fn append(path: &Path, record: &Record) -> Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("opening {}", path.display()))?;
        writeln!(file, "{}", serde_json::to_string(record)?)
            .with_context(|| format!("writing {}", path.display()))
    }

    /// The runs on the same models as `like`, oldest first.
    fn comparable(&self, like: Option<&ModelsKey>) -> Vec<&Record> {
        self.records
            .iter()
            .filter(|r| r.models.as_ref() == like)
            .collect()
    }

    /// Say how `now` differs from the newest earlier run on its models:
    /// the cases that changed sides, each with how often it passed in the
    /// runs before, then the numbers that moved.
    pub(crate) fn compare(&self, now: &Record, out: &mut impl Write) -> Result<()> {
        let earlier = self.comparable(now.models.as_ref());
        let Some(last) = earlier.last() else {
            writeln!(
                out,
                "\nNo earlier run on these models in the history: this one is the baseline."
            )?;
            return Ok(());
        };
        writeln!(
            out,
            "\nAgainst the last run on these models ({}; {} in the history)",
            last.run.label(),
            match earlier.len() {
                1 => String::from("the only one"),
                n => format!("one of {n}"),
            }
        )?;
        let recent: Vec<&Record> = earlier.iter().rev().take(LOOK_BACK).copied().collect();
        let mut quiet = true;
        for (section, cases) in &now.cases {
            let Some(before) = last.cases.get(section) else {
                writeln!(out, "  {section}: not in that run ({} cases)", cases.len())?;
                quiet = false;
                continue;
            };
            let changes = Changes::between(before, cases);
            if changes.is_empty() {
                continue;
            }
            quiet = false;
            let count = |record: &Record| {
                record
                    .passed(section)
                    .map_or_else(String::new, |(ok, n)| format!("{ok}/{n}"))
            };
            writeln!(out, "  {section}: {} -> {}", count(last), count(now))?;
            for (heading, names) in [
                ("now wrong", &changes.now_wrong),
                ("now right", &changes.now_right),
            ] {
                for name in names {
                    writeln!(
                        out,
                        "    {heading}: {} ({})",
                        excerpt(name),
                        pass_rate(&recent, section, name)
                    )?;
                }
            }
            if changes.added > 0 || changes.removed > 0 {
                writeln!(
                    out,
                    "    {} new, {} no longer asked",
                    changes.added, changes.removed
                )?;
            }
        }
        for section in last.cases.keys().filter(|s| !now.cases.contains_key(*s)) {
            writeln!(out, "  {section}: not in this run")?;
            quiet = false;
        }
        let names: BTreeSet<&String> = now.scores.keys().chain(last.scores.keys()).collect();
        for name in names {
            // The per-case sections are told above, case by case.
            let section = name.split(['.', '[']).next().unwrap_or(name);
            if now.cases.contains_key(section) && last.cases.contains_key(section) {
                continue;
            }
            if let (Some(a), Some(b)) = (last.scores.get(name), now.scores.get(name))
                && (a - b).abs() > 5e-4
            {
                writeln!(out, "  {name}: {a:.3} -> {b:.3}")?;
                quiet = false;
            }
        }
        if quiet {
            writeln!(out, "  nothing changed")?;
        }
        Ok(())
    }

    /// The last `runs` runs on the newest run's models, one line each, with
    /// the passed counts of every section that has cases.
    pub(crate) fn trend(&self, runs: usize, out: &mut impl Write) -> Result<()> {
        let Some(newest) = self.records.last() else {
            writeln!(out, "The history holds no runs.")?;
            return Ok(());
        };
        let all = self.comparable(newest.models.as_ref());
        let shown: Vec<&Record> = all
            .iter()
            .skip(all.len().saturating_sub(runs))
            .copied()
            .collect();
        let sections: BTreeSet<&String> = shown.iter().flat_map(|r| r.cases.keys()).collect();
        match &newest.models {
            Some(m) => writeln!(
                out,
                "Chat {}, embeddings {}, vision {} ({} of {} runs)",
                m.chat,
                m.embedding,
                m.vision.as_deref().unwrap_or("none"),
                shown.len(),
                all.len()
            )?,
            None => writeln!(out, "Offline ({} of {} runs)", shown.len(), all.len())?,
        }
        write!(out, "{:<20} {:<14}", "run", "commit")?;
        for section in &sections {
            write!(out, " {section:>11}")?;
        }
        writeln!(out)?;
        for record in shown {
            write!(
                out,
                "{:<20} {:<14}",
                record.run.at,
                record
                    .run
                    .commit
                    .as_deref()
                    .map_or_else(|| String::from("-"), short)
            )?;
            for section in &sections {
                let cell = record
                    .passed(section)
                    .map_or_else(|| String::from("-"), |(ok, n)| format!("{ok}/{n}"));
                write!(out, " {cell:>11}")?;
            }
            writeln!(out)?;
        }
        Ok(())
    }
}

/// How one section's cases differ between two runs.
#[derive(Debug, Default, PartialEq, Eq)]
struct Changes {
    now_wrong: Vec<String>,
    now_right: Vec<String>,
    added: usize,
    removed: usize,
}

impl Changes {
    fn between(before: &BTreeMap<String, bool>, now: &BTreeMap<String, bool>) -> Self {
        let mut changes = Self::default();
        for (name, ok) in now {
            match (before.get(name), ok) {
                (Some(true), false) => changes.now_wrong.push(name.clone()),
                (Some(false), true) => changes.now_right.push(name.clone()),
                (Some(_), _) => {}
                (None, _) => changes.added = changes.added.saturating_add(1),
            }
        }
        changes.removed = before.keys().filter(|k| !now.contains_key(*k)).count();
        changes
    }

    fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// `right in 9 of the 10 runs before`: what tells a regression from a case
/// that wavers.
fn pass_rate(recent: &[&Record], section: &str, name: &str) -> String {
    let asked: Vec<bool> = recent
        .iter()
        .filter_map(|r| r.cases.get(section)?.get(name).copied())
        .collect();
    let right = asked.iter().filter(|ok| **ok).count();
    match asked.len() {
        1 => String::from("one run before"),
        n => format!("right in {right} of the {n} runs before"),
    }
}

fn excerpt(text: &str) -> String {
    if text.chars().count() <= QUESTION_SHOWN {
        return text.to_owned();
    }
    let mut cut: String = text.chars().take(QUESTION_SHOWN).collect();
    cut.push_str("...");
    cut
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(at: &str, chat: Option<&str>, agent: &[(&str, bool)]) -> Record {
        Record {
            run: RunInfo {
                at: at.to_owned(),
                commit: Some(String::from("0123456789abcdef")),
                branch: None,
                quack: String::from("quack 1"),
            },
            models: chat.map(|chat| ModelsKey {
                chat: chat.to_owned(),
                embedding: String::from("e"),
                dimension: 8,
                vision: None,
                decision: None,
            }),
            scores: BTreeMap::from([(String::from("retrieval.hybrid.mrr"), 0.5)]),
            cases: BTreeMap::from([(
                String::from("agent"),
                agent.iter().map(|(q, ok)| ((*q).to_owned(), *ok)).collect(),
            )]),
        }
    }

    fn compared(history: &History, now: &Record) -> String {
        let mut out = Vec::new();
        assert!(history.compare(now, &mut out).is_ok());
        String::from_utf8_lossy(&out).into_owned()
    }

    #[test]
    fn a_first_run_is_the_baseline() {
        let text = compared(&History::default(), &record("t1", Some("m"), &[]));
        assert!(text.contains("baseline"), "{text}");
    }

    #[test]
    fn a_run_is_compared_only_with_runs_on_its_models() {
        let history = History {
            records: vec![record("t1", Some("other"), &[("q", true)])],
        };
        let text = compared(&history, &record("t2", Some("m"), &[("q", false)]));
        assert!(text.contains("baseline"), "{text}");
    }

    #[test]
    fn changed_cases_are_named_with_their_pass_rate() {
        let history = History {
            records: vec![
                record(
                    "t1",
                    Some("m"),
                    &[("a", true), ("b", false), ("gone", true)],
                ),
                record(
                    "t2",
                    Some("m"),
                    &[("a", true), ("b", false), ("gone", true)],
                ),
            ],
        };
        let mut now = record("t3", Some("m"), &[("a", false), ("b", true), ("new", true)]);
        now.scores
            .insert(String::from("retrieval.hybrid.mrr"), 0.75);
        let text = compared(&history, &now);
        assert!(text.contains("0123456, t2; one of 2 in"), "{text}");
        assert!(text.contains("agent: 2/3 -> 2/3"), "{text}");
        assert!(
            text.contains("now wrong: a (right in 2 of the 2 runs before)"),
            "{text}"
        );
        assert!(
            text.contains("now right: b (right in 0 of the 2 runs before)"),
            "{text}"
        );
        assert!(text.contains("1 new, 1 no longer asked"), "{text}");
        assert!(
            text.contains("retrieval.hybrid.mrr: 0.500 -> 0.750"),
            "{text}"
        );
    }

    #[test]
    fn an_unchanged_run_says_so() {
        let history = History {
            records: vec![record("t1", None, &[("a", true)])],
        };
        let text = compared(&history, &record("t2", None, &[("a", true)]));
        assert!(text.contains("nothing changed"), "{text}");
    }

    #[test]
    #[expect(clippy::unwrap_used, reason = "a test fails on an I/O error")]
    fn the_file_round_trips_and_skips_a_bad_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("history.jsonl");
        assert!(History::load(&path).unwrap().records.is_empty());
        History::append(&path, &record("t1", Some("m"), &[("a", true)])).unwrap();
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"not json\n")
            .unwrap();
        History::append(&path, &record("t2", Some("m"), &[("a", false)])).unwrap();
        let history = History::load(&path).unwrap();
        assert_eq!(history.records.len(), 2);
        let mut out = Vec::new();
        history.trend(TREND_RUNS, &mut out).unwrap();
        let text = String::from_utf8_lossy(&out).into_owned();
        assert!(text.contains("2 of 2 runs"), "{text}");
        assert!(text.contains("1/1"), "{text}");
        assert!(text.contains("0/1"), "{text}");
    }

    #[test]
    fn a_dirty_commit_keeps_its_mark() {
        assert_eq!(short("0123456789abcdef"), "0123456");
        assert_eq!(short("0123456789abcdef-dirty"), "0123456-dirty");
    }
}
