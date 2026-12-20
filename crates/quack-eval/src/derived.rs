//! Questions derived from statements, not written by hand
//! (`fixture/derived_questions.json`, made by `quack-eval generate`). Each
//! starts from a statement that runs over the fixture's tables, whose rows
//! are the answer, and works back to the question: a literal one written
//! from a template, which names the table, the column, and the value as
//! they are stored, and a paraphrase a model wrote from a plain description
//! of the figure, as a person who has never seen the schema would ask.
//!
//! Both are scored the way a hand-written table question is: one `run_sql`
//! step must have returned the statement's rows. The two are tallied
//! apart, so the gap between them is what phrasing costs.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::agent::{self, AgentCase, AgentReport};
use crate::quack::{Quack, progress};

/// The file under the fixture directory.
const FILE: &str = "derived_questions.json";

/// One statement and the questions worked back from it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Derived {
    /// The literal question. Edit it by hand and the edit is kept: the
    /// generator matches entries by `sql`.
    pub(crate) question: String,
    /// The question as a person would ask it, written by a model and kept
    /// only once the agent answered it with the statement's rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) paraphrase: Option<String>,
    /// Which template made it; the tally groups by this.
    pub(crate) template: String,
    /// What the statement computes, in plain words: what the model that
    /// writes the paraphrase is shown in place of the SQL.
    pub(crate) describes: String,
    /// The statement whose rows are the answer.
    pub(crate) sql: String,
    /// What the prose must hold, when the answer is a value with one
    /// spelling (a name, a whole number under a million).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) expect: Vec<Vec<String>>,
    /// Set by hand to leave a question out of the runs; kept by the
    /// generator, so a question judged silly stays out.
    #[serde(default, skip_serializing_if = "is_false")]
    pub(crate) skip: bool,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde's skip_serializing_if hands the field by reference"
)]
fn is_false(flag: &bool) -> bool {
    !*flag
}

impl Derived {
    fn case(&self, question: &str) -> AgentCase {
        AgentCase {
            question: question.to_owned(),
            kind: self.template.clone(),
            expect: self.expect.clone(),
            tools: vec![String::from("run_sql")],
            expect_sql: Some(self.sql.clone()),
            ..AgentCase::default()
        }
    }

    /// The literal question as a case for the agent.
    pub(crate) fn literal(&self) -> AgentCase {
        self.case(&self.question)
    }

    /// The paraphrase as a case, when there is one.
    pub(crate) fn paraphrased(&self) -> Option<AgentCase> {
        self.paraphrase.as_deref().map(|q| self.case(q))
    }
}

/// The committed questions.
#[derive(Debug, Default)]
pub(crate) struct DerivedFile {
    pub(crate) entries: Vec<Derived>,
}

impl DerivedFile {
    pub(crate) fn path(fixture: &Path) -> PathBuf {
        fixture.join(FILE)
    }

    /// Read the fixture's file; none yet is an empty one.
    pub(crate) fn load(fixture: &Path) -> Result<Self> {
        let path = Self::path(fixture);
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        let entries =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        Ok(Self { entries })
    }

    pub(crate) fn save(&self, fixture: &Path) -> Result<()> {
        let path = Self::path(fixture);
        let mut text = serde_json::to_string_pretty(&self.entries)?;
        text.push('\n');
        std::fs::write(&path, text).with_context(|| format!("writing {}", path.display()))
    }

    /// Take the generator's `candidates` as the file's entries, keeping
    /// what a person or an earlier run added to an entry with the same
    /// statement: an edited question, the paraphrase, `skip`. An entry
    /// whose statement is no longer generated goes.
    pub(crate) fn merge(&mut self, candidates: Vec<Derived>) -> Merge {
        let mut merge = Merge::default();
        let mut entries = Vec::with_capacity(candidates.len());
        for mut candidate in candidates {
            match self.entries.iter().find(|e| e.sql == candidate.sql) {
                Some(kept) => {
                    candidate.question.clone_from(&kept.question);
                    candidate.paraphrase.clone_from(&kept.paraphrase);
                    candidate.skip = kept.skip;
                    merge.kept = merge.kept.saturating_add(1);
                }
                None => merge.added = merge.added.saturating_add(1),
            }
            entries.push(candidate);
        }
        merge.dropped = self
            .entries
            .iter()
            .filter(|e| !entries.iter().any(|n| n.sql == e.sql))
            .count();
        self.entries = entries;
        merge
    }

    /// The entries a run asks: not skipped, and at most `limit` of them
    /// spread evenly over the file, so a short run still touches every
    /// template and asks the same ones each time.
    fn asked(&self, limit: Option<usize>) -> Vec<&Derived> {
        let live: Vec<&Derived> = self.entries.iter().filter(|e| !e.skip).collect();
        let Some(limit) = limit.filter(|limit| *limit < live.len()) else {
            return live;
        };
        (0..limit)
            .filter_map(|i| {
                let at = i.saturating_mul(live.len()).checked_div(limit)?;
                live.get(at).copied()
            })
            .collect()
    }
}

/// What a merge did, for the generator to say.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Merge {
    pub(crate) added: usize,
    pub(crate) kept: usize,
    pub(crate) dropped: usize,
}

/// The agent over the derived questions: the literal ones, and the
/// paraphrases of the same statements when the file holds any.
#[derive(Debug, Serialize)]
pub(crate) struct DerivedReport {
    pub(crate) literal: AgentReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) paraphrased: Option<AgentReport>,
}

impl DerivedReport {
    pub(crate) fn print(&self, out: &mut impl Write, chat: &str) -> Result<()> {
        self.literal.print(
            out,
            &format!(
                "Derived questions, as the tables name things ({} questions, chat model {chat})",
                self.literal.n
            ),
        )?;
        if let Some(paraphrased) = &self.paraphrased {
            paraphrased.print(
                out,
                &format!(
                    "Derived questions, as a person would ask ({} questions, chat model {chat})",
                    paraphrased.n
                ),
            )?;
        }
        Ok(())
    }
}

/// Ask the fixture's derived questions over `workspace`, which holds the
/// fixture's tables. `limit` (`QUACK_EVAL_DERIVED_LIMIT`) caps how many
/// statements are asked about.
pub(crate) fn evaluate(
    quack: &Quack,
    workspace: &str,
    fixture: &Path,
    repeat: u32,
    limit: Option<usize>,
) -> Result<DerivedReport> {
    let file = DerivedFile::load(fixture)?;
    let asked = file.asked(limit);
    progress(&format!(
        "\nDerived questions: {} of {} statements",
        asked.len(),
        file.entries.len()
    ));
    let literal: Vec<AgentCase> = asked.iter().map(|e| e.literal()).collect();
    let paraphrased: Vec<AgentCase> = asked.iter().filter_map(|e| e.paraphrased()).collect();
    Ok(DerivedReport {
        literal: agent::ask_all(quack, workspace, &literal, repeat),
        paraphrased: (!paraphrased.is_empty())
            .then(|| agent::ask_all(quack, workspace, &paraphrased, repeat)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(sql: &str, question: &str) -> Derived {
        Derived {
            question: question.to_owned(),
            paraphrase: None,
            template: String::from("count"),
            describes: String::from("a figure"),
            sql: sql.to_owned(),
            expect: Vec::new(),
            skip: false,
        }
    }

    #[test]
    fn a_merge_keeps_what_was_added_by_hand() {
        let mut file = DerivedFile {
            entries: vec![
                Derived {
                    paraphrase: Some(String::from("asked plainly?")),
                    skip: true,
                    ..entry("SELECT 1", "edited by hand?")
                },
                entry("SELECT 2", "no longer generated?"),
            ],
        };
        let merge = file.merge(vec![
            entry("SELECT 1", "from the template?"),
            entry("SELECT 3", "new?"),
        ]);
        assert_eq!(
            merge,
            Merge {
                added: 1,
                kept: 1,
                dropped: 1
            }
        );
        let first = file.entries.first();
        assert_eq!(first.map(|e| e.question.as_str()), Some("edited by hand?"));
        assert_eq!(
            first.and_then(|e| e.paraphrase.as_deref()),
            Some("asked plainly?")
        );
        assert_eq!(first.map(|e| e.skip), Some(true));
        assert_eq!(file.entries.len(), 2);
    }

    #[test]
    fn a_limit_spreads_over_the_file_and_leaves_out_skipped() {
        let mut entries: Vec<Derived> = (0..10)
            .map(|n| entry(&format!("SELECT {n}"), "q?"))
            .collect();
        if let Some(first) = entries.first_mut() {
            first.skip = true;
        }
        let file = DerivedFile { entries };
        assert_eq!(file.asked(None).len(), 9);
        let asked: Vec<&str> = file.asked(Some(3)).iter().map(|e| e.sql.as_str()).collect();
        assert_eq!(asked, ["SELECT 1", "SELECT 4", "SELECT 7"]);
        assert_eq!(file.asked(Some(50)).len(), 9);
    }

    #[test]
    fn an_entry_becomes_a_case_scored_by_its_statement() {
        let derived = Derived {
            paraphrase: Some(String::from("plainly?")),
            ..entry("SELECT 1", "literally?")
        };
        let literal = derived.literal();
        assert_eq!(literal.question, "literally?");
        assert_eq!(literal.expect_sql.as_deref(), Some("SELECT 1"));
        assert_eq!(literal.kind, "count");
        assert_eq!(
            derived.paraphrased().map(|c| c.question),
            Some(String::from("plainly?"))
        );
    }
}
