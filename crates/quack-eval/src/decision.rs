//! The decision model on quack's own work (`--decision`): the rows `quack
//! classify` labels, scored against answers written by hand, and the
//! same-entity probability `quack graph merges --judge` puts on merge
//! proposals, scored against which names are aliases of one entity.
//!
//! Beside accuracy each part says how far the probabilities can be
//! trusted: the Brier score (the mean squared distance between the
//! probability and the truth; 0 is perfect, 0.25 is a coin), and how many
//! answers the model gave at [`SURE`] or more with how many of those were
//! right, which is the number an automatic decision would stand on.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::quack::{Quack, progress};
use crate::share;

/// The workspace this section builds.
const WORKSPACE: &str = "decision";

/// The probability from which an answer counts as one the model is sure of.
pub(crate) const SURE: f64 = 0.9;

/// `fixture/decision/cases.json`.
#[derive(Debug, Deserialize)]
struct Cases {
    labelling: Vec<LabelCase>,
    /// The ontology the entities' classes come from, in interchange form.
    ontology: Value,
    entities: Vec<Entity>,
}

/// One table to label: `TABLE.csv` holds the rows, `TABLE_gold.csv` the
/// answer for each id, kept out of the table the model reads.
#[derive(Debug, Deserialize)]
struct LabelCase {
    name: String,
    table: String,
    kind: Kind,
    /// What a person would type after `quack classify TABLE`.
    sentence: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    /// A true-or-false question; the gold is `true` or `false`.
    Boolean,
    /// One of several options; the gold is the option.
    Choice,
}

impl Kind {
    /// The question type `quack classify show` reports for it.
    fn question_type(self) -> &'static str {
        match self {
            Self::Boolean => "noul",
            Self::Choice => "choice",
        }
    }
}

/// One real-world entity and every name the fixture gives it: two nodes
/// are the same entity exactly when their names stand in one list.
#[derive(Debug, Deserialize)]
struct Entity {
    class: String,
    names: Vec<String>,
}

/// One answer of the model: whether it was right, and the probability it
/// gave to the answer it chose.
#[derive(Debug, Clone, Copy)]
struct Judged {
    right: bool,
    /// The probability of the chosen answer, when the model gave one.
    chosen: Option<f64>,
    /// The squared distance between the probability and the truth, for a
    /// true-or-false answer.
    squared_error: Option<f64>,
}

/// The numbers of one part.
#[derive(Debug, Default, Serialize)]
pub(crate) struct Tally {
    pub(crate) n: usize,
    pub(crate) correct: usize,
    pub(crate) accuracy: f64,
    /// Mean squared distance between probability and truth; true-or-false
    /// answers only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) brier: Option<f64>,
    /// Answers given at [`SURE`] or more.
    pub(crate) sure: usize,
    pub(crate) sure_correct: usize,
}

impl Tally {
    fn of(judged: &[Judged]) -> Self {
        let correct = judged.iter().filter(|j| j.right).count();
        let sure: Vec<&Judged> = judged
            .iter()
            .filter(|j| j.chosen.is_some_and(|p| p >= SURE))
            .collect();
        let errors: Vec<f64> = judged.iter().filter_map(|j| j.squared_error).collect();
        let brier =
            (!errors.is_empty()).then(|| errors.iter().sum::<f64>() / share(errors.len(), 1));
        Self {
            n: judged.len(),
            correct,
            accuracy: if judged.is_empty() {
                0.0
            } else {
                share(correct, judged.len())
            },
            brier,
            sure: sure.len(),
            sure_correct: sure.iter().filter(|j| j.right).count(),
        }
    }

    fn line(&self) -> String {
        format!(
            "{:>7} {:>9.3} {:>7} {:>11}",
            format!("{}/{}", self.correct, self.n),
            self.accuracy,
            self.brier
                .map_or_else(|| String::from("-"), |b| format!("{b:.3}")),
            format!("{}/{}", self.sure_correct, self.sure),
        )
    }
}

/// One labelled table.
#[derive(Debug, Serialize)]
pub(crate) struct LabelReport {
    pub(crate) name: String,
    kind: Kind,
    /// The question the chat model drafted from the sentence.
    #[serde(skip_serializing_if = "Option::is_none")]
    question: Option<String>,
    #[serde(flatten)]
    pub(crate) tally: Tally,
    /// Whether each row was labelled right, by its id.
    pub(crate) rows: BTreeMap<String, bool>,
    seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

/// The merge proposals of the fixture's entities.
#[derive(Debug, Serialize)]
pub(crate) struct MergeReport {
    /// Alias pairs the fixture holds.
    alias_pairs: usize,
    /// Alias pairs that never became a proposal, so were never judged.
    not_proposed: Vec<String>,
    #[serde(flatten)]
    pub(crate) tally: Tally,
    /// Proposals judged the same at [`SURE`] or more, and how many of
    /// those are aliases: what accepting them unreviewed would have done.
    sure_same: usize,
    sure_same_correct: usize,
    /// Whether each proposal was judged right, by its two labels.
    pub(crate) pairs: BTreeMap<String, bool>,
    seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct DecisionReport {
    pub(crate) model: String,
    pub(crate) labelling: Vec<LabelReport>,
    pub(crate) merges: MergeReport,
}

impl DecisionReport {
    pub(crate) fn print(&self, out: &mut impl Write) -> Result<()> {
        writeln!(out, "\nDecision model ({})", self.model)?;
        writeln!(
            out,
            "{:<22} {:>7} {:>9} {:>7} {:>11}",
            "part", "right", "accuracy", "brier", "sure right"
        )?;
        let failed = |e: &Option<String>| {
            e.as_deref()
                .map_or_else(String::new, |e| format!("  error: {e}"))
        };
        for case in &self.labelling {
            writeln!(
                out,
                "{:<22} {}{}",
                format!("classify {}", case.name),
                case.tally.line(),
                failed(&case.error)
            )?;
        }
        let merges = &self.merges;
        writeln!(
            out,
            "{:<22} {}{}",
            "merge proposals",
            merges.tally.line(),
            failed(&merges.error)
        )?;
        writeln!(
            out,
            "  judged the same at {SURE} or more: {} proposals, {} of them aliases; \
             {} of {} alias pairs were never proposed",
            merges.sure_same,
            merges.sure_same_correct,
            merges.not_proposed.len(),
            merges.alias_pairs,
        )?;
        Ok(())
    }
}

/// Lowercase letters and digits only, so `Winter Storm`, `winter_storm`,
/// and `winter-storm` are one option.
fn folded(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// The name of the first question of `kind` among the questions `quack
/// classify show --format json` printed, and its instructions. The
/// document is searched for the `questions` object wherever it sits.
fn drafted_question(shown: &Value, kind: Kind) -> Option<(String, String)> {
    match shown {
        Value::Object(map) => {
            if let Some(Value::Object(questions)) = map.get("questions") {
                let found = questions.iter().find(|(_, q)| {
                    q.get("type").and_then(Value::as_str) == Some(kind.question_type())
                });
                if let Some((name, question)) = found {
                    let instructions = question
                        .get("instructions")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    return Some((name.clone(), instructions.to_owned()));
                }
            }
            map.values().find_map(|v| drafted_question(v, kind))
        }
        Value::Array(items) => items.iter().find_map(|v| drafted_question(v, kind)),
        _ => None,
    }
}

/// `name` as a quoted SQL identifier.
fn quoted(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// How one row's label compares with its gold answer. `label` is the
/// probability of true for a true-or-false question, the option for a
/// choice; `chosen` the option's probability.
fn judge_row(kind: Kind, gold: &Value, label: &Value, chosen: &Value) -> Option<Judged> {
    let gold = match gold {
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        other => other.to_string(),
    };
    match kind {
        Kind::Boolean => {
            let p = label.as_f64()?;
            let truth = folded(&gold) == "true";
            let said = p >= 0.5;
            let target = if truth { 1.0 } else { 0.0 };
            Some(Judged {
                right: said == truth,
                chosen: Some(if said { p } else { 1.0 - p }),
                squared_error: Some((p - target) * (p - target)),
            })
        }
        Kind::Choice => Some(Judged {
            right: folded(label.as_str()?) == folded(&gold),
            chosen: chosen.as_f64(),
            squared_error: None,
        }),
    }
}

/// Label one table as a person would and score the labels.
fn label(quack: &Quack, dir: &Path, case: &LabelCase) -> Result<(Vec<(String, Judged)>, String)> {
    for file in [
        format!("{}.csv", case.table),
        format!("{}_gold.csv", case.table),
    ] {
        let run = quack.ingest(&dir.join(&file), WORKSPACE)?;
        if !run.ok() {
            bail!("ingesting {file}: {}", run.failure());
        }
    }
    let run = quack.run(&[
        "classify",
        &case.table,
        &case.sentence,
        "-y",
        "-w",
        WORKSPACE,
    ])?;
    if !run.ok() {
        bail!("{}", run.failure());
    }
    let shown: Value = quack.json(&[
        "classify",
        "show",
        &case.table,
        "--format",
        "json",
        "-w",
        WORKSPACE,
    ])?;
    let (question, instructions) = drafted_question(&shown, case.kind).with_context(|| {
        format!(
            "the sentence was drafted into no {} question",
            case.kind.question_type()
        )
    })?;
    // Aliased so the columns sort as written: `-f json` keeps no order.
    let chosen = match case.kind {
        Kind::Boolean => String::from("NULL"),
        Kind::Choice => format!("l.{}", quoted(&format!("{question}_p"))),
    };
    let sql = format!(
        "SELECT CAST(g.id AS VARCHAR) AS a_id, CAST(g.gold AS VARCHAR) AS b_gold, \
         l.{} AS c_label, {chosen} AS d_chosen \
         FROM {} g LEFT JOIN {} l ON l.id = g.id ORDER BY g.id",
        quoted(&question),
        quoted(&format!("{}_gold", case.table)),
        quoted(&format!("{}_labels", case.table)),
    );
    let mut judged = Vec::new();
    for row in quack.query(&sql, WORKSPACE)? {
        let [id, gold, label, chosen] = row.as_slice() else {
            bail!("the labels query returned {} columns, not 4", row.len());
        };
        let id = id.as_str().unwrap_or_default().to_owned();
        // A row the model left unlabelled is a wrong answer, not a gap.
        let row = judge_row(case.kind, gold, label, chosen).unwrap_or(Judged {
            right: false,
            chosen: None,
            squared_error: None,
        });
        judged.push((id, row));
    }
    Ok((judged, instructions))
}

/// One proposal of `quack graph merges --format json`.
#[derive(Debug, Deserialize)]
struct Proposal {
    keep: Labelled,
    drop: Labelled,
    same_entity: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct Labelled {
    label: String,
}

#[derive(Debug, Deserialize)]
struct Merges {
    merges: Vec<Proposal>,
}

/// `a` and `b` in one order, whichever way a proposal folds them.
fn pair(a: &str, b: &str) -> String {
    if a <= b {
        format!("{a} | {b}")
    } else {
        format!("{b} | {a}")
    }
}

/// Every pair of names that stand for one entity.
fn aliases(entities: &[Entity]) -> BTreeSet<String> {
    let mut pairs = BTreeSet::new();
    for entity in entities {
        for (at, name) in entity.names.iter().enumerate() {
            for other in entity.names.iter().skip(at.saturating_add(1)) {
                pairs.insert(pair(name, other));
            }
        }
    }
    pairs
}

/// What judging the proposals came to.
struct MergeOutcome {
    judged: Vec<(String, Judged)>,
    sure_same: usize,
    sure_same_correct: usize,
    not_proposed: Vec<String>,
}

/// Assert every name as a node, let resolution propose merges, have the
/// decision model judge them, and score each proposal: the same entity
/// exactly when both names stand in one of the fixture's lists.
fn merges(
    quack: &Quack,
    cases: &Cases,
    aliases: &BTreeSet<String>,
    scratch: &Path,
) -> Result<MergeOutcome> {
    let ontology = scratch.join("decision-ontology.json");
    std::fs::write(&ontology, serde_json::to_string(&cases.ontology)?)?;
    let ontology = ontology.to_str().context("the scratch path is not UTF-8")?;
    let must = |args: &[&str]| -> Result<()> {
        let run = quack.run(args)?;
        if run.ok() {
            Ok(())
        } else {
            bail!("quack {}: {}", args.join(" "), run.failure())
        }
    };
    must(&["ontology", "import", ontology, "-w", WORKSPACE])?;
    for entity in &cases.entities {
        for name in &entity.names {
            must(&[
                "graph",
                "add",
                "node",
                name,
                "--class",
                &entity.class,
                "-w",
                WORKSPACE,
            ])?;
        }
    }
    // No table is mapped, so this only embeds the labels and proposes.
    must(&[
        "graph", "extract", "--source", "tables", "-y", "-w", WORKSPACE,
    ])?;
    let listed: Merges = quack.json(&[
        "graph", "merges", "--judge", "--format", "json", "-w", WORKSPACE,
    ])?;
    let mut outcome = MergeOutcome {
        judged: Vec::new(),
        sure_same: 0,
        sure_same_correct: 0,
        not_proposed: Vec::new(),
    };
    let mut proposed = BTreeSet::new();
    for proposal in &listed.merges {
        let name = pair(&proposal.keep.label, &proposal.drop.label);
        let truth = aliases.contains(&name);
        proposed.insert(name.clone());
        let Some(p) = proposal.same_entity else {
            continue;
        };
        let said = p >= 0.5;
        if p >= SURE {
            outcome.sure_same = outcome.sure_same.saturating_add(1);
            if truth {
                outcome.sure_same_correct = outcome.sure_same_correct.saturating_add(1);
            }
        }
        let target = if truth { 1.0 } else { 0.0 };
        outcome.judged.push((
            name,
            Judged {
                right: said == truth,
                chosen: Some(if said { p } else { 1.0 - p }),
                squared_error: Some((p - target) * (p - target)),
            },
        ));
    }
    outcome.not_proposed = aliases.difference(&proposed).cloned().collect::<Vec<_>>();
    Ok(outcome)
}

/// Run the section. A part that cannot run (the model is not pulled, the
/// sentence drafts no usable question) is reported with its error and
/// scores nothing; the run goes on.
pub(crate) fn evaluate(
    quack: &Quack,
    fixture: &Path,
    scratch: &Path,
    model: &str,
) -> Result<DecisionReport> {
    let dir = fixture.join("decision");
    let path = dir.join("cases.json");
    let cases: Cases = serde_json::from_str(
        &std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?,
    )
    .with_context(|| format!("parsing {}", path.display()))?;
    progress(&format!(
        "\nLabelling {} tables and judging merge proposals with {model}...",
        cases.labelling.len()
    ));
    quack.create_workspace(WORKSPACE)?;
    let mut labelling = Vec::with_capacity(cases.labelling.len());
    for case in &cases.labelling {
        let started = std::time::Instant::now();
        let (judged, question, error) = match label(quack, &dir, case) {
            Ok((judged, question)) => (judged, Some(question), None),
            Err(e) => (Vec::new(), None, Some(format!("{e:#}"))),
        };
        let rows: Vec<Judged> = judged.iter().map(|(_, j)| *j).collect();
        let tally = Tally::of(&rows);
        let seconds = started.elapsed().as_secs_f64();
        progress(&format!(
            "  {seconds:>5.1}s  classify {:<12} {}/{} right{}",
            case.name,
            tally.correct,
            tally.n,
            error.as_deref().map_or(String::new(), |e| format!(": {e}")),
        ));
        labelling.push(LabelReport {
            name: case.name.clone(),
            kind: case.kind,
            question,
            tally,
            rows: judged.into_iter().map(|(id, j)| (id, j.right)).collect(),
            seconds,
            error,
        });
    }
    let started = std::time::Instant::now();
    let aliases = aliases(&cases.entities);
    let (outcome, error) = match merges(quack, &cases, &aliases, scratch) {
        Ok(outcome) => (outcome, None),
        Err(e) => (
            MergeOutcome {
                judged: Vec::new(),
                sure_same: 0,
                sure_same_correct: 0,
                not_proposed: Vec::new(),
            },
            Some(format!("{e:#}")),
        ),
    };
    let rows: Vec<Judged> = outcome.judged.iter().map(|(_, j)| *j).collect();
    let tally = Tally::of(&rows);
    let seconds = started.elapsed().as_secs_f64();
    progress(&format!(
        "  {seconds:>5.1}s  merge proposals       {}/{} right{}",
        tally.correct,
        tally.n,
        error.as_deref().map_or(String::new(), |e| format!(": {e}")),
    ));
    Ok(DecisionReport {
        model: model.to_owned(),
        labelling,
        merges: MergeReport {
            alias_pairs: aliases.len(),
            not_proposed: outcome.not_proposed,
            tally,
            sure_same: outcome.sure_same,
            sure_same_correct: outcome.sure_same_correct,
            pairs: outcome
                .judged
                .into_iter()
                .map(|(name, j)| (name, j.right))
                .collect(),
            seconds,
            error,
        },
    })
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests fail by panicking")]

    use serde_json::json;

    use super::*;

    #[test]
    fn a_true_or_false_label_is_right_on_its_side_of_a_half() {
        let row = judge_row(Kind::Boolean, &json!("true"), &json!(0.8), &Value::Null).unwrap();
        assert!(row.right);
        assert!((row.squared_error.unwrap() - 0.04).abs() < 1e-9);
        let row = judge_row(Kind::Boolean, &json!("false"), &json!(0.95), &Value::Null).unwrap();
        assert!(!row.right);
        assert!(row.chosen.unwrap() >= SURE, "wrong and sure of it");
        assert!(judge_row(Kind::Boolean, &json!("true"), &Value::Null, &Value::Null).is_none());
    }

    #[test]
    fn a_choice_matches_whatever_its_spelling() {
        let row = judge_row(
            Kind::Choice,
            &json!("winter storm"),
            &json!("Winter_Storm"),
            &json!(0.7),
        )
        .unwrap();
        assert!(row.right);
        assert_eq!(row.chosen, Some(0.7));
        let row = judge_row(
            Kind::Choice,
            &json!("flood"),
            &json!("tornado"),
            &json!(0.6),
        )
        .unwrap();
        assert!(!row.right);
    }

    #[test]
    fn the_tally_counts_the_sure_answers_apart() {
        let judged = [
            Judged {
                right: true,
                chosen: Some(0.95),
                squared_error: Some(0.0025),
            },
            Judged {
                right: false,
                chosen: Some(0.92),
                squared_error: Some(0.8464),
            },
            Judged {
                right: true,
                chosen: Some(0.6),
                squared_error: Some(0.16),
            },
            Judged {
                right: false,
                chosen: None,
                squared_error: None,
            },
        ];
        let tally = Tally::of(&judged);
        assert_eq!((tally.n, tally.correct), (4, 2));
        assert_eq!((tally.sure, tally.sure_correct), (2, 1));
        assert!((tally.brier.unwrap() - (0.0025 + 0.8464 + 0.16) / 3.0).abs() < 1e-9);
    }

    #[test]
    fn the_drafted_question_is_found_wherever_the_document_keeps_it() {
        let shown = json!({ "draft": { "set": { "questions": {
            "topic": { "type": "choice", "instructions": "Which topic?" },
            "injured": { "type": "noul", "instructions": "Was anyone hurt?" },
        } } } });
        assert_eq!(
            drafted_question(&shown, Kind::Boolean),
            Some(("injured".to_owned(), "Was anyone hurt?".to_owned()))
        );
        assert_eq!(
            drafted_question(&json!({ "draft": null }), Kind::Choice),
            None
        );
    }

    #[test]
    fn the_fixture_parses_and_every_gold_file_matches_its_table() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixture/decision");
        let cases: Cases =
            serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json")).unwrap())
                .unwrap();
        for case in &cases.labelling {
            let lines = |file: String| {
                std::fs::read_to_string(dir.join(file))
                    .unwrap()
                    .lines()
                    .count()
            };
            assert_eq!(
                lines(format!("{}.csv", case.table)),
                lines(format!("{}_gold.csv", case.table)),
                "{}",
                case.table
            );
        }
        let names: Vec<&String> = cases.entities.iter().flat_map(|e| &e.names).collect();
        let distinct: BTreeSet<&String> = names.iter().copied().collect();
        assert_eq!(names.len(), distinct.len(), "a name stands for one entity");
        assert_eq!(pair("b", "a"), pair("a", "b"));
    }
}
