//! The decision model's opinion of each pending merge proposal (issue #709):
//! one true-or-false question, "do these two entries name the same entity",
//! whose probability is recorded on the proposal. It is advice for the
//! reviewer: the review queue sorts by it and shows it, and nothing merges
//! or is kept apart because of it.

use std::time::Instant;

use futures::StreamExt;

use super::Node;
use super::resolve::{self, MergeProposal};
use crate::error::{Error, Result};
use crate::ids::MergeId;
use crate::llm::decision::{
    Answer, DecisionModel, Instructions, NoulCriteria, Question, QuestionName, Questions,
    RowOutcome, State,
};
use crate::progress::{ChunkDone, RunControl};
use crate::storage::workspace::WorkspaceDb;
use crate::storage::writer::Writer;
use crate::text::OneLine;

/// The question's name in the set sent to the model.
const QUESTION: &str = "same_entity";

/// What the model is asked about each pair.
const INSTRUCTIONS: &str = "The text describes two entries of a knowledge graph, `first` and \
     `second`. Do the two entries name the same real-world entity?";

/// What a judging pass did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, utoipa::ToSchema)]
pub struct Judging {
    /// Proposals that now carry the model's probability.
    pub judged: u32,
    /// Proposals whose text the model refused; they stay unjudged.
    pub unfit: u32,
}

/// The one-question set every pair is asked.
fn questions() -> Result<Questions> {
    let invalid = |e: &dyn std::fmt::Display| Error::Llm(format!("the merge question: {e}"));
    let name = QuestionName::try_from(QUESTION.to_owned()).map_err(|e| invalid(&e))?;
    let instructions = Instructions::try_from(INSTRUCTIONS.to_owned()).map_err(|e| invalid(&e))?;
    let question = Question::Noul {
        instructions,
        criteria: Some(NoulCriteria {
            yes: Some(
                "One entity under two spellings, an abbreviation and its long form, or a name \
                 and its alias."
                    .to_owned(),
            ),
            no: Some(
                "Two different entities, however alike their names: a parent and its \
                 subsidiary, two people sharing a surname, two places."
                    .to_owned(),
            ),
        }),
    };
    Questions::new(vec![(name, question)]).map_err(|e| invalid(&e))
}

/// One entry as the model reads it: label, class, then its properties.
fn entry(node: &Node) -> String {
    let mut parts = vec![format!(
        "{} (class {})",
        OneLine(&node.label),
        node.class_id
    )];
    parts.extend(node.properties.iter().map(|(key, value)| {
        let value = match value {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        format!("{}: {}", OneLine(key), OneLine(&value))
    }));
    parts.join("; ")
}

/// The pair of a proposal as the state of one request.
fn state(proposal: &MergeProposal) -> State {
    State::new([
        ("first".to_owned(), Some(entry(&proposal.keep))),
        ("second".to_owned(), Some(entry(&proposal.drop))),
    ])
}

/// The probability in the answer to the one question.
fn probability(outcome: RowOutcome) -> Option<f64> {
    let RowOutcome::Answered(answers) = outcome else {
        return None;
    };
    answers.iter().find_map(|(_, answer)| match answer {
        Answer::Noul { probability } => Some(*probability),
        Answer::Choice { .. } | Answer::Score { .. } => None,
    })
}

/// Record `probability` on a proposal that is still pending.
fn record(db: &WorkspaceDb, id: &MergeId, probability: f64, model: &str) -> Result<()> {
    db.connection().execute(
        "UPDATE _quack_graph_merges SET same_entity = ?, judged_by = ? \
         WHERE id = ? AND status = ?",
        duckdb::params![probability, model, id, resolve::MergeStatus::Pending],
    )?;
    Ok(())
}

/// Ask `model` about every pending proposal it has not judged yet (none, or
/// one another model judged) and record each probability as it arrives, so
/// a cancel or a failure keeps the ones already written. Nothing is merged.
///
/// # Errors
///
/// Returns a model or database error, or [`Error::Cancelled`].
pub async fn judge_pending(
    db: &Writer,
    model: &DecisionModel,
    control: RunControl<'_>,
) -> Result<Judging> {
    let label = model.label().to_owned();
    let by = label.clone();
    let waiting: Vec<MergeProposal> = db
        .run(move |db| {
            Ok(resolve::pending(db)?
                .into_iter()
                .filter(|m| m.judged_by.as_deref() != Some(by.as_str()))
                .collect())
        })
        .await?;
    let mut done = Judging::default();
    if waiting.is_empty() {
        return Ok(done);
    }
    let total = u32::try_from(waiting.len()).unwrap_or(u32::MAX);
    let questions = questions()?;
    let asker = control.or_cancelled(model.asker(&questions)).await?;
    let started = Instant::now();
    let asker = &asker;
    let mut answers = futures::stream::iter(waiting)
        .map(|proposal| async move {
            let asked = Instant::now();
            let outcome = control.or_cancelled(asker.ask(&state(&proposal))).await;
            (proposal.id, outcome, asked.elapsed())
        })
        .buffered(model.concurrency().max(1));
    while let Some((id, outcome, took)) = answers.next().await {
        match probability(outcome?) {
            Some(probability) => {
                let by = label.clone();
                db.run(move |db| record(db, &id, probability, &by)).await?;
                done.judged = done.judged.saturating_add(1);
            }
            None => done.unfit = done.unfit.saturating_add(1),
        }
        (control.progress)(ChunkDone {
            done: done.judged.saturating_add(done.unfit),
            total,
            failed: done.unfit,
            took,
            elapsed: started.elapsed(),
        });
    }
    Ok(done)
}

#[cfg(test)]
mod tests;
