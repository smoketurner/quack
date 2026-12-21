#![expect(clippy::unwrap_used, reason = "tests fail by panicking")]

use std::sync::Arc;

use super::*;
use crate::embedding::Dimension;
use crate::graph::store::{self, NewNode};
use crate::graph::{Properties, Standing};
use crate::ids::ClassId;
use crate::llm::decision::fixture::{model, scoped};
use crate::llm::decision::stub::DecisionStub;

/// A company node with one property.
fn company(db: &WorkspaceDb, label: &str, city: &str) -> String {
    let properties = Properties::from(serde_json::json!({ "city": city }));
    store::upsert_node(
        db,
        &NewNode {
            label: label.to_owned(),
            class_id: ClassId::from("company"),
            properties,
            standing: Standing::Reviewed,
        },
    )
    .unwrap()
    .to_string()
}

/// A pending proposal folding `drop` into `keep`.
fn propose(db: &WorkspaceDb, id: &str, keep: &str, drop: &str, distance: f64) {
    db.connection()
        .execute(
            "INSERT INTO _quack_graph_merges (id, keep_node_id, drop_node_id, distance) \
             VALUES (?, ?, ?, ?)",
            duckdb::params![id, keep, drop, distance],
        )
        .unwrap();
}

/// A workspace with two proposals: `near` is the closer pair by distance,
/// and `far` is the one whose text holds the word the stub answers 0.9 to.
fn workspace() -> Arc<Writer> {
    let db = WorkspaceDb::open_in_memory(Dimension::new(4)).unwrap();
    let acme = company(&db, "Acme Corp", "Leeds");
    let acme_ltd = company(&db, "Acme Ltd", "York");
    let cancel = company(&db, "Cancel Co", "Bath");
    let cancel_inc = company(&db, "Cancel Inc", "Bath");
    propose(&db, "near", &acme, &acme_ltd, 0.01);
    propose(&db, "far", &cancel, &cancel_inc, 0.20);
    Arc::new(Writer::spawn(db).unwrap())
}

async fn pending(db: &Writer) -> Vec<MergeProposal> {
    db.run(resolve::pending).await.unwrap()
}

#[tokio::test]
async fn the_queue_sorts_by_the_probability_once_the_model_was_asked() {
    let stub = DecisionStub::start().await;
    let decision = scoped(model(&stub)).await;
    let db = workspace();
    let before = pending(&db).await;
    assert_eq!(
        before.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
        ["near", "far"],
        "unjudged proposals sort by distance"
    );
    assert_eq!(before.first().unwrap().same_entity_label(), "-");

    let done = scoped(judge_pending(&db, &decision, RunControl::unobserved()))
        .await
        .unwrap();
    assert_eq!(
        done,
        Judging {
            judged: 2,
            unfit: 0
        }
    );

    let after = pending(&db).await;
    assert_eq!(
        after
            .iter()
            .map(|m| (m.id.as_str(), m.same_entity_label()))
            .collect::<Vec<_>>(),
        [("far", "90%".to_owned()), ("near", "10%".to_owned())],
        "the likelier pair leads, whatever the distance"
    );
    assert!(
        after
            .iter()
            .all(|m| m.judged_by.as_deref() == Some(decision.label()))
    );
    assert!(
        after
            .iter()
            .all(|m| m.status == resolve::MergeStatus::Pending),
        "advice only: nothing was merged or rejected"
    );
    // Each entry reaches the model with its class and properties.
    let bodies = stub.bodies().join("\n");
    assert!(
        bodies.contains("Acme Corp (class company); city: Leeds"),
        "{bodies}"
    );
    assert!(
        bodies.contains("Acme Ltd (class company); city: York"),
        "{bodies}"
    );
}

#[tokio::test]
async fn a_second_pass_asks_only_about_what_is_new() {
    let stub = DecisionStub::start().await;
    let decision = scoped(model(&stub)).await;
    let db = workspace();
    scoped(judge_pending(&db, &decision, RunControl::unobserved()))
        .await
        .unwrap();
    let asked = stub.requests();

    let again = scoped(judge_pending(&db, &decision, RunControl::unobserved()))
        .await
        .unwrap();
    assert_eq!(again, Judging::default());
    assert_eq!(stub.requests(), asked, "nothing new, so no request at all");

    db.run(|db| {
        let a = company(db, "Borealis", "Hull");
        let b = company(db, "Borealis Group", "Hull");
        propose(db, "new", &a, &b, 0.05);
        Ok(())
    })
    .await
    .unwrap();
    let third = scoped(judge_pending(&db, &decision, RunControl::unobserved()))
        .await
        .unwrap();
    assert_eq!(third.judged, 1);
}

#[tokio::test]
async fn a_cancelled_pass_stops_before_asking() {
    let stub = DecisionStub::start().await;
    let decision = scoped(model(&stub)).await;
    let db = workspace();
    let cancel = tokio_util::sync::CancellationToken::new();
    cancel.cancel();
    let control = RunControl {
        progress: &|_| {},
        cancel: Some(&cancel),
    };
    let stopped = scoped(judge_pending(&db, &decision, control)).await;
    assert!(matches!(stopped, Err(Error::Cancelled)), "{stopped:?}");
    assert!(pending(&db).await.iter().all(|m| m.same_entity.is_none()));
}
