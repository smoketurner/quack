//! Reranking hook for retrieval: hybrid search over-fetches candidates,
//! a [`Reranker`] orders them by relevance to the query, and the top `k`
//! go to the model. The hook is a no-op unless `[retrieval].rerank =
//! "reranker"` names a dedicated rerank model (a cross-encoder), which scores
//! each candidate through rig's `Rerank` operation. The chat model never
//! orders retrieval: what is retrieved is decided by scores, not by it.

use rig::operation::RerankRequest;

use crate::error::{Error, Result};
use crate::llm::RerankModel;
use crate::storage::workspace::{ChunkSearchResult, Ranks};

/// One candidate's place in a reranker's answer: its index among the
/// candidates, and the score that put it there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ranked {
    pub index: usize,
    pub score: Option<f64>,
}

impl Ranked {
    /// A place with no score.
    #[must_use]
    pub const fn at(index: usize) -> Self {
        Self { index, score: None }
    }
}

/// Orders retrieval candidates by relevance to a query.
pub enum Reranker {
    /// A dedicated rerank model scores each one. Boxed: rig's model is
    /// far larger than the test order beside it.
    Scored(Box<ScoredReranker>),
    /// A fixed order, named for the step summary.
    #[cfg(test)]
    Fixed {
        name: &'static str,
        rank: fn(&[ChunkSearchResult]) -> Result<Vec<Ranked>>,
    },
}

impl Reranker {
    /// A dedicated rerank model.
    #[must_use]
    pub fn scored(model: RerankModel) -> Self {
        Self::Scored(Box::new(ScoredReranker { model }))
    }

    /// The candidates in relevance order, best first. Candidates left
    /// out keep their fused order behind the ranked ones; indices out of
    /// range or repeated are ignored.
    async fn rank(&self, query: &str, candidates: &[ChunkSearchResult]) -> Result<Vec<Ranked>> {
        match self {
            Self::Scored(reranker) => reranker.rank(query, candidates).await,
            #[cfg(test)]
            Self::Fixed { rank, .. } => rank(candidates),
        }
    }

    /// A short name for the tool step summary (`reranked by reranker`).
    const fn name(&self) -> &'static str {
        match self {
            Self::Scored(_) => "reranker",
            #[cfg(test)]
            Self::Fixed { name, .. } => name,
        }
    }
}

/// Reorder `candidates` with `reranker` and keep the first `top_k`, each
/// carrying its rerank place and score. A failure in the reranker keeps the
/// fused order: retrieval must not fail because ranking did, so the error
/// is logged and the summary says so.
pub async fn apply(
    reranker: &Reranker,
    query: &str,
    candidates: Vec<ChunkSearchResult>,
    top_k: usize,
) -> Reranked {
    if candidates.len() <= 1 {
        let mut results = candidates;
        results.truncate(top_k);
        return Reranked {
            results,
            outcome: RerankOutcome::Skipped,
        };
    }
    match reranker.rank(query, &candidates).await {
        Ok(order) => {
            let mut results = reorder(candidates, &order);
            results.truncate(top_k);
            Reranked {
                results,
                outcome: RerankOutcome::Reranked(reranker.name()),
            }
        }
        Err(e) => {
            tracing::warn!(error = %e, reranker = reranker.name(), "reranking failed; keeping the fused order");
            let mut results = candidates;
            results.truncate(top_k);
            Reranked {
                results,
                outcome: RerankOutcome::Failed(e.to_string()),
            }
        }
    }
}

/// The candidates `apply` kept, in order, and what it did.
#[derive(Debug, Clone)]
pub struct Reranked {
    pub results: Vec<ChunkSearchResult>,
    pub outcome: RerankOutcome,
}

/// What `apply` did, for the tool step summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RerankOutcome {
    /// One candidate or none: nothing to order.
    Skipped,
    Reranked(&'static str),
    Failed(String),
}

impl RerankOutcome {
    /// The outcome as a tool step's summary ends: empty when skipped.
    #[must_use]
    pub fn suffix(&self) -> String {
        match self {
            Self::Skipped => String::new(),
            Self::Reranked(name) => format!(", reranked by {name}"),
            Self::Failed(_) => String::from(", reranking failed"),
        }
    }

    /// The outcome for a person reading a search: what ordered the hits.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Skipped => String::from("not reranked"),
            Self::Reranked(name) => format!("reranked by the {name}"),
            Self::Failed(e) => format!("reranking failed ({e}); the fused order is kept"),
        }
    }
}

/// `candidates` in `order`, each marked with its place and score, then the
/// rest in their original order.
fn reorder(candidates: Vec<ChunkSearchResult>, order: &[Ranked]) -> Vec<ChunkSearchResult> {
    let mut slots: Vec<Option<ChunkSearchResult>> = candidates.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(slots.len());
    for ranked in order {
        if let Some(slot) = slots.get_mut(ranked.index)
            && let Some(mut chunk) = slot.take()
        {
            chunk.ranks.rerank_rank = Some(Ranks::place(out.len()));
            chunk.ranks.rerank_score = ranked.score;
            out.push(chunk);
        }
    }
    out.extend(slots.into_iter().flatten());
    out
}

/// How long one ranking call may take.
pub const RERANK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// A dedicated rerank model: one `/rerank` call scores every candidate
/// against the query, and the order is the scores', best first.
pub struct ScoredReranker {
    model: RerankModel,
}

impl ScoredReranker {
    async fn rank(&self, query: &str, candidates: &[ChunkSearchResult]) -> Result<Vec<Ranked>> {
        let request = RerankRequest {
            query: query.to_owned(),
            documents: candidates.iter().map(|c| c.content.clone()).collect(),
        };
        let mut response = tokio::time::timeout(RERANK_TIMEOUT, self.model.rank(request))
            .await
            .map_err(|_| Error::Llm(String::from("the rerank model did not answer in time")))?
            .map_err(|e| Error::Llm(format!("the rerank model failed: {e}")))?;
        // rig passes the server's order through as it came.
        response
            .results
            .sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
        Ok(response
            .results
            .into_iter()
            .map(|r| Ranked {
                index: r.index,
                score: Some(r.relevance_score),
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::ids::{ChunkId, DocumentId};
    use crate::ingestion::parser::SectionKind;
    use crate::llm::egress::Egress;

    fn hit(n: u32) -> ChunkSearchResult {
        ChunkSearchResult {
            id: ChunkId::from(format!("c{n}")),
            content: format!("passage {n}"),
            document_id: DocumentId::from("d"),
            chunk_index: n,
            filename: String::from("f.md"),
            heading: None,
            page: None,
            score: 1.0,
            kind: SectionKind::Body,
            locator: None,
            ingested_at: jiff::civil::DateTime::constant(2026, 10, 5, 0, 0, 0, 0),
            ranks: Ranks::default(),
        }
    }

    const REVERSE: Reranker = Reranker::Fixed {
        name: "reverse",
        rank: |candidates| Ok((0..candidates.len()).rev().map(Ranked::at).collect()),
    };

    const BROKEN: Reranker = Reranker::Fixed {
        name: "broken",
        rank: |_| Err(Error::Analysis(String::from("boom"))),
    };

    #[tokio::test]
    async fn apply_reorders_and_truncates() {
        let Reranked {
            results: kept,
            outcome,
        } = apply(&REVERSE, "q", vec![hit(1), hit(2), hit(3)], 2).await;
        assert_eq!(outcome, RerankOutcome::Reranked("reverse"));
        let ids: Vec<&str> = kept.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, ["c3", "c2"]);
        let places: Vec<Option<u32>> = kept.iter().map(|c| c.ranks.rerank_rank).collect();
        assert_eq!(places, [Some(1), Some(2)]);
        assert!(kept.iter().all(|c| c.ranks.rerank_score.is_none()));
    }

    #[tokio::test]
    async fn apply_keeps_the_fused_order_when_the_reranker_fails_or_has_one_candidate() {
        let Reranked {
            results: kept,
            outcome,
        } = apply(&BROKEN, "q", vec![hit(1), hit(2)], 5).await;
        assert!(matches!(outcome, RerankOutcome::Failed(ref m) if m.contains("boom")));
        assert_eq!(kept.len(), 2);
        assert_eq!(kept.first().map(|c| c.id.as_str()), Some("c1"));
        assert!(kept.iter().all(|c| c.ranks.rerank_rank.is_none()));
        assert_eq!(
            outcome.describe(),
            "reranking failed (analysis error: boom); the fused order is kept"
        );
        assert_eq!(outcome.suffix(), ", reranking failed");
        let Reranked {
            results: kept,
            outcome,
        } = apply(&REVERSE, "q", vec![hit(1)], 5).await;
        assert_eq!(outcome, RerankOutcome::Skipped);
        assert_eq!(kept.len(), 1);
        let Reranked {
            results: kept,
            outcome,
        } = apply(&REVERSE, "q", Vec::new(), 5).await;
        assert_eq!(outcome, RerankOutcome::Skipped);
        assert!(kept.is_empty());
    }

    /// A server that answers one request with `reply` and hands back the
    /// request it read, lowercased head and body.
    #[expect(clippy::unwrap_used, reason = "test")]
    async fn answer_once(reply: &'static str) -> (String, tokio::task::JoinHandle<String>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let seen = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut read = Vec::new();
            let mut buf = [0_u8; 4096];
            while let Ok(n) = stream.read(&mut buf).await {
                read.extend_from_slice(buf.get(..n).unwrap_or_default());
                let text = String::from_utf8_lossy(&read).to_string();
                if n == 0 || text.ends_with('}') {
                    break;
                }
            }
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()
            );
            drop(stream.write_all(response.as_bytes()).await);
            String::from_utf8_lossy(&read).to_ascii_lowercase()
        });
        (base, seen)
    }

    #[tokio::test]
    #[expect(clippy::unwrap_used, reason = "test")]
    async fn a_rerank_model_scores_the_candidates_and_its_order_is_kept() {
        Egress::scope(Some(Egress::NoWorkspace), async {
        let (base, seen) = answer_once(
            r#"{"results":[{"index":0,"relevance_score":0.2},{"index":2,"relevance_score":0.9},{"index":1,"relevance_score":-1.5}]}"#,
        )
        .await;
        let config = Config::parse(&format!(
            "[retrieval]\nrerank = \"reranker\"\nrerank_model = \"tei/bge-reranker\"\n\
             [providers.tei]\ntype = \"openai\"\nbase_url = \"{base}\"\n\
             [providers.tei.headers]\nX-Team = \"quack\"\n"
        ))
        .unwrap();
        let model = config.rerank_model_ref().unwrap().unwrap();
        let reranker = Reranker::scored(RerankModel::with_key(model, None).unwrap());
        let Reranked { results, outcome } =
            apply(&reranker, "refunds?", vec![hit(1), hit(2), hit(3)], 2).await;
        assert_eq!(outcome, RerankOutcome::Reranked("reranker"));
        let ids: Vec<&str> = results.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, ["c3", "c1"]);
        let scores: Vec<Option<f64>> = results.iter().map(|c| c.ranks.rerank_score).collect();
        assert_eq!(scores, [Some(0.9), Some(0.2)]);

        let request = seen.await.unwrap();
        assert!(request.starts_with("post /v1/rerank "), "{request}");
        assert!(request.contains("x-team: quack"), "{request}");
        assert!(
            !request.contains("authorization:"),
            "no key, no bearer: {request}"
        );
        let body = request.split("\r\n\r\n").nth(1).unwrap_or_default();
        let body: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(
            body,
            serde_json::json!({
                "model": "bge-reranker",
                "query": "refunds?",
                "documents": ["passage 1", "passage 2", "passage 3"],
            })
        );
        })
        .await;
    }

    #[test]
    fn reorder_appends_unranked_and_ignores_bad_indices() {
        let order = [2, 9, 2, 0].map(Ranked::at);
        let out = reorder(vec![hit(1), hit(2), hit(3), hit(4)], &order);
        let ids: Vec<&str> = out.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, ["c3", "c1", "c2", "c4"]);
        let places: Vec<Option<u32>> = out.iter().map(|c| c.ranks.rerank_rank).collect();
        assert_eq!(places, [Some(1), Some(2), None, None]);
    }
}
