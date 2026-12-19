//! The model that writes a derived statement's paraphrase. It is shown a
//! plain description of the figure and never the SQL, so the question it
//! writes cannot copy the statement's table and column names.
//!
//! This is the one place the harness talks to a model itself and not
//! through quack: the question writer must not be the system under test.
//! It posts to Ollama's `/api/chat` with `curl`, so the harness still
//! links no HTTP client, and like quack it never sends a loopback request
//! through a proxy.

use std::io::Write as _;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::json;

use crate::config::Models;

/// The longest question kept; past it the model wrote something else.
const LONGEST_QUESTION: usize = 300;

const INSTRUCTIONS: &str = "You write the questions people ask about their data. You are \
given a fact: a plain description of one figure that a database holds, and its value. Write \
the single question a person would ask to learn that figure. The person has never seen the \
database, so do not use the words table, row, or column, and prefer everyday words to field \
names. Keep every specific name, code, and date the description mentions, so the question \
has exactly one answer; you may write a name the way a person would (Texas for TEXAS). Do \
not include the value. Reply with the question alone, on one line.";

#[derive(Debug, Deserialize)]
struct ChatReply {
    message: ChatMessage,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    content: String,
}

/// What the model made of one description.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Written {
    Question(String),
    /// Why its reply is not a question, and the reply.
    Unusable(String),
}

/// The writer model on the run's Ollama server.
pub(crate) struct Writer {
    url: String,
    model: String,
    seconds: u64,
}

impl Writer {
    /// `QUACK_EVAL_WRITER_MODEL`, or the chat model when unset.
    pub(crate) fn new(models: &Models) -> Self {
        let model = std::env::var("QUACK_EVAL_WRITER_MODEL")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| models.chat.clone());
        Self {
            url: format!("{}/api/chat", models.url.trim_end_matches('/')),
            model,
            seconds: models.turn_seconds,
        }
    }

    pub(crate) fn model(&self) -> &str {
        &self.model
    }

    /// The question a person would ask to learn what `describes` says.
    /// An error is the server's (not reached, no such model), which the
    /// next statement would meet too; what the model wrote that is not a
    /// question is `Written::Unusable`, this statement's alone.
    pub(crate) fn question(&self, describes: &str) -> Result<Written> {
        let body = json!({
            "model": self.model,
            "stream": false,
            "options": { "temperature": 0.2, "seed": 7 },
            "messages": [
                { "role": "system", "content": INSTRUCTIONS },
                { "role": "user", "content": format!("Fact: {describes}.") },
            ],
        });
        let mut child = Command::new("curl")
            .args([
                "--silent",
                "--show-error",
                "--fail-with-body",
                "--noproxy",
                "127.0.0.1,localhost,::1",
                "--max-time",
                &self.seconds.to_string(),
                "--header",
                "Content-Type: application/json",
                "--data-binary",
                "@-",
                &self.url,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("starting curl (the question writer posts to Ollama with it)")?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(body.to_string().as_bytes())?;
        }
        let output = child.wait_with_output()?;
        if !output.status.success() {
            bail!(
                "{}: {} {}",
                self.url,
                String::from_utf8_lossy(&output.stderr).trim(),
                String::from_utf8_lossy(&output.stdout).trim()
            );
        }
        let reply: ChatReply = serde_json::from_slice(&output.stdout)
            .with_context(|| format!("{} did not answer with a chat message", self.url))?;
        Ok(match cleaned(&reply.message.content) {
            Ok(question) => Written::Question(question),
            Err(why) => Written::Unusable(format!(
                "{why}: {}",
                reply.message.content.trim().replace('\n', " ")
            )),
        })
    }
}

/// The question out of what the model wrote: its reasoning, if it shows
/// any, and wrapping quotation marks removed; refused unless one line
/// that ends in a question mark is left.
fn cleaned(reply: &str) -> Result<String> {
    let said = reply
        .rsplit_once("</think>")
        .map_or(reply, |(_, after)| after)
        .trim()
        .trim_matches(['"', '\u{201c}', '\u{201d}', '`', '*'])
        .trim();
    if said.is_empty() || said.contains('\n') {
        bail!("not one line");
    }
    if !said.ends_with('?') {
        bail!("not a question");
    }
    if said.chars().count() > LONGEST_QUESTION {
        bail!("longer than {LONGEST_QUESTION} characters");
    }
    Ok(said.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reply_is_cleaned_to_its_question() {
        assert_eq!(
            cleaned("<think>count them</think>\n\"How many storms hit Texas?\"\n").ok(),
            Some(String::from("How many storms hit Texas?"))
        );
    }

    #[test]
    fn a_reply_that_is_not_one_question_is_refused() {
        assert!(cleaned("").is_err());
        assert!(cleaned("Here is the question:\nHow many?").is_err());
        assert!(cleaned("The count of storms in Texas.").is_err());
        assert!(cleaned(&format!("{}?", "a".repeat(400))).is_err());
    }
}
