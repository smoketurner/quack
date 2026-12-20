//! `quack-eval generate`: derive questions from statements. It loads the
//! fixture's tables through the binary, reads what they hold (columns,
//! types, distinct counts, which column refers to which table's key),
//! writes every statement its templates allow, runs each, and keeps those
//! with exactly one answer: one row, not null, and for a "which is the
//! most" statement a winner that is not tied. Each kept statement gets a
//! literal question and a plain description of what it computes.
//!
//! No model is needed for that, and the same fixture always gives the same
//! file. With `--ollama`, a model then writes each statement's paraphrase
//! from the description (`writer`), and the agent must answer it with the
//! statement's rows before it is kept.

use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::Value;

use crate::agent::scored;
use crate::config::Models;
use crate::derived::{Derived, DerivedFile};
use crate::quack::{Quack, progress};
use crate::writer::{Writer, Written};
use crate::{config, ingest_dir};

const WORKSPACE: &str = "generate";
/// A column with more distinct values than this is not grouped or
/// filtered on: past it the values are names of things, not categories.
const MAX_GROUPS: u64 = 80;
/// Measures a table's templates use, in column order.
const MEASURES: usize = 3;
/// The largest whole number expected in the prose as written; past it a
/// model writes `1.76 million` as readily as the digits.
const SPELLED_OUT: f64 = 1_000_000.0;

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// How a column's values can be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Whole,
    Decimal,
    Text,
    Date,
    Other,
}

impl Kind {
    /// From the type name `DuckDB` reports.
    fn of(data_type: &str) -> Self {
        let name = data_type.to_ascii_uppercase();
        if name == "DATE" {
            Self::Date
        } else if name == "VARCHAR" {
            Self::Text
        } else if name.contains("INT") {
            Self::Whole
        } else if ["DOUBLE", "FLOAT", "REAL", "DECIMAL"]
            .iter()
            .any(|t| name.starts_with(t))
        {
            Self::Decimal
        } else {
            Self::Other
        }
    }

    fn is_number(self) -> bool {
        matches!(self, Self::Whole | Self::Decimal)
    }
}

#[derive(Debug, Clone)]
struct Column {
    name: String,
    kind: Kind,
    distinct: u64,
    nulls: u64,
}

impl Column {
    /// The name as a person reads it: `event type` for `event_type`.
    fn words(&self) -> String {
        self.name.replace('_', " ")
    }

    /// A number that names something (an id, a code, a year), which no
    /// one adds up.
    fn names_something(&self) -> bool {
        let name = self.name.to_ascii_lowercase();
        ["id", "code", "fips", "zip", "year", "yr", "number", "no"]
            .iter()
            .any(|word| name == *word || name.ends_with(&format!("_{word}")))
    }
}

#[derive(Debug, Clone)]
struct Table {
    name: String,
    rows: u64,
    columns: Vec<Column>,
}

impl Table {
    /// The column that names each row: the first with a different value
    /// in every row.
    fn key(&self) -> Option<&Column> {
        self.columns.iter().find(|c| {
            matches!(c.kind, Kind::Text | Kind::Whole) && c.nulls == 0 && c.distinct == self.rows
        })
    }

    /// Columns whose values sort the rows into groups.
    fn groups(&self) -> impl Iterator<Item = &Column> {
        self.columns.iter().filter(|c| {
            c.kind == Kind::Text
                && c.distinct >= 2
                && c.distinct < self.rows
                && c.distinct <= MAX_GROUPS
        })
    }

    /// Columns worth adding up or ranking by.
    fn measures(&self) -> impl Iterator<Item = &Column> {
        let key = self.key().map(|k| k.name.as_str());
        self.columns
            .iter()
            .filter(move |c| {
                c.kind.is_number()
                    && c.distinct > 2
                    && !c.names_something()
                    && Some(c.name.as_str()) != key
            })
            .take(MEASURES)
    }
}

/// `"name"`, as SQL takes an identifier.
fn ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// `'value'`, as SQL takes a string.
fn literal(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}

/// What the prose must hold for an answer of `value`: a name as written,
/// a whole number under a million; nothing for a date or a larger or
/// fractional number, which a model may write several ways.
fn expected_prose(value: &Value) -> Vec<Vec<String>> {
    let one = |text: String| vec![vec![text]];
    match value {
        Value::String(text) if !looks_like_date(text) => one(text.clone()),
        Value::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(whole), Some(size)) if size.abs() < SPELLED_OUT => one(whole.to_string()),
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}

/// `2024-02-02`, with or without a time after it.
fn looks_like_date(text: &str) -> bool {
    let shape = ['d', 'd', 'd', 'd', '-', 'd', 'd', '-', 'd', 'd'];
    let mut chars = text.chars();
    shape.iter().all(|want| match (want, chars.next()) {
        ('d', Some(c)) => c.is_ascii_digit(),
        (_, c) => c == Some('-'),
    })
}

/// The statements kept so far, each run as it is added.
struct Maker<'a> {
    quack: &'a Quack,
    made: Vec<Derived>,
    refused: usize,
}

impl Maker<'_> {
    fn rows(&self, sql: &str) -> Result<Vec<Vec<Value>>> {
        self.quack.query(sql, WORKSPACE)
    }

    /// The one cell of a statement that returns one.
    fn cell(&self, sql: &str) -> Result<Option<Value>> {
        let rows = self.rows(sql)?;
        let [row] = rows.as_slice() else {
            return Ok(None);
        };
        let [cell] = row.as_slice() else {
            return Ok(None);
        };
        Ok((!cell.is_null()).then(|| cell.clone()))
    }

    fn count(&self, sql: &str) -> Result<u64> {
        Ok(self.cell(sql)?.and_then(|v| v.as_u64()).unwrap_or(0))
    }

    /// Whether `ranked`, a statement returning each contender's measure
    /// best first, has one winner: a tie for first place is a question
    /// with two right answers.
    fn one_winner(&self, ranked: &str) -> Result<bool> {
        let rows = self.rows(&format!("{ranked} LIMIT 2"))?;
        let measure = |n: usize| rows.get(n).and_then(|row| row.first());
        Ok(match (measure(0), measure(1)) {
            (Some(first), Some(second)) => !first.is_null() && first != second,
            (Some(first), None) => !first.is_null(),
            _ => false,
        })
    }

    /// Keep `sql` when it has exactly one answer.
    fn add(
        &mut self,
        template: &str,
        question: String,
        describes: String,
        sql: String,
    ) -> Result<()> {
        let Some(answer) = self.cell(&sql)? else {
            self.refused = self.refused.saturating_add(1);
            return Ok(());
        };
        self.made.push(Derived {
            question,
            paraphrase: None,
            template: template.to_owned(),
            describes,
            expect: expected_prose(&answer),
            sql,
            skip: false,
        });
        Ok(())
    }

    /// The most and the least common value of a grouping column, when
    /// they differ.
    fn common_values(&self, table: &Table, column: &Column) -> Result<Vec<String>> {
        let (t, c) = (ident(&table.name), ident(&column.name));
        let pick = |order: &str| -> Result<Option<String>> {
            let sql = format!(
                "SELECT {c} FROM {t} WHERE {c} IS NOT NULL GROUP BY {c} ORDER BY count(*) {order}, {c} LIMIT 1"
            );
            Ok(self.cell(&sql)?.and_then(|v| v.as_str().map(str::to_owned)))
        };
        let mut values: Vec<String> = pick("DESC")?.into_iter().collect();
        if let Some(least) = pick("ASC")?
            && !values.contains(&least)
        {
            values.push(least);
        }
        Ok(values)
    }

    /// Everything one table's own columns allow.
    fn table(&mut self, table: &Table) -> Result<()> {
        let t = ident(&table.name);
        let name = &table.name;
        self.add(
            "count",
            format!("How many rows does the {name} table have?"),
            format!("the number of rows in the {name} table"),
            format!("SELECT count(*) FROM {t}"),
        )?;
        let measures: Vec<&Column> = table.measures().collect();
        for group in table.groups() {
            self.group(table, group, &measures)?;
        }
        for measure in &measures {
            self.measure(table, measure)?;
        }
        for date in table.columns.iter().filter(|c| c.kind == Kind::Date) {
            self.dates(table, date)?;
        }
        Ok(())
    }

    /// A grouping column: how many groups, the fullest, the rows of its
    /// most and least common values, and the group with the highest total
    /// of each measure.
    fn group(&mut self, table: &Table, group: &Column, measures: &[&Column]) -> Result<()> {
        let (t, name) = (ident(&table.name), &table.name);
        let (c, words) = (ident(&group.name), group.words());
        self.add(
            "distinct",
            format!("How many different {words} values does the {name} table have?"),
            format!("the number of different values of {words} in the {name} table"),
            format!("SELECT count(DISTINCT {c}) FROM {t}"),
        )?;
        let ranked = format!(
            "SELECT count(*) AS a_measure, {c} AS b_label FROM {t} WHERE {c} IS NOT NULL GROUP BY {c} ORDER BY a_measure DESC"
        );
        if self.one_winner(&ranked)? {
            self.add(
                    "top_group",
                    format!("Which {words} appears in the most rows of the {name} table?"),
                    format!("the {words} that the most rows of the {name} table have"),
                    format!(
                        "SELECT {c} FROM {t} WHERE {c} IS NOT NULL GROUP BY {c} ORDER BY count(*) DESC LIMIT 1"
                    ),
                )?;
        }
        let values = self.common_values(table, group)?;
        for value in &values {
            self.add(
                "filter",
                format!("How many rows of the {name} table have \"{value}\" as their {words}?"),
                format!("the number of rows in the {name} table whose {words} is {value}"),
                format!("SELECT count(*) FROM {t} WHERE {c} = {}", literal(value)),
            )?;
        }
        if let (Some(measure), Some(value)) = (measures.first(), values.first()) {
            let (m, measured) = (ident(&measure.name), measure.words());
            self.add(
                    "filter_sum",
                    format!(
                        "What is the sum of {measured} over the rows of the {name} table that have \"{value}\" as their {words}?"
                    ),
                    format!(
                        "the total of {measured} over the rows of the {name} table whose {words} is {value}"
                    ),
                    format!("SELECT sum({m}) FROM {t} WHERE {c} = {}", literal(value)),
                )?;
        }
        for measure in measures.iter().take(2) {
            let (m, measured) = (ident(&measure.name), measure.words());
            let ranked = format!(
                "SELECT sum({m}) AS a_measure, {c} AS b_label FROM {t} WHERE {c} IS NOT NULL GROUP BY {c} ORDER BY a_measure DESC NULLS LAST"
            );
            if self.one_winner(&ranked)? {
                self.add(
                        "group_sum",
                        format!("Which {words} has the highest total {measured} in the {name} table?"),
                        format!(
                            "the {words} whose rows of the {name} table add up to the highest {measured}"
                        ),
                        format!(
                            "SELECT {c} FROM {t} WHERE {c} IS NOT NULL GROUP BY {c} ORDER BY sum({m}) DESC NULLS LAST LIMIT 1"
                        ),
                    )?;
            }
        }
        Ok(())
    }

    /// A measure: its highest value, its total, and the row that holds
    /// the highest.
    fn measure(&mut self, table: &Table, measure: &Column) -> Result<()> {
        let (t, name) = (ident(&table.name), &table.name);
        let (m, measured) = (ident(&measure.name), measure.words());
        self.add(
            "max",
            format!("What is the highest {measured} in the {name} table?"),
            format!("the highest {measured} in the {name} table"),
            format!("SELECT max({m}) FROM {t}"),
        )?;
        self.add(
            "sum",
            format!("What is the sum of {measured} over the whole {name} table?"),
            format!("the total of {measured} over every row of the {name} table"),
            format!("SELECT sum({m}) FROM {t}"),
        )?;
        if let Some(key) = table.key() {
            let (k, keyed) = (ident(&key.name), key.words());
            let ranked =
                format!("SELECT {m} AS a_measure FROM {t} ORDER BY a_measure DESC NULLS LAST");
            if self.one_winner(&ranked)? {
                self.add(
                    "argmax",
                    format!("Which {keyed} in the {name} table has the highest {measured}?"),
                    format!("the {keyed} of the {name} row with the highest {measured}"),
                    format!("SELECT {k} FROM {t} ORDER BY {m} DESC NULLS LAST LIMIT 1"),
                )?;
            }
        }
        Ok(())
    }

    /// A date column: its ends, and the rows of its fullest month.
    fn dates(&mut self, table: &Table, date: &Column) -> Result<()> {
        let (t, c, words, name) = (
            ident(&table.name),
            ident(&date.name),
            date.words(),
            &table.name,
        );
        for (template, end, function) in
            [("earliest", "earliest", "min"), ("latest", "latest", "max")]
        {
            self.add(
                template,
                format!("What is the {end} value of {words} in the {name} table?"),
                format!("the {end} {words} in the {name} table"),
                format!("SELECT CAST({function}({c}) AS VARCHAR) FROM {t}"),
            )?;
        }
        let ranked = format!(
            "SELECT count(*) AS a_measure, year({c}) AS b_year, month({c}) AS c_month FROM {t} \
             WHERE {c} IS NOT NULL GROUP BY b_year, c_month ORDER BY a_measure DESC"
        );
        if !self.one_winner(&ranked)? {
            return Ok(());
        }
        let rows = self.rows(&format!("{ranked} LIMIT 1"))?;
        let part = |n: usize| {
            rows.first()
                .and_then(|row| row.get(n))
                .and_then(Value::as_u64)
        };
        let (Some(year), Some(month)) = (part(1), part(2)) else {
            return Ok(());
        };
        let Some(month_name) = usize::try_from(month)
            .ok()
            .and_then(|m| MONTHS.get(m.checked_sub(1)?))
        else {
            return Ok(());
        };
        self.add(
            "month",
            format!("How many rows of the {name} table have a {words} in {month_name} {year}?"),
            format!(
                "the number of rows in the {name} table whose {words} falls in {month_name} {year}"
            ),
            format!("SELECT count(*) FROM {t} WHERE year({c}) = {year} AND month({c}) = {month}"),
        )
    }

    /// Whether every value of `column` in `from` is a key of `to`.
    fn refers(&self, from: &Table, column: &Column, to: &Table, key: &Column) -> Result<bool> {
        if from.name == to.name
            || column.kind != Kind::Text
            || key.kind != Kind::Text
            || column.distinct < 2
            || from.key().is_some_and(|k| k.name == column.name)
        {
            return Ok(false);
        }
        let stray = self.count(&format!(
            "SELECT count(*) FROM (SELECT DISTINCT {c} AS v FROM {a} WHERE {c} IS NOT NULL) \
             WHERE v NOT IN (SELECT {k} FROM {b})",
            c = ident(&column.name),
            a = ident(&from.name),
            k = ident(&key.name),
            b = ident(&to.name),
        ))?;
        Ok(stray == 0)
    }

    /// What two tables allow once one's column refers to the other's key.
    fn join(&mut self, from: &Table, column: &Column, to: &Table, key: &Column) -> Result<()> {
        let (a, b) = (&from.name, &to.name);
        let on = format!(
            "{} AS a JOIN {} AS b ON a.{} = b.{}",
            ident(a),
            ident(b),
            ident(&column.name),
            ident(&key.name)
        );
        let through = column.words();
        for group in to.groups() {
            let (c, words) = (ident(&group.name), group.words());
            if let Some(value) = self.common_values(to, group)?.first() {
                self.add(
                    "join_count",
                    format!(
                        "How many rows of the {a} table have their {through} matching a row of the {b} table whose {words} is \"{value}\"?"
                    ),
                    format!(
                        "the number of rows in {a} that refer, through {through}, to a row of {b} whose {words} is {value}"
                    ),
                    format!("SELECT count(*) FROM {on} WHERE b.{c} = {}", literal(value)),
                )?;
            }
            let ranked = format!(
                "SELECT count(*) AS a_measure, b.{c} AS b_label FROM {on} WHERE b.{c} IS NOT NULL GROUP BY b.{c} ORDER BY a_measure DESC"
            );
            if self.one_winner(&ranked)? {
                self.add(
                    "join_top",
                    format!(
                        "Counting each row of the {a} table under the {words} of the {b} row its {through} matches, which {words} has the most rows?"
                    ),
                    format!(
                        "the {words}, taken from {b}, that the most rows of {a} refer to through {through}"
                    ),
                    format!(
                        "SELECT b.{c} FROM {on} WHERE b.{c} IS NOT NULL GROUP BY b.{c} ORDER BY count(*) DESC LIMIT 1"
                    ),
                )?;
            }
        }
        let Some(looked_up) = to.measures().next() else {
            return Ok(());
        };
        // The first measure whose highest value one row holds alone.
        for ranking in from.measures() {
            let (m, ranked_by) = (ident(&ranking.name), ranking.words());
            let ranked = format!(
                "SELECT {m} AS a_measure FROM {} ORDER BY a_measure DESC NULLS LAST",
                ident(a)
            );
            if !self.one_winner(&ranked)? {
                continue;
            }
            let wanted = looked_up.words();
            return self.add(
                "join_lookup",
                format!(
                    "What is the {wanted} of the {b} row matched by the {through} of the {a} row with the highest {ranked_by}?"
                ),
                format!(
                    "the {wanted} of the {b} row that the {a} row with the highest {ranked_by} refers to through {through}"
                ),
                format!(
                    "SELECT b.{} FROM {on} ORDER BY a.{m} DESC NULLS LAST LIMIT 1",
                    ident(&looked_up.name)
                ),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
struct ListedTable {
    table: String,
}

#[derive(Debug, Deserialize)]
struct DescribedColumn {
    column_name: String,
    column_type: String,
}

/// What the workspace's tables hold, read through the binary.
fn schema(quack: &Quack) -> Result<Vec<Table>> {
    // `quack tables --format json` prints one object per table, a line each.
    let args = ["tables", "-w", WORKSPACE, "--format", "json"];
    let run = quack.run(&args)?;
    if !run.ok() {
        bail!("quack {}: {}", args.join(" "), run.failure());
    }
    let listed = run
        .stdout
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(serde_json::from_str::<ListedTable>)
        .collect::<Result<Vec<_>, _>>()
        .with_context(|| format!("quack {} printed: {}", args.join(" "), run.stdout))?;
    let mut tables = Vec::with_capacity(listed.len());
    for ListedTable { table: name } in listed {
        let t = ident(&name);
        let described: Vec<DescribedColumn> = quack.json(&[
            "-q",
            &format!("DESCRIBE {t}"),
            "-w",
            WORKSPACE,
            "-f",
            "json",
        ])?;
        let count = |sql: String| -> Result<u64> {
            Ok(quack
                .query(&sql, WORKSPACE)?
                .first()
                .and_then(|row| row.first())
                .and_then(Value::as_u64)
                .unwrap_or(0))
        };
        let rows = count(format!("SELECT count(*) FROM {t}"))?;
        let mut columns = Vec::with_capacity(described.len());
        for column in described {
            let c = ident(&column.column_name);
            columns.push(Column {
                kind: Kind::of(&column.column_type),
                distinct: count(format!("SELECT count(DISTINCT {c}) FROM {t}"))?,
                nulls: count(format!("SELECT count(*) - count({c}) FROM {t}"))?,
                name: column.column_name,
            });
        }
        tables.push(Table {
            name,
            rows,
            columns,
        });
    }
    tables.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(tables)
}

/// Every statement the templates allow over the fixture's tables.
fn candidates(quack: &Quack) -> Result<(Vec<Derived>, usize)> {
    let tables = schema(quack)?;
    if tables.is_empty() {
        bail!("the fixture loaded no tables");
    }
    let mut maker = Maker {
        quack,
        made: Vec::new(),
        refused: 0,
    };
    for table in &tables {
        maker.table(table)?;
    }
    for from in &tables {
        for column in &from.columns {
            for to in &tables {
                let Some(key) = to.key() else { continue };
                if maker.refers(from, column, to, key)? {
                    maker.join(from, column, to, key)?;
                }
            }
        }
    }
    Ok((maker.made, maker.refused))
}

/// Run the generator and write `fixture/derived_questions.json`. With
/// `models`, also write and check the paraphrase of every entry that has
/// none yet.
pub(crate) fn run(bin: &Path, fixture: &Path, models: Option<&Models>, check: bool) -> Result<()> {
    let data_dir = tempfile::tempdir().context("creating the data directory")?;
    config::write(data_dir.path(), models)?;
    let turn = models.map_or(60, |m| m.turn_seconds);
    let quack = Quack::new(
        bin.to_path_buf(),
        data_dir.path(),
        Duration::from_secs(turn),
    )?;
    progress("Loading the fixture's tables...");
    quack.create_workspace(WORKSPACE)?;
    ingest_dir(&quack, WORKSPACE, &fixture.join("tables"))?;
    ingest_dir(&quack, WORKSPACE, &fixture.join("agent_tables"))?;

    let (made, refused) = candidates(&quack)?;
    let mut file = DerivedFile::load(fixture)?;
    let before = file.entries.clone();
    let merge = file.merge(made);
    progress(&format!(
        "{} statements with one answer ({} new, {} already in the file, {} no longer generated; {} had no single answer)",
        file.entries.len(),
        merge.added,
        merge.kept,
        merge.dropped,
        refused
    ));
    if check {
        if file.entries != before {
            bail!(
                "{} is out of step with the generator: run `make eval-generate` and commit the result",
                DerivedFile::path(fixture).display()
            );
        }
        progress("The file is in step with the generator.");
        return Ok(());
    }
    file.save(fixture)?;
    if let Some(models) = models {
        paraphrase(&quack, fixture, models, &mut file)?;
    }
    progress(&format!("Wrote {}", DerivedFile::path(fixture).display()));
    Ok(())
}

/// Have the writer model put each statement's description as a person
/// would ask it, and keep the question once the agent, asked it cold,
/// returns the statement's rows. The file is saved after every one, so a
/// run stopped part-way loses nothing.
fn paraphrase(
    quack: &Quack,
    fixture: &Path,
    models: &Models,
    file: &mut DerivedFile,
) -> Result<()> {
    let writer = Writer::new(models);
    let waiting = file
        .entries
        .iter()
        .filter(|e| !e.skip && e.paraphrase.is_none())
        .count();
    progress(&format!(
        "Writing {waiting} paraphrases with {}, each checked by the agent on {}...",
        writer.model(),
        models.chat
    ));
    let mut done = 0_usize;
    for at in 0..file.entries.len() {
        let Some(entry) = file
            .entries
            .get(at)
            .filter(|e| !e.skip && e.paraphrase.is_none())
        else {
            continue;
        };
        done = done.saturating_add(1);
        let verdict = match writer
            .question(&entry.describes)
            .context("the writer model did not answer")?
        {
            Written::Unusable(why) => format!("no question ({why})"),
            Written::Question(question) => {
                let case = Derived {
                    paraphrase: Some(question.clone()),
                    ..entry.clone()
                }
                .paraphrased()
                .unwrap_or_default();
                let (outcome, _) = scored(quack, WORKSPACE, &case, &case.kind, None, 1);
                if outcome.correct {
                    if let Some(entry) = file.entries.get_mut(at) {
                        entry.paraphrase = Some(question.clone());
                    }
                    file.save(fixture)?;
                    format!("kept: {question}")
                } else {
                    format!("not kept (the agent's rows differ): {question}")
                }
            }
        };
        progress(&format!("  [{done}/{waiting}] {verdict}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn column(name: &str, kind: Kind, distinct: u64) -> Column {
        Column {
            name: name.to_owned(),
            kind,
            distinct,
            nulls: 0,
        }
    }

    #[test]
    fn column_types_are_read_from_duckdb_names() {
        assert_eq!(Kind::of("BIGINT"), Kind::Whole);
        assert_eq!(Kind::of("DECIMAL(18,3)"), Kind::Decimal);
        assert_eq!(Kind::of("DOUBLE"), Kind::Decimal);
        assert_eq!(Kind::of("VARCHAR"), Kind::Text);
        assert_eq!(Kind::of("DATE"), Kind::Date);
        assert_eq!(Kind::of("TIMESTAMP"), Kind::Other);
    }

    #[test]
    fn a_table_knows_its_key_groups_and_measures() {
        let table = Table {
            name: String::from("events"),
            rows: 25,
            columns: vec![
                column("event_id", Kind::Text, 25),
                column("state", Kind::Text, 6),
                column("zone_id", Kind::Whole, 9),
                column("deaths", Kind::Whole, 7),
                column("flag", Kind::Whole, 2),
            ],
        };
        assert_eq!(table.key().map(|c| c.name.as_str()), Some("event_id"));
        let groups: Vec<&str> = table.groups().map(|c| c.name.as_str()).collect();
        assert_eq!(groups, ["state"]);
        let measures: Vec<&str> = table.measures().map(|c| c.name.as_str()).collect();
        assert_eq!(measures, ["deaths"]);
    }

    #[test]
    fn names_and_values_are_quoted_for_sql() {
        assert_eq!(ident("a\"b"), "\"a\"\"b\"");
        assert_eq!(literal("O'Brien"), "'O''Brien'");
    }

    #[test]
    fn prose_is_expected_only_for_an_answer_with_one_spelling() {
        assert_eq!(
            expected_prose(&json!("TEXAS")),
            vec![vec![String::from("TEXAS")]]
        );
        assert_eq!(expected_prose(&json!(25)), vec![vec![String::from("25")]]);
        assert!(expected_prose(&json!(1_764_000)).is_empty());
        assert!(expected_prose(&json!(2.5)).is_empty());
        assert!(expected_prose(&json!("2024-02-02")).is_empty());
    }
}
