//! L3 Analytics & RFT Trace Exporter (DuckDB-native NDJSON + DuckDB SQL analytics).
//!
//! Records every harness session trajectory to a DuckDB-native NDJSON trace log (`l3_traces.jsonl`),
//! provides zero-C++-toolchain pure-Rust SQL-equivalent statistics & `snn-cli --sft` compatible
//! RFT JSONL export, and generates ready-to-run `duckdb` CLI SQL queries (including Parquet export).
//! When compiled with `--features duckdb`, an embedded DuckDB query path is also available.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::memory::now_iso8601_utc;

/// Single tool invocation record inside a [`SessionTrace`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallTrace {
    pub round: usize,
    pub command: String,
    pub argument: String,
    pub observation: String,
    pub ok: bool,
    pub duration_ms: u64,
}

/// Complete session trace stored in L3 (`l3_traces.jsonl`) for analytics & RFT filtering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionTrace {
    pub trace_id: String,
    pub timestamp: String,
    pub user_prompt: String,
    pub full_trajectory: String,
    pub tool_calls: Vec<ToolCallTrace>,
    pub rust_check_ok: Option<bool>,
    pub calc_ok: Option<bool>,
    pub final_answer: String,
    pub accepted_for_rft: bool,
}

/// Ready-to-run DuckDB CLI query recipe over the L3 NDJSON trace store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuckDbQuerySpec {
    pub name: String,
    pub description: String,
    pub sql: String,
}

/// Aggregate L3 analytics metrics returned by `/api/l3/stats`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct L3Stats {
    pub trace_log_path: String,
    pub duckdb_backend: String,
    pub total_traces: usize,
    pub accepted_rft_traces: usize,
    pub rust_check_attempts: usize,
    pub rust_check_passes: usize,
    pub rust_check_pass_rate: f64,
    pub calc_attempts: usize,
    pub calc_passes: usize,
    pub calc_pass_rate: f64,
    pub avg_tool_calls: f64,
    pub duckdb_cli_queries: Vec<DuckDbQuerySpec>,
}

/// Summary returned after exporting verified RFT traces to `snn-cli --sft` JSONL.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RftExportSummary {
    pub output_path: String,
    pub duckdb_sql_path: String,
    pub total_traces_scanned: usize,
    pub exported_records: usize,
}

/// `snn-cli --sft` compatible JSONL record (`{"user", "think", "assistant"}`).
///
/// Preserves `<|call|>...</|call|>` and `<|obs|>...</|obs|>` verbatim inside `think`
/// (or `assistant` when no separate think block exists) so `snn-cli`'s loss masker
/// automatically masks `<|obs|>...</|obs|>` spans during SFT / RFT training.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SftRftRecord {
    pub user: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub think: Option<String>,
    pub assistant: String,
}

/// DuckDB-native NDJSON trace store and RFT exporter.
#[derive(Debug, Clone)]
pub struct L3AnalyticsStore {
    log_path: PathBuf,
}

impl L3AnalyticsStore {
    /// Creates or attaches to an L3 trace log file (`l3_traces.jsonl`).
    pub fn new(log_path: impl AsRef<Path>) -> Result<Self> {
        let log_path = log_path.as_ref().to_path_buf();
        if let Some(parent) = log_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create L3 log directory '{}'", parent.display())
            })?;
        }
        Ok(Self { log_path })
    }

    /// Path to the NDJSON trace log.
    pub fn log_path(&self) -> &Path {
        &self.log_path
    }

    /// Appends one [`SessionTrace`] record as a single NDJSON line.
    pub fn record_trace(&self, trace: &SessionTrace) -> Result<()> {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log_path)
            .with_context(|| format!("failed to open L3 trace log '{}'", self.log_path.display()))?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer(&mut writer, trace)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        Ok(())
    }

    /// Reads all valid [`SessionTrace`] records from the NDJSON trace log.
    pub fn load_traces(&self) -> Result<Vec<SessionTrace>> {
        if !self.log_path.exists() {
            return Ok(Vec::new());
        }
        let file = File::open(&self.log_path)
            .with_context(|| format!("failed to read L3 trace log '{}'", self.log_path.display()))?;
        let reader = BufReader::new(file);
        let mut traces = Vec::new();
        for (idx, line) in reader.lines().enumerate() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let trace: SessionTrace = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "invalid JSON on line {} of '{}'",
                    idx + 1,
                    self.log_path.display()
                )
            })?;
            traces.push(trace);
        }
        Ok(traces)
    }

    /// Computes aggregate L3 statistics + ready-to-run DuckDB CLI queries.
    pub fn stats(&self) -> Result<L3Stats> {
        #[cfg(feature = "duckdb")]
        {
            if self.log_path.exists() {
                if let Ok(stats) = self.stats_via_embedded_duckdb() {
                    return Ok(stats);
                }
            }
        }
        self.stats_pure_rust()
    }

    fn stats_pure_rust(&self) -> Result<L3Stats> {
        let traces = self.load_traces()?;
        let total_traces = traces.len();
        let accepted_rft_traces = traces.iter().filter(|t| t.accepted_for_rft).count();

        let mut rust_check_attempts = 0usize;
        let mut rust_check_passes = 0usize;
        let mut calc_attempts = 0usize;
        let mut calc_passes = 0usize;
        let mut total_tool_calls = 0usize;

        for t in &traces {
            total_tool_calls += t.tool_calls.len();
            if let Some(ok) = t.rust_check_ok {
                rust_check_attempts += 1;
                if ok {
                    rust_check_passes += 1;
                }
            }
            if let Some(ok) = t.calc_ok {
                calc_attempts += 1;
                if ok {
                    calc_passes += 1;
                }
            }
        }

        let rust_check_pass_rate = if rust_check_attempts > 0 {
            rust_check_passes as f64 / rust_check_attempts as f64
        } else {
            0.0
        };
        let calc_pass_rate = if calc_attempts > 0 {
            calc_passes as f64 / calc_attempts as f64
        } else {
            0.0
        };
        let avg_tool_calls = if total_traces > 0 {
            total_tool_calls as f64 / total_traces as f64
        } else {
            0.0
        };

        Ok(L3Stats {
            trace_log_path: self.log_path.display().to_string(),
            duckdb_backend: if cfg!(feature = "duckdb") {
                "embedded-duckdb (fallback pure-rust)".to_string()
            } else {
                "duckdb-ndjson-pure-rust".to_string()
            },
            total_traces,
            accepted_rft_traces,
            rust_check_attempts,
            rust_check_passes,
            rust_check_pass_rate,
            calc_attempts,
            calc_passes,
            calc_pass_rate,
            avg_tool_calls,
            duckdb_cli_queries: self.duckdb_cli_queries(),
        })
    }

    #[cfg(feature = "duckdb")]
    fn stats_via_embedded_duckdb(&self) -> Result<L3Stats> {
        let conn = duckdb::Connection::open_in_memory()?;
        let escaped = self.log_path.to_string_lossy().replace('\'', "''");
        let sql = format!(
            "SELECT
                COUNT(*)::BIGINT AS total_traces,
                SUM(CASE WHEN accepted_for_rft THEN 1 ELSE 0 END)::BIGINT AS accepted_rft,
                SUM(CASE WHEN rust_check_ok IS NOT NULL THEN 1 ELSE 0 END)::BIGINT AS rc_att,
                SUM(CASE WHEN rust_check_ok = true THEN 1 ELSE 0 END)::BIGINT AS rc_pass,
                SUM(CASE WHEN calc_ok IS NOT NULL THEN 1 ELSE 0 END)::BIGINT AS calc_att,
                SUM(CASE WHEN calc_ok = true THEN 1 ELSE 0 END)::BIGINT AS calc_pass,
                COALESCE(AVG(len(tool_calls)), 0.0)::DOUBLE AS avg_tools
             FROM read_json_auto('{escaped}')"
        );
        let mut stmt = conn.prepare(&sql)?;
        let (total, accepted, rc_att, rc_pass, calc_att, calc_pass, avg_tools): (
            i64,
            i64,
            i64,
            i64,
            i64,
            i64,
            f64,
        ) = stmt.query_row([], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
                r.get(6)?,
            ))
        })?;
        let rc_att = rc_att.max(0) as usize;
        let rc_pass = rc_pass.max(0) as usize;
        let calc_att = calc_att.max(0) as usize;
        let calc_pass = calc_pass.max(0) as usize;
        Ok(L3Stats {
            trace_log_path: self.log_path.display().to_string(),
            duckdb_backend: "embedded-duckdb".to_string(),
            total_traces: total.max(0) as usize,
            accepted_rft_traces: accepted.max(0) as usize,
            rust_check_attempts: rc_att,
            rust_check_passes: rc_pass,
            rust_check_pass_rate: if rc_att > 0 {
                rc_pass as f64 / rc_att as f64
            } else {
                0.0
            },
            calc_attempts: calc_att,
            calc_passes: calc_pass,
            calc_pass_rate: if calc_att > 0 {
                calc_pass as f64 / calc_att as f64
            } else {
                0.0
            },
            avg_tool_calls: avg_tools,
            duckdb_cli_queries: self.duckdb_cli_queries(),
        })
    }

    /// Generates ready-to-run `duckdb` CLI SQL queries for analytics, Parquet archival, and RFT export.
    pub fn duckdb_cli_queries(&self) -> Vec<DuckDbQuerySpec> {
        let p = self
            .log_path
            .to_string_lossy()
            .replace('\\', "/")
            .replace('\'', "''");
        vec![
            DuckDbQuerySpec {
                name: "summary_pass_rates".to_string(),
                description: "Aggregate RFT acceptance, rust_check pass rate, and calc pass rate"
                    .to_string(),
                sql: format!(
                    "SELECT COUNT(*) AS total, \
                     SUM(CASE WHEN accepted_for_rft THEN 1 ELSE 0 END) AS rft_ok, \
                     AVG(CASE WHEN rust_check_ok THEN 1.0 ELSE 0.0 END) FILTER (WHERE rust_check_ok IS NOT NULL) AS rust_pass_rate, \
                     AVG(CASE WHEN calc_ok THEN 1.0 ELSE 0.0 END) FILTER (WHERE calc_ok IS NOT NULL) AS calc_pass_rate \
                     FROM read_json_auto('{p}');"
                ),
            },
            DuckDbQuerySpec {
                name: "export_parquet".to_string(),
                description: "Convert NDJSON traces to compressed Parquet for fast DuckDB analytics"
                    .to_string(),
                sql: format!(
                    "COPY (SELECT * FROM read_json_auto('{p}')) TO 'l3_traces.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);"
                ),
            },
            DuckDbQuerySpec {
                name: "export_rft_jsonl".to_string(),
                description: "Extract accepted RFT traces directly to snn-cli --sft JSONL"
                    .to_string(),
                sql: format!(
                    "COPY (SELECT user_prompt AS user, full_trajectory AS think, final_answer AS assistant \
                     FROM read_json_auto('{p}') WHERE accepted_for_rft = true) \
                     TO 'rft_verified.jsonl' (FORMAT JSON);"
                ),
            },
        ]
    }

    /// Exports all `accepted_for_rft == true` traces into `snn-cli --sft` compatible JSONL
    /// (`{"user", "think", "assistant"}`), preserving `<|call|>...</|call|>` and `<|obs|>...</|obs|>`
    /// so `snn-cli` automatically applies `<|obs|>` loss masking.
    ///
    /// Also writes a companion `.duckdb.sql` script next to `out_path` for DuckDB CLI workflows.
    pub fn export_rft_jsonl(&self, out_path: impl AsRef<Path>) -> Result<RftExportSummary> {
        let out_path = out_path.as_ref();
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let traces = self.load_traces()?;
        let total_traces_scanned = traces.len();
        let file = File::create(out_path)
            .with_context(|| format!("failed to create RFT export '{}'", out_path.display()))?;
        let mut writer = BufWriter::new(file);
        let mut exported_records = 0usize;

        for trace in &traces {
            if !trace.accepted_for_rft {
                continue;
            }
            let record = trace_to_sft_record(trace);
            serde_json::to_writer(&mut writer, &record)?;
            writer.write_all(b"\n")?;
            exported_records += 1;
        }
        writer.flush()?;

        // Write companion DuckDB CLI SQL analytics & export script.
        let sql_path = out_path.with_extension("duckdb.sql");
        let mut sql_content = format!(
            "-- Generated by snn-harness at {}\n-- Run with: duckdb < {}\n\n",
            now_iso8601_utc(),
            sql_path.display()
        );
        for q in self.duckdb_cli_queries() {
            sql_content.push_str(&format!("-- {}: {}\n{}\n\n", q.name, q.description, q.sql));
        }
        fs::write(&sql_path, sql_content)?;

        Ok(RftExportSummary {
            output_path: out_path.display().to_string(),
            duckdb_sql_path: sql_path.display().to_string(),
            total_traces_scanned,
            exported_records,
        })
    }
}

/// Converts a verified [`SessionTrace`] into a `snn-cli --sft` compatible [`SftRftRecord`].
pub fn trace_to_sft_record(trace: &SessionTrace) -> SftRftRecord {
    // Keep tool-calling trajectory (`<|call|>...</|call|><|obs|>...</|obs|>`) inside `think`
    // so `snn-cli --sft` puts it in `<|think|>...<|/think|>` and masks `<|obs|>...</|obs|>`.
    let trajectory = trace.full_trajectory.trim();
    let final_answer = trace.final_answer.trim();

    let think = if !trace.tool_calls.is_empty() || trajectory != final_answer {
        let prefix = if !final_answer.is_empty() && trajectory.ends_with(final_answer) {
            trajectory[..trajectory.len() - final_answer.len()].trim()
        } else {
            trajectory
        };
        if prefix.is_empty() {
            None
        } else {
            Some(prefix.to_string())
        }
    } else {
        None
    };

    let assistant = if final_answer.is_empty() {
        trajectory.to_string()
    } else {
        final_answer.to_string()
    };

    SftRftRecord {
        user: trace.user_prompt.clone(),
        think,
        assistant,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l3_records_stats_and_exports_sft_compatible_rft_jsonl() {
        let dir = std::env::temp_dir().join(format!(
            "snn_harness_l3_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let log_path = dir.join("l3_traces.jsonl");
        let export_path = dir.join("rft_out.jsonl");
        let store = L3AnalyticsStore::new(&log_path).unwrap();

        let ok_trace = SessionTrace {
            trace_id: "t-1".to_string(),
            timestamp: now_iso8601_utc(),
            user_prompt: "Compute 12 * 34".to_string(),
            full_trajectory: "<|call|>\ncalc\n12 * 34\n</|call|><|obs|>\nOK: 408\n</|obs|>\nThe answer is 408."
                .to_string(),
            tool_calls: vec![ToolCallTrace {
                round: 1,
                command: "calc".to_string(),
                argument: "12 * 34".to_string(),
                observation: "OK: 408".to_string(),
                ok: true,
                duration_ms: 1,
            }],
            rust_check_ok: None,
            calc_ok: Some(true),
            final_answer: "The answer is 408.".to_string(),
            accepted_for_rft: true,
        };
        let bad_trace = SessionTrace {
            trace_id: "t-2".to_string(),
            timestamp: now_iso8601_utc(),
            user_prompt: "Write broken rust".to_string(),
            full_trajectory: "broken".to_string(),
            tool_calls: vec![ToolCallTrace {
                round: 1,
                command: "rust_check".to_string(),
                argument: "fn bad(".to_string(),
                observation: "ERR: expected `)`".to_string(),
                ok: false,
                duration_ms: 120,
            }],
            rust_check_ok: Some(false),
            calc_ok: None,
            final_answer: "Failed.".to_string(),
            accepted_for_rft: false,
        };

        store.record_trace(&ok_trace).unwrap();
        store.record_trace(&bad_trace).unwrap();

        let stats = store.stats().unwrap();
        assert_eq!(stats.total_traces, 2);
        assert_eq!(stats.accepted_rft_traces, 1);
        assert_eq!(stats.calc_attempts, 1);
        assert_eq!(stats.calc_passes, 1);
        assert_eq!(stats.rust_check_attempts, 1);
        assert_eq!(stats.rust_check_passes, 0);
        assert!(!stats.duckdb_cli_queries.is_empty());

        let summary = store.export_rft_jsonl(&export_path).unwrap();
        assert_eq!(summary.total_traces_scanned, 2);
        assert_eq!(summary.exported_records, 1);
        assert!(Path::new(&summary.duckdb_sql_path).exists());

        let exported = fs::read_to_string(&export_path).unwrap();
        let lines: Vec<&str> = exported.lines().collect();
        assert_eq!(lines.len(), 1);
        let rec: SftRftRecord = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(rec.user, "Compute 12 * 34");
        assert_eq!(rec.assistant, "The answer is 408.");
        let think = rec.think.expect("think should preserve call/obs trajectory");
        assert!(think.contains("<|call|>"));
        assert!(think.contains("<|obs|>"));

        let _ = fs::remove_dir_all(&dir);
    }
}
