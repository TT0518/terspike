//! 2-Tier External Memory (L1 SQLite `:memory:` scratchpad + L2 SQLite file with FTS5)
//! with Anti-Memory-Poisoning Verification Gate (Sections 3.4 & 5.5).
//!
//! Safety invariant:
//! - Models may freely write/edit/delete L1 scratchpad entries.
//! - L2 persistent RAG auto-promotion is ONLY allowed when `last_verified_ok == true`
//!   (set immediately after a passing `rust_check` or `calc` tool execution, reset to `false`
//!   on any tool failure or turn reset), OR via explicit human approval (`promote_l1_to_l2_human`).

use std::collections::HashSet;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::salience::SalienceSpan;

/// Memory tier identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryTier {
    /// Volatile in-memory SQLite scratchpad (`:memory:`).
    L1,
    /// Persistent file-backed SQLite + FTS5 knowledge base.
    L2,
}

impl MemoryTier {
    /// Short display label (`"L1"` or `"L2"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::L1 => "L1",
            Self::L2 => "L2",
        }
    }
}

/// Well-known L1 scratchpad entry source: emitted by the model (`mem_put`).
pub const L1_SOURCE_MODEL: &str = "model";
/// Well-known L1 scratchpad entry source: authored by a human user (e.g., Web Cockpit UI).
pub const L1_SOURCE_USER: &str = "user";
/// Well-known L1 scratchpad entry source: pinned automatically by Semantic Salience during Prefill.
///
/// Safety invariant: `auto_salience` entries stay strictly in L1 and MUST NEVER auto-promote to L2.
pub const L1_SOURCE_AUTO_SALIENCE: &str = "auto_salience";

/// A single entry stored in L1 or L2.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: i64,
    pub tier: MemoryTier,
    pub key: String,
    pub content: String,
    pub verified: bool,
    pub source: String,
    pub created_at: String,
    pub updated_at: String,
}

/// Type alias for L1 scratchpad entries (all [`MemoryEntry`] rows carry `pub source: String`).
pub type L1Entry = MemoryEntry;

/// Outcome category for `mem_put`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemPutStatus {
    /// Saved to L1 only (`auto_promote == false`).
    SavedL1Only,
    /// Saved to L1 and auto-promoted to L2 because `last_verified_ok == true`.
    PromotedToL2,
    /// Saved to L1, but automatic L2 promotion was blocked by the anti-poisoning gate.
    RejectedUnverifiedL2,
}

/// Detailed result returned by [`MemoryStore::mem_put`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemPutOutcome {
    pub l1_entry: MemoryEntry,
    pub promoted_to_l2: bool,
    pub l2_entry: Option<MemoryEntry>,
    pub status: MemPutStatus,
    pub message: String,
}

/// 2-tier external memory store (L1 volatile SQLite + L2 persistent FTS5 SQLite)
/// with anti-poisoning verification gating.
pub struct MemoryStore {
    l1: Connection,
    l2: Connection,
    last_verified_ok: bool,
}

impl MemoryStore {
    /// Opens an in-memory L1 SQLite database and a file-backed L2 SQLite+FTS5 database.
    pub fn open(l2_db_path: impl AsRef<Path>) -> Result<Self> {
        let l2_path = l2_db_path.as_ref();
        if let Some(parent) = l2_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create parent directory for L2 DB '{}'", l2_path.display())
            })?;
        }
        let l1 = Connection::open_in_memory().context("failed to open L1 SQLite :memory:")?;
        let l2 = Connection::open(l2_path)
            .with_context(|| format!("failed to open L2 SQLite DB '{}'", l2_path.display()))?;
        Self::init_connections(l1, l2)
    }

    /// Opens both L1 and L2 in `:memory:` (ideal for isolated unit/integration tests).
    pub fn open_in_memory() -> Result<Self> {
        let l1 = Connection::open_in_memory().context("failed to open L1 SQLite :memory:")?;
        let l2 = Connection::open_in_memory().context("failed to open L2 SQLite :memory:")?;
        Self::init_connections(l1, l2)
    }

    fn init_connections(l1: Connection, l2: Connection) -> Result<Self> {
        l1.execute_batch(
            "CREATE TABLE IF NOT EXISTS mem_l1 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL,
                content TEXT NOT NULL,
                verified INTEGER NOT NULL DEFAULT 0,
                source TEXT NOT NULL DEFAULT 'model',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );",
        )
        .context("failed to initialize L1 schema")?;

        l2.execute_batch(
            "PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS mem_l2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'verified_tool',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS mem_l2_fts USING fts5(
                key,
                content,
                content='mem_l2',
                content_rowid='id'
            );
            CREATE TRIGGER IF NOT EXISTS mem_l2_ai AFTER INSERT ON mem_l2 BEGIN
                INSERT INTO mem_l2_fts(rowid, key, content) VALUES (new.id, new.key, new.content);
            END;
            CREATE TRIGGER IF NOT EXISTS mem_l2_ad AFTER DELETE ON mem_l2 BEGIN
                INSERT INTO mem_l2_fts(mem_l2_fts, rowid, key, content)
                VALUES ('delete', old.id, old.key, old.content);
            END;
            CREATE TRIGGER IF NOT EXISTS mem_l2_au AFTER UPDATE ON mem_l2 BEGIN
                INSERT INTO mem_l2_fts(mem_l2_fts, rowid, key, content)
                VALUES ('delete', old.id, old.key, old.content);
                INSERT INTO mem_l2_fts(rowid, key, content) VALUES (new.id, new.key, new.content);
            END;",
        )
        .context("failed to initialize L2 SQLite + FTS5 schema")?;

        Ok(Self {
            l1,
            l2,
            last_verified_ok: false,
        })
    }

    /// Marks the verification gate as passed (call ONLY after `rust_check` OK or `calc` OK).
    pub fn mark_verified_ok(&mut self) {
        self.last_verified_ok = true;
    }

    /// Resets the verification gate to `false` (call on any tool failure or turn reset).
    pub fn clear_verified_ok(&mut self) {
        self.last_verified_ok = false;
    }

    /// Returns whether automatic L2 promotion is currently unlocked by a verified tool pass.
    pub fn is_verified_ok(&self) -> bool {
        self.last_verified_ok
    }

    // -------------------------------------------------------------------------
    // L1 Scratchpad operations
    // -------------------------------------------------------------------------

    /// Inserts a new entry into L1 scratchpad with default source (`"model"`).
    pub fn l1_insert(&self, key: &str, content: &str) -> Result<MemoryEntry> {
        self.l1_insert_with_meta(key, content, false, L1_SOURCE_MODEL)
    }

    /// Inserts a new entry into L1 scratchpad with default source (`"model"`).
    ///
    /// Strictly L1-only: never promotes to L2 regardless of `last_verified_ok`.
    pub fn l1_put(&self, key: &str, content: &str) -> Result<MemoryEntry> {
        self.l1_put_with_source(key, content, L1_SOURCE_MODEL)
    }

    /// Inserts a new entry into L1 scratchpad with an explicit `source` tag
    /// (`"model"`, `"user"`, or `"auto_salience"`).
    ///
    /// Safety invariant (anti-poisoning): strictly L1-only (`verified = false`),
    /// and MUST NEVER auto-promote to L2 even when `last_verified_ok == true`.
    pub fn l1_put_with_source(
        &self,
        key: &str,
        content: &str,
        source: &str,
    ) -> Result<MemoryEntry> {
        let normalized = normalize_l1_source(source);
        self.l1_insert_with_meta(key, content, false, normalized)
    }

    /// Alias for [`Self::l1_put_with_source`].
    pub fn l1_insert_with_source(
        &self,
        key: &str,
        content: &str,
        source: &str,
    ) -> Result<MemoryEntry> {
        self.l1_put_with_source(key, content, source)
    }

    /// Finds an existing L1 entry matching exact `content` (case-sensitive, trimmed) and `source`, if any.
    pub fn l1_find_by_content_and_source(
        &self,
        content: &str,
        source: &str,
    ) -> Result<Option<MemoryEntry>> {
        let content = content.trim();
        let source = normalize_l1_source(source);
        self.l1
            .query_row(
                "SELECT id, key, content, verified, source, created_at, updated_at
                 FROM mem_l1
                 WHERE content = ?1 AND source = ?2
                 ORDER BY id DESC
                 LIMIT 1",
                params![content, source],
                |row| {
                    Ok(MemoryEntry {
                        id: row.get(0)?,
                        tier: MemoryTier::L1,
                        key: row.get(1)?,
                        content: row.get(2)?,
                        verified: row.get::<_, i32>(3)? != 0,
                        source: row.get(4)?,
                        created_at: row.get(5)?,
                        updated_at: row.get(6)?,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    /// Deduplicates/upserts an L1 entry by exact `(content, source)` text, updating its `key` and
    /// `updated_at` timestamp if already present, or inserting a fresh L1 row otherwise.
    ///
    /// Strictly L1-only (`verified = false`); never touches L2.
    pub fn l1_upsert_with_source(
        &self,
        key: &str,
        content: &str,
        source: &str,
    ) -> Result<MemoryEntry> {
        let trimmed_key = key.trim();
        let trimmed_content = content.trim();
        let normalized_source = normalize_l1_source(source);
        if let Some(existing) =
            self.l1_find_by_content_and_source(trimmed_content, normalized_source)?
        {
            let ts = now_iso8601_utc();
            self.l1.execute(
                "UPDATE mem_l1 SET key = ?1, updated_at = ?2 WHERE id = ?3",
                params![trimmed_key, ts, existing.id],
            )?;
            Ok(MemoryEntry {
                key: trimmed_key.to_string(),
                updated_at: ts,
                ..existing
            })
        } else {
            self.l1_insert_with_meta(trimmed_key, trimmed_content, false, normalized_source)
        }
    }

    fn l1_insert_with_meta(
        &self,
        key: &str,
        content: &str,
        verified: bool,
        source: &str,
    ) -> Result<MemoryEntry> {
        let key = key.trim();
        let content = content.trim();
        let ts = now_iso8601_utc();
        self.l1.execute(
            "INSERT INTO mem_l1 (key, content, verified, source, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![key, content, i32::from(verified), source, ts, ts],
        )?;
        let id = self.l1.last_insert_rowid();
        Ok(MemoryEntry {
            id,
            tier: MemoryTier::L1,
            key: key.to_string(),
            content: content.to_string(),
            verified,
            source: source.to_string(),
            created_at: ts.clone(),
            updated_at: ts,
        })
    }

    /// Updates an existing L1 entry's content (and optionally key).
    pub fn l1_update(
        &self,
        id: i64,
        key: Option<&str>,
        content: &str,
    ) -> Result<Option<MemoryEntry>> {
        let ts = now_iso8601_utc();
        let content = content.trim();
        let changed = match key {
            Some(k) if !k.trim().is_empty() => self.l1.execute(
                "UPDATE mem_l1 SET key = ?1, content = ?2, updated_at = ?3 WHERE id = ?4",
                params![k.trim(), content, ts, id],
            )?,
            _ => self.l1.execute(
                "UPDATE mem_l1 SET content = ?1, updated_at = ?2 WHERE id = ?3",
                params![content, ts, id],
            )?,
        };
        if changed == 0 {
            return Ok(None);
        }
        self.l1_get(id)
    }

    /// Fetches a single L1 entry by ID.
    pub fn l1_get(&self, id: i64) -> Result<Option<MemoryEntry>> {
        self.l1
            .query_row(
                "SELECT id, key, content, verified, source, created_at, updated_at
                 FROM mem_l1 WHERE id = ?1",
                params![id],
                |row| {
                    Ok(MemoryEntry {
                        id: row.get(0)?,
                        tier: MemoryTier::L1,
                        key: row.get(1)?,
                        content: row.get(2)?,
                        verified: row.get::<_, i32>(3)? != 0,
                        source: row.get(4)?,
                        created_at: row.get(5)?,
                        updated_at: row.get(6)?,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    /// Deletes an L1 entry by ID. Returns `true` if a row was removed.
    pub fn l1_delete(&self, id: i64) -> Result<bool> {
        let n = self
            .l1
            .execute("DELETE FROM mem_l1 WHERE id = ?1", params![id])?;
        Ok(n > 0)
    }

    /// Lists all L1 entries ordered newest-first.
    pub fn l1_list(&self) -> Result<Vec<MemoryEntry>> {
        let mut stmt = self.l1.prepare(
            "SELECT id, key, content, verified, source, created_at, updated_at
             FROM mem_l1 ORDER BY id DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(MemoryEntry {
                id: row.get(0)?,
                tier: MemoryTier::L1,
                key: row.get(1)?,
                content: row.get(2)?,
                verified: row.get::<_, i32>(3)? != 0,
                source: row.get(4)?,
                created_at: row.get(5)?,
                updated_at: row.get(6)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Searches L1 entries by substring/token relevance (newest tie-broken).
    pub fn l1_search(&self, query: &str, limit: usize) -> Result<Vec<MemoryEntry>> {
        let q = query.trim();
        if limit == 0 {
            return Ok(Vec::new());
        }
        if q.is_empty() {
            return Ok(self.l1_list()?.into_iter().take(limit).collect());
        }

        let entries = self.l1_list()?;
        let q_lower = q.to_lowercase();
        let terms: Vec<String> = q_lower
            .split_whitespace()
            .filter(|t| !t.is_empty())
            .map(ToOwned::to_owned)
            .collect();

        let mut scored: Vec<(usize, MemoryEntry)> = entries
            .into_iter()
            .filter_map(|e| {
                let hay_key = e.key.to_lowercase();
                let hay_content = e.content.to_lowercase();
                let mut score = 0usize;
                if hay_key == q_lower {
                    score += 100;
                } else if hay_key.contains(&q_lower) {
                    score += 40;
                }
                if hay_content.contains(&q_lower) {
                    score += 20;
                }
                for term in &terms {
                    if hay_key.contains(term) {
                        score += 10;
                    }
                    if hay_content.contains(term) {
                        score += 5;
                    }
                }
                if score > 0 { Some((score, e)) } else { None }
            })
            .collect();

        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.id.cmp(&a.1.id)));
        Ok(scored.into_iter().take(limit).map(|(_, e)| e).collect())
    }

    /// Decodes extracted [`SalienceSpan`]s from `observed_tokens`, trims empty/whitespace-only
    /// spans, deduplicates/upserts identical span text into L1 with `source = "auto_salience"`,
    /// and returns the pinned L1 entries.
    ///
    /// Safety invariant (anti-poisoning): auto-salience entries stay strictly in L1
    /// (`verified = false`, `source = "auto_salience"`) and MUST NEVER auto-promote to L2,
    /// even when `self.is_verified_ok() == true`.
    pub fn pin_salience_spans<T, F>(
        &self,
        spans: &[SalienceSpan],
        observed_tokens: &[T],
        decode: F,
    ) -> Result<Vec<MemoryEntry>>
    where
        F: Fn(&[T]) -> String,
    {
        let mut pinned = Vec::new();
        let mut seen_texts = HashSet::new();
        let total_tokens = observed_tokens.len();

        for span in spans {
            let start = span.start.min(total_tokens);
            let end = span.end.min(total_tokens);
            if start >= end {
                continue;
            }
            let decoded = decode(&observed_tokens[start..end]);
            let trimmed = decoded.trim();
            if trimmed.is_empty() {
                continue;
            }
            if !seen_texts.insert(trimmed.to_string()) {
                continue;
            }
            let key = format!(
                "salience:{}:{}..{}",
                span.axis.as_str().to_ascii_lowercase(),
                start,
                end
            );
            let entry = self.l1_upsert_with_source(&key, trimmed, L1_SOURCE_AUTO_SALIENCE)?;
            pinned.push(entry);
        }

        Ok(pinned)
    }

    /// Clears all entries in L1 scratchpad.
    pub fn l1_clear(&self) -> Result<usize> {
        let n = self.l1.execute("DELETE FROM mem_l1", [])?;
        Ok(n)
    }

    // -------------------------------------------------------------------------
    // L2 Persistent RAG (SQLite + FTS5)
    // -------------------------------------------------------------------------

    fn l2_insert(&self, key: &str, content: &str, source: &str) -> Result<MemoryEntry> {
        let key = key.trim();
        let content = content.trim();
        let ts = now_iso8601_utc();
        self.l2.execute(
            "INSERT INTO mem_l2 (key, content, source, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![key, content, source, ts, ts],
        )?;
        let id = self.l2.last_insert_rowid();
        Ok(MemoryEntry {
            id,
            tier: MemoryTier::L2,
            key: key.to_string(),
            content: content.to_string(),
            verified: true,
            source: source.to_string(),
            created_at: ts.clone(),
            updated_at: ts,
        })
    }

    /// Lists all L2 persistent entries ordered newest-first.
    pub fn l2_list(&self) -> Result<Vec<MemoryEntry>> {
        let mut stmt = self.l2.prepare(
            "SELECT id, key, content, source, created_at, updated_at
             FROM mem_l2 ORDER BY id DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(MemoryEntry {
                id: row.get(0)?,
                tier: MemoryTier::L2,
                key: row.get(1)?,
                content: row.get(2)?,
                verified: true,
                source: row.get(3)?,
                created_at: row.get(4)?,
                updated_at: row.get(5)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Deletes an L2 entry by ID (FTS5 index stays synchronized via SQLite trigger).
    pub fn l2_delete(&self, id: i64) -> Result<bool> {
        let n = self
            .l2
            .execute("DELETE FROM mem_l2 WHERE id = ?1", params![id])?;
        Ok(n > 0)
    }

    /// Searches L2 persistent RAG using FTS5 BM25 ranking, gracefully falling back to
    /// `LIKE` substring matching if the query contains punctuation / CJK / syntax unsupported by FTS5.
    pub fn l2_search(&self, query: &str, limit: usize) -> Result<Vec<MemoryEntry>> {
        let q = query.trim();
        if limit == 0 {
            return Ok(Vec::new());
        }
        if q.is_empty() {
            return Ok(self.l2_list()?.into_iter().take(limit).collect());
        }

        // 1. Try FTS5 query (safely sanitized into quoted OR/AND phrase tokens).
        if let Some(fts_query) = build_safe_fts5_query(q)
            && let Ok(fts_hits) = self.l2_search_fts5_raw(&fts_query, limit)
            && !fts_hits.is_empty()
        {
            return Ok(fts_hits);
        }

        // 2. Fallback to LIKE search (handles punctuation like `Result<T, E>` or partial CJK).
        self.l2_search_like(q, limit)
    }

    fn l2_search_fts5_raw(&self, fts_query: &str, limit: usize) -> rusqlite::Result<Vec<MemoryEntry>> {
        let mut stmt = self.l2.prepare(
            "SELECT m.id, m.key, m.content, m.source, m.created_at, m.updated_at
             FROM mem_l2_fts f
             JOIN mem_l2 m ON m.id = f.rowid
             WHERE mem_l2_fts MATCH ?1
             ORDER BY bm25(mem_l2_fts), m.id DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![fts_query, limit as i64], |row| {
            Ok(MemoryEntry {
                id: row.get(0)?,
                tier: MemoryTier::L2,
                key: row.get(1)?,
                content: row.get(2)?,
                verified: true,
                source: row.get(3)?,
                created_at: row.get(4)?,
                updated_at: row.get(5)?,
            })
        })?;
        rows.collect()
    }

    fn l2_search_like(&self, query: &str, limit: usize) -> Result<Vec<MemoryEntry>> {
        let pattern = format!("%{}%", escape_like(query));
        let mut stmt = self.l2.prepare(
            "SELECT id, key, content, source, created_at, updated_at
             FROM mem_l2
             WHERE key LIKE ?1 ESCAPE '\\' OR content LIKE ?1 ESCAPE '\\'
             ORDER BY id DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![pattern, limit as i64], |row| {
            Ok(MemoryEntry {
                id: row.get(0)?,
                tier: MemoryTier::L2,
                key: row.get(1)?,
                content: row.get(2)?,
                verified: true,
                source: row.get(3)?,
                created_at: row.get(4)?,
                updated_at: row.get(5)?,
            })
        })?;
        let mut hits: Vec<MemoryEntry> = rows.collect::<rusqlite::Result<Vec<_>>>()?;

        // If full-string LIKE had no hits and query has multiple terms, try per-term LIKE.
        if hits.is_empty() {
            let terms: Vec<&str> = query.split_whitespace().filter(|t| t.len() >= 2).collect();
            let mut seen = HashSet::new();
            for term in terms {
                if hits.len() >= limit {
                    break;
                }
                let tpat = format!("%{}%", escape_like(term));
                let mut tstmt = self.l2.prepare(
                    "SELECT id, key, content, source, created_at, updated_at
                     FROM mem_l2
                     WHERE key LIKE ?1 ESCAPE '\\' OR content LIKE ?1 ESCAPE '\\'
                     ORDER BY id DESC
                     LIMIT ?2",
                )?;
                let trows = tstmt.query_map(params![tpat, limit as i64], |row| {
                    Ok(MemoryEntry {
                        id: row.get(0)?,
                        tier: MemoryTier::L2,
                        key: row.get(1)?,
                        content: row.get(2)?,
                        verified: true,
                        source: row.get(3)?,
                        created_at: row.get(4)?,
                        updated_at: row.get(5)?,
                    })
                })?;
                for row in trows {
                    let entry = row?;
                    if seen.insert(entry.id) {
                        hits.push(entry);
                        if hits.len() >= limit {
                            break;
                        }
                    }
                }
            }
        }
        Ok(hits)
    }

    // -------------------------------------------------------------------------
    // Unified Tool Operations & Verification Gate
    // -------------------------------------------------------------------------

    /// Searches L1 first, then L2 (FTS5), returning up to `limit` deduplicated snippets.
    pub fn mem_get(&self, query: &str, limit: usize) -> Result<Vec<MemoryEntry>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut results = Vec::new();
        let mut seen = HashSet::new();

        for entry in self.l1_search(query, limit)? {
            let sig = (entry.key.clone(), entry.content.clone());
            if seen.insert(sig) {
                results.push(entry);
                if results.len() >= limit {
                    return Ok(results);
                }
            }
        }

        let remaining = limit - results.len();
        for entry in self.l2_search(query, remaining + 2)? {
            let sig = (entry.key.clone(), entry.content.clone());
            if seen.insert(sig) {
                results.push(entry);
                if results.len() >= limit {
                    break;
                }
            }
        }

        Ok(results)
    }

    /// Writes `key | content` to L1, and applies the Anti-Memory-Poisoning Verification Gate
    /// for automatic promotion to L2.
    pub fn mem_put(
        &mut self,
        key: &str,
        content: &str,
        auto_promote: bool,
    ) -> Result<MemPutOutcome> {
        let verified = self.last_verified_ok;
        let l1_entry = self.l1_insert_with_meta(key, content, verified, "model")?;

        if !auto_promote {
            return Ok(MemPutOutcome {
                l1_entry,
                promoted_to_l2: false,
                l2_entry: None,
                status: MemPutStatus::SavedL1Only,
                message: "SAVED (L1)".to_string(),
            });
        }

        if verified {
            let l2_entry = self.l2_insert(key, content, "verified_tool")?;
            Ok(MemPutOutcome {
                l1_entry,
                promoted_to_l2: true,
                l2_entry: Some(l2_entry),
                status: MemPutStatus::PromotedToL2,
                message: "PROMOTED (L2)".to_string(),
            })
        } else {
            Ok(MemPutOutcome {
                l1_entry,
                promoted_to_l2: false,
                l2_entry: None,
                status: MemPutStatus::RejectedUnverifiedL2,
                message: "SAVED (L1); L2 promotion requires verified OK or human approval"
                    .to_string(),
            })
        }
    }

    /// Explicitly promotes an L1 entry into L2 via human approval (e.g., from the Web Cockpit UI),
    /// bypassing the automated tool verification flag safely.
    pub fn promote_l1_to_l2_human(&self, l1_id: i64) -> Result<Option<MemoryEntry>> {
        let Some(entry) = self.l1_get(l1_id)? else {
            return Ok(None);
        };
        let l2_entry = self.l2_insert(&entry.key, &entry.content, "human_approved")?;
        let ts = now_iso8601_utc();
        self.l1.execute(
            "UPDATE mem_l1 SET verified = 1, updated_at = ?1 WHERE id = ?2",
            params![ts, l1_id],
        )?;
        Ok(Some(l2_entry))
    }

    /// Convenience alias for [`Self::promote_l1_to_l2_human`]: promotes an L1 entry to L2
    /// strictly via explicit human approval.
    pub fn promote_l1_to_l2(&self, l1_id: i64) -> Result<Option<MemoryEntry>> {
        self.promote_l1_to_l2_human(l1_id)
    }
}

fn normalize_l1_source(source: &str) -> &str {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        L1_SOURCE_MODEL
    } else {
        trimmed
    }
}

/// Free-function wrapper around [`MemoryStore::pin_salience_spans`]: decodes extracted
/// [`SalienceSpan`]s, trims empty/whitespace-only spans, deduplicates/upserts identical span text
/// into L1 with `source = "auto_salience"`, and never touches L2.
pub fn pin_salience_spans<T, F>(
    store: &MemoryStore,
    spans: &[SalienceSpan],
    observed_tokens: &[T],
    decode: F,
) -> Result<Vec<MemoryEntry>>
where
    F: Fn(&[T]) -> String,
{
    store.pin_salience_spans(spans, observed_tokens, decode)
}

fn build_safe_fts5_query(query: &str) -> Option<String> {
    let tokens: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
        .map(|s| format!("\"{}\"", s.replace('"', "\"\"")))
        .collect();
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" OR "))
    }
}

fn escape_like(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

/// Pure-Rust UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SSZ`) without external datetime crates.
pub(crate) fn now_iso8601_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format_unix_secs_utc(secs)
}

/// Converts Unix epoch seconds into `YYYY-MM-DDTHH:MM:SSZ` using Howard Hinnant's civil calendar formula.
pub(crate) fn format_unix_secs_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anti_poisoning_gate_blocks_unverified_and_allows_verified_and_human() {
        let mut store = MemoryStore::open_in_memory().unwrap();
        assert!(!store.is_verified_ok());

        // 1. Unverified mem_put saves to L1 ONLY and rejects L2 auto-promotion.
        let r1 = store
            .mem_put("guess", "unverified claim", true)
            .unwrap();
        assert_eq!(r1.status, MemPutStatus::RejectedUnverifiedL2);
        assert!(!r1.promoted_to_l2);
        assert!(r1.l2_entry.is_none());
        assert_eq!(store.l1_list().unwrap().len(), 1);
        assert!(store.l2_list().unwrap().is_empty());

        // 2. Human approval promotes L1 -> L2 cleanly.
        let promoted = store
            .promote_l1_to_l2_human(r1.l1_entry.id)
            .unwrap()
            .expect("L1 entry should exist");
        assert_eq!(promoted.tier, MemoryTier::L2);
        assert_eq!(promoted.source, "human_approved");
        assert_eq!(store.l2_list().unwrap().len(), 1);

        // 3. Verified OK allows automatic L2 promotion.
        store.mark_verified_ok();
        let r2 = store
            .mem_put("rust_pattern", "Result<i32, String> compiles cleanly", true)
            .unwrap();
        assert_eq!(r2.status, MemPutStatus::PromotedToL2);
        assert!(r2.promoted_to_l2);
        assert_eq!(store.l2_list().unwrap().len(), 2);

        // 4. FTS5 search + punctuation LIKE fallback both work.
        let fts_hits = store.l2_search("rust_pattern compiles", 3).unwrap();
        assert_eq!(fts_hits.len(), 1);
        let punct_hits = store.l2_search("Result<i32, String>", 3).unwrap();
        assert_eq!(punct_hits.len(), 1);
    }

    #[test]
    fn l1_source_column_supports_model_user_and_auto_salience_without_l2_promotion() {
        let mut store = MemoryStore::open_in_memory().unwrap();
        // Even if the tool verification gate is currently unlocked, L1 direct/auto_salience puts
        // MUST NEVER auto-promote to L2.
        store.mark_verified_ok();
        assert!(store.is_verified_ok());

        let e_default: L1Entry = store.l1_put("k_model", "model scratchpad").unwrap();
        assert_eq!(e_default.source, L1_SOURCE_MODEL);
        assert!(!e_default.verified);

        let e_user = store
            .l1_put_with_source("k_user", "user note", L1_SOURCE_USER)
            .unwrap();
        assert_eq!(e_user.source, L1_SOURCE_USER);
        assert!(!e_user.verified);

        let e_sal = store
            .l1_put_with_source(
                "salience:micro:0..12",
                "7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a",
                L1_SOURCE_AUTO_SALIENCE,
            )
            .unwrap();
        assert_eq!(e_sal.source, L1_SOURCE_AUTO_SALIENCE);
        assert!(!e_sal.verified);

        // L2 MUST remain completely empty!
        assert!(store.l2_list().unwrap().is_empty());

        // Deduplicating upsert updates key without duplicating identical auto_salience text.
        let e_sal_dup = store
            .l1_upsert_with_source(
                "salience:macro:0..12",
                "7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a",
                L1_SOURCE_AUTO_SALIENCE,
            )
            .unwrap();
        assert_eq!(e_sal_dup.id, e_sal.id);
        assert_eq!(e_sal_dup.key, "salience:macro:0..12");
        assert_eq!(e_sal_dup.source, L1_SOURCE_AUTO_SALIENCE);
        assert_eq!(store.l1_list().unwrap().len(), 3);
        assert!(store.l2_list().unwrap().is_empty());

        // Explicit human approval promotes auto_salience L1 entry cleanly.
        let promoted = store
            .promote_l1_to_l2(e_sal.id)
            .unwrap()
            .expect("auto_salience entry should promote on human approval");
        assert_eq!(promoted.tier, MemoryTier::L2);
        assert_eq!(promoted.source, "human_approved");
        assert_eq!(store.l2_list().unwrap().len(), 1);
    }

    #[test]
    fn pin_salience_spans_trims_deduplicates_and_never_touches_l2() {
        use crate::salience::SalienceAxis;

        let mut store = MemoryStore::open_in_memory().unwrap();
        // Even with verification gate unlocked, pin_salience_spans must stay strictly in L1.
        store.mark_verified_ok();

        let text = "   UUID: 7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a   7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a";
        let bytes_u32: Vec<u32> = text.as_bytes().iter().map(|&b| b as u32).collect();
        let uuid_start = text.find("7f3c9a12").unwrap();
        let uuid_end = uuid_start + 36;
        let uuid2_start = text.rfind("7f3c9a12").unwrap();
        let uuid2_end = uuid2_start + 36;

        let spans = vec![
            // Whitespace-only span -> must be skipped.
            SalienceSpan {
                start: 0,
                end: 3,
                score: 20.0,
                axis: SalienceAxis::Micro,
            },
            // First UUID occurrence -> pinned.
            SalienceSpan {
                start: uuid_start,
                end: uuid_end,
                score: 18.5,
                axis: SalienceAxis::Micro,
            },
            // Duplicate identical UUID span in same batch -> deduplicated.
            SalienceSpan {
                start: uuid2_start,
                end: uuid2_end,
                score: 15.0,
                axis: SalienceAxis::Macro,
            },
            // Empty/OOB span -> safely skipped.
            SalienceSpan {
                start: 999,
                end: 1024,
                score: 10.0,
                axis: SalienceAxis::Violation,
            },
        ];

        let decode_u32 = |ids: &[u32]| {
            let bs: Vec<u8> = ids.iter().filter_map(|&x| u8::try_from(x).ok()).collect();
            String::from_utf8_lossy(&bs).into_owned()
        };

        let pinned = pin_salience_spans(&store, &spans, &bytes_u32, decode_u32).unwrap();
        assert_eq!(pinned.len(), 1);
        assert_eq!(pinned[0].content, "7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a");
        assert_eq!(pinned[0].source, L1_SOURCE_AUTO_SALIENCE);
        assert_eq!(pinned[0].tier, MemoryTier::L1);
        assert!(!pinned[0].verified);
        assert!(store.l2_list().unwrap().is_empty());

        // Second call with `&[usize]` tokens and identical UUID upserts rather than duplicating.
        let bytes_usize: Vec<usize> = text.as_bytes().iter().map(|&b| b as usize).collect();
        let pinned2 = store
            .pin_salience_spans(
                &[SalienceSpan {
                    start: uuid_start,
                    end: uuid_end,
                    score: 19.0,
                    axis: SalienceAxis::Violation,
                }],
                &bytes_usize,
                |ids: &[usize]| {
                    let bs: Vec<u8> = ids.iter().filter_map(|&x| u8::try_from(x).ok()).collect();
                    String::from_utf8_lossy(&bs).into_owned()
                },
            )
            .unwrap();
        assert_eq!(pinned2.len(), 1);
        assert_eq!(pinned2[0].id, pinned[0].id);
        assert_eq!(store.l1_list().unwrap().len(), 1);
        assert!(store.l2_list().unwrap().is_empty());

        // Retrievable via mem_get.
        let hits = store.mem_get("7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a", 3).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].source, L1_SOURCE_AUTO_SALIENCE);
    }
}
