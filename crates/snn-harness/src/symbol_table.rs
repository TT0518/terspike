//! Layer A: Zero-overhead Symbol Virtualization (`SymbolTable` & `StreamExpander`).
//!
//! Replaces high-entropy opaque identifiers (UUIDs, long HEX hashes/keys, IPv4/IPv6
//! addresses, MAC addresses, and high-entropy device/serial IDs) with deterministic
//! session aliases (`ID_1`, `ID_2`, ...) before tokenization, and expands them back
//! 100% losslessly during streaming or non-streaming output.
//!
//! Pure `std` implementation with zero external regex dependencies.

use std::collections::HashMap;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::str::FromStr;

/// Session-scoped bidirectional table mapping opaque identifiers to short aliases
/// (`ID_1`, `ID_2`, ...) and back.
///
/// Designed to persist across model state `/reset` turns until explicitly cleared
/// via [`SymbolTable::clear`].
#[derive(Debug, Clone, Default)]
pub struct SymbolTable {
    raw_to_alias: HashMap<String, String>,
    alias_to_raw: HashMap<String, String>,
    ordered: Vec<(String, String)>,
}

impl SymbolTable {
    /// Creates an empty [`SymbolTable`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Scans `input` and replaces strict opaque identifiers with deterministic session
    /// aliases (`ID_1`, `ID_2`, ...). Repeated occurrences of the exact same raw value
    /// always map to the same alias.
    ///
    /// Non-destructive guardrails preserve ordinary numbers (`120`, `3.14`, `-42`, `0x10`,
    /// `2026-12-29`), ordinary English/Japanese text, regular code identifiers
    /// (`binary_search_first`), existing aliases (`ID_1`), and TerSpike control tags
    /// (`<|call|>`, `</|call|>`, `<|obs|>`, `</|obs|>`, `<|user|>`, `<|assistant|>`,
    /// `<|think|>`, `<|/think|>`, `<|eos|>`).
    pub fn virtualize(&mut self, input: &str) -> String {
        if input.is_empty() {
            return String::new();
        }

        let bytes = input.as_bytes();
        let len = bytes.len();
        let mut out = String::with_capacity(len);
        let mut i = 0usize;

        while i < len {
            let b = bytes[i];

            // 1. Guardrail: skip TerSpike control tags (`<|...|>`, `</|...|>`).
            if b == b'<'
                && let Some(tag_end) = match_control_tag(bytes, i)
            {
                out.push_str(&input[i..tag_end]);
                i = tag_end;
                continue;
            }

            // 2. Fast path: only ASCII alnum at a word boundary, or `:` (for `::...` IPv6),
            // can start an opaque identifier.
            let can_start = if b.is_ascii_alphanumeric() {
                i == 0 || !is_ident_byte(bytes[i - 1])
            } else if b == b':' {
                i == 0 || (!is_ident_byte(bytes[i - 1]) && bytes[i - 1] != b':' && bytes[i - 1] != b'.')
            } else {
                false
            };
            if can_start
                && let Some(end) = match_opaque_identifier(input, bytes, i)
            {
                let raw = &input[i..end];
                let alias = self.intern(raw);
                out.push_str(alias);
                i = end;
                continue;
            }

            // Advance by one full UTF-8 character to keep non-ASCII (e.g. Japanese) intact.
            let ch = input[i..].chars().next().expect("valid UTF-8 boundary");
            out.push(ch);
            i += ch.len_utf8();
        }

        out
    }

    /// Non-streaming exact replacement of known `ID_<digits>` aliases in `text`,
    /// respecting ASCII identifier boundaries (`ID_10` != `ID_1` + `0`, `ID_foo` untouched).
    pub fn expand(&self, text: &str) -> String {
        if text.is_empty() || self.alias_to_raw.is_empty() {
            return text.to_string();
        }

        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut out = String::with_capacity(len);
        let mut i = 0usize;

        while i < len {
            if bytes[i] == b'I'
                && i + 3 < len
                && bytes[i + 1] == b'D'
                && bytes[i + 2] == b'_'
                && bytes[i + 3].is_ascii_digit()
                && !prev_is_ident_byte(bytes, i)
            {
                let mut end = i + 3;
                while end < len && bytes[end].is_ascii_digit() {
                    end += 1;
                }
                if !next_is_ident_byte(bytes, end)
                    && let Some(raw) = self.alias_to_raw.get(&text[i..end])
                {
                    out.push_str(raw);
                    i = end;
                    continue;
                }
            }

            let ch = text[i..].chars().next().expect("valid UTF-8 boundary");
            out.push(ch);
            i += ch.len_utf8();
        }

        out
    }

    /// Looks up the original raw identifier for an alias such as `"ID_1"`.
    pub fn lookup_raw(&self, alias: &str) -> Option<&str> {
        self.alias_to_raw.get(alias).map(String::as_str)
    }

    /// Looks up the assigned alias for a previously virtualized raw identifier.
    pub fn lookup_alias(&self, raw: &str) -> Option<&str> {
        self.raw_to_alias.get(raw).map(String::as_str)
    }

    /// Returns the number of registered symbol mappings in this session.
    pub fn len(&self) -> usize {
        self.ordered.len()
    }

    /// Returns `true` if no symbols have been virtualized yet.
    pub fn is_empty(&self) -> bool {
        self.ordered.is_empty()
    }

    /// Clears all symbol mappings (explicit session reset).
    pub fn clear(&mut self) {
        self.raw_to_alias.clear();
        self.alias_to_raw.clear();
        self.ordered.clear();
    }

    /// Returns all registered `(alias, raw)` mappings in deterministic insertion order.
    pub fn entries(&self) -> Vec<(String, String)> {
        self.ordered.clone()
    }

    fn intern(&mut self, raw: &str) -> &str {
        if !self.raw_to_alias.contains_key(raw) {
            let next_id = self.ordered.len() + 1;
            let alias = format!("ID_{next_id}");
            let raw_owned = raw.to_string();
            self.raw_to_alias.insert(raw_owned.clone(), alias.clone());
            self.alias_to_raw.insert(alias.clone(), raw_owned.clone());
            self.ordered.push((alias, raw_owned));
        }
        self.raw_to_alias
            .get(raw)
            .map(String::as_str)
            .expect("just inserted")
    }
}

/// Streaming reverse expander for [`SymbolTable`] with a bounded trailing holdback buffer.
///
/// Holds back only a trailing partial alias candidate (`I`, `ID`, `ID_`, or unterminated
/// `ID_<digits>`) so aliases split across arbitrary token/chunk boundaries expand 100%
/// losslessly while non-alias text streams out with minimal latency.
#[derive(Debug, Clone, Default)]
pub struct StreamExpander {
    pending: String,
    prev_was_ident: bool,
    stalled_pushes: usize,
}

/// Maximum consecutive non-advancing pushes before forcing a safe flush of `pending`.
const MAX_STALLED_HOLDBACK_PUSHES: usize = 2;

/// Upper bound on held digit count after `ID_` to keep the holdback buffer tiny even on
/// adversarial streams.
const MAX_ALIAS_DIGITS: usize = 18;

impl StreamExpander {
    /// Creates a new empty [`StreamExpander`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds the next decoded text `chunk` and returns all text that is safe to emit now.
    pub fn push(&mut self, chunk: &str, table: &SymbolTable) -> String {
        if chunk.is_empty() {
            if !self.pending.is_empty() {
                self.stalled_pushes += 1;
                if self.stalled_pushes >= MAX_STALLED_HOLDBACK_PUSHES {
                    return self.flush_pending_as_complete(table);
                }
            }
            return String::new();
        }

        self.stalled_pushes = 0;

        let mut buf = std::mem::take(&mut self.pending);
        buf.push_str(chunk);

        let bytes = buf.as_bytes();
        let len = bytes.len();
        let mut out = String::with_capacity(len);
        let mut i = 0usize;

        while i < len {
            let at_ident_start = if i == 0 {
                !self.prev_was_ident
            } else {
                !is_ident_byte(bytes[i - 1])
            };

            if bytes[i] == b'I' && at_ident_start {
                let rem = &bytes[i..];
                match classify_alias_prefix(rem) {
                    AliasMatch::Complete(alias_len) => {
                        let alias = &buf[i..i + alias_len];
                        if let Some(raw) = table.lookup_raw(alias) {
                            out.push_str(raw);
                        } else {
                            out.push_str(alias);
                        }
                        i += alias_len;
                        // Next byte (if any) is guaranteed non-ident, so we update on emission below.
                        continue;
                    }
                    AliasMatch::Holdback => {
                        // Hold back ONLY this trailing candidate (`I`, `ID`, `ID_`, `ID_<digits>`).
                        self.prev_was_ident = if i == 0 {
                            self.prev_was_ident
                        } else {
                            is_ident_byte(bytes[i - 1])
                        };
                        self.pending.push_str(&buf[i..]);
                        return out;
                    }
                    AliasMatch::NoMatch => {}
                }
            }

            let ch = buf[i..].chars().next().expect("valid UTF-8 boundary");
            out.push(ch);
            i += ch.len_utf8();
        }

        // Everything in `buf` was emitted; update boundary state from the last byte of `buf`.
        self.prev_was_ident = bytes.last().copied().is_some_and(is_ident_byte);
        out
    }

    /// Resolves and flushes any remaining held-back candidate at end-of-stream, then resets.
    pub fn finish(&mut self, table: &SymbolTable) -> String {
        let out = self.flush_pending_as_complete(table);
        self.reset();
        out
    }

    /// Clears internal holdback and boundary state without emitting.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.prev_was_ident = false;
        self.stalled_pushes = 0;
    }

    fn flush_pending_as_complete(&mut self, table: &SymbolTable) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let pending = std::mem::take(&mut self.pending);
        self.stalled_pushes = 0;
        let out = if !self.prev_was_ident && is_exact_alias(&pending) {
            table
                .lookup_raw(&pending)
                .map(str::to_string)
                .unwrap_or(pending)
        } else {
            pending
        };
        self.prev_was_ident = out.as_bytes().last().copied().is_some_and(is_ident_byte);
        out
    }
}

enum AliasMatch {
    /// Complete `ID_<digits>` terminated by a non-identifier boundary inside the current buffer.
    Complete(usize),
    /// Trailing partial prefix (`I`, `ID`, `ID_`, or `ID_<digits>` touching buffer end).
    Holdback,
    /// Definitely not an alias.
    NoMatch,
}

fn classify_alias_prefix(rem: &[u8]) -> AliasMatch {
    debug_assert_eq!(rem.first().copied(), Some(b'I'));
    let len = rem.len();
    if len == 1 {
        return AliasMatch::Holdback; // "I"
    }
    if rem[1] != b'D' {
        return AliasMatch::NoMatch;
    }
    if len == 2 {
        return AliasMatch::Holdback; // "ID"
    }
    if rem[2] != b'_' {
        return AliasMatch::NoMatch;
    }
    if len == 3 {
        return AliasMatch::Holdback; // "ID_"
    }
    if !rem[3].is_ascii_digit() {
        return AliasMatch::NoMatch; // e.g. "ID_foo"
    }

    let mut pos = 3usize;
    while pos < len && rem[pos].is_ascii_digit() {
        pos += 1;
    }

    if pos == len {
        // Still at end of buffer: wait for next chunk unless unreasonably long.
        if pos - 3 <= MAX_ALIAS_DIGITS {
            AliasMatch::Holdback
        } else {
            AliasMatch::NoMatch
        }
    } else if is_ident_byte(rem[pos]) {
        // e.g. "ID_1a" or "ID_1_bar" — not a standalone alias.
        AliasMatch::NoMatch
    } else {
        // Terminated by whitespace, punctuation, newline, or UTF-8 lead byte (e.g. CJK).
        AliasMatch::Complete(pos)
    }
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn prev_is_ident_byte(bytes: &[u8], i: usize) -> bool {
    i > 0 && is_ident_byte(bytes[i - 1])
}

#[inline]
fn next_is_ident_byte(bytes: &[u8], end: usize) -> bool {
    end < bytes.len() && is_ident_byte(bytes[end])
}

fn is_exact_alias(s: &str) -> bool {
    let Some(rest) = s.strip_prefix("ID_") else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

/// Matches TerSpike special control tags (`<|...|>`, `</|...|>`), returning the byte end index.
fn match_control_tag(bytes: &[u8], start: usize) -> Option<usize> {
    let len = bytes.len();
    if start + 4 >= len || bytes[start] != b'<' {
        return None;
    }
    let body_start = if bytes[start + 1] == b'|' {
        start + 2
    } else if start + 2 < len && bytes[start + 1] == b'/' && bytes[start + 2] == b'|' {
        start + 3
    } else {
        return None;
    };

    let limit = (body_start + 32).min(len);
    let mut j = body_start;
    while j + 1 < limit {
        let c = bytes[j];
        if c == b'|' && bytes[j + 1] == b'>' {
            if j > body_start {
                return Some(j + 2);
            }
            return None;
        }
        if !(c.is_ascii_alphanumeric() || c == b'_' || c == b'/' || c == b'-') {
            return None;
        }
        j += 1;
    }
    None
}

/// Attempts to match any of the 5 strict opaque identifier classes starting at byte `start`.
fn match_opaque_identifier(input: &str, bytes: &[u8], start: usize) -> Option<usize> {
    if let Some(end) = match_uuid(bytes, start) {
        return Some(end);
    }
    if let Some(end) = match_mac(bytes, start) {
        return Some(end);
    }
    if let Some(end) = match_ipv6(input, bytes, start) {
        return Some(end);
    }
    if let Some(end) = match_ipv4(input, bytes, start) {
        return Some(end);
    }
    if let Some(end) = match_long_hex(bytes, start) {
        return Some(end);
    }
    if let Some(end) = match_high_entropy_serial(input, bytes, start) {
        return Some(end);
    }
    None
}

/// Class 1: Canonical UUID (`8-4-4-4-12` hex digits with `-`).
fn match_uuid(bytes: &[u8], start: usize) -> Option<usize> {
    let end = start + 36;
    if end > bytes.len() {
        return None;
    }
    if start > 0 && (is_ident_byte(bytes[start - 1]) || bytes[start - 1] == b'-') {
        return None;
    }
    if end < bytes.len() && (is_ident_byte(bytes[end]) || bytes[end] == b'-') {
        return None;
    }

    let s = &bytes[start..end];
    if s[8] != b'-' || s[13] != b'-' || s[18] != b'-' || s[23] != b'-' {
        return None;
    }
    for (idx, &b) in s.iter().enumerate() {
        if matches!(idx, 8 | 13 | 18 | 23) {
            continue;
        }
        if !b.is_ascii_hexdigit() {
            return None;
        }
    }
    Some(end)
}

/// Class 4: MAC address (6 hex byte pairs separated uniformly by `:` or `-`).
fn match_mac(bytes: &[u8], start: usize) -> Option<usize> {
    let end = start + 17;
    if end > bytes.len() {
        return None;
    }
    let sep = bytes[start + 2];
    if sep != b':' && sep != b'-' {
        return None;
    }
    if start > 0 && (is_ident_byte(bytes[start - 1]) || bytes[start - 1] == sep) {
        return None;
    }
    if end < bytes.len() && (is_ident_byte(bytes[end]) || bytes[end] == sep) {
        return None;
    }

    let s = &bytes[start..end];
    for i in 0..6 {
        let base = i * 3;
        if !s[base].is_ascii_hexdigit() || !s[base + 1].is_ascii_hexdigit() {
            return None;
        }
        if i < 5 && s[base + 2] != sep {
            return None;
        }
    }
    Some(end)
}

/// Class 3b: IPv6 address (standard colon-hex notation with `>= 2` colons, verified via `std::net::Ipv6Addr`).
fn match_ipv6(input: &str, bytes: &[u8], start: usize) -> Option<usize> {
    if start > 0 {
        let prev = bytes[start - 1];
        if is_ident_byte(prev) || prev == b':' || prev == b'.' {
            return None;
        }
    }

    // Must start with hex digit or `::`.
    let first = bytes[start];
    let starts_with_double_colon =
        first == b':' && start + 1 < bytes.len() && bytes[start + 1] == b':';
    if !first.is_ascii_hexdigit() && !starts_with_double_colon {
        return None;
    }

    let mut end = start;
    let mut colon_count = 0usize;
    while end < bytes.len() {
        let c = bytes[end];
        if c.is_ascii_hexdigit() || c == b'.' {
            end += 1;
        } else if c == b':' {
            colon_count += 1;
            end += 1;
        } else {
            break;
        }
    }

    if colon_count < 2 {
        return None;
    }

    // Trim trailing sentence punctuation `.` or lone `:` (not `::`).
    while end > start {
        let last = bytes[end - 1];
        if last == b'.' {
            end -= 1;
        } else if last == b':' && (end - start < 2 || bytes[end - 2] != b':') {
            end -= 1;
            colon_count = colon_count.saturating_sub(1);
        } else {
            break;
        }
    }

    if colon_count < 2 || end <= start + 2 {
        return None;
    }
    if end < bytes.len() && (is_ident_byte(bytes[end]) || bytes[end] == b':') {
        return None;
    }

    let cand = &input[start..end];
    if cand == "::" {
        return None;
    }

    // Guard against Rust paths like `ab::cd` that have only 2 colons and zero digits.
    let has_digit = cand.bytes().any(|b| b.is_ascii_digit());
    if colon_count == 2 && !has_digit {
        return None;
    }

    Ipv6Addr::from_str(cand).ok()?;
    Some(end)
}

/// Class 3a: IPv4 address (`a.b.c.d`, each octet `0..=255`, strict boundary check).
fn match_ipv4(input: &str, bytes: &[u8], start: usize) -> Option<usize> {
    if !bytes[start].is_ascii_digit() {
        return None;
    }
    if start > 0 {
        let prev = bytes[start - 1];
        if is_ident_byte(prev) || prev == b'.' {
            return None;
        }
    }

    let mut end = start;
    let mut dot_count = 0usize;
    while end < bytes.len() {
        let c = bytes[end];
        if c.is_ascii_digit() {
            end += 1;
        } else if c == b'.' {
            dot_count += 1;
            end += 1;
        } else {
            break;
        }
    }

    // Allow a single trailing sentence period (e.g. "Host 192.168.1.1.").
    if end > start && bytes[end - 1] == b'.' {
        let next_is_continuation =
            end < bytes.len() && (is_ident_byte(bytes[end]) || bytes[end] == b'.');
        if !next_is_continuation {
            end -= 1;
            dot_count = dot_count.saturating_sub(1);
        }
    }

    if dot_count != 3 {
        return None;
    }
    if end < bytes.len() && is_ident_byte(bytes[end]) {
        return None;
    }

    let cand = &input[start..end];
    // Validate 4 strict octets (rejecting leading zeros such as `01`).
    let mut parts = 0usize;
    for part in cand.split('.') {
        if part.is_empty() || part.len() > 3 || (part.len() > 1 && part.starts_with('0')) {
            return None;
        }
        parts += 1;
    }
    if parts != 4 {
        return None;
    }
    Ipv4Addr::from_str(cand).ok()?;
    Some(end)
}

/// Class 2: Long HEX hash/key (`>= 16` hex digits, optionally `0x`/`0X`-prefixed;
/// rejects pure decimal strings unless `0x`-prefixed or containing `a-f`/`A-F`).
fn match_long_hex(bytes: &[u8], start: usize) -> Option<usize> {
    if start > 0 && (is_ident_byte(bytes[start - 1]) || bytes[start - 1] == b'-') {
        return None;
    }

    let (hex_start, has_prefix) = if start + 2 < bytes.len()
        && bytes[start] == b'0'
        && (bytes[start + 1] == b'x' || bytes[start + 1] == b'X')
    {
        (start + 2, true)
    } else {
        (start, false)
    };

    let mut end = hex_start;
    let mut has_hex_alpha = false;
    while end < bytes.len() && bytes[end].is_ascii_hexdigit() {
        if bytes[end].is_ascii_alphabetic() {
            has_hex_alpha = true;
        }
        end += 1;
    }

    let hex_len = end - hex_start;
    if hex_len < 16 {
        return None;
    }
    if !has_prefix && !has_hex_alpha {
        // Pure decimal number like `1234567890123456`: do NOT virtualize.
        return None;
    }
    if end < bytes.len() && (is_ident_byte(bytes[end]) || bytes[end] == b'-') {
        return None;
    }

    Some(end)
}

/// Class 5: Long high-entropy serial / device IDs (e.g., `DEV-A9F3-88K2-Q7`, `sn_9f8a7b6c5d4e`).
///
/// Strictly avoids ordinary snake_case code identifiers (`binary_search_first`),
/// ISO dates (`2026-12-29`), and existing aliases (`ID_1`).
fn match_high_entropy_serial(input: &str, bytes: &[u8], start: usize) -> Option<usize> {
    if !bytes[start].is_ascii_alphanumeric() {
        return None;
    }
    if start > 0 && (is_ident_byte(bytes[start - 1]) || bytes[start - 1] == b'-') {
        return None;
    }

    let mut end = start;
    while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'-' || bytes[end] == b'_') {
        end += 1;
    }

    // Trim any trailing separator (`-` or `_`).
    while end > start && (bytes[end - 1] == b'-' || bytes[end - 1] == b'_') {
        end -= 1;
    }

    let tok_len = end - start;
    if !(10..=128).contains(&tok_len) {
        return None;
    }

    let cand = &input[start..end];
    if is_exact_alias(cand) || looks_like_iso_date_prefix(cand.as_bytes()) {
        return None;
    }

    // Analyze characters, segments, and transitions in a single pass.
    let mut has_dash = false;
    let mut has_underscore = false;
    let mut has_lower = false;
    let mut digit_count = 0usize;
    let mut letter_count = 0usize;
    let mut in_seg_transitions = 0usize;
    let mut seg_count = 1usize;
    let mut mixed_segments = 0usize;
    let mut has_long_hex_seg = false;

    let mut distinct_mask_lo = 0u64;
    let mut distinct_mask_hi = 0u64;

    let mut seg_len = 0usize;
    let mut seg_digits = 0usize;
    let mut seg_letters = 0usize;
    let mut seg_all_hex = true;
    let mut seg_transitions = 0usize;
    let mut prev_in_seg: Option<u8> = None;

    let finish_segment = |seg_len: usize,
                          seg_digits: usize,
                          seg_letters: usize,
                          seg_all_hex: bool,
                          seg_transitions: usize,
                          mixed_segments: &mut usize,
                          has_long_hex_seg: &mut bool| {
        if seg_digits > 0 && seg_letters > 0 {
            *mixed_segments += 1;
            if seg_len >= 8 && seg_all_hex && seg_transitions >= 2 {
                *has_long_hex_seg = true;
            }
        }
    };

    for &b in cand.as_bytes() {
        if b == b'-' || b == b'_' {
            // Reject consecutive separators (e.g. `foo__bar` or `a--b`).
            if seg_len == 0 {
                return None;
            }
            if b == b'-' {
                has_dash = true;
            } else {
                has_underscore = true;
            }
            finish_segment(
                seg_len,
                seg_digits,
                seg_letters,
                seg_all_hex,
                seg_transitions,
                &mut mixed_segments,
                &mut has_long_hex_seg,
            );
            seg_count += 1;
            seg_len = 0;
            seg_digits = 0;
            seg_letters = 0;
            seg_all_hex = true;
            seg_transitions = 0;
            prev_in_seg = None;
            continue;
        }

        // Track distinct ASCII characters via 128-bit bitset.
        if b < 64 {
            distinct_mask_lo |= 1u64 << b;
        } else if b < 128 {
            distinct_mask_hi |= 1u64 << (b - 64);
        }

        if b.is_ascii_digit() {
            digit_count += 1;
            seg_digits += 1;
            if let Some(prev) = prev_in_seg
                && prev.is_ascii_alphabetic()
            {
                in_seg_transitions += 1;
                seg_transitions += 1;
            }
        } else if b.is_ascii_alphabetic() {
            letter_count += 1;
            seg_letters += 1;
            if b.is_ascii_lowercase() {
                has_lower = true;
            }
            if !b.is_ascii_hexdigit() {
                seg_all_hex = false;
            }
            if let Some(prev) = prev_in_seg
                && prev.is_ascii_digit()
            {
                in_seg_transitions += 1;
                seg_transitions += 1;
            }
        }
        seg_len += 1;
        prev_in_seg = Some(b);
    }

    finish_segment(
        seg_len,
        seg_digits,
        seg_letters,
        seg_all_hex,
        seg_transitions,
        &mut mixed_segments,
        &mut has_long_hex_seg,
    );

    if !(has_dash || has_underscore) {
        return None;
    }
    if digit_count < 3 || letter_count < 2 {
        return None;
    }
    let distinct_alnum = (distinct_mask_lo.count_ones() + distinct_mask_hi.count_ones()) as usize;
    if distinct_alnum < 6 {
        return None;
    }

    let alnum_count = digit_count + letter_count;
    let digit_ratio = (digit_count as f32) / (alnum_count as f32);

    let qualifies = has_long_hex_seg
        || (in_seg_transitions >= 3 && digit_count >= 4)
        || (!has_lower
            && has_dash
            && digit_count >= 4
            && digit_ratio >= 0.30
            && (mixed_segments >= 1 || seg_count >= 3));

    if qualifies { Some(end) } else { None }
}

/// Rejects ISO-8601 date/timestamp prefixes like `2026-12-29` or `2026-12-29T103019Z`.
fn looks_like_iso_date_prefix(b: &[u8]) -> bool {
    b.len() >= 10
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn virtualize_all_five_opaque_classes_consistently() {
        let mut tbl = SymbolTable::new();
        let uuid = "550e8400-e29b-41d4-a716-446655440000";
        let sha = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        let hex_prefixed = "0x1234567890123456";
        let ipv4 = "192.168.10.42";
        let ipv6 = "2001:db8::8a2e:370:7334";
        let mac = "00:1A:2B:3C:4D:5E";
        let dev_id = "DEV-A9F3-88K2-Q7";
        let serial = "sn_9f8a7b6c5d4e";

        let prompt = format!(
            "uuid={uuid} again={uuid} sha={sha} key={hex_prefixed} ip={ipv4} ip6={ipv6} mac={mac} dev={dev_id} sn={serial}"
        );
        let virt = tbl.virtualize(&prompt);

        assert_eq!(
            virt,
            "uuid=ID_1 again=ID_1 sha=ID_2 key=ID_3 ip=ID_4 ip6=ID_5 mac=ID_6 dev=ID_7 sn=ID_8"
        );
        assert_eq!(tbl.len(), 8);
        assert!(!tbl.is_empty());
        assert_eq!(tbl.lookup_raw("ID_1"), Some(uuid));
        assert_eq!(tbl.lookup_alias(uuid), Some("ID_1"));
        assert_eq!(tbl.lookup_raw("ID_8"), Some(serial));
        assert_eq!(tbl.entries().len(), 8);
        assert_eq!(tbl.entries()[0], ("ID_1".to_string(), uuid.to_string()));

        // Exact lossless roundtrip via non-streaming expand.
        assert_eq!(tbl.expand(&virt), prompt);

        // Explicit clear resets session mappings.
        tbl.clear();
        assert!(tbl.is_empty());
        assert_eq!(tbl.len(), 0);
        assert_eq!(tbl.lookup_raw("ID_1"), None);
    }

    #[test]
    fn virtualize_edge_cases_mac_dash_full_ipv6_ipv4_port_and_period() {
        let mut tbl = SymbolTable::new();
        let prompt = "Host 10.0.0.1:8080, backup 192.168.1.1., loopback ::1, full 2001:0db8:85a3:0000:0000:8a2e:0370:7334, mac aa-bb-cc-dd-ee-ff, hex 0XABCDEF0123456789.";
        let virt = tbl.virtualize(prompt);
        assert_eq!(
            virt,
            "Host ID_1:8080, backup ID_2., loopback ID_3, full ID_4, mac ID_5, hex ID_6."
        );
        assert_eq!(tbl.expand(&virt), prompt);
    }

    #[test]
    fn non_destructive_guardrails_preserve_normal_tokens_and_tags() {
        let mut tbl = SymbolTable::new();
        let text = concat!(
            "<|user|> Check values: 120, 3.14, -42, 0x10, 0xdeadbeef, 1234567890123456, ",
            "2026-12-29, 12:34:56, v1.2.3, v1.2.3.4.5, 1.2.3.4.5, std::vec::Vec, ",
            "binary_search_first, my_func_name, snn_v2_500m_ddp, ID_1, 日本語のテスト ",
            "<|call|>\ncalc\n6 * 7\n</|call|><|obs|>\n42\n</|obs|>",
            "<|assistant|><|think|>ok<|/think|><|eos|>"
        );
        let virt = tbl.virtualize(text);
        assert_eq!(virt, text, "normal text, numbers, code identifiers, and tags must not be virtualized");
        assert!(tbl.is_empty());
    }

    #[test]
    fn expand_respects_identifier_boundaries() {
        let mut tbl = SymbolTable::new();
        // Register 10 distinct symbols so ID_1 and ID_10 both exist.
        for i in 0..10 {
            let uuid = format!("550e8400-e29b-41d4-a716-4466554400{i:02}");
            let _ = tbl.virtualize(&uuid);
        }
        assert_eq!(tbl.len(), 10);

        let text = "ID_1 and ID_10 and MY_ID_1 and ID_1a and ID_foo and ID_999 and サーバーID_1はOK";
        let expanded = tbl.expand(text);
        let u1 = tbl.lookup_raw("ID_1").unwrap();
        let u10 = tbl.lookup_raw("ID_10").unwrap();
        assert_eq!(
            expanded,
            format!("{u1} and {u10} and MY_ID_1 and ID_1a and ID_foo and ID_999 and サーバー{u1}はOK")
        );
    }

    #[test]
    fn stream_expander_handles_arbitrary_chunk_splits_and_non_aliases() {
        let mut tbl = SymbolTable::new();
        let mut uuids = Vec::new();
        for i in 0..12 {
            let u = format!("11111111-2222-3333-4444-5555555500{i:02}");
            let _ = tbl.virtualize(&u);
            uuids.push(u);
        }

        // Case 1: "ID_" + "1" at EOF.
        let mut exp = StreamExpander::new();
        let mut out = String::new();
        out.push_str(&exp.push("ID_", &tbl));
        assert!(out.is_empty());
        out.push_str(&exp.push("1", &tbl));
        assert!(out.is_empty());
        out.push_str(&exp.finish(&tbl));
        assert_eq!(out, uuids[0]);

        // Case 2: "I" + "D_" + "12" + "."
        let mut out = String::new();
        out.push_str(&exp.push("I", &tbl));
        out.push_str(&exp.push("D_", &tbl));
        out.push_str(&exp.push("12", &tbl));
        assert!(out.is_empty());
        out.push_str(&exp.push(".", &tbl));
        out.push_str(&exp.finish(&tbl));
        assert_eq!(out, format!("{}.", uuids[11]));

        // Case 3: "ID_1" followed by "0" -> ID_10 (not ID_1 + "0"!).
        let mut out = String::new();
        out.push_str(&exp.push("Target ", &tbl));
        assert_eq!(out, "Target ");
        out.push_str(&exp.push("ID_1", &tbl));
        out.push_str(&exp.push("0", &tbl));
        out.push_str(&exp.push(" ok", &tbl));
        out.push_str(&exp.finish(&tbl));
        assert_eq!(out, format!("Target {} ok", uuids[9]));

        // Case 4: Non-alias flushes ("ID_foo", "ID_999", "ID_" at EOF, "MY_ID_1").
        let mut out = String::new();
        out.push_str(&exp.push("ID_", &tbl));
        out.push_str(&exp.push("foo ", &tbl));
        out.push_str(&exp.push("ID_999 ", &tbl));
        out.push_str(&exp.push("MY_", &tbl));
        out.push_str(&exp.push("ID_1 ", &tbl));
        out.push_str(&exp.push("ID_", &tbl));
        out.push_str(&exp.finish(&tbl));
        assert_eq!(out, "ID_foo ID_999 MY_ID_1 ID_");

        // Case 5: Multi-alias stream roundtrip split 1 char at a time (including CJK).
        let full = "結果: ID_1 -> ID_10 / ID_12。";
        let mut out = String::new();
        for ch in full.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            out.push_str(&exp.push(s, &tbl));
        }
        out.push_str(&exp.finish(&tbl));
        assert_eq!(
            out,
            format!("結果: {} -> {} / {}。", uuids[0], uuids[9], uuids[11])
        );
    }

    #[test]
    fn benchmark_symbol_table_virtualize_latency() {
        let prompt = concat!(
            "Deploy service instance 550e8400-e29b-41d4-a716-446655440000 on host 192.168.10.42 ",
            "(IPv6 2001:db8::8a2e:370:7334, MAC 00:1A:2B:3C:4D:5E) with artifact sha256 ",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 and token ",
            "0x9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c. Device DEV-A9F3-88K2-Q7 (serial sn_9f8a7b6c5d4e) ",
            "reported latency 120 ms, ratio 3.14, flags 0x10 on 2026-12-29 in binary_search_first. ",
            "Verify peer 550e8400-e29b-41d4-a716-446655440000 and backup host 10.0.42.99 ",
            "running checksum 9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d before emitting <|call|>\ncalc\n6 * 7\n</|call|>."
        );
        // ~1 KB prompt
        let long_prompt = format!("{prompt}\n{prompt}");
        let iters = 500usize;
        let t0 = Instant::now();
        let mut last_len = 0usize;
        for _ in 0..iters {
            let mut tbl = SymbolTable::new();
            let virt = tbl.virtualize(&long_prompt);
            last_len = virt.len();
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        let mean_us = elapsed_us / (iters as f64);
        eprintln!(
            "[bench] SymbolTable::virtualize ({} bytes, {} iters): mean = {:.2} us/call (out={} bytes)",
            long_prompt.len(),
            iters,
            mean_us,
            last_len
        );
        assert!(last_len > 0);
    }
}
