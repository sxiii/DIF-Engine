//! Tokenizer for Qwen4-35B-A3B: GGUF `tokenizer.ggml.model = gpt2`, `pre = qwen4`.
//!
//! Port of llama.cpp's behaviour (MIT): `unicode_regex_split_custom_qwen35` (src/unicode.cpp) for the
//! pre-tokenizer, `llm_tokenizer_bpe_session::tokenize` (src/llama-vocab.cpp) for the merges, with
//! `ignore_merges = true` (a pre-token that is itself a vocabulary entry is emitted directly), and
//! `tokenizer_st_partition` for special tokens. Unicode tables are generated from llama.cpp's
//! unicode-data.cpp so that character classes match exactly.

use std::collections::HashMap;
use std::sync::OnceLock;

mod bpe;
mod unicode_data;

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2` pattern (from Qwen2 tokenizer.json).
const QWEN2_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_GPT2` pattern.
const GPT2_RE: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";

fn pre_regex(qwen2: bool) -> &'static fancy_regex::Regex {
    static Q2: OnceLock<fancy_regex::Regex> = OnceLock::new();
    static G2: OnceLock<fancy_regex::Regex> = OnceLock::new();
    if qwen2 {
        Q2.get_or_init(|| fancy_regex::Regex::new(QWEN2_RE).unwrap())
    } else {
        G2.get_or_init(|| fancy_regex::Regex::new(GPT2_RE).unwrap())
    }
}

/// Split text into pre-token pieces like llama.cpp's regex pretokenizer.
fn regex_split(s: &str, qwen2: bool) -> Vec<&str> {
    pre_regex(qwen2)
        .find_iter(s)
        .map(|m| m.unwrap().as_str())
        .collect()
}

const UNDEFINED: u16 = 0x0001;
const NUMBER: u16 = 0x0002;
const LETTER: u16 = 0x0004;
const ACCENT_MARK: u16 = 0x0010;
const WHITESPACE: u16 = 0x0100;

/// Category flags of a codepoint as llama.cpp computes them (`unicode_cpt_flags_from_cpt`).
pub fn cpt_flags(c: u32) -> u16 {
    if c >= 0x110000 {
        return UNDEFINED;
    }
    let r = &unicode_data::RANGES_FLAGS;
    let i = r.partition_point(|&(start, _)| start <= c) - 1;
    let mut f = r[i].1;
    if unicode_data::WHITESPACE.binary_search(&c).is_ok() {
        f |= WHITESPACE;
    }
    f
}

fn tolower(c: u32) -> u32 {
    match unicode_data::LOWERCASE.binary_search_by_key(&c, |&(a, _)| a) {
        Ok(i) => unicode_data::LOWERCASE[i].1,
        Err(_) => c,
    }
}

/// Pre-tokenize one fragment (codepoints) into [start, end) codepoint ranges.
/// Mirrors `unicode_regex_split_custom_qwen35`, including its quirks.
pub fn split_qwen35(cpts: &[u32]) -> Vec<(usize, usize)> {
    const OOR: u32 = 0xFFFF_FFFF;
    let end = cpts.len();
    let get = |p: usize| if p < end { cpts[p] } else { OOR };
    let fl = |p: usize| if p < end { cpt_flags(cpts[p]) } else { 0 };
    let mut out = Vec::new();
    let mut prev = 0usize;
    let mut add = |e: usize, prev: &mut usize| -> usize {
        let len = e - *prev;
        if len > 0 {
            out.push((*prev, e));
        }
        *prev = e;
        len
    };
    let is = |f: u16, m: u16| f & m != 0;
    let mut pos = 0usize;
    while pos < end {
        let cpt = get(pos);
        let flags = fl(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cpt == '\'' as u32 && pos + 1 < end {
            let n1 = tolower(get(pos + 1));
            if n1 == 's' as u32 || n1 == 't' as u32 || n1 == 'm' as u32 || n1 == 'd' as u32 {
                pos += add(pos + 2, &mut prev);
                continue;
            }
            if pos + 2 < end {
                let n2 = tolower(get(pos + 2));
                if (n1 == 'r' as u32 && n2 == 'e' as u32)
                    || (n1 == 'v' as u32 && n2 == 'e' as u32)
                    || (n1 == 'l' as u32 && n2 == 'l' as u32)
                {
                    pos += add(pos + 3, &mut prev);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if !(cpt == '\r' as u32 || cpt == '\n' as u32 || is(flags, NUMBER))
            && (is(flags, LETTER)
                || is(flags, ACCENT_MARK)
                || is(fl(pos + 1), ACCENT_MARK)
                || is(fl(pos + 1), LETTER))
        {
            pos += 1;
            while is(fl(pos), LETTER | ACCENT_MARK) {
                pos += 1;
            }
            add(pos, &mut prev);
            continue;
        }

        // \p{N}
        if is(flags, NUMBER) {
            pos += 1;
            add(pos, &mut prev);
            continue;
        }

        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let mut flags2 = if cpt == ' ' as u32 {
            fl(pos + 1)
        } else {
            flags
        };
        let cls = WHITESPACE | LETTER | ACCENT_MARK | NUMBER;
        if !is(flags2, cls) && flags != 0 {
            if cpt == ' ' as u32 {
                pos += 1;
            }
            while !is(flags2, cls) && flags2 != 0 {
                pos += 1;
                flags2 = fl(pos);
            }
            let mut c2 = get(pos);
            while c2 == '\r' as u32 || c2 == '\n' as u32 {
                pos += 1;
                c2 = get(pos);
            }
            add(pos, &mut prev);
            continue;
        }

        let mut nws = 0usize;
        let mut last_rn = 0usize;
        while is(fl(pos + nws), WHITESPACE) {
            let c2 = get(pos + nws);
            if c2 == '\r' as u32 || c2 == '\n' as u32 {
                last_rn = pos + nws + 1;
            }
            nws += 1;
        }
        // \s*[\r\n]+
        if last_rn > 0 {
            pos = last_rn;
            add(pos, &mut prev);
            continue;
        }
        // \s+(?!\S)
        if nws > 1 && get(pos + nws) != OOR {
            pos += nws - 1;
            add(pos, &mut prev);
            continue;
        }
        // \s+
        if nws > 0 {
            pos += nws;
            add(pos, &mut prev);
            continue;
        }
        // no match
        pos += 1;
        add(pos, &mut prev);
    }
    out
}

/// GPT-2 byte → printable codepoint table (`unicode_byte_to_utf8_map`).
fn byte_table() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut set = [false; 256];
    for ch in (0x21..=0x7e).chain(0xa1..=0xac).chain(0xae..=0xff) {
        map[ch] = char::from_u32(ch as u32).unwrap();
        set[ch] = true;
    }
    let mut n = 0;
    for ch in 0..256 {
        if !set[ch] {
            map[ch] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    map
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub types: Vec<TokenType>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<String, HashMap<String, u32>>,
    /// special tokens for partitioning, longest text first
    specials: Vec<(String, u32)>,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    pub eos: u32,
    pub pad: u32,
    /// `tokenizer.ggml.pre`: "qwen4" | "qwen2" | "gpt2" ("" treated as "gpt2").
    pre: String,
}

impl Tokenizer {
    pub fn from_gguf(m: &gguf::Model) -> Result<Tokenizer, String> {
        if m.kv_str("tokenizer.ggml.model").ok() != Some("gpt2")
            || !matches!(
                m.kv_str("tokenizer.ggml.pre").ok(),
                Some("qwen4") | Some("qwen2") | Some("gpt2") | None
            )
        {
            return Err("tokenizer must be gpt2 / qwen2 / qwen4".into());
        }
        let arr = |k: &str| {
            m.kv(k)
                .and_then(|v| v.as_array())
                .ok_or(format!("missing {k}"))
        };
        let tokens: Vec<String> = arr("tokenizer.ggml.tokens")?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let types: Vec<TokenType> = arr("tokenizer.ggml.token_type")?
            .iter()
            .map(|v| match v.as_i64().unwrap_or(1) {
                2 => TokenType::Unknown,
                3 => TokenType::Control,
                4 => TokenType::UserDefined,
                5 => TokenType::Unused,
                6 => TokenType::Byte,
                _ => TokenType::Normal,
            })
            .collect();
        let mut merges = HashMap::new();
        for (rank, v) in arr("tokenizer.ggml.merges")?.iter().enumerate() {
            let s = v.as_str().ok_or("merge not a string")?;
            let (a, b) = s.split_once(' ').ok_or(format!("bad merge {s:?}"))?;
            merges
                .entry(a.to_string())
                .or_insert_with(HashMap::new)
                .insert(b.to_string(), rank as u32);
        }
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }
        let mut specials: Vec<(String, u32)> = types
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                matches!(
                    t,
                    TokenType::Control | TokenType::UserDefined | TokenType::Unknown
                )
            })
            .map(|(i, _)| (tokens[i].clone(), i as u32))
            .collect();
        // llama.cpp sorts by text length, longest first (stable on id for equal lengths)
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        let byte_enc = byte_table();
        let byte_dec = byte_enc
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        Ok(Tokenizer {
            tokens,
            types,
            token_to_id,
            merges,
            specials,
            byte_enc,
            byte_dec,
            eos: m
                .kv_u64("tokenizer.ggml.eos_token_id")
                .map_err(|e| e.to_string())? as u32,
            pad: m
                .kv_u64("tokenizer.ggml.padding_token_id")
                .map_err(|e| e.to_string())? as u32,
            pre: m.kv_str("tokenizer.ggml.pre").unwrap_or("gpt2").to_string(),
        })
    }

    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.token_to_id.get(text).copied()
    }

    /// Tokenize `text`. With `parse_special`, occurrences of control-token texts become those tokens.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        // fragments: Ok(text slice) or Err(special id)
        let mut frags: Vec<Result<&str, u32>> = vec![Ok(text)];
        if parse_special {
            for (st, id) in &self.specials {
                let mut next = Vec::with_capacity(frags.len());
                for f in frags {
                    match f {
                        Ok(s) => {
                            let mut rest = s;
                            while let Some(i) = rest.find(st.as_str()) {
                                if i > 0 {
                                    next.push(Ok(&rest[..i]));
                                }
                                next.push(Err(*id));
                                rest = &rest[i + st.len()..];
                            }
                            if !rest.is_empty() {
                                next.push(Ok(rest));
                            }
                        }
                        e => next.push(e),
                    }
                }
                frags = next;
            }
        }
        let mut out = Vec::new();
        for f in frags {
            match f {
                Err(id) => out.push(id),
                Ok(s) => self.encode_fragment(s, &mut out),
            }
        }
        out
    }

    fn encode_fragment(&self, s: &str, out: &mut Vec<u32>) {
        if self.pre == "qwen4" {
            let chars: Vec<char> = s.chars().collect();
            let cpts: Vec<u32> = chars.iter().map(|&c| c as u32).collect();
            for (a, b) in split_qwen35(&cpts) {
                let piece: String = chars[a..b].iter().collect();
                self.bpe_piece(&piece, out);
            }
        } else {
            for piece in regex_split(s, self.pre == "qwen2") {
                self.bpe_piece(piece, out);
            }
        }
    }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut enc = String::with_capacity(piece.len() * 2);
        for &byte in piece.as_bytes() {
            enc.push(self.byte_enc[byte as usize]);
        }
        self.bpe_word(&enc, out);
    }

    fn bpe_word(&self, word: &str, out: &mut Vec<u32>) {
        if let Some(&id) = self.token_to_id.get(word) {
            out.push(id); // ignore_merges
            return;
        }
        for s in bpe::symbols(word, &self.merges) {
            match self.token_to_id.get(s) {
                Some(&id) => out.push(id),
                None => {
                    // byte fallback: each character of the encoded symbol is one byte token
                    for c in s.chars() {
                        if let Some(&id) = self.token_to_id.get(&c.to_string()) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    /// Ids of the control / user-defined tokens (chat, thinking and tool tags, …), ascending, without
    /// the `[PAD…]` fillers at the end of the vocabulary.
    pub fn special_ids(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self
            .specials
            .iter()
            .filter(|(t, _)| !t.starts_with("[PAD"))
            .map(|(_, id)| *id)
            .collect();
        v.sort_unstable();
        v
    }

    /// Bytes of one token (control tokens yield their text, normal tokens are byte-decoded).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let t = &self.tokens[id as usize];
        match self.types[id as usize] {
            TokenType::Normal | TokenType::Byte => t
                .chars()
                .map(|c| self.byte_dec.get(&c).copied().unwrap_or(b'?'))
                .collect(),
            _ => t.as_bytes().to_vec(),
        }
    }

    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter().flat_map(|&i| self.token_bytes(i)).collect()
    }
}
