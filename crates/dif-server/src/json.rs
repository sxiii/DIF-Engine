//! Minimal JSON parser and escaping — the workspace keeps zero external dependencies
//! (even the GGUF reader is hand-rolled), so the server hand-rolls these too.
//! The parser accepts the subset OpenAI clients send: objects, arrays, strings
//! (with the standard escapes incl. \uXXXX + surrogate pairs), numbers, true/false/null.

#[derive(Clone, Debug)]
pub enum J {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    pub fn get(&self, key: &str) -> Option<&J> {
        match self {
            J::Obj(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            J::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            J::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[J]> {
        match self {
            J::Arr(a) => Some(a),
            _ => None,
        }
    }
}

pub fn parse(input: &str) -> Result<J, String> {
    let b: Vec<char> = input.chars().collect();
    let mut p = Parsed { b, i: 0 };
    p.ws();
    let v = p.value()?;
    p.ws();
    if p.i != p.b.len() {
        return Err(format!("trailing characters at {}", p.i));
    }
    Ok(v)
}

struct Parsed {
    b: Vec<char>,
    i: usize,
}

impl Parsed {
    fn peek(&self) -> Option<char> {
        self.b.get(self.i).copied()
    }
    fn ws(&mut self) {
        while matches!(self.peek(), Some(c) if c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            self.i += 1;
        }
    }
    fn eat(&mut self, c: char) -> Result<(), String> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("expected {c:?} at {}", self.i))
        }
    }
    fn value(&mut self) -> Result<J, String> {
        match self.peek() {
            None => Err("unexpected end of input".into()),
            Some('{') => self.object(),
            Some('[') => self.array(),
            Some('"') => Ok(J::Str(self.string()?)),
            Some('t') => self.lit("true", J::Bool(true)),
            Some('f') => self.lit("false", J::Bool(false)),
            Some('n') => self.lit("null", J::Null),
            Some(_) => self.number(),
        }
    }
    fn lit(&mut self, word: &str, v: J) -> Result<J, String> {
        for c in word.chars() {
            self.eat(c)?;
        }
        Ok(v)
    }
    fn object(&mut self) -> Result<J, String> {
        self.eat('{')?;
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some('}') {
            self.i += 1;
            return Ok(J::Obj(items));
        }
        loop {
            self.ws();
            let k = self.string()?;
            self.ws();
            self.eat(':')?;
            self.ws();
            let v = self.value()?;
            items.push((k, v));
            self.ws();
            match self.peek() {
                Some(',') => self.i += 1,
                Some('}') => {
                    self.i += 1;
                    return Ok(J::Obj(items));
                }
                _ => return Err(format!("expected , or }} at {}", self.i)),
            }
        }
    }
    fn array(&mut self) -> Result<J, String> {
        self.eat('[')?;
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some(']') {
            self.i += 1;
            return Ok(J::Arr(items));
        }
        loop {
            self.ws();
            items.push(self.value()?);
            self.ws();
            match self.peek() {
                Some(',') => self.i += 1,
                Some(']') => {
                    self.i += 1;
                    return Ok(J::Arr(items));
                }
                _ => return Err(format!("expected , or ] at {}", self.i)),
            }
        }
    }
    fn string(&mut self) -> Result<String, String> {
        self.eat('"')?;
        let mut s = String::new();
        loop {
            let c = match self.peek() {
                None => return Err("unterminated string".into()),
                Some(c) => c,
            };
            self.i += 1;
            match c {
                '"' => return Ok(s),
                '\\' => {
                    let e = match self.peek() {
                        None => return Err("unterminated escape".into()),
                        Some(e) => e,
                    };
                    self.i += 1;
                    match e {
                        '"' => s.push('"'),
                        '\\' => s.push('\\'),
                        '/' => s.push('/'),
                        'b' => s.push('\u{8}'),
                        'f' => s.push('\u{c}'),
                        'n' => s.push('\n'),
                        'r' => s.push('\r'),
                        't' => s.push('\t'),
                        'u' => {
                            let hi = self.hex4()?;
                            if (0xD800..0xDC00).contains(&hi) {
                                // surrogate pair: expect a low surrogate
                                if self.peek() == Some('\\') {
                                    self.i += 1;
                                    self.eat('u')?;
                                    let lo = self.hex4()?;
                                    if (0xDC00..0xE000).contains(&lo) {
                                        let c = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                                        if let Some(ch) = char::from_u32(c) {
                                            s.push(ch);
                                        }
                                    }
                                }
                            } else if let Some(ch) = char::from_u32(hi) {
                                s.push(ch);
                            }
                        }
                        _ => return Err(format!("bad escape {e:?}")),
                    }
                }
                _ => s.push(c),
            }
        }
    }
    fn hex4(&mut self) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..4 {
            let c = self.peek().ok_or("truncated \\u escape")?;
            self.i += 1;
            v = v * 16 + c.to_digit(16).ok_or_else(|| format!("bad hex {c:?}"))?;
        }
        Ok(v)
    }
    fn number(&mut self) -> Result<J, String> {
        let start = self.i;
        if self.peek() == Some('-') || self.peek() == Some('+') {
            self.i += 1;
        }
        while matches!(self.peek(), Some(c) if c.is_ascii_digit() || c == '.' || c == 'e' || c == 'E' || c == '-' || c == '+') {
            self.i += 1;
        }
        let txt: String = self.b[start..self.i].iter().collect();
        txt.parse::<f64>().map(J::Num).map_err(|e| format!("bad number {txt:?}: {e}"))
    }
}

/// Escape a string as a JSON string body (quotes, backslash, control chars).
pub fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}