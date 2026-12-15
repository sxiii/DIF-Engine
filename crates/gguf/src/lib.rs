//! GGUF v3 reader: metadata, tensor directory, split files, mmap access to tensor bytes.
//!
//! Format: little-endian. Header = magic `GGUF`, version u32, tensor count u64, kv count u64,
//! then kv pairs, then tensor infos (name, n_dims u32, dims u64 × n, type u32, offset u64).
//! Tensor data starts at the next multiple of `general.alignment` (default 32) after the infos;
//! each tensor offset is relative to that start. `dims[0]` is the innermost (row) length.

use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

mod types;
pub use types::GgmlType;

mod model;
pub use model::*;

pub mod locate;

/// Parallel streams [`Model::read_at`] offers per shard. Measured 2026-12-08 on the model's drive
/// (cold page cache): one buffered stream reads 4.0 GB/s, four read 6.7 GB/s, which is the drive.
pub const READ_LANES: usize = 4;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Format(String),
    File(PathBuf, Box<Error>),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Format(s) => write!(f, "gguf: {s}"),
            Error::File(path, e) => write!(f, "cannot open {}: {e}", path.display()),
        }
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
pub type Result<T> = std::result::Result<T, Error>;
fn bad<T>(s: impl Into<String>) -> Result<T> {
    Err(Error::Format(s.into()))
}

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<Value>),
}

impl Value {
    /// Any integer type as i64 (u64 values above i64::MAX are rejected).
    pub fn as_i64(&self) -> Option<i64> {
        Some(match *self {
            Value::U8(v) => v as i64,
            Value::I8(v) => v as i64,
            Value::U16(v) => v as i64,
            Value::I16(v) => v as i64,
            Value::U32(v) => v as i64,
            Value::I32(v) => v as i64,
            Value::U64(v) => i64::try_from(v).ok()?,
            Value::I64(v) => v,
            _ => return None,
        })
    }
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U64(v) => Some(v),
            _ => self.as_i64().and_then(|v| u64::try_from(v).ok()),
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// One tensor's directory entry.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// `dims[0]` is the row length (innermost).
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Offset from the start of the file's tensor data section.
    pub offset: u64,
    /// Index of the shard file that holds the tensor.
    pub shard: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn row_len(&self) -> u64 {
        self.dims[0]
    }
    pub fn n_rows(&self) -> u64 {
        self.dims[1..].iter().product()
    }
    pub fn n_bytes(&self) -> u64 {
        self.ty.row_bytes(self.dims[0]) * self.n_rows()
    }
}

/// One parsed GGUF file.
pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub kv: BTreeMap<String, Value>,
    /// Key order as stored in the file.
    pub kv_order: Vec<String>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    pub data_offset: u64,
    /// Also used by the background reader, one bounded range at a time.
    pub mmap: Arc<Mmap>,
    /// Handles for [`Model::read_at`], one per lane: each keeps its own read-ahead state.
    lanes: Vec<File>,
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.b.len() - self.p {
            return bad(format!("unexpected end of header at byte {}", self.p));
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        let s = self.take(n)?;
        String::from_utf8(s.to_vec()).map_err(|_| Error::Format("non-utf8 string".into()))
    }
    fn value(&mut self, ty: u32, depth: u8) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                if depth >= 16 || n > self.b.len() - self.p {
                    return bad("invalid metadata array depth or count");
                }
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            t => return bad(format!("unknown value type {t}")),
        })
    }
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>, shard: usize) -> Result<GgufFile> {
        let path = path.as_ref();
        Self::read(path.to_path_buf(), shard)
            .map_err(|e| Error::File(path.to_path_buf(), Box::new(e)))
    }

    fn read(path: PathBuf, shard: usize) -> Result<GgufFile> {
        let file = File::open(&path)?;
        // SAFETY: the model files are read-only inputs that are not modified while mapped.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut lanes = vec![file];
        for _ in 1..READ_LANES {
            lanes.push(File::open(&path)?);
        }
        let mut r = Reader { b: &mmap, p: 0 };
        if r.take(4)? != b"GGUF" {
            return bad("not a GGUF file");
        }
        let version = r.u32()?;
        if version != 3 {
            return bad(format!("unsupported GGUF version {version}"));
        }
        let n_tensors = r.u64()? as usize;
        let n_kv = r.u64()? as usize;
        // The smallest metadata entry needs a string length, type and one byte.
        // Tensor records need at least one dimension. Avoid reserving from raw counts.
        if n_kv > mmap.len() / 13 || n_tensors > mmap.len() / 32 {
            return bad("directory counts exceed file size");
        }
        let mut kv = BTreeMap::new();
        let mut kv_order = Vec::with_capacity(n_kv.min(4096));
        for _ in 0..n_kv {
            let k = r.string()?;
            let t = r.u32()?;
            let v = r.value(t, 0)?;
            kv_order.push(k.clone());
            kv.insert(k, v);
        }
        let mut tensors = Vec::with_capacity(n_tensors.min(4096));
        for _ in 0..n_tensors {
            let name = r.string()?;
            let nd = r.u32()? as usize;
            if nd == 0 || nd > 4 {
                return bad(format!("{name}: {nd} dims"));
            }
            let dims = (0..nd).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
            let tid = r.u32()?;
            let ty = GgmlType::from_id(tid)
                .ok_or_else(|| Error::Format(format!("{name}: unknown ggml type {tid}")))?;
            let offset = r.u64()?;
            if dims[0] % ty.block_size() != 0 {
                return bad(format!(
                    "{name}: row length {} not a multiple of block {}",
                    dims[0],
                    ty.block_size()
                ));
            }
            tensors.push(TensorInfo {
                name,
                dims,
                ty,
                offset,
                shard,
            });
        }
        let alignment = kv
            .get("general.alignment")
            .and_then(Value::as_u64)
            .unwrap_or(32);
        if !alignment.is_power_of_two() {
            return bad(format!("invalid GGUF alignment {alignment}"));
        }
        let data_offset = (r.p as u64).next_multiple_of(alignment);
        let f = GgufFile {
            path,
            version,
            kv,
            kv_order,
            tensors,
            alignment,
            data_offset,
            mmap: Arc::new(mmap),
            lanes,
        };
        for t in &f.tensors {
            if t.offset % alignment != 0 {
                return bad(format!("{}: offset {} not aligned", t.name, t.offset));
            }
            let end = tensor_end(t, f.data_offset)
                .ok_or_else(|| Error::Format(format!("{}: invalid tensor extent", t.name)))?;
            if end > f.mmap.len() as u64 {
                return bad(format!(
                    "{}: data ends at {end}, file has {} bytes",
                    t.name,
                    f.mmap.len()
                ));
            }
        }
        Ok(f)
    }
}

/// Check the arithmetic once at open so subsequent tensor access stays cheap.
fn tensor_end(t: &TensorInfo, base: u64) -> Option<u64> {
    let elements = t.dims.iter().try_fold(1u64, |n, &d| n.checked_mul(d))?;
    if elements == 0 {
        return None;
    }
    let bytes = (elements / t.ty.block_size()).checked_mul(t.ty.block_bytes())?;
    base.checked_add(t.offset)?.checked_add(bytes)
}

#[test]
fn rejects_invalid_ranges_before_tensor_access() {
    let mut t = TensorInfo {
        name: "test".into(),
        dims: vec![256, 2],
        ty: GgmlType::Q4_K,
        offset: 32,
        shard: 0,
    };
    assert_eq!(tensor_end(&t, 32), Some(64 + t.n_bytes()));
    assert_eq!(tensor_end(&t, u64::MAX), None);
    t.dims[1] = u64::MAX;
    assert_eq!(tensor_end(&t, 0), None);
    t.dims[1] = 0;
    assert_eq!(tensor_end(&t, 0), None);
    let mut r = Reader { b: &[0; 8], p: 1 };
    assert!(r.take(usize::MAX).is_err());
}
