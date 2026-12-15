//! Tests against the real model files (skipped when they are absent).
//! Expected values come from `research/gguf-header-*.txt` (made by `tools/ggufdump.py`).
use gguf::{GgmlType, Model, Value};
use std::path::{Path, PathBuf};

fn model_path() -> Option<PathBuf> {
    let p = gguf::locate::model_path();
    p.exists().then_some(p)
}

fn dump(name: &str) -> String {
    std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../research")
            .join(name),
    )
    .unwrap()
}

#[test]
fn shard_paths_split_pattern() {
    let p = gguf::shard_paths(Path::new("/x/Model-A-00002-of-00003.gguf"));
    assert_eq!(p.len(), 3);
    assert_eq!(p[0], Path::new("/x/Model-A-00001-of-00003.gguf"));
    assert_eq!(
        gguf::shard_paths(Path::new("/x/m.gguf")),
        vec![PathBuf::from("/x/m.gguf")]
    );
}

#[test]
fn header_matches_dump() {
    let Some(p) = model_path() else {
        return eprintln!("model absent, skipped");
    };
    let m = Model::open(&p).unwrap();
    assert_eq!(m.files.len(), 2);
    assert_eq!(m.files[0].tensors.len(), 911);
    assert_eq!(m.files[0].kv.len(), 70);
    assert_eq!(m.files[1].tensors.len(), 1);
    assert_eq!(m.files[1].kv.len(), 3);
    assert_eq!(m.tensors().len(), 912);

    // every scalar "key = value" line of the dump must match
    let d = dump("gguf-header-shard1.txt");
    let mut checked = 0;
    for line in d.lines().skip(2) {
        let Some((k, v)) = line.split_once(" = ") else {
            continue;
        };
        if line.starts_with(' ')
            || v.starts_with("'<array")
            || v.starts_with("\"<array")
            || v.ends_with("...")
        {
            continue;
        }
        let got = m.kv(k).unwrap_or_else(|| panic!("missing key {k}"));
        let s = match got {
            Value::Str(s) => format!("'{s}'"),
            Value::Bool(b) => {
                if *b {
                    "True".into()
                } else {
                    "False".into()
                }
            }
            Value::F32(f) => format!("{}", *f as f64),
            Value::Array(a) => format!(
                "[{}]",
                a.iter()
                    .map(|x| match x {
                        Value::Bool(b) =>
                            if *b {
                                "True".into()
                            } else {
                                "False".into()
                            },
                        Value::Str(s) => format!("'{s}'"),
                        o => o
                            .as_i64()
                            .map(|i| i.to_string())
                            .unwrap_or_else(|| format!("{o:?}")),
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            o => o.as_i64().map(|i| i.to_string()).unwrap(),
        };
        // python prints floats with repr(); compare numerically when both parse
        match (s.parse::<f64>(), v.parse::<f64>()) {
            (Ok(a), Ok(b)) => assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{k}: {a} vs {b}"),
            _ => assert_eq!(s, v, "{k}"),
        }
        checked += 1;
    }
    assert!(checked >= 55, "only {checked} keys checked");
    assert_eq!(m.kv_str("general.architecture").unwrap(), "qwen4exp");
    let toks = m.kv("tokenizer.ggml.tokens").unwrap().as_array().unwrap();
    assert_eq!(toks.len(), 248320);
    assert_eq!(toks[0].as_str(), Some("!"));
    assert_eq!(
        m.kv("tokenizer.ggml.merges")
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        247587
    );
}

#[test]
fn tensors_match_dump() {
    let Some(p) = model_path() else {
        return eprintln!("model absent, skipped");
    };
    let m = Model::open(&p).unwrap();
    let check = |name: &str, dims: &[u64], ty: GgmlType| {
        let t = m.tensor(name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(t.dims, dims, "{name}");
        assert_eq!(t.ty, ty, "{name}");
    };
    check("output.weight", &[2048, 248320], GgmlType::Q6_K);
    check("token_embd.weight", &[2048, 248320], GgmlType::Q5_K);
    check("blk.40.nextn.hnorm.weight", &[8192], GgmlType::F32);
    check(
        "blk.40.nextn.hc_head_up.weight",
        &[256, 8192],
        GgmlType::Q5_K,
    );
    check(
        "per_layer_token_embd.weight",
        &[128, 160003584],
        GgmlType::IQ4_NL,
    );
    assert_eq!(m.tensor("per_layer_token_embd.weight").unwrap().shard, 1);

    // tensor lines in the dump: "  name [d0, d1] TYPE"
    let d = dump("gguf-header-shard1.txt");
    let mut n = 0;
    for line in d.lines().filter(|l| l.starts_with("  ")) {
        let line = line.trim();
        let (name, rest) = line.split_once(' ').unwrap();
        let (dims, ty) = rest.rsplit_once(' ').unwrap();
        let dims: Vec<u64> = dims
            .trim_matches(['[', ']'])
            .split(", ")
            .map(|x| x.parse().unwrap())
            .collect();
        let t = m.tensor(name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(t.dims, dims, "{name}");
        assert_eq!(t.ty.name(), ty, "{name}");
        n += 1;
    }
    assert!(n > 20, "only {n} tensor lines");

    // byte accounting: all tensors lie inside their files, no overlaps
    for f in &m.files {
        let mut spans: Vec<(u64, u64)> = f
            .tensors
            .iter()
            .map(|t| (t.offset, t.offset + t.n_bytes()))
            .collect();
        spans.sort();
        for w in spans.windows(2) {
            assert!(w[0].1 <= w[1].0, "overlap in {}", f.path.display());
        }
        let end = f.data_offset + spans.last().unwrap().1;
        assert!(end <= f.mmap.len() as u64 && f.mmap.len() as u64 - end < f.alignment.max(64));
    }
    // a data slice can be read (first block of the F32 norm)
    let t = m.tensor("blk.40.nextn.hnorm.weight").unwrap();
    let b = m.data(t);
    assert_eq!(b.len(), 8192 * 4);
    let v = f32::from_le_bytes(b[0..4].try_into().unwrap());
    assert!(v.is_finite());
}
