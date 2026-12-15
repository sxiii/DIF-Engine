use std::collections::HashMap;

fn main() {
    let path = std::env::args().nth(1).expect("usage: info FILE.gguf");
    let m = gguf::Model::open(&path).expect("open");
    println!("== KV ==");
    for (k, v) in &m.files[0].kv {
        match v {
            gguf::Value::Array(a) if a.len() > 4 => println!("{k}: [{} items]", a.len()),
            other => println!("{k}: {other:?}"),
        }
    }
    println!("\n== tensors ({}) ==", m.tensors().len());
    let mut by_type: HashMap<String, (u64, u64)> = HashMap::new();
    for t in m.tensors() {
        let e = by_type.entry(format!("{:?}", t.ty)).or_default();
        e.0 += 1;
        e.1 += t.n_bytes();
    }
    for (ty, (n, b)) in by_type {
        println!("{ty}: {n} tensors, {:.1} MiB", b as f64 / (1u64 << 20) as f64);
    }
    println!();
    for t in m.tensors() {
        println!("{:<60} {:?} [{} x {}]", t.name, t.ty, t.n_rows(), t.row_len());
    }
}