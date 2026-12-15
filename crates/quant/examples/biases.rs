use std::collections::HashMap;

fn main() {
    let path = std::env::args().nth(1).expect("usage: biases FILE.gguf");
    let m = gguf::Model::open(&path).expect("open");
    let mut stats: HashMap<String, (f64, f64, f64, usize)> = HashMap::new();
    for t in m.tensors() {
        if !t.name.ends_with(".bias") && !t.name.contains("norm") {
            continue;
        }
        let n = t.n_elements() as usize;
        let mut y = vec![0.0f32; n];
        quant::dequantize(t.ty, m.data(t), &mut y);
        let mean: f64 = y.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let rms: f64 = (y.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n as f64).sqrt();
        let mx: f64 = y.iter().map(|&v| v as f64).fold(f64::NEG_INFINITY, f64::max);
        let key = t.name.rsplit_once('.').map(|(p, _)| p.split('.').next_back().unwrap_or(p)).unwrap_or("?").to_string();
        let e = stats.entry(key).or_default();
        e.0 += mean;
        e.1 += rms;
        e.2 = e.2.max(mx);
        e.3 += 1;
    }
    let mut v: Vec<_> = stats.into_iter().collect();
    v.sort_by_key(|(k, _)| k.clone());
    for (k, (mean, rms, mx, n)) in v {
        println!("{k} (x{n}): mean={:.4} rms={:.4} max={mx:.4}", mean / n as f64, rms / n as f64);
    }
}