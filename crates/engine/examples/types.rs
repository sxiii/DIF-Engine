//! Print the stored ggml type of every tensor of the model (checking for non-Q4_K types).
use gguf::Model;

fn main() {
    let path = std::env::args().nth(1).expect("model path");
    let m = Model::open(&path).expect("open");
    let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
    for t in m.tensors() {
        *counts.entry(format!("{:?}", t.ty)).or_default() += 1;
        if format!("{:?}", t.ty) != "Q4_K" {
            println!("{:>40}: {:?}  n_elem={} offset={}", t.name, t.ty, t.n_elements(), t.offset);
        }
    }
    println!("--- type counts ---");
    for (k, v) in counts {
        println!("{k}: {v}");
    }
}