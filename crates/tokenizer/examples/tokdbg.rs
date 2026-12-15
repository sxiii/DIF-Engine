fn main() {
    let a: Vec<String> = std::env::args().collect();
    let m = gguf::Model::open(&a[1]).unwrap();
    let t = tokenizer::Tokenizer::from_gguf(&m).unwrap();
    let text = std::fs::read_to_string(&a[2]).unwrap();
    for id in t.encode(&text, true) {
        print!("{id}:{:?} ", t.tokens[id as usize]);
    }
    println!();
    if a.len() > 3 {
        for id in a[3].split(',') {
            let id: usize = id.trim().parse().unwrap();
            print!("{id}:{:?} ", t.tokens[id]);
        }
        println!();
    }
}
