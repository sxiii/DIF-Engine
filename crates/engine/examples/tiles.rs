//! Round-trip check of the f16-tile layout used by `engine::to_tiles` (no GPU needed).
//!
//! Re-decodes random (row, col) entries from the tiles with the gemm-A addressing formula
//! (`gemm_f16`'s `ao + k*1024 + 256*i` scheme) and compares against `quant::dequantize`.
//!
//! usage: cargo run --release -p engine --example tiles -- models/Dream-Coder-v0-Base-7B.i1-Q4_K_M.gguf

fn main() {
    let path = std::env::args().nth(1).expect("gguf path");
    let m = gguf::Model::open(&path).expect("open");
    for name in [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_down.weight",
        "output.weight",
    ] {
        let t = m.tensor(name).expect(name);
        let rows = t.n_rows() as usize;
        let k = t.row_len() as usize;
        let tiles = engine::to_tiles(t.ty, m.data(t), rows, k);
        let mut y = vec![0f32; k];
        let rb = t.ty.row_bytes(k as u64) as usize;
        let mut rng = 0x5eed_u64;
        let mut worst = 0f32;
        for _ in 0..200 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let r = (rng % rows as u64) as usize;
            let c = (rng % k as u64) as usize;
            quant::dequantize(t.ty, &m.data(t)[r * rb..(r + 1) * rb], &mut y);
            // gemm-A addressing: tile block r/64, k-step c/16, row-in-tile r%64, col-in-group c%16
            let kg = (k / 16) as u64;
            let e = ((r as u64 / 64) * kg + c as u64 / 16) * 64 + r as u64 % 64;
            let o = ((e * 16 + c as u64 % 16) * 2) as usize;
            let got =
                half::f16::from_bits(u16::from_le_bytes([tiles[o], tiles[o + 1]])).to_f32();
            let want = y[c];
            let rel = (got - want).abs() / want.abs().max(1e-6);
            worst = worst.max(rel);
        }
        println!("{name}: {rows}x{k}, worst rel err {worst:.e} (f16 rounding ~5e-4)");
        assert!(worst < 1e-2, "tile layout mismatch in {name}");
    }
    // embedding: plain f16 rows (to_f16_rows path)
    {
        let t = m.tensor("token_embd.weight").expect("emb");
        let rows = t.n_rows() as usize;
        let k = t.row_len() as usize;
        let data = engine::to_f16_rows(t.ty, m.data(t), rows, k);
        let mut y = vec![0f32; k];
        let rb = t.ty.row_bytes(k as u64) as usize;
        let mut rng = 0xc0ffee_u64;
        let mut worst = 0f32;
        for _ in 0..200 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let r = (rng % rows as u64) as usize;
            let c = (rng % k as u64) as usize;
            quant::dequantize(t.ty, &m.data(t)[r * rb..(r + 1) * rb], &mut y);
            let o = (r * k + c) * 2;
            let got =
                half::f16::from_bits(u16::from_le_bytes([data[o], data[o + 1]])).to_f32();
            let rel = (got - y[c]).abs() / y[c].abs().max(1e-6);
            worst = worst.max(rel);
        }
        println!("token_embd.weight: {rows}x{k} f16 rows, worst rel err {worst:.e}");
        assert!(worst < 1e-2, "emb f16 mismatch");
    }
    println!("OK: tile layout matches the gemm addressing formula");
}