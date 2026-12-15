//! Compare dequantised GGUF tensors against HF safetensors (same model).
//! usage: cmp-weights FILE.gguf HF_DIR LAYER
use std::collections::HashMap;

fn main() {
    let gguf_path = std::env::args().nth(1).expect("usage: cmp-weights GGUF HF_DIR [LAYER]");
    let hf_dir = std::env::args().nth(2).expect("hf dir");
    let only_layer: Option<usize> = std::env::args().nth(3).and_then(|s| s.parse().ok());

    // Load safetensors index + tensors lazily via python? No — parse safetensors header in Rust.
    // Simpler: shell out is ugly; instead read the safetensors files directly (format is simple).
    let idx_path = format!("{hf_dir}/model.safetensors.index.json");
    let idx: String = std::fs::read_to_string(&idx_path).expect("index");
    // crude JSON parse of weight_map
    let idx: String = std::fs::read_to_string(&idx_path).expect("index");
    // extract "key": "value" pairs from the weight_map section
    let mut wmap: HashMap<String, String> = HashMap::new();
    let start = idx.find("\"weight_map\"").expect("no weight_map");
    {
        let section = &idx[start..];
        let end = section.find('}').unwrap_or(section.len());
        let section = &section[..end];
        let mut chars = section.char_indices().peekable();
        // simple scan: find quoted strings in pairs
        let mut quoted: Vec<String> = Vec::new();
        let mut cur = String::new();
        let mut in_q = false;
        for (i, c) in chars.by_ref().flat_map(|(i, c)| std::iter::once((i, c))) {
            if c == '"' {
                if in_q {
                    quoted.push(cur.clone());
                    cur.clear();
                    in_q = false;
                } else {
                    in_q = true;
                }
            } else if in_q {
                cur.push(c);
            }
        }
        let mut it = quoted.into_iter().skip(1); // first quoted string is "weight_map" itself
        while let (Some(k), Some(v)) = (it.next(), it.next()) {
            wmap.insert(k, v);
        }
        eprintln!("wmap entries: {}, sample: {:?}", wmap.len(), wmap.get("lm_head.weight"));
    }

    // safetensors file cache: (path -> (header json string, data start))
    let mut st_cache: HashMap<String, (serde_st::Header, Vec<u8>)> = HashMap::new();
    let mut get_tensor = |name: &str, cache: &mut HashMap<String, (serde_st::Header, Vec<u8>)>| -> Option<(serde_st::Dtype, Vec<u64>, Vec<u8>)> {
        let file = wmap.get(name)?.clone();
        if !cache.contains_key(&file) {
            let bytes = std::fs::read(format!("{hf_dir}/{file}")).expect("read safetensors");
            let hlen = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
            let hjson = String::from_utf8(bytes[8..8 + hlen].to_vec()).unwrap();
            let header: serde_st::Header = serde_st::parse(&hjson);
            cache.insert(file.clone(), (header, bytes[8 + hlen..].to_vec()));
        }
        let (header, data) = cache.get(&file)?;
        let info = header.tensors.get(name)?;
        let mut buf = vec![0u8; info.data.end - info.data.start];
        buf.copy_from_slice(&data[info.data.start..info.data.end]);
        Some((info.dtype, info.shape.clone(), buf))
    };

    let m = gguf::Model::open(&gguf_path).expect("open gguf");
    let mut checked = 0;
    for t in m.tensors() {
        // map gguf name -> hf name
        let hf_name = if t.name == "token_embd.weight" {
            "model.embed_tokens.weight".to_string()
        } else if t.name == "output.weight" {
            "lm_head.weight".to_string()
        } else if t.name == "output_norm.weight" {
            "model.norm.weight".to_string()
        } else {
            // blk.N.attn_q.weight -> model.layers.N.self_attn.q_proj.weight
            let Some(rest) = t.name.strip_prefix("blk.") else { continue };
            let Some((blk, rest)) = rest.split_once('.') else { continue };
            if let Some(only) = only_layer {
                if blk.parse::<usize>().ok() != Some(only) {
                    continue;
                }
            }
            let Some((suffix, kind)) = rest.split_once('.').map(|(s, k)| if k == "weight" { (s, "weight") } else { (rest, "bias") }) else { continue };
            let hf = match suffix {
                "attn_norm" => "input_layernorm",
                "ffn_norm" => "post_attention_layernorm",
                "attn_q" => "self_attn.q_proj",
                "attn_k" => "self_attn.k_proj",
                "attn_v" => "self_attn.v_proj",
                "attn_output" => "self_attn.o_proj",
                "ffn_gate" => "mlp.gate_proj",
                "ffn_up" => "mlp.up_proj",
                "ffn_down" => "mlp.down_proj",
                _ => {
                    eprintln!("skip {}", t.name);
                    continue;
                }
            };
            format!("model.layers.{blk}.{hf}.{kind}")
        };
        let Some((dtype, shape, bytes)) = get_tensor(&hf_name, &mut st_cache) else {
            eprintln!("missing in HF: {hf_name}");
            continue;
        };
        // dequantise gguf row 0
        let cols = t.row_len() as usize;
        let rb = t.ty.row_bytes(t.row_len()) as usize;
        let mut y = vec![0.0f32; cols];
        quant::dequantize(t.ty, &m.data(t)[0..rb], &mut y);
        // hf row 0 (same layout: [out][in], row-major)
        let hf_ty = match dtype {
            serde_st::Dtype::F32 => 4,
            serde_st::Dtype::BF16 => 2,
            serde_st::Dtype::F16 => 2,
            other => {
                eprintln!("unsupported dtype {other:?} for {hf_name}");
                continue;
            }
        };
        let mut x = vec![0.0f32; cols];
        let row_bytes = &bytes[0..cols * hf_ty];
        for i in 0..cols {
            x[i] = match dtype {
                serde_st::Dtype::F32 => f32::from_le_bytes(row_bytes[i * 4..i * 4 + 4].try_into().unwrap()),
                serde_st::Dtype::BF16 => {
                    let b = u16::from_le_bytes(row_bytes[i * 2..i * 2 + 2].try_into().unwrap());
                    f32::from_bits((b as u32) << 16)
                }
                _ => unimplemented!(),
            };
        }
        // stats
        let mut maxd = 0.0f32;
        let mut sumd = 0.0f64;
        let mut sumx = 0.0f64;
        for i in 0..cols {
            let d = (y[i] - x[i]).abs();
            maxd = maxd.max(d);
            sumd += (d as f64) * (d as f64);
            sumx += (x[i] as f64) * (x[i] as f64);
        }
        let rel = (sumd / sumx.max(1e-12)).sqrt();
        checked += 1;
        println!(
            "{:<45} vs {:<50} maxdiff={maxd:.5} rel_rms={rel:.5} shape={:?}",
            t.name, hf_name, shape
        );
        if checked >= 40 {
            break;
        }
    }
    println!("checked {checked} tensors");
}

mod serde_st {
    #[derive(Debug, Clone, Copy)]
    pub enum Dtype {
        F32,
        BF16,
        F16,
        Other(u8),
    }
    pub struct TI {
        pub dtype: Dtype,
        pub shape: Vec<u64>,
        pub data: Range,
    }
    pub struct Range {
        pub start: usize,
        pub end: usize,
    }
    pub struct Header {
        pub tensors: std::collections::HashMap<String, TI>,
    }
    pub fn parse(json: &str) -> Header {
        let b = json.as_bytes();
        let mut pos = 0;
        let mut tensors = std::collections::HashMap::new();
        let mut skip_ws = |pos: &mut usize| {
            while *pos < b.len() && (b[*pos] as char).is_ascii_whitespace() {
                *pos += 1;
            }
        };
        let mut read_str = |pos: &mut usize| -> String {
            skip_ws(pos);
            assert!(*pos < b.len() && b[*pos] == b'"');
            *pos += 1;
            let start = *pos;
            while b[*pos] != b'"' {
                *pos += 1;
            }
            let s = json[start..*pos].to_string();
            *pos += 1;
            s
        };
        let mut read_arr = |pos: &mut usize| -> Vec<u64> {
            skip_ws(pos);
            assert!(b[*pos] == b'[');
            *pos += 1;
            let mut v = Vec::new();
            loop {
                skip_ws(pos);
                if b[*pos] == b']' {
                    *pos += 1;
                    break;
                }
                if b[*pos] == b',' {
                    *pos += 1;
                    continue;
                }
                let start = *pos;
                while b[*pos] != b',' && b[*pos] != b']' {
                    *pos += 1;
                }
                let txt = json[start..*pos].trim();
                match txt.parse::<u64>() {
                    Ok(val) => v.push(val),
                    Err(e) => panic!("parse '{txt}' at {start}: {e}; ctx: {}", &json[start.min(json.len())..(start + 40).min(json.len())]),
                };
            }
            v
        };
        skip_ws(&mut pos);
        assert!(b[pos] == b'{');
        pos += 1;
        loop {
            skip_ws(&mut pos);
            if b[pos] == b'}' {
                break;
            }
            let name = read_str(&mut pos);
            skip_ws(&mut pos);
            assert!(b[pos] == b':');
            pos += 1;
            skip_ws(&mut pos);
            assert!(b[pos] == b'{');
            pos += 1;
            if name == "__metadata__" {
                // skip to the matching closing brace
                let mut depth = 1;
                while depth > 0 {
                    if b[pos] == b'{' {
                        depth += 1;
                    } else if b[pos] == b'}' {
                        depth -= 1;
                    }
                    pos += 1;
                }
                skip_ws(&mut pos);
                if b[pos] == b',' {
                    pos += 1;
                }
                continue;
            }
            let dtype_key = read_str(&mut pos);
            assert!(dtype_key == "dtype", "got {dtype_key}");
            skip_ws(&mut pos);
            assert!(b[pos] == b':');
            pos += 1;
            let dtype_s = read_str(&mut pos);
            skip_ws(&mut pos);
            assert!(b[pos] == b',', "expected comma after dtype");
            pos += 1;
            let dtype = match dtype_s.as_str() {
                "F32" => Dtype::F32,
                "BF16" => Dtype::BF16,
                "F16" => Dtype::F16,
                _ => Dtype::Other(0),
            };
            skip_ws(&mut pos);
            // expect "shape"
            let shape_key = read_str(&mut pos);
            assert!(shape_key == "shape", "got {shape_key}");
            skip_ws(&mut pos);
            assert!(b[pos] == b':');
            pos += 1;
            let shape = read_arr(&mut pos);
            skip_ws(&mut pos);
            assert!(b[pos] == b',', "expected comma after shape");
            pos += 1;
            let off_key = read_str(&mut pos);
            assert!(off_key == "data_offsets", "got {off_key}");
            skip_ws(&mut pos);
            assert!(b[pos] == b':');
            pos += 1;
            let offs = read_arr(&mut pos);
            skip_ws(&mut pos);
            assert!(b[pos] == b'}');
            pos += 1;
            tensors.insert(
                name,
                TI {
                    dtype,
                    shape,
                    data: Range {
                        start: offs[0] as usize,
                        end: offs[1] as usize,
                    },
                },
            );
            skip_ws(&mut pos);
            if b[pos] == b',' {
                pos += 1;
            }
        }
        Header { tensors }
    }
}