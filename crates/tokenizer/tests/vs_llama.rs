//! Token ids must equal `llama-tokenize` (CPU reference build) on a hard corpus. Skipped if absent.
use std::path::{Path, PathBuf};
use std::process::Command;

fn paths() -> Option<(PathBuf, PathBuf)> {
    let bin = gguf::locate::reference_build().join("bin/llama-tokenize");
    let model = gguf::locate::model_path();
    (bin.exists() && model.exists()).then_some((bin, model))
}

fn reference(bin: &Path, model: &Path, text: &str, dir: &Path, i: usize) -> Vec<u32> {
    let f = dir.join(format!("case{i}.txt"));
    std::fs::write(&f, text).unwrap();
    let out = Command::new(bin)
        .arg("-m")
        .arg(model)
        .arg("-f")
        .arg(&f)
        .args(["--ids", "--log-disable", "--no-escape"])
        .output()
        .unwrap();
    let s = String::from_utf8_lossy(&out.stdout);
    let line = s
        .lines()
        .rev()
        .find(|l| l.starts_with('['))
        .unwrap_or_else(|| panic!("no ids for case {i}: {s}"));
    let inner = line.trim().trim_start_matches('[').trim_end_matches(']');
    if inner.is_empty() {
        vec![]
    } else {
        inner.split(", ").map(|x| x.parse().unwrap()).collect()
    }
}

fn corpus() -> Vec<String> {
    let mut v: Vec<String> = [
        "Hello world",
        "The quick brown fox jumps over the lazy dog. In the beginning",
        "I'm, you're, he'll, she'd, it's, we've, THEY'RE, I'M, O'Neil's 'quoted' 'S 'LL",
        "fn main() {\n    let x: Vec<u32> = (0..10).map(|i| i * 2).collect();\n    println!(\"{x:?}\");\n}\n",
        "def f(a, b=3):\n\tif a > b:\n\t\treturn a  # comment\n\n\n\treturn b\r\n",
        "   leading spaces and trailing spaces   ",
        "\n\n\nnewlines\n \n  \n\t\n",
        "numbers 1234567890 3.14159 1e-9 0x1F 1,000,000 ½ ² ٣ 四",
        "中文分词测试，我们的模型很快。日本語のテキストもあります。한국어 문장입니다.",
        "Emoji 😀👍🏽👨‍👩‍👧‍👦 🇩🇪 ❤️ ✅",
        "العربية مع تشكيل: مُحَمَّد  हिन्दी में पाठ  ภาษาไทย  עברית",
        "Combining: e\u{301} a\u{308} n\u{303} \u{301}alone x\u{20D7}",
        "Zero width: a\u{200B}b\u{200C}c\u{200D}d\u{FEFF}e \u{00A0}nbsp \u{3000}ideographic space",
        "Unassigned: \u{0378} \u{E000} private \u{10FFFD} \u{1FFFE}",
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello",
        "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>\n</tool_call>",
        "<|endoftext|><|endoftext|> <|im_end|>x<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>",
        "not special: <|im_start  <think <|fake|> [PAD248077]",
        "   \t  \t ",
        "a",
        " ",
        "''''' ''s '''t",
        "!!!??? ... --- *** ### $$$ %%% ^^^ &&& ((( ))) [[[ ]]] {{{ }}} \\\\ ||| ~~~ ``` ;;; :::",
        "URL https://example.com/path?q=1&b=two#frag and email a.b+c@d.co",
        "Mixed\r\nline\rendings\n\r\n",
        "ÀÉÎÕÜ àéîõü ß ẞ ǅ ǈ ǋ Ⅻ ⅻ ℌ ℍ",
        "tabs\tin\tthe\tmiddle\t\t\tend\t",
        "    indented 4\n        indented 8\n",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    v.push("ababa".repeat(3277));
    // the real bench prompts
    for p in ["copy", "reason", "long", "novel", "doc"] {
        v.push(gguf::locate::prompt(p));
    }
    // deterministic fuzz: mixtures of characters from many classes
    let pool: Vec<char> = "aZ09 \t\n\r'_-.,;:!?\"()[]{}<>/\\|@#$%^&*~`éüßñ中文한글あア😀👍\u{301}\u{308}\u{200D}\u{A0}\u{3000}٣½²Ⅻ\u{378}\u{E000}"
        .chars()
        .collect();
    let mut s = 12345u64;
    for _ in 0..60 {
        let mut t = String::new();
        let n = 5 + (s % 60) as usize;
        for _ in 0..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            t.push(pool[(s % pool.len() as u64) as usize]);
        }
        v.push(t);
    }
    v
}

#[test]
fn ids_equal_llama_tokenize() {
    let Some((bin, model)) = paths() else {
        return eprintln!("reference absent, skipped");
    };
    let m = gguf::Model::open(&model).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&m).unwrap();
    let dir = std::env::temp_dir().join(format!("tok-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut fails = 0;
    let cases = corpus();
    let mut total = 0;
    for (i, text) in cases.iter().enumerate() {
        let want = reference(&bin, &model, text, &dir, i);
        let got = tok.encode(text, true);
        total += want.len();
        if got != want {
            fails += 1;
            let k = got
                .iter()
                .zip(&want)
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(want.len()));
            eprintln!(
                "case {i} differs at token {k}: ours {:?} ref {:?}\n  text: {:?}",
                &got[k..(k + 6).min(got.len())],
                &want[k..(k + 6).min(want.len())],
                text.chars().take(80).collect::<String>()
            );
        }
        // round trip
        assert_eq!(
            tok.decode(&got),
            text.as_bytes(),
            "decode round trip, case {i}"
        );
    }
    std::fs::remove_dir_all(&dir).ok();
    eprintln!(
        "{} cases, {total} reference tokens, {fails} mismatches",
        cases.len()
    );
    assert_eq!(fails, 0);
}
