use gguf::{Model, shard_paths};
use std::{fs, path::Path};

#[test]
fn missing_and_truncated_second_shard_name_the_failing_path() {
    let root =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("shards-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let paths = shard_paths(&root.join("test-00001-of-00002.gguf"));
    let mut header = [0u8; 32];
    header[..8].copy_from_slice(b"GGUF\x03\0\0\0");
    fs::write(&paths[0], header).unwrap();
    for truncated in [false, true] {
        if truncated {
            fs::write(&paths[1], &header[..8]).unwrap();
        }
        let message = Model::open(&paths[0]).err().unwrap().to_string();
        assert!(message.contains("test-00002-of-00002.gguf"), "{message}");
        assert!(!message.contains("test-00001-of-00002.gguf"), "{message}");
        if truncated {
            assert!(message.contains("unexpected end"), "{message}");
        }
    }
    fs::remove_dir_all(root).unwrap();
}
