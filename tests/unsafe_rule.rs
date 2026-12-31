//! `unsafe` is allowed in `src/avx2.rs` only. `Cargo.toml` tells the compiler to
//! reject it; this makes sure that no file switches that off for itself.
//!
//! The other file that has it calls OpenH264, a C library, to compare results
//! with. It is there only with the feature `reference-decoder`, for tests.

use std::fs;
use std::path::Path;

/// The files below `folder` in which the code has `word`. A comment does not
/// count, and neither does the word in quotes: an option of ffmpeg is called that.
fn files_with(word: &str, folder: &Path, found: &mut Vec<String>) {
    for entry in fs::read_dir(folder).expect("a folder of the project") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            files_with(word, &path, found);
        } else if path.extension().is_some_and(|ending| ending == "rs") {
            let text = fs::read_to_string(&path).expect("a source file");
            let code = text.lines().map(|line| line.split("//").next().unwrap_or_default());
            let name = format!("\"{word}\"");
            if code.into_iter().any(|line| line.replace(&name, "").contains(word)) {
                let root = Path::new(env!("CARGO_MANIFEST_DIR"));
                let name = path.strip_prefix(root).expect("inside").display().to_string();
                found.push(name.replace('\\', "/"));
            }
        }
    }
}

#[test]
fn only_the_named_files_have_it() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut found = Vec::new();
    // In two parts, or this file would be found too.
    let word = concat!("un", "safe");
    for folder in ["src", "tests", "examples"] {
        files_with(word, &root.join(folder), &mut found);
    }
    found.sort();
    assert_eq!(found, ["src/avx2.rs", "src/codec/h264/reference.rs"]);
    let decoder = fs::read_to_string(root.join("src/codec/h264/mod.rs")).expect("a module");
    assert!(decoder.contains("#[cfg(feature = \"reference-decoder\")]\npub mod reference;"));

    let manifest = fs::read_to_string(root.join("Cargo.toml")).expect("Cargo.toml");
    assert!(manifest.contains(&format!("[lints.rust]\n{word}_code = \"deny\"\n")));
    let allowed = fs::read_to_string(root.join("src/avx2.rs")).expect("the one file");
    let uses = allowed.lines().filter(|line| {
        let code = line.split("//").next().unwrap_or_default();
        code.contains(word) && !code.contains("allow(")
    });
    assert_eq!(uses.count(), 1, "one call, and no more");
}
