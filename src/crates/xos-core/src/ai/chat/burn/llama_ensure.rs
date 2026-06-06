//! Download pre-packaged LLaMA Burn ZIPs from HuggingFace into
//! `auth_data_dir()/models/chat/llama/{key}/` using URLs from
//! **`llama_burn_download_links.json`**.

#![cfg(all(feature = "llama_burn", not(target_arch = "wasm32"), not(target_os = "ios")))]

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use zip::ZipArchive;

const MANIFEST: &str = include_str!("llama_burn_download_links.json");
const STREAM_BUF: usize = 256 * 1024;

type Manifest = HashMap<String, BurnZipSource>;

#[derive(Debug, Deserialize)]
struct BurnZipSource {
    zip_url: String,
}

/// Returns true when the directory contains the three artifacts needed for Burn inference.
pub(crate) fn model_ready(dir: &Path, stem: &str) -> bool {
    let cfg = dir.join(format!("{stem}.cfg"));
    let tok = dir.join(format!("{stem}-tokenizer.json"));
    let f32_bpk = dir.join(format!("{stem}.bpk"));
    let f16_bpk = dir.join(format!("{stem}-f16.bpk"));
    cfg.is_file() && tok.is_file() && (f32_bpk.is_file() || f16_bpk.is_file())
}

fn download_zip_to_file(url: &str, dest: &Path) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
    }
    let part = dest.with_extension("zip.part");
    if part.exists() {
        fs::remove_file(&part).ok();
    }

    // Resume support: check how much we already have
    let existing_bytes = if part.exists() {
        fs::metadata(&part).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };

    let agent = ureq::AgentBuilder::new()
        .timeout_read(std::time::Duration::from_secs(300))  // 5 min read timeout
        .timeout_connect(std::time::Duration::from_secs(30))
        .build();

    let mut req = agent
        .get(url)
        .set("User-Agent", "xos-llama-burn/1.0")
        .set("Accept-Encoding", "identity"); // prevent gzip — critical for large files

    if existing_bytes > 0 {
        req = req.set("Range", &format!("bytes={existing_bytes}-"));
    }

    let resp = req.call().map_err(|e| format!("GET {url}: {e}"))?;

    // Follow HuggingFace XET redirect if needed
    let status = resp.status();
    if status == 302 || status == 301 {
        let location = resp
            .header("Location")
            .ok_or_else(|| format!("redirect with no Location header from {url}"))?
            .to_string();
        return download_zip_to_file(&location, dest);
    }

    let mut reader = resp.into_reader();
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(existing_bytes > 0)
        .write(true)
        .open(&part)
        .map_err(|e| format!("open {}: {e}", part.display()))?;

    let mut buf = vec![0u8; STREAM_BUF];
    let mut total = existing_bytes;
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("read body {url}: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| format!("write {}: {e}", part.display()))?;
        total += n as u64;
    }
    drop(file);

    if total == 0 {
        return Err(format!("download {url}: server returned empty body"));
    }

    fs::rename(&part, dest)
        .map_err(|e| format!("rename {} → {}: {e}", part.display(), dest.display()))?;
    Ok(())
}

fn extract_zip_to_dir(zip_path: &Path, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create_dir_all {}: {e}", out_dir.display()))?;
    let file =
        fs::File::open(zip_path).map_err(|e| format!("open zip {}: {e}", zip_path.display()))?;
    let mut archive = ZipArchive::new(file).map_err(|e| format!("open zip archive: {e}"))?;
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("zip entry {i}: {e}"))?;
        let rel = match entry.enclosed_name() {
            Some(p) => p.to_path_buf(),
            None => continue,
        };
        let outpath = out_dir.join(&rel);
        if entry.name().ends_with('/') {
            fs::create_dir_all(&outpath)
                .map_err(|e| format!("mkdir {}: {e}", outpath.display()))?;
        } else {
            if let Some(parent) = outpath.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
            let mut outf = fs::File::create(&outpath)
                .map_err(|e| format!("create {}: {e}", outpath.display()))?;
            std::io::copy(&mut entry, &mut outf)
                .map_err(|e| format!("write {}: {e}", outpath.display()))?;
        }
    }
    Ok(())
}

fn is_junk_dir(name: &str) -> bool {
    name == "__MACOSX" || name.starts_with('.')
}

fn lift_one_directory_up(inner: &Path, out_dir: &Path) -> Result<(), String> {
    for ent in fs::read_dir(inner).map_err(|e| format!("read_dir inner: {e}"))? {
        let ent = ent.map_err(|e| e.to_string())?;
        let from = ent.path();
        let to = out_dir.join(ent.file_name());
        fs::rename(&from, &to).map_err(|e| format!("rename {:?} -> {:?}: {e}", from, to))?;
    }
    fs::remove_dir(inner).map_err(|e| format!("remove inner dir: {e}"))?;
    Ok(())
}

fn lift_single_subdirectory_if_needed(out_dir: &Path, stem: &str) -> Result<(), String> {
    if fs::read_dir(out_dir)
        .ok()
        .map(|rd| rd.filter_map(|e| e.ok()).any(|e| {
            let n = e.file_name();
            let s = n.to_string_lossy();
            s.ends_with(".bpk") || s.ends_with(".cfg")
        }))
        .unwrap_or(false)
    {
        return Ok(());
    }
    let _ = fs::remove_dir_all(out_dir.join("__MACOSX"));
    let mut subdirs: Vec<PathBuf> = fs::read_dir(out_dir)
        .map_err(|e| format!("read_dir {}: {e}", out_dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| !is_junk_dir(n))
                .unwrap_or(false)
        })
        .collect();
    if subdirs.len() == 1 {
        let inner = subdirs.pop().expect("len checked");
        return lift_one_directory_up(&inner, out_dir);
    }
    Err(format!(
        "after extracting Burn zip, expected .bpk/.cfg under {} or one subfolder; \
         found {} non-junk subdirectories",
        out_dir.display(),
        subdirs.len()
    ))
}

fn copy_dir_all(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("create_dir_all {}: {e}", dst.display()))?;
    for ent in fs::read_dir(src).map_err(|e| format!("read_dir {}: {e}", src.display()))? {
        let ent = ent.map_err(|e| e.to_string())?;
        let s = ent.path();
        let t = dst.join(ent.file_name());
        if s.is_dir() {
            copy_dir_all(&s, &t)?;
        } else {
            fs::copy(&s, &t)
                .map_err(|e| format!("copy {} -> {}: {e}", s.display(), t.display()))?;
        }
    }
    Ok(())
}

fn place_extracted_dir(staging: &Path, out_dir: &Path) -> Result<(), String> {
    if let Some(p) = out_dir.parent() {
        fs::create_dir_all(p)
            .map_err(|e| format!("create_dir_all parent of {}: {e}", out_dir.display()))?;
    }
    if out_dir.exists() {
        fs::remove_dir_all(out_dir)
            .map_err(|e| format!("remove existing model dir {}: {e}", out_dir.display()))?;
    }
    match fs::rename(staging, out_dir) {
        Ok(()) => Ok(()),
        Err(e_rename) => {
            copy_dir_all(staging, out_dir).map_err(|e| {
                format!(
                    "move {} → {}: rename: {e_rename}; copy fallback: {e}",
                    staging.display(),
                    out_dir.display()
                )
            })?;
            fs::remove_dir_all(staging).ok();
            Ok(())
        }
    }
}

pub(crate) fn ensure_llama_burn_artifacts(
    manifest_key: &str,
    stem: &str,
    out_dir: &Path,
) -> Result<(), String> {
    if model_ready(out_dir, stem) {
        return Ok(());
    }
    let manifest: Manifest = serde_json::from_str(MANIFEST)
        .map_err(|e| format!("llama_burn_download_links.json: {e}"))?;
    let entry = manifest.get(manifest_key).ok_or_else(|| {
        format!(
            "no entry '{manifest_key}' in \
             src/crates/xos-core/src/ai/chat/burn/llama_burn_download_links.json"
        )
    })?;

    let safe_name: String = manifest_key
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '-' })
        .collect();
    let staging = std::env::temp_dir().join(format!("xos-llama-burn-{safe_name}"));
    let zip_path = std::env::temp_dir().join(format!("xos-llama-burn-{safe_name}.zip"));

    if staging.exists() {
        let _ = fs::remove_dir_all(&staging);
    }
    fs::create_dir_all(&staging)
        .map_err(|e| format!("create temp staging {}: {e}", staging.display()))?;

    eprintln!("[xos-llama-burn] Downloading weights for {manifest_key}…");
    download_zip_to_file(&entry.zip_url, &zip_path)?;
    eprintln!("[xos-llama-burn] Downloaded.");
    eprintln!("[xos-llama-burn] Extracting → {} …", staging.display());
    extract_zip_to_dir(&zip_path, &staging)?;
    let _ = fs::remove_file(&zip_path);
    eprintln!("[xos-llama-burn] Extracted.");
    lift_single_subdirectory_if_needed(&staging, stem)?;

    if !model_ready(&staging, stem) {
        return Err(format!(
            "Burn zip extracted to {} but required files are still missing \
             (need {stem}.cfg, {stem}-tokenizer.json, {stem}.bpk or {stem}-f16.bpk).",
            staging.display()
        ));
    }
    place_extracted_dir(&staging, out_dir)?;
    eprintln!("[xos-llama-burn] Model ready at {}.", out_dir.display());
    Ok(())
}
