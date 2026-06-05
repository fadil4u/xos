use serde_json::json;
use std::fs;
use std::io::Write;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Response, Server};
use uuid::Uuid;

const TEST_DONE_SENTINEL: &str = "__XOS_WASM_TEST_DONE__";

fn collect_test_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_test_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("py") {
            out.push(path);
        }
    }
}

fn percent_encode_query_component(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.as_bytes() {
        match *byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*byte as char);
            }
            b => {
                out.push('%');
                out.push_str(&format!("{b:02X}"));
            }
        }
    }
    out
}

fn mime_type(path: &Path) -> &'static str {
    match path.extension().and_then(|ext| ext.to_str()) {
        Some("html") => "text/html",
        Some("js") => "application/javascript",
        Some("wasm") => "application/wasm",
        Some("css") => "text/css",
        Some("txt") => "text/plain",
        Some("py") => "text/plain",
        _ => "application/octet-stream",
    }
}

fn bind_wasm_http_server() -> Result<(u16, Server), String> {
    for port in 8080..=8099 {
        match Server::http(format!("127.0.0.1:{port}")) {
            Ok(server) => return Ok((port, server)),
            Err(_) => continue,
        }
    }
    Err("no free local port in 8080-8099".to_string())
}

fn serve_wasm_http_server(server: Server, static_dir: PathBuf, stop: Arc<AtomicBool>) {
    let index_path = static_dir.join("index.html");
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let Ok(Some(request)) = server.recv_timeout(Duration::from_millis(200)) else {
            continue;
        };
        let url = request.url().to_string();
        let url_path = url.split('?').next().unwrap_or("/");
        let path = if url_path == "/" {
            index_path.clone()
        } else {
            let full = static_dir.join(url_path.trim_start_matches('/'));
            if fs::metadata(&full).map(|m| m.is_file()).unwrap_or(false) {
                full
            } else {
                index_path.clone()
            }
        };

        match fs::read(&path) {
            Ok(data) => {
                let mut response = Response::from_data(data);
                if let Ok(header) = Header::from_bytes(&b"Content-Type"[..], mime_type(&path)) {
                    response = response.with_header(header);
                }
                let _ = request.respond(response);
            }
            Err(_) => {
                let _ = request.respond(Response::from_string("404 Not Found").with_status_code(404));
            }
        }
    }
}

fn command_exists(cmd: &str) -> bool {
    Command::new(cmd)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn build_wasm_test_runner_source(
    test_files: &[PathBuf],
    filter_name: Option<&str>,
) -> Result<String, String> {
    let mut cases = Vec::with_capacity(test_files.len());
    for path in test_files {
        let source = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
        cases.push(json!({
            "path": canonical.display().to_string(),
            "source": source,
        }));
    }
    let payload =
        serde_json::to_string(&cases).map_err(|e| format!("serialize wasm test payload: {e}"))?;
    let filter_literal = match filter_name {
        Some(name) => {
            serde_json::to_string(name).map_err(|e| format!("serialize test name filter: {e}"))?
        }
        None => "null".to_string(),
    };

    let script = format!(
        r#"import json
import xos

_cases = json.loads({payload_literal})
_name_filter = {filter_literal}
_load_failures = 0

xos._clear_registry()

def _exec_case(path, source):
    g = {{
        "__name__": "__main__",
        "__file__": path,
        "xos": xos,
    }}
    exec(compile(source, path, "exec"), g)
    xos._register_module_tests(g)

for case in _cases:
    _path = case.get("path", "<unknown>")
    _source = case.get("source", "")
    try:
        _exec_case(_path, _source)
    except Exception as e:
        _load_failures += 1
        print(f"[wasm-test] failed to load {{_path}}: {{e}}")

try:
    _ok = xos._run_all(_name_filter) if _name_filter else xos._run_all()
except Exception as e:
    print(f"[wasm-test] test runner error: {{e}}")
    _ok = False

_exit_ok = bool(_ok) and (_load_failures == 0)
print("{sentinel} " + ("1" if _exit_ok else "0"))
"#,
        payload_literal = serde_json::to_string(&payload)
            .map_err(|e| format!("serialize payload string literal: {e}"))?,
        filter_literal = filter_literal,
        sentinel = TEST_DONE_SENTINEL,
    );
    Ok(script)
}

fn write_playwright_runner_script(port: u16, url: &str) -> Result<PathBuf, String> {
    let tmp = std::env::temp_dir().join(format!(
        "xos-wasm-test-runner-{}-{}.mjs",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    ));
    let js = format!(
        r#"import {{ chromium }} from "playwright";

const targetUrl = {url_literal};
const sentinel = {sentinel_literal};
const timeoutMs = 180000;

let done = false;
let exitCode = 1;

const browser = await chromium.launch({{ headless: true }});
const page = await browser.newPage({{
  viewport: {{ width: 1400, height: 900 }},
}});

page.on("console", (msg) => {{
  const text = msg.text();
  console.log(text);
  if (text.startsWith(sentinel + " ")) {{
    const flag = text.slice((sentinel + " ").length).trim();
    exitCode = flag === "1" ? 0 : 1;
    done = true;
  }}
}});

page.on("pageerror", (err) => {{
  console.error(`[wasm-test] page error: ${{err}}`);
  done = true;
  exitCode = 1;
}});

await page.goto(targetUrl, {{ waitUntil: "load" }});

const started = Date.now();
while (!done) {{
  await new Promise((resolve) => setTimeout(resolve, 100));
  if (Date.now() - started > timeoutMs) {{
    console.error("[wasm-test] timeout waiting for sentinel");
    done = true;
    exitCode = 1;
  }}
}}

await browser.close();
process.exit(exitCode);
"#,
        url_literal =
            serde_json::to_string(url).map_err(|e| format!("serialize playwright url: {e}"))?,
        sentinel_literal = serde_json::to_string(TEST_DONE_SENTINEL)
            .map_err(|e| format!("serialize sentinel: {e}"))?,
    );
    fs::write(&tmp, js).map_err(|e| format!("write playwright runner script: {e}"))?;
    let _ = port;
    Ok(tmp)
}

fn wake_server(port: u16) {
    if let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) {
        let _ = stream.write_all(
            b"GET /__xos_shutdown__ HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        );
    }
}

pub fn run_wasm_test_suite(tests_dir: &Path, filter_name: Option<&str>) -> i32 {
    let project_root = match xos::find_xos_project_root() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("❌ {e}");
            return 1;
        }
    };

    let wasm_static_dir = project_root.join("target").join("wasm").join("main");
    let wasm_js = wasm_static_dir.join("pkg").join("xos_wasm.js");
    if !wasm_js.is_file() {
        eprintln!("❌ wasm output not found at {}", wasm_static_dir.display());
        eprintln!("   Run `xos compile --wasm` first.");
        return 1;
    }

    let mut test_files = Vec::new();
    collect_test_files(tests_dir, &mut test_files);
    test_files.sort();
    if test_files.is_empty() {
        eprintln!("❌ no tests found under {}", tests_dir.display());
        return 1;
    }

    if !command_exists("node") {
        eprintln!("❌ Node.js is required for `xos test --wasm`.");
        eprintln!("   Install Node and Playwright (`npm i -D playwright`) in this repo.");
        return 1;
    }

    let source = match build_wasm_test_runner_source(&test_files, filter_name) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("❌ {e}");
            return 1;
        }
    };

    let payload_id = Uuid::new_v4().simple().to_string();
    let payload_dir = wasm_static_dir.join("app_payloads").join(&payload_id);
    if let Err(e) = fs::create_dir_all(&payload_dir) {
        eprintln!(
            "❌ failed to create wasm test payload dir {}: {e}",
            payload_dir.display()
        );
        return 1;
    }
    if let Err(e) = fs::write(payload_dir.join("main.py"), source) {
        eprintln!("❌ failed to write wasm test main.py: {e}");
        let _ = fs::remove_dir_all(&payload_dir);
        return 1;
    }
    let _ = fs::write(payload_dir.join("flags.txt"), "");

    let (port, server) = match bind_wasm_http_server() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("❌ failed to bind local wasm test server: {e}");
            let _ = fs::remove_dir_all(&payload_dir);
            return 1;
        }
    };
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let static_bg = wasm_static_dir.clone();
    let server_thread = thread::spawn(move || {
        serve_wasm_http_server(server, static_bg, stop_bg);
    });

    let url = format!(
        "http://127.0.0.1:{port}/?app=xpy&xpy_id={}&filename={}",
        percent_encode_query_component(&payload_id),
        percent_encode_query_component("<xos-wasm-test-suite>")
    );

    println!("🧪 Running wasm tests in headless browser...");
    println!("🌐 {}", url);

    let runner_path = match write_playwright_runner_script(port, &url) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("❌ {e}");
            stop.store(true, Ordering::Relaxed);
            wake_server(port);
            let _ = server_thread.join();
            let _ = fs::remove_dir_all(&payload_dir);
            return 1;
        }
    };

    let status = Command::new("node")
        .arg(&runner_path)
        .current_dir(&project_root)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status();

    stop.store(true, Ordering::Relaxed);
    wake_server(port);
    let _ = server_thread.join();
    let _ = fs::remove_file(&runner_path);
    let _ = fs::remove_dir_all(&payload_dir);

    match status {
        Ok(s) if s.success() => 0,
        Ok(_) => 1,
        Err(e) => {
            eprintln!("❌ failed to launch headless browser runner: {e}");
            eprintln!("   Ensure Playwright is installed: npm i -D playwright");
            1
        }
    }
}
use serde_json::json;
use std::fs;
use std::io::Write;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Response, Server};
use uuid::Uuid;

const TEST_DONE_SENTINEL: &str = "__XOS_WASM_TEST_DONE__";

fn collect_test_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_test_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("py") {
            out.push(path);
        }
    }
}

fn percent_encode_query_component(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.as_bytes() {
        match *byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*byte as char);
            }
            b => {
                out.push('%');
                out.push_str(&format!("{b:02X}"));
            }
        }
    }
    out
}

fn mime_type(path: &Path) -> &'static str {
    match path.extension().and_then(|ext| ext.to_str()) {
        Some("html") => "text/html",
        Some("js") => "application/javascript",
        Some("wasm") => "application/wasm",
        Some("css") => "text/css",
        Some("txt") => "text/plain",
        Some("py") => "text/plain",
        _ => "application/octet-stream",
    }
}

fn bind_wasm_http_server() -> Result<(u16, Server), String> {
    for port in 8080..=8099 {
        match Server::http(format!("127.0.0.1:{port}")) {
            Ok(server) => return Ok((port, server)),
            Err(_) => continue,
        }
    }
    Err("no free local port in 8080-8099".to_string())
}

fn serve_wasm_http_server(server: Server, static_dir: PathBuf, stop: Arc<AtomicBool>) {
    let index_path = static_dir.join("index.html");
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let Ok(Some(request)) = server.recv_timeout(Duration::from_millis(200)) else {
            continue;
        };
        let url = request.url().to_string();
        let url_path = url.split('?').next().unwrap_or("/");
        let path = if url_path == "/" {
            index_path.clone()
        } else {
            let full = static_dir.join(url_path.trim_start_matches('/'));
            if fs::metadata(&full).map(|m| m.is_file()).unwrap_or(false) {
                full
            } else {
                index_path.clone()
            }
        };

        match fs::read(&path) {
            Ok(data) => {
                let mut response = Response::from_data(data);
                if let Ok(header) = Header::from_bytes(&b"Content-Type"[..], mime_type(&path)) {
                    response = response.with_header(header);
                }
                let _ = request.respond(response);
            }
            Err(_) => {
                let _ = request.respond(Response::from_string("404 Not Found").with_status_code(404));
            }
        }
    }
}

fn command_exists(cmd: &str) -> bool {
    Command::new(cmd)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn build_wasm_test_runner_source(test_files: &[PathBuf], filter_name: Option<&str>) -> Result<String, String> {
    let mut cases = Vec::with_capacity(test_files.len());
    for path in test_files {
        let source = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
        cases.push(json!({
            "path": canonical.display().to_string(),
            "source": source,
        }));
    }
    let payload = serde_json::to_string(&cases).map_err(|e| format!("serialize wasm test payload: {e}"))?;
    let filter_literal = match filter_name {
        Some(name) => serde_json::to_string(name).map_err(|e| format!("serialize test name filter: {e}"))?,
        None => "null".to_string(),
    };

    let script = format!(
        r#"import json
import xos

_cases = json.loads({payload_literal})
_name_filter = {filter_literal}
_load_failures = 0

xos._clear_registry()

def _exec_case(path, source):
    g = {{
        "__name__": "__main__",
        "__file__": path,
        "xos": xos,
    }}
    exec(compile(source, path, "exec"), g)
    xos._register_module_tests(g)

for case in _cases:
    _path = case.get("path", "<unknown>")
    _source = case.get("source", "")
    try:
        _exec_case(_path, _source)
    except Exception as e:
        _load_failures += 1
        print(f"[wasm-test] failed to load {{_path}}: {{e}}")

try:
    _ok = xos._run_all(_name_filter) if _name_filter else xos._run_all()
except Exception as e:
    print(f"[wasm-test] test runner error: {{e}}")
    _ok = False

_exit_ok = bool(_ok) and (_load_failures == 0)
print("{sentinel} " + ("1" if _exit_ok else "0"))
"#,
        payload_literal = serde_json::to_string(&payload)
            .map_err(|e| format!("serialize payload string literal: {e}"))?,
        filter_literal = filter_literal,
        sentinel = TEST_DONE_SENTINEL,
    );
    Ok(script)
}

fn write_playwright_runner_script(port: u16, url: &str) -> Result<PathBuf, String> {
    let tmp = std::env::temp_dir().join(format!(
        "xos-wasm-test-runner-{}-{}.mjs",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    ));
    let js = format!(
        r#"import {{ chromium }} from "playwright";

const targetUrl = {url_literal};
const sentinel = {sentinel_literal};
const timeoutMs = 180000;

let done = false;
let exitCode = 1;

const browser = await chromium.launch({{ headless: true }});
const page = await browser.newPage({{
  viewport: {{ width: 1400, height: 900 }},
}});

page.on("console", (msg) => {{
  const text = msg.text();
  console.log(text);
  if (text.startsWith(sentinel + " ")) {{
    const flag = text.slice((sentinel + " ").length).trim();
    exitCode = flag === "1" ? 0 : 1;
    done = true;
  }}
}});

page.on("pageerror", (err) => {{
  console.error(`[wasm-test] page error: ${{err}}`);
  done = true;
  exitCode = 1;
}});

await page.goto(targetUrl, {{ waitUntil: "load" }});

const started = Date.now();
while (!done) {{
  await new Promise((resolve) => setTimeout(resolve, 100));
  if (Date.now() - started > timeoutMs) {{
    console.error("[wasm-test] timeout waiting for sentinel");
    done = true;
    exitCode = 1;
  }}
}}

await browser.close();
process.exit(exitCode);
"#,
        url_literal = serde_json::to_string(url).map_err(|e| format!("serialize playwright url: {e}"))?,
        sentinel_literal = serde_json::to_string(TEST_DONE_SENTINEL)
            .map_err(|e| format!("serialize sentinel: {e}"))?,
    );
    fs::write(&tmp, js).map_err(|e| format!("write playwright runner script: {e}"))?;
    let _ = port;
    Ok(tmp)
}

fn wake_server(port: u16) {
    if let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) {
        let _ = stream.write_all(b"GET /__xos_shutdown__ HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    }
}

pub fn run_wasm_test_suite(tests_dir: &Path, filter_name: Option<&str>) -> i32 {
    let project_root = match xos::find_xos_project_root() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("❌ {e}");
            return 1;
        }
    };

    let wasm_static_dir = project_root.join("target").join("wasm").join("main");
    let wasm_js = wasm_static_dir.join("pkg").join("xos_wasm.js");
    if !wasm_js.is_file() {
        eprintln!("❌ wasm output not found at {}", wasm_static_dir.display());
        eprintln!("   Run `xos compile --wasm` first.");
        return 1;
    }

    let mut test_files = Vec::new();
    collect_test_files(tests_dir, &mut test_files);
    test_files.sort();
    if test_files.is_empty() {
        eprintln!("❌ no tests found under {}", tests_dir.display());
        return 1;
    }

    if !command_exists("node") {
        eprintln!("❌ Node.js is required for `xos test --wasm`.");
        eprintln!("   Install Node and Playwright (`npm i -D playwright`) in this repo.");
        return 1;
    }

    let source = match build_wasm_test_runner_source(&test_files, filter_name) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("❌ {e}");
            return 1;
        }
    };

    let payload_id = Uuid::new_v4().simple().to_string();
    let payload_dir = wasm_static_dir.join("app_payloads").join(&payload_id);
    if let Err(e) = fs::create_dir_all(&payload_dir) {
        eprintln!("❌ failed to create wasm test payload dir {}: {e}", payload_dir.display());
        return 1;
    }
    if let Err(e) = fs::write(payload_dir.join("main.py"), source) {
        eprintln!("❌ failed to write wasm test main.py: {e}");
        let _ = fs::remove_dir_all(&payload_dir);
        return 1;
    }
    let _ = fs::write(payload_dir.join("flags.txt"), "");

    let (port, server) = match bind_wasm_http_server() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("❌ failed to bind local wasm test server: {e}");
            let _ = fs::remove_dir_all(&payload_dir);
            return 1;
        }
    };
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let static_bg = wasm_static_dir.clone();
    let server_thread = thread::spawn(move || {
        serve_wasm_http_server(server, static_bg, stop_bg);
    });

    let url = format!(
        "http://127.0.0.1:{port}/?app=xpy&xpy_id={}&filename={}",
        percent_encode_query_component(&payload_id),
        percent_encode_query_component("<xos-wasm-test-suite>")
    );

    println!("🧪 Running wasm tests in headless browser...");
    println!("🌐 {}", url);

    let runner_path = match write_playwright_runner_script(port, &url) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("❌ {e}");
            stop.store(true, Ordering::Relaxed);
            wake_server(port);
            let _ = server_thread.join();
            let _ = fs::remove_dir_all(&payload_dir);
            return 1;
        }
    };

    let status = Command::new("node")
        .arg(&runner_path)
        .current_dir(&project_root)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status();

    stop.store(true, Ordering::Relaxed);
    wake_server(port);
    let _ = server_thread.join();
    let _ = fs::remove_file(&runner_path);
    let _ = fs::remove_dir_all(&payload_dir);

    match status {
        Ok(s) if s.success() => 0,
        Ok(_) => 1,
        Err(e) => {
            eprintln!("❌ failed to launch headless browser runner: {e}");
            eprintln!("   Ensure Playwright is installed: npm i -D playwright");
            1
        }
    }
}
use serde_json::json;
use std::fs;
use std::io::Write;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Response, Server};
use uuid::Uuid;

const TEST_DONE_SENTINEL: &str = "__XOS_WASM_TEST_DONE__";

fn collect_test_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_test_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("py") {
            out.push(path);
        }
    }
}

fn percent_encode_query_component(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.as_bytes() {
        match *byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*byte as char);
            }
            b => {
                out.push('%');
                out.push_str(&format!("{b:02X}"));
            }
        }
    }
    out
}

fn mime_type(path: &Path) -> &'static str {
    match path.extension().and_then(|ext| ext.to_str()) {
        Some("html") => "text/html",
        Some("js") => "application/javascript",
        Some("wasm") => "application/wasm",
        Some("css") => "text/css",
        Some("txt") => "text/plain",
        Some("py") => "text/plain",
        _ => "application/octet-stream",
    }
}

fn bind_wasm_http_server() -> Result<(u16, Server), String> {
    for port in 8080..=8099 {
        match Server::http(format!("127.0.0.1:{port}")) {
            Ok(server) => return Ok((port, server)),
            Err(_) => continue,
        }
    }
    Err("no free local port in 8080-8099".to_string())
}

fn serve_wasm_http_server(server: Server, static_dir: PathBuf, stop: Arc<AtomicBool>) {
    let index_path = static_dir.join("index.html");
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let Ok(Some(request)) = server.recv_timeout(Duration::from_millis(200)) else {
            continue;
        };
        let url = request.url().to_string();
        let url_path = url.split('?').next().unwrap_or("/");
        let path = if url_path == "/" {
            index_path.clone()
        } else {
            let full = static_dir.join(url_path.trim_start_matches('/'));
            if fs::metadata(&full).map(|m| m.is_file()).unwrap_or(false) {
                full
            } else {
                index_path.clone()
            }
        };

        match fs::read(&path) {
            Ok(data) => {
                let mut response = Response::from_data(data);
                if let Ok(header) = Header::from_bytes(&b"Content-Type"[..], mime_type(&path)) {
                    response = response.with_header(header);
                }
                let _ = request.respond(response);
            }
            Err(_) => {
                let _ = request.respond(Response::from_string("404 Not Found").with_status_code(404));
            }
        }
    }
}

fn command_exists(cmd: &str) -> bool {
    Command::new(cmd)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn build_wasm_test_runner_source(test_files: &[PathBuf], filter_name: Option<&str>) -> Result<String, String> {
    let mut cases = Vec::with_capacity(test_files.len());
    for path in test_files {
        let source = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
        cases.push(json!({
            "path": canonical.display().to_string(),
            "source": source,
        }));
    }
    let payload = serde_json::to_string(&cases).map_err(|e| format!("serialize wasm test payload: {e}"))?;
    let filter_literal = match filter_name {
        Some(name) => serde_json::to_string(name).map_err(|e| format!("serialize test name filter: {e}"))?,
        None => "null".to_string(),
    };

    let script = format!(
        r#"import json
import xos

_cases = json.loads({payload_literal})
_name_filter = {filter_literal}
_load_failures = 0

xos._clear_registry()

def _exec_case(path, source):
    g = {{
        "__name__": "__main__",
        "__file__": path,
        "xos": xos,
    }}
    exec(compile(source, path, "exec"), g)
    xos._register_module_tests(g)

for case in _cases:
    _path = case.get("path", "<unknown>")
    _source = case.get("source", "")
    try:
        _exec_case(_path, _source)
    except Exception as e:
        _load_failures += 1
        print(f"[wasm-test] failed to load {{_path}}: {{e}}")

try:
    _ok = xos._run_all(_name_filter) if _name_filter else xos._run_all()
except Exception as e:
    print(f"[wasm-test] test runner error: {{e}}")
    _ok = False

_exit_ok = bool(_ok) and (_load_failures == 0)
print("{sentinel} " + ("1" if _exit_ok else "0"))
"#,
        payload_literal = serde_json::to_string(&payload)
            .map_err(|e| format!("serialize payload string literal: {e}"))?,
        filter_literal = filter_literal,
        sentinel = TEST_DONE_SENTINEL,
    );
    Ok(script)
}

fn write_playwright_runner_script(port: u16, url: &str) -> Result<PathBuf, String> {
    let tmp = std::env::temp_dir().join(format!(
        "xos-wasm-test-runner-{}-{}.mjs",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    ));
    let js = format!(
        r#"import {{ chromium }} from "playwright";

const targetUrl = {url_literal};
const sentinel = {sentinel_literal};
const timeoutMs = 180000;

let done = false;
let exitCode = 1;

const browser = await chromium.launch({{ headless: true }});
const page = await browser.newPage({{
  viewport: {{ width: 1400, height: 900 }},
}});

page.on("console", (msg) => {{
  const text = msg.text();
  console.log(text);
  if (text.startsWith(sentinel + " ")) {{
    const flag = text.slice((sentinel + " ").length).trim();
    exitCode = flag === "1" ? 0 : 1;
    done = true;
  }}
}});

page.on("pageerror", (err) => {{
  console.error(`[wasm-test] page error: ${{err}}`);
  done = true;
  exitCode = 1;
}});

await page.goto(targetUrl, {{ waitUntil: "load" }});

const started = Date.now();
while (!done) {{
  await new Promise((resolve) => setTimeout(resolve, 100));
  if (Date.now() - started > timeoutMs) {{
    console.error("[wasm-test] timeout waiting for sentinel");
    done = true;
    exitCode = 1;
  }}
}}

await browser.close();
process.exit(exitCode);
"#,
        url_literal = serde_json::to_string(url).map_err(|e| format!("serialize playwright url: {e}"))?,
        sentinel_literal = serde_json::to_string(TEST_DONE_SENTINEL)
            .map_err(|e| format!("serialize sentinel: {e}"))?,
    );
    fs::write(&tmp, js).map_err(|e| format!("write playwright runner script: {e}"))?;
    let _ = port;
    Ok(tmp)
}

fn wake_server(port: u16) {
    if let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) {
        let _ = stream.write_all(b"GET /__xos_shutdown__ HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    }
}

pub fn run_wasm_test_suite(tests_dir: &Path, filter_name: Option<&str>) -> i32 {
    let project_root = match xos::find_xos_project_root() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("❌ {e}");
            return 1;
        }
    };

    let wasm_static_dir = project_root.join("target").join("wasm").join("main");
    let wasm_js = wasm_static_dir.join("pkg").join("xos_wasm.js");
    if !wasm_js.is_file() {
        eprintln!("❌ wasm output not found at {}", wasm_static_dir.display());
        eprintln!("   Run `xos compile --wasm` first.");
        return 1;
    }

    let mut test_files = Vec::new();
    collect_test_files(tests_dir, &mut test_files);
    test_files.sort();
    if test_files.is_empty() {
        eprintln!("❌ no tests found under {}", tests_dir.display());
        return 1;
    }

    if !command_exists("node") {
        eprintln!("❌ Node.js is required for `xos test --wasm`.");
        eprintln!("   Install Node and Playwright (`npm i -D playwright`) in this repo.");
        return 1;
    }

    let source = match build_wasm_test_runner_source(&test_files, filter_name) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("❌ {e}");
            return 1;
        }
    };

    let payload_id = Uuid::new_v4().simple().to_string();
    let payload_dir = wasm_static_dir.join("app_payloads").join(&payload_id);
    if let Err(e) = fs::create_dir_all(&payload_dir) {
        eprintln!("❌ failed to create wasm test payload dir {}: {e}", payload_dir.display());
        return 1;
    }
    if let Err(e) = fs::write(payload_dir.join("main.py"), source) {
        eprintln!("❌ failed to write wasm test main.py: {e}");
        let _ = fs::remove_dir_all(&payload_dir);
        return 1;
    }
    let _ = fs::write(payload_dir.join("flags.txt"), "");

    let (port, server) = match bind_wasm_http_server() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("❌ failed to bind local wasm test server: {e}");
            let _ = fs::remove_dir_all(&payload_dir);
            return 1;
        }
    };
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let static_bg = wasm_static_dir.clone();
    let server_thread = thread::spawn(move || {
        serve_wasm_http_server(server, static_bg, stop_bg);
    });

    let url = format!(
        "http://127.0.0.1:{port}/?app=xpy&xpy_id={}&filename={}",
        percent_encode_query_component(&payload_id),
        percent_encode_query_component("<xos-wasm-test-suite>")
    );

    println!("🧪 Running wasm tests in headless browser...");
    println!("🌐 {}", url);

    let runner_path = match write_playwright_runner_script(port, &url) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("❌ {e}");
            stop.store(true, Ordering::Relaxed);
            wake_server(port);
            let _ = server_thread.join();
            let _ = fs::remove_dir_all(&payload_dir);
            return 1;
        }
    };

    let status = Command::new("node")
        .arg(&runner_path)
        .current_dir(&project_root)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status();

    stop.store(true, Ordering::Relaxed);
    wake_server(port);
    let _ = server_thread.join();
    let _ = fs::remove_file(&runner_path);
    let _ = fs::remove_dir_all(&payload_dir);

    match status {
        Ok(s) if s.success() => 0,
        Ok(_) => 1,
        Err(e) => {
            eprintln!("❌ failed to launch headless browser runner: {e}");
            eprintln!("   Ensure Playwright is installed: npm i -D playwright");
            1
        }
    }
}
use fantoccini::wd::Capabilities;
use fantoccini::ClientBuilder;
use serde_json::{json, Map, Value};
use std::fs;
use std::io::Cursor;
use std::io::Write;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tiny_http::{Header, Response, Server};
use uuid::Uuid;

const TEST_DONE_SENTINEL: &str = "__XOS_WASM_TEST_DONE__";

fn collect_test_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_test_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("py") {
            out.push(path);
        }
    }
}

fn percent_encode_query_component(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.as_bytes() {
        match *byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*byte as char);
            }
            b => {
                out.push('%');
                out.push_str(&format!("{b:02X}"));
            }
        }
    }
    out
}

fn mime_type(path: &Path) -> &'static str {
    match path.extension().and_then(|ext| ext.to_str()) {
        Some("html") => "text/html",
        Some("js") => "application/javascript",
        Some("wasm") => "application/wasm",
        Some("css") => "text/css",
        Some("txt") => "text/plain",
        Some("py") => "text/plain",
        _ => "application/octet-stream",
    }
}

fn bind_wasm_http_server() -> Result<(u16, Server), String> {
    for port in 8080..=8099 {
        match Server::http(format!("127.0.0.1:{port}")) {
            Ok(server) => return Ok((port, server)),
            Err(_) => continue,
        }
    }
    Err("no free local port in 8080-8099".to_string())
}

fn serve_wasm_http_server(server: Server, static_dir: PathBuf, stop: Arc<AtomicBool>) {
    let index_path = static_dir.join("index.html");
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let Ok(Some(request)) = server.recv_timeout(Duration::from_millis(200)) else {
            continue;
        };
        let url = request.url().to_string();
        let url_path = url.split('?').next().unwrap_or("/");
        let path = if url_path == "/" {
            index_path.clone()
        } else {
            let full = static_dir.join(url_path.trim_start_matches('/'));
            if fs::metadata(&full).map(|m| m.is_file()).unwrap_or(false) {
                full
            } else {
                index_path.clone()
            }
        };

        match fs::read(&path) {
            Ok(data) => {
                let mut response = Response::from_data(data);
                if let Ok(header) = Header::from_bytes(&b"Content-Type"[..], mime_type(&path)) {
                    response = response.with_header(header);
                }
                let _ = request.respond(response);
            }
            Err(_) => {
                let _ = request.respond(Response::from_string("404 Not Found").with_status_code(404));
            }
        }
    }
}

fn command_exists(cmd: &str) -> bool {
    Command::new(cmd)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn build_wasm_test_runner_source(test_files: &[PathBuf], filter_name: Option<&str>) -> Result<String, String> {
    let mut cases = Vec::with_capacity(test_files.len());
    for path in test_files {
        let source = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
        cases.push(json!({
            "path": canonical.display().to_string(),
            "source": source,
        }));
    }
    let payload = serde_json::to_string(&cases).map_err(|e| format!("serialize wasm test payload: {e}"))?;
    let filter_literal = match filter_name {
        Some(name) => serde_json::to_string(name).map_err(|e| format!("serialize test name filter: {e}"))?,
        None => "null".to_string(),
    };

    let script = format!(
        r#"import json
import time
import xos

_cases = json.loads({payload_literal})
_name_filter = {filter_literal}
_load_failures = 0

# Give the webdriver runner a brief moment to install console hooks.
time.sleep(1.5)

xos._clear_registry()

def _exec_case(path, source):
    g = {{
        "__name__": "__main__",
        "__file__": path,
        "xos": xos,
    }}
    exec(compile(source, path, "exec"), g)
    xos._register_module_tests(g)

for case in _cases:
    _path = case.get("path", "<unknown>")
    _source = case.get("source", "")
    try:
        _exec_case(_path, _source)
    except Exception as e:
        _load_failures += 1
        print(f"[wasm-test] failed to load {{_path}}: {{e}}")

try:
    _ok = xos._run_all(_name_filter) if _name_filter else xos._run_all()
except Exception as e:
    print(f"[wasm-test] test runner error: {{e}}")
    _ok = False

_exit_ok = bool(_ok) and (_load_failures == 0)
print("{sentinel} " + ("1" if _exit_ok else "0"))
"#,
        payload_literal = serde_json::to_string(&payload)
            .map_err(|e| format!("serialize payload string literal: {e}"))?,
        filter_literal = filter_literal,
        sentinel = TEST_DONE_SENTINEL,
    );
    Ok(script)
}

struct WebDriverConfig {
    command: PathBuf,
    endpoint: String,
    port: u16,
    capabilities: Capabilities,
}

fn chrome_caps() -> Capabilities {
    let mut caps = Map::new();
    caps.insert(
        "goog:chromeOptions".to_string(),
        json!({
            "args": [
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--window-size=1400,900"
            ]
        }),
    );
    caps
}

fn platform_chromedriver_asset() -> Result<(&'static str, &'static str), String> {
    if cfg!(target_os = "windows") {
        if cfg!(target_arch = "x86_64") {
            return Ok(("win64", "chromedriver.exe"));
        }
        return Ok(("win32", "chromedriver.exe"));
    }
    if cfg!(target_os = "macos") {
        if cfg!(target_arch = "aarch64") {
            return Ok(("mac-arm64", "chromedriver"));
        }
        return Ok(("mac-x64", "chromedriver"));
    }
    if cfg!(target_os = "linux") {
        return Ok(("linux64", "chromedriver"));
    }
    Err("unsupported platform for automatic chromedriver install".to_string())
}

fn cached_chromedriver_path(project_root: &Path, tag: &str) -> Result<PathBuf, String> {
    let (_, exe_name) = platform_chromedriver_asset()?;
    Ok(project_root
        .join("target")
        .join("webdriver")
        .join(format!("chromedriver-{tag}"))
        .join(exe_name))
}

fn extract_major_version(text: &str) -> Option<u32> {
    for token in text.split_whitespace() {
        if !token.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            continue;
        }
        let cleaned = token.trim_matches(|c: char| !(c.is_ascii_digit() || c == '.'));
        let major = cleaned.split('.').next()?;
        if let Ok(v) = major.parse::<u32>() {
            return Some(v);
        }
    }
    None
}

fn detect_installed_chrome_major() -> Option<u32> {
    let mut candidates = Vec::new();
    if let Some(program_files) = std::env::var_os("PROGRAMFILES") {
        candidates.push(
            PathBuf::from(program_files)
                .join("Google")
                .join("Chrome")
                .join("Application")
                .join("chrome.exe"),
        );
    }
    if let Some(program_files_x86) = std::env::var_os("PROGRAMFILES(X86)") {
        candidates.push(
            PathBuf::from(program_files_x86)
                .join("Google")
                .join("Chrome")
                .join("Application")
                .join("chrome.exe"),
        );
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        candidates.push(
            PathBuf::from(local_app_data)
                .join("Google")
                .join("Chrome")
                .join("Application")
                .join("chrome.exe"),
        );
    }

    for path in candidates {
        if !path.is_file() {
            continue;
        }
        for arg in ["--version", "--product-version"] {
            let output = match Command::new(&path).arg(arg).output() {
                Ok(out) => out,
                Err(_) => continue,
            };
            let stdout = String::from_utf8_lossy(&output.stdout);
            if let Some(major) = extract_major_version(&stdout) {
                return Some(major);
            }
            let stderr = String::from_utf8_lossy(&output.stderr);
            if let Some(major) = extract_major_version(&stderr) {
                return Some(major);
            }
        }
    }
    None
}

fn fetch_chromedriver_download_url(platform: &str, preferred_major: Option<u32>) -> Result<(String, String), String> {
    let response_text = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| format!("build http client: {e}"))?
        .get("https://googlechromelabs.github.io/chrome-for-testing/known-good-versions-with-downloads.json")
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("download chromedriver manifest: {e}"))?
        .text()
        .map_err(|e| format!("read chromedriver manifest: {e}"))?;

    let manifest: Value =
        serde_json::from_str(&response_text).map_err(|e| format!("parse chromedriver manifest: {e}"))?;

    let versions = manifest
        .get("versions")
        .and_then(Value::as_array)
        .ok_or_else(|| "chromedriver manifest missing versions list".to_string())?;

    let mut stable_fallback: Option<(String, String)> = None;
    for version_entry in versions.iter().rev() {
        let version = version_entry
            .get("version")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let major = version
            .split('.')
            .next()
            .and_then(|m| m.parse::<u32>().ok());
        let downloads = version_entry
            .get("downloads")
            .and_then(|d| d.get("chromedriver"))
            .and_then(Value::as_array);
        let Some(downloads) = downloads else {
            continue;
        };
        for entry in downloads {
            let matches_platform = entry.get("platform").and_then(Value::as_str) == Some(platform);
            if !matches_platform {
                continue;
            }
            if let Some(url) = entry.get("url").and_then(Value::as_str) {
                if preferred_major.is_some() && preferred_major == major {
                    return Ok((url.to_string(), version.to_string()));
                }
                if stable_fallback.is_none() {
                    stable_fallback = Some((url.to_string(), version.to_string()));
                }
            }
        }
    }

    if let Some((url, version)) = stable_fallback {
        return Ok((url, version));
    }
    Err(format!("chromedriver manifest has no download for platform '{platform}'"))
}

fn ensure_chromedriver_available(project_root: &Path, preferred_major: Option<u32>) -> Result<PathBuf, String> {
    let (platform, exe_name) = platform_chromedriver_asset()?;

    if preferred_major.is_none() && command_exists("chromedriver") {
        return Ok(PathBuf::from("chromedriver"));
    }

    let tag = preferred_major
        .map(|m| m.to_string())
        .unwrap_or_else(|| "stable".to_string());
    let cached = cached_chromedriver_path(project_root, &tag)?;
    if cached.is_file() {
        return Ok(cached);
    }

    let desired = preferred_major
        .map(|m| format!("Chrome {m}"))
        .unwrap_or_else(|| "stable Chrome".to_string());
    println!("⬇️ chromedriver not found; downloading driver for {desired} ({platform})...");
    let (url, downloaded_version) = fetch_chromedriver_download_url(platform, preferred_major)?;
    let zip_bytes = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| format!("build http client: {e}"))?
        .get(&url)
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("download chromedriver zip: {e}"))?
        .bytes()
        .map_err(|e| format!("read chromedriver zip: {e}"))?;

    let mut archive = zip::ZipArchive::new(Cursor::new(zip_bytes))
        .map_err(|e| format!("open chromedriver zip archive: {e}"))?;
    let mut extracted: Option<Vec<u8>> = None;
    for i in 0..archive.len() {
        let mut file = archive
            .by_index(i)
            .map_err(|e| format!("read zip entry {i}: {e}"))?;
        let name = file.name().replace('\\', "/");
        if name.ends_with(&format!("/{exe_name}")) || name == exe_name {
            let mut bytes = Vec::new();
            std::io::copy(&mut file, &mut bytes).map_err(|e| format!("extract {exe_name}: {e}"))?;
            extracted = Some(bytes);
            break;
        }
    }
    let bytes = extracted.ok_or_else(|| format!("could not find {exe_name} in chromedriver zip"))?;

    if let Some(parent) = cached.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create chromedriver cache dir {}: {e}", parent.display()))?;
    }
    fs::write(&cached, bytes)
        .map_err(|e| format!("write cached chromedriver {}: {e}", cached.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&cached)
            .map_err(|e| format!("read chromedriver metadata {}: {e}", cached.display()))?
            .permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&cached, perms)
            .map_err(|e| format!("set executable bit on {}: {e}", cached.display()))?;
    }

    println!(
        "✅ installed chromedriver {} at {}",
        downloaded_version,
        cached.display()
    );
    Ok(cached)
}

fn resolve_webdriver(project_root: &Path) -> Result<WebDriverConfig, String> {
    let chrome_major = detect_installed_chrome_major();
    let command = match ensure_chromedriver_available(project_root, chrome_major) {
        Ok(path) => path,
        Err(primary_err) => {
            if chrome_major.is_some() {
                eprintln!(
                    "⚠️ failed to download Chrome-matching chromedriver ({primary_err}); trying stable fallback..."
                );
                ensure_chromedriver_available(project_root, None)?
            } else {
                return Err(primary_err);
            }
        }
    };
    Ok(WebDriverConfig {
        command,
        endpoint: "http://127.0.0.1:9515".to_string(),
        port: 9515,
        capabilities: chrome_caps(),
    })
}

fn can_connect_local(port: u16) -> bool {
    TcpStream::connect(("127.0.0.1", port)).is_ok()
}

fn start_webdriver_if_needed(cfg: &WebDriverConfig) -> Result<Option<Child>, String> {
    if can_connect_local(cfg.port) {
        return Ok(None);
    }
    let child = Command::new(&cfg.command)
        .arg(format!("--port={}", cfg.port))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to start {}: {e}", cfg.command.display()))?;

    for _ in 0..40 {
        if can_connect_local(cfg.port) {
            return Ok(Some(child));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Err(format!(
        "{} did not start listening on port {}",
        cfg.command.display(),
        cfg.port
    ))
}

async fn run_wasm_headless_webdriver(
    endpoint: &str,
    capabilities: Capabilities,
    url: &str,
) -> Result<bool, String> {
    let client = ClientBuilder::native()
        .capabilities(capabilities)
        .connect(endpoint)
        .await
        .map_err(|e| format!("webdriver connect failed: {e}"))?;

    client
        .goto(url)
        .await
        .map_err(|e| format!("webdriver goto failed: {e}"))?;

    client
        .execute(
            r#"
if (!window.__xos_test_log_buffer) {
  window.__xos_test_log_buffer = [];
  const render = (arg) => {
    try {
      if (typeof arg === "string") return arg;
      return JSON.stringify(arg);
    } catch (_) {
      return String(arg);
    }
  };
  const wrap = (name) => {
    const orig = console[name] ? console[name].bind(console) : null;
    console[name] = (...args) => {
      window.__xos_test_log_buffer.push(args.map(render).join(" "));
      if (orig) orig(...args);
    };
  };
  wrap("log");
  wrap("info");
  wrap("warn");
  wrap("error");
  window.addEventListener("error", (evt) => {
    const msg = evt && evt.message ? evt.message : "unknown page error";
    window.__xos_test_log_buffer.push("[wasm-test] page error: " + msg);
  });
}
return true;
"#,
            vec![],
        )
        .await
        .map_err(|e| format!("failed to install browser console hook: {e}"))?;

    let mut passed = None;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(180);
    while tokio::time::Instant::now() < deadline {
        let logs_value = client
            .execute(
                r#"
if (!window.__xos_test_log_buffer) {
  return [];
}
const out = window.__xos_test_log_buffer.slice();
window.__xos_test_log_buffer.length = 0;
return out;
"#,
                vec![],
            )
            .await
            .map_err(|e| format!("failed to poll browser console logs: {e}"))?;

        if let Value::Array(items) = logs_value {
            for item in items {
                if let Some(line) = item.as_str() {
                    println!("{line}");
                    if let Some(rest) = line.strip_prefix(TEST_DONE_SENTINEL) {
                        let flag = rest.trim();
                        passed = Some(flag == "1");
                    }
                } else {
                    let line = item.to_string();
                    println!("{line}");
                    if let Some(rest) = line.strip_prefix(TEST_DONE_SENTINEL) {
                        let flag = rest.trim();
                        passed = Some(flag == "1");
                    }
                }
            }
        }
        if let Some(ok) = passed {
            let _ = client.close().await;
            return Ok(ok);
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }

    let _ = client.close().await;
    Err("timeout waiting for wasm test sentinel in browser logs".to_string())
}

fn wake_server(port: u16) {
    if let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) {
        let _ = stream.write_all(b"GET /__xos_shutdown__ HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    }
}

pub fn run_wasm_test_suite(tests_dir: &Path, filter_name: Option<&str>) -> i32 {
    let project_root = match xos::find_xos_project_root() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("❌ {e}");
            return 1;
        }
    };

    let wasm_static_dir = project_root.join("target").join("wasm").join("main");
    let wasm_js = wasm_static_dir.join("pkg").join("xos_wasm.js");
    if !wasm_js.is_file() {
        eprintln!("❌ wasm output not found at {}", wasm_static_dir.display());
        eprintln!("   Run `xos compile --wasm` first.");
        return 1;
    }

    let mut test_files = Vec::new();
    collect_test_files(tests_dir, &mut test_files);
    test_files.sort();
    if test_files.is_empty() {
        eprintln!("❌ no tests found under {}", tests_dir.display());
        return 1;
    }

    let driver_cfg = match resolve_webdriver(&project_root) {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!("❌ {e}");
            return 1;
        }
    };

    let source = match build_wasm_test_runner_source(&test_files, filter_name) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("❌ {e}");
            return 1;
        }
    };

    let payload_id = Uuid::new_v4().simple().to_string();
    let payload_dir = wasm_static_dir.join("app_payloads").join(&payload_id);
    if let Err(e) = fs::create_dir_all(&payload_dir) {
        eprintln!("❌ failed to create wasm test payload dir {}: {e}", payload_dir.display());
        return 1;
    }
    if let Err(e) = fs::write(payload_dir.join("main.py"), source) {
        eprintln!("❌ failed to write wasm test main.py: {e}");
        let _ = fs::remove_dir_all(&payload_dir);
        return 1;
    }
    let _ = fs::write(payload_dir.join("flags.txt"), "");

    let (port, server) = match bind_wasm_http_server() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("❌ failed to bind local wasm test server: {e}");
            let _ = fs::remove_dir_all(&payload_dir);
            return 1;
        }
    };
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let static_bg = wasm_static_dir.clone();
    let server_thread = thread::spawn(move || {
        serve_wasm_http_server(server, static_bg, stop_bg);
    });

    let mut webdriver_child = match start_webdriver_if_needed(&driver_cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("❌ {e}");
            stop.store(true, Ordering::Relaxed);
            wake_server(port);
            let _ = server_thread.join();
            let _ = fs::remove_dir_all(&payload_dir);
            return 1;
        }
    };

    let url = format!(
        "http://127.0.0.1:{port}/?app=xpy&xpy_id={}&filename={}",
        percent_encode_query_component(&payload_id),
        percent_encode_query_component("<xos-wasm-test-suite>")
    );

    println!("🧪 Running wasm tests in headless browser (WebDriver)...");
    println!("🌐 {}", url);

    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("❌ failed to create tokio runtime: {e}");
            stop.store(true, Ordering::Relaxed);
            wake_server(port);
            let _ = server_thread.join();
            let _ = fs::remove_dir_all(&payload_dir);
            if let Some(child) = webdriver_child.as_mut() {
                let _ = child.kill();
            }
            return 1;
        }
    };

    let result = runtime.block_on(run_wasm_headless_webdriver(
        &driver_cfg.endpoint,
        driver_cfg.capabilities,
        &url,
    ));

    stop.store(true, Ordering::Relaxed);
    wake_server(port);
    let _ = server_thread.join();
    let _ = fs::remove_dir_all(&payload_dir);
    if let Some(child) = webdriver_child.as_mut() {
        let _ = child.kill();
    }

    match result {
        Ok(true) => 0,
        Ok(false) => 1,
        Err(e) => {
            eprintln!("❌ {}", e);
            1
        }
    }
}
