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

fn resolve_tool_command(candidates: &[&str]) -> Option<String> {
    for candidate in candidates {
        if command_exists(candidate) {
            return Some((*candidate).to_string());
        }
    }
    None
}

fn ensure_playwright_ready(project_root: &Path) -> Result<PathBuf, String> {
    #[cfg(target_os = "windows")]
    let npm_cmd = resolve_tool_command(&["npm.cmd", "npm"]).ok_or_else(|| {
        "npm is required for `xos test --wasm` (if PowerShell blocks npm.ps1, ensure npm.cmd is on PATH)"
            .to_string()
    })?;
    #[cfg(not(target_os = "windows"))]
    let npm_cmd = resolve_tool_command(&["npm"]).ok_or_else(|| {
        "npm is required for `xos test --wasm` (Node is installed but npm is unavailable)".to_string()
    })?;

    #[cfg(target_os = "windows")]
    let npx_cmd = resolve_tool_command(&["npx.cmd", "npx"]).ok_or_else(|| {
        "npx is required for `xos test --wasm` (if PowerShell blocks npx.ps1, ensure npx.cmd is on PATH)"
            .to_string()
    })?;
    #[cfg(not(target_os = "windows"))]
    let npx_cmd = resolve_tool_command(&["npx"]).ok_or_else(|| {
        "npx is required for `xos test --wasm` (Node is installed but npx is unavailable)".to_string()
    })?;

    let node_dir = project_root
        .join("target")
        .join("wasm")
        .join(".xos-wasm-node-runner");
    fs::create_dir_all(&node_dir)
        .map_err(|e| format!("failed to create node runtime dir {}: {e}", node_dir.display()))?;

    let package_json_path = node_dir.join("package.json");
    if !package_json_path.is_file() {
        let package_json = r#"{
  "name": "xos-wasm-test-runner",
  "private": true
}
"#;
        fs::write(&package_json_path, package_json).map_err(|e| {
            format!(
                "failed to write local wasm test package.json {}: {e}",
                package_json_path.display()
            )
        })?;
    }

    let playwright_marker = node_dir.join("node_modules").join("playwright").join("package.json");
    if !playwright_marker.is_file() {
        println!("📦 Installing local Playwright runtime for wasm tests...");
        let status = Command::new(&npm_cmd)
            .args(["install", "--save-dev", "playwright", "--no-fund", "--no-audit"])
            .current_dir(&node_dir)
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .map_err(|e| format!("failed to run npm install for Playwright: {e}"))?;
        if !status.success() {
            return Err("npm install playwright failed".to_string());
        }
    }

    println!("📦 Ensuring Playwright Chromium is installed...");
    let browser_status = Command::new(&npx_cmd)
        .args(["playwright", "install", "chromium"])
        .current_dir(&node_dir)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|e| format!("failed to run Playwright browser install: {e}"))?;
    if !browser_status.success() {
        return Err("Playwright browser install failed".to_string());
    }

    Ok(node_dir)
}

fn build_wasm_test_runner_source(
    test_files: &[PathBuf],
    filter_name: Option<&str>,
) -> Result<String, String> {
    let mut case_lines = Vec::with_capacity(test_files.len());
    for path in test_files {
        let source = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
        let path_lit = serde_json::to_string(&canonical.display().to_string())
            .map_err(|e| format!("serialize test path literal: {e}"))?;
        let source_lit = serde_json::to_string(&source)
            .map_err(|e| format!("serialize test source literal: {e}"))?;
        case_lines.push(format!("    ({path_lit}, {source_lit}),"));
    }
    let cases_literal = format!("[\n{}\n]", case_lines.join("\n"));
    let filter_literal = match filter_name {
        Some(name) => {
            serde_json::to_string(name).map_err(|e| format!("serialize test name filter: {e}"))?
        }
        None => "None".to_string(),
    };

    let script = format!(
        r#"import xos
_cases = {cases_literal}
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
    _path = case[0] if len(case) > 0 else "<unknown>"
    _source = case[1] if len(case) > 1 else ""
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
        cases_literal = cases_literal,
        filter_literal = filter_literal,
        sentinel = TEST_DONE_SENTINEL,
    );
    Ok(script)
}

fn write_playwright_runner_script(node_runner_dir: &Path, port: u16, url: &str) -> Result<PathBuf, String> {
    let tmp = node_runner_dir.join(format!(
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
let runnerError = false;

function markRunnerError(label, err) {{
  runnerError = true;
  console.error(`[wasm-test] ${{label}}: ${{err}}`);
}}

process.on("uncaughtException", (err) => {{
  markRunnerError("uncaught exception", err);
}});

process.on("unhandledRejection", (err) => {{
  markRunnerError("unhandled rejection", err);
}});

const browser = await chromium.launch({{
  headless: true,
  args: [
    "--disable-gpu",
    "--enable-unsafe-webgpu",
    "--use-angle=swiftshader",
    "--use-vulkan=swiftshader",
    "--ignore-gpu-blocklist",
    "--no-sandbox",
  ],
}});
const page = await browser.newPage({{
  viewport: {{ width: 1400, height: 900 }},
}});

page.on("console", (msg) => {{
  const text = msg.text();
  process.stdout.write(text.endsWith("\n") ? text : text + "\n");
  if (text.startsWith(sentinel + " ")) {{
    const flag = text.slice((sentinel + " ").length).trim();
    exitCode = flag === "1" ? 0 : 1;
    done = true;
  }}
}});

page.on("pageerror", (err) => {{
  console.error(`[wasm-test] page error: ${{err}}`);
  // Keep the browser runner alive so the Python test harness can
  // continue collecting failures from remaining tests.
}});

page.on("crash", () => {{
  console.error("[wasm-test] page crashed");
  done = true;
  exitCode = 1;
}});

try {{
  await page.goto(targetUrl, {{ waitUntil: "load" }});
}} catch (err) {{
  markRunnerError("page goto error", err);
}}

const started = Date.now();
while (!done) {{
  await new Promise((resolve) => setTimeout(resolve, 100));
  if (Date.now() - started > timeoutMs) {{
    console.error("[wasm-test] timeout waiting for sentinel");
    done = true;
    exitCode = 1;
  }}
}}

try {{
  await browser.close();
}} catch (err) {{
  markRunnerError("browser close error", err);
}}
if (runnerError && exitCode === 0) {{
  exitCode = 1;
}}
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
        eprintln!("   Install Node.js and retry.");
        return 1;
    }
    let node_runner_dir = match ensure_playwright_ready(&project_root) {
        Ok(p) => p,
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

    let runner_path = match write_playwright_runner_script(&node_runner_dir, port, &url) {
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
        .current_dir(&node_runner_dir)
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
            eprintln!("   Ensure Node/npm are available and rerun `xos test --wasm`.");
            1
        }
    }
}
