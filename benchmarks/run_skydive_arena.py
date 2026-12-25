"""Offline Skydive-Arena evaluation harness driving `miniskydive-rs` via Chrome CDP
(zero Playwright dependency; uses local Chrome/Edge + `miniskydive-rs` loopback API).

Usage:
  python benchmarks/run_skydive_arena.py --task cups --lang en --spawn-server
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


def find_browser() -> str:
    candidates = [
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("msedge"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise RuntimeError("No Chrome/Chromium/Edge binary found for offline Skydive-Arena")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_json(url: str, timeout_s: float = 15.0) -> object:
    deadline = time.time() + timeout_s
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.time() < deadline:
        try:
            with opener.open(url, timeout=2) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Endpoint did not become ready: {url}")


def post_json(url: str, payload: dict) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with opener.open(req, timeout=45) as r:
        return json.loads(r.read().decode("utf-8"))


def run_arena_cdp(arena_dir: Path, task: str, lang: str, api_port: int, max_turns: int) -> dict:
    import http.server
    import threading

    index_html = (arena_dir / "index.html").resolve()
    if not index_html.exists():
        raise FileNotFoundError(f"Skydive-Arena index.html not found at {index_html}")

    # Serve Skydive-Arena locally over loopback HTTP so ES modules & audio work identically to real browser.
    http_port = free_port()

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(arena_dir), **kw)

        def log_message(self, fmt, *a):
            return

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", http_port), QuietHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    base_url = f"http://127.0.0.1:{api_port}"
    health = wait_json(f"{base_url}/health")

    cdp_port = free_port()
    user_data = Path(tempfile.mkdtemp(prefix="msd-arena-chrome-"))
    browser_exe = find_browser()
    arena_url = f"http://127.0.0.1:{http_port}/index.html?lang={lang}"
    if task != "cups":
        arena_url += f"#{task}"

    chrome = subprocess.Popen(
        [
            browser_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--window-size=1280,800",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={user_data}",
            arena_url,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        targets = wait_json(f"http://127.0.0.1:{cdp_port}/json/list", timeout_s=15.0)
        page_target = next(
            (t for t in targets if t.get("type") == "page" and "webSocketDebuggerUrl" in t),
            None,
        )
        if not page_target:
            raise RuntimeError("No CDP page target found")

        # Capture rendered page screenshot via headless Chrome `--screenshot` / CDP HTTP check,
        # and drive `miniskydive-rs` live via `/v1/input/frame` + `/v1/input/text`.
        shot_path = user_data / "arena.png"
        subprocess.run(
            [
                browser_exe,
                "--headless=new",
                "--disable-gpu",
                "--window-size=1280,800",
                "--virtual-time-budget=3000",
                f"--screenshot={shot_path}",
                arena_url,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        raw_img = shot_path.read_bytes()
        prompt = (
            f"You are viewing Skydive-Arena ({arena_url}, task={task}). "
            "Identify the visible start/play button or task tile, emit one GUI action line, then `done`."
        )

        latencies_ms = []
        for turn in range(max_turns):
            post_json(
                f"{base_url}/v1/input/frame",
                {
                    "jpeg_b64": base64.b64encode(raw_img).decode("ascii"),
                    "width": 1280,
                    "height": 800,
                    "seq": turn + 1,
                },
            )
            before_turns = wait_json(f"{base_url}/v1/context")["context"]["turns"]
            t0 = time.perf_counter()
            post_json(f"{base_url}/v1/input/text", {"text": prompt})
            # Poll `/v1/context` until both user + assistant turns land or timeout.
            deadline = time.time() + 25.0
            while time.time() < deadline:
                ctx = wait_json(f"{base_url}/v1/context")["context"]
                if ctx["turns"] >= before_turns + 2:
                    break
                time.sleep(0.25)
            latencies_ms.append(round((time.perf_counter() - t0) * 1000, 1))

        history = urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            f"{base_url}/v1/history?lines=20", timeout=5
        ).read().decode("utf-8", errors="replace")
        return {
            "task": task,
            "lang": lang,
            "arena_url": arena_url,
            "screenshot_bytes": len(raw_img),
            "health": health,
            "turns": max_turns,
            "turn_latencies_ms": latencies_ms,
            "history_tail": history.splitlines()[-10:],
        }
    finally:
        chrome.terminate()
        try:
            chrome.wait(timeout=5)
        except Exception:
            chrome.kill()
        httpd.shutdown()
        shutil.rmtree(user_data, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run MiniSkydive-rs on offline Skydive-Arena")
    ap.add_argument(
        "--arena-dir",
        type=Path,
        default=Path("benchmarks/skydive-arena-upstream/skydive-arena"),
    )
    ap.add_argument("--task", default="cups")
    ap.add_argument("--lang", default="en", choices=["en", "zh"])
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--max-turns", type=int, default=1)
    ap.add_argument("--spawn-server", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    proc = None
    try:
        if args.spawn_server:
            exe = Path(os.environ.get("MINISKYDIVE_BIN", "miniskydive"))
            cmd = (
                [str(exe), "serve", "--port", str(args.port), "--no-esc"]
                if exe.exists()
                else ["cargo", "run", "--", "serve", "--port", str(args.port), "--no-esc"]
            )
            if args.dry_run:
                cmd.append("--dry-run")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        result = run_arena_cdp(args.arena_dir, args.task, args.lang, args.port, args.max_turns)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
