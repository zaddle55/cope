"""Read-only live preview of the paper PDF.

Watches the LaTeX sources, rebuilds with pdflatex + bibtex into a private
build directory, and serves the last good PDF plus an auto-refreshing page
over an owner-only Unix socket. Sources are never written; the server only
answers GET/HEAD.

    work/vllm-env/bin/python report/preview.py
    # on your machine:
    ssh -N -L 8765:<repo>/work/preview/sock -p <ssh-port> <user>@<host>
    # then open http://localhost:8765/
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SUFFIXES = {".tex", ".bib", ".sty", ".bst", ".cls"}
FIGURE_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg"}
SOCKET_PATH_MAX = 107  # sun_path is 108 bytes including the trailing NUL
ERROR_LINES_MAX = 20

INDEX_HTML = """<!doctype html>
<meta charset="utf-8">
<title>Paper preview</title>
<style>
  html, body { margin: 0; height: 100%; font: 13px sans-serif; }
  body { display: flex; flex-direction: column; }
  #bar { padding: 4px 8px; background: #f2f2f2; border-bottom: 1px solid #ddd; }
  #bar.err { background: #fde8e8; }
  #err { margin: 4px 0 0; font: 12px monospace; white-space: pre-wrap; }
  #err:empty { display: none; }
  iframe { flex: 1; border: 0; width: 100%; }
</style>
<div id="bar"><span id="msg">waiting for first build</span><pre id="err"></pre></div>
<iframe id="pdf" title="paper"></iframe>
<script>
  let shown = null;
  async function poll() {
    const msg = document.getElementById("msg");
    try {
      const res = await fetch("status.json", {cache: "no-store"});
      if (!res.ok) return;
      const s = await res.json();
      document.getElementById("bar").className = s.ok ? "" : "err";
      msg.textContent = (s.ok ? "built " : "build FAILED, showing last good PDF; attempted ")
        + s.attempted_at + " (v" + s.version + ")";
      document.getElementById("err").textContent = s.ok ? "" : s.error;
      if (s.version > 0 && s.version !== shown) {
        shown = s.version;
        document.getElementById("pdf").src = "main.pdf?v=" + s.version;
      }
    } catch (e) {
      msg.textContent = "preview server unreachable";
    }
  }
  poll();
  setInterval(poll, 3000);
</script>
"""


def source_stamp(src: Path) -> tuple:
    """Snapshot of watched files; changes on edit, add, delete or rename."""
    entries = []
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        watched = path.suffix in SOURCE_SUFFIXES or (
            rel.parts[0] == "figures" and path.suffix in FIGURE_SUFFIXES
        )
        if not watched:
            continue
        try:
            entries.append((str(rel), path.stat().st_mtime_ns))
        except FileNotFoundError:  # removed while scanning
            continue
    return tuple(sorted(entries))


def error_excerpt(log: str) -> str:
    """Keep TeX error lines (and the line after each) from a run's output."""
    lines = log.splitlines()
    keep = []
    for i, line in enumerate(lines):
        if line.startswith("!") or ".tex:" in line or "error" in line.lower():
            keep.extend(lines[i : i + 2])
    excerpt = keep or lines[-ERROR_LINES_MAX:]
    return "\n".join(excerpt[:ERROR_LINES_MAX])


def build(src: Path, build_dir: Path, job: str) -> tuple:
    """pdflatex -> bibtex -> pdflatex x2. Returns (ok, error_excerpt)."""
    build_dir.mkdir(parents=True, exist_ok=True)
    tex = [
        "pdflatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        f"-output-directory={build_dir}",
        f"{job}.tex",
    ]
    env = dict(os.environ, BIBINPUTS=f"{src}:", BSTINPUTS=f"{src}:")
    # bibtex exits 1 on warnings and 2 or more on errors.
    steps = [(tex, src, 1), (["bibtex", job], build_dir, 2), (tex, src, 1), (tex, src, 1)]
    for cmd, cwd, fail_at in steps:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=300,
        )
        if proc.returncode >= fail_at:
            out = proc.stdout.decode("utf-8", errors="replace")
            return False, f"{cmd[0]} exited {proc.returncode}\n{error_excerpt(out)}"
    return True, ""


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class Handler(SimpleHTTPRequestHandler):
    def address_string(self) -> str:  # Unix sockets have no client address
        return "unix"

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # keep job output quiet
        pass


class UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def claim_socket(sock: Path) -> None:
    """Remove a stale socket; refuse to start if another server answers on it."""
    if len(str(sock)) > SOCKET_PATH_MAX:
        sys.exit(f"socket path too long ({len(str(sock))} > {SOCKET_PATH_MAX}): {sock}")
    if not sock.exists():
        return
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.connect(str(sock))
    except (ConnectionRefusedError, FileNotFoundError):
        sock.unlink(missing_ok=True)
        return
    finally:
        probe.close()
    sys.exit(f"another preview server is already listening on {sock}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", type=Path, default=ROOT / "report")
    parser.add_argument("--out", type=Path, default=ROOT / "work" / "preview")
    parser.add_argument("--job", default="main")
    parser.add_argument("--interval", type=float, default=2.0, help="poll seconds")
    args = parser.parse_args()

    src, out = args.src.resolve(), args.out.resolve()
    site, build_dir, sock = out / "site", out / "build", out / "sock"
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    site.mkdir(exist_ok=True)
    write_atomic(site / "index.html", INDEX_HTML.encode())

    claim_socket(sock)
    server = UnixHTTPServer(str(sock), partial(Handler, directory=str(site)))
    os.chmod(sock, 0o600)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"serving {site} on {sock}", flush=True)

    version, last = 0, None
    try:
        while True:
            stamp = source_stamp(src)
            if stamp != last:
                time.sleep(args.interval)  # let editors finish writing
                if source_stamp(src) != stamp:
                    continue
                last = stamp
                started = time.monotonic()
                ok, error = build(src, build_dir, args.job)
                if ok:
                    shutil.copyfile(build_dir / f"{args.job}.pdf", site / "main.pdf.tmp")
                    os.replace(site / "main.pdf.tmp", site / "main.pdf")
                    version += 1
                status = {
                    "ok": ok,
                    "version": version,
                    "attempted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "build_s": round(time.monotonic() - started, 1),
                    "error": error,
                }
                write_atomic(site / "status.json", json.dumps(status).encode())
                print(json.dumps({k: v for k, v in status.items() if k != "error"}), flush=True)
            time.sleep(args.interval)
    finally:
        server.shutdown()
        server.server_close()
        sock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
