"""HTTP server lokal untuk Phase 0 browser benchmark harness dengan header COOP/COEP ketat.

Melayani 100% file secara lokal (ZERO CDN):
- `/` -> `tools/browser_bench/` (index.html, bench.mjs)
- `/ort/` -> `tools/browser_bench/node_modules/onnxruntime-web/dist/` (.wasm & .mjs lokal)
- `/models/` -> `models/onnx/` (.onnx & manifest.json)
- `/samples/` -> `tools/browser_bench/samples/` (gambar nyata & reference.json)
- `POST /api/save-report` -> simpan laporan ke `outputs/reports/phase0_onnx_browser_report.json`
"""

from __future__ import annotations

import argparse
import http.server
import json
import mimetypes
import posixpath
import socketserver
from pathlib import Path
from urllib.parse import unquote, urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
ORT_DIST_DIR = BENCH_DIR / "node_modules" / "onnxruntime-web" / "dist"
MODELS_ONNX_DIR = PROJECT_ROOT / "models" / "onnx"
SAMPLES_DIR = BENCH_DIR / "samples"
REPORT_OUT_PATH = PROJECT_ROOT / "outputs" / "reports" / "phase0_onnx_browser_report.json"

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/octet-stream", ".onnx")
mimetypes.add_type("application/json", ".json")


def _safe_resolve(base: Path, rel_path: str) -> Path | None:
    clean = posixpath.normpath("/" + rel_path).lstrip("/")
    candidate = (base / clean).resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError:
        return None
    return candidate


class CrossOriginIsolatedHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_security_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")

    def _route_file(self, url_path: str) -> Path | None:
        decoded = unquote(urlparse(url_path).path)
        if decoded in ("", "/"):
            return BENCH_DIR / "index.html"
        if decoded.startswith("/ort/"):
            return _safe_resolve(ORT_DIST_DIR, decoded[len("/ort/") :])
        if decoded.startswith("/models/"):
            return _safe_resolve(MODELS_ONNX_DIR, decoded[len("/models/") :])
        if decoded.startswith("/samples/"):
            return _safe_resolve(SAMPLES_DIR, decoded[len("/samples/") :])
        return _safe_resolve(BENCH_DIR, decoded.lstrip("/"))

    def do_HEAD(self) -> None:  # noqa: N802
        self._serve_static(send_body=False)

    def do_GET(self) -> None:  # noqa: N802
        self._serve_static(send_body=True)

    def _serve_static(self, *, send_body: bool) -> None:
        target = self._route_file(self.path)
        if target is None or not target.is_file():
            body = b"404 Not Found"
            self.send_response(404)
            self._send_security_headers()
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if send_body:
                self.wfile.write(body)
            return

        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".mjs":
            ctype = "text/javascript; charset=utf-8"
        elif target.suffix == ".wasm":
            ctype = "application/wasm"
        elif target.suffix == ".onnx":
            ctype = "application/octet-stream"
        elif ctype is None:
            ctype = "application/octet-stream"

        data = target.read_bytes()
        self.send_response(200)
        self._send_security_headers()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if send_body:
            self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path).path
        if parsed != "/api/save-report":
            body = b'{"error":"Not Found"}'
            self.send_response(404)
            self._send_security_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            err = json.dumps({"error": f"JSON tidak valid: {exc}"}).encode("utf-8")
            self.send_response(400)
            self._send_security_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return

        REPORT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_OUT_PATH.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        ok_body = json.dumps({"saved_to": str(REPORT_OUT_PATH)}).encode("utf-8")
        self.send_response(200)
        self._send_security_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(ok_body)))
        self.end_headers()
        self.wfile.write(ok_body)

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[bench-server] {self.address_string()} - {fmt % args}")


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 Local Browser Benchmark Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if not ORT_DIST_DIR.is_dir():
        raise SystemExit(
            f"Folder onnxruntime-web lokal tidak ditemukan: {ORT_DIST_DIR}\n"
            "Jalankan: npm install --prefix tools/browser_bench"
        )

    with ThreadingHTTPServer((args.host, args.port), CrossOriginIsolatedHandler) as httpd:
        print(f"Phase 0 Browser Benchmark Server aktif di http://{args.host}:{args.port}")
        print(f"  ORT lokal  : {ORT_DIST_DIR}")
        print(f"  Model ONNX : {MODELS_ONNX_DIR}")
        print(f"  Sampel uji : {SAMPLES_DIR}")
        print("  Headers    : COOP=same-origin, COEP=require-corp (ZERO CDN)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer dihentikan.")


if __name__ == "__main__":
    main()
