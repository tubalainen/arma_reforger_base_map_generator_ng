"""
A Range-capable HTTP file server for tests that read through GDAL /vsicurl/.

Run as its own process (python _range_server.py ROOT): GDAL holds the GIL
during some network reads (overview IFDs, for one), so a server thread inside
the test process can deadlock against it.

Serves ROOT/<rest> at /<prefix>/<rest>. The first path segment is a free
prefix, so each test can use its own URLs and never see GDAL's cache from
another test. Requests are recorded under /<rest>.

Control endpoints:
  POST /__config  JSON {"auth": "Basic ...", "status": int|null,
                        "failures": {"/rest": n}, "forbidden": ["/rest"]}
                  replaces the config and clears the stats.
  GET  /__stats   JSON {"requests": [[method, path, range, auth], ...],
                        "bytes": {"/rest": n}}

Answers 401 without the configured Authorization, 403 for forbidden paths,
`status` for every file when set, 500 for the first n requests to a path in
`failures`, 404 for missing files, else 206/200 with the bytes.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
STATE = {"config": {}, "requests": [], "bytes": {}}
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes = b"", headers=None, with_body=True):
        self.send_response(code)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if with_body and body:
            self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n)
        if self.path == "/__config":
            with LOCK:
                STATE["config"] = json.loads(body or b"{}")
                STATE["requests"] = []
                STATE["bytes"] = {}
            return self._send(200, b"{}")
        return self._send(404)

    def _answer(self, with_body: bool):
        if self.path == "/__stats":
            with LOCK:
                out = json.dumps({"requests": STATE["requests"],
                                  "bytes": STATE["bytes"]}).encode()
            return self._send(200, out)

        parts = self.path.split("/", 2)
        rest = "/" + parts[2] if len(parts) == 3 else self.path
        rng = self.headers.get("Range")
        auth = self.headers.get("Authorization")
        with LOCK:
            cfg = STATE["config"]
            STATE["requests"].append([self.command, rest, rng, auth])
            failures = cfg.setdefault("failures", {})
            fail = failures.get(rest, 0) > 0
            if fail:
                failures[rest] -= 1

        if auth != cfg.get("auth"):
            return self._send(401, with_body=with_body)
        if rest in cfg.get("forbidden", []):
            return self._send(403, with_body=with_body)
        file = ROOT / rest.lstrip("/")
        if not file.is_file():
            return self._send(404, with_body=with_body)
        if cfg.get("status"):
            return self._send(int(cfg["status"]), with_body=with_body)
        if fail:
            return self._send(500, with_body=with_body)

        data = file.read_bytes()
        if rng:
            a, b = rng.split("=", 1)[1].split("-")
            a, b = int(a), min(int(b), len(data) - 1)
            chunk = data[a:b + 1]
            code = 206
            headers = {"Content-Range": f"bytes {a}-{b}/{len(data)}"}
        else:
            chunk, code, headers = data, 200, {}
        headers["Accept-Ranges"] = "bytes"
        self._send(code, chunk, headers, with_body)
        if with_body:
            with LOCK:
                STATE["bytes"][rest] = STATE["bytes"].get(rest, 0) + len(chunk)

    def do_GET(self):
        self._answer(True)

    def do_HEAD(self):
        self._answer(False)


def main() -> None:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    print(httpd.server_address[1], flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
