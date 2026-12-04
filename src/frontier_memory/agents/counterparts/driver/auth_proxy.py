"""The build's auth proxy: the only holder of the model credential during a run.

pipeline.py (root) reads the credential file (root, 0600), starts this proxy on 127.0.0.1 in its own process and
runs every build stage as the unprivileged build user. Claude Code talks to the proxy (ANTHROPIC_BASE_URL) with a
placeholder; the proxy drops the client's auth headers, adds the real one, and forwards to the one upstream host
(api.anthropic.com). The build user cannot read the credential file or root's /proc entries, so no session can
reach the credential.

Only POST /v1/messages and POST /v1/messages/count_tokens are forwarded; anything else is refused (403) and logged.
A 429 or 529 is retried here with backoff (retry-after when given, else 5, 10, 20, 40, 80, 120 s), on both auth
paths, unless its body names a usage limit (the subscription's weekly or session limit), which goes back as it came
so the build stops. Every request is logged (time, method, path, upstream host, status, attempts, ms), never a header.
"""
from __future__ import annotations

import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "api.anthropic.com"
ALLOWED = {("POST", "/v1/messages"), ("POST", "/v1/messages/count_tokens")}
USAGE_LIMIT = (b"usage limit", b"weekly limit", b"session limit", b"spend limit", b"you've hit your", b"extra usage")
HOP = {"host", "connection", "keep-alive", "proxy-connection", "transfer-encoding", "upgrade", "te", "trailer",
       "x-api-key", "authorization", "content-length"}


def serve(kind: str, secret: str, log_path: str, port: int = 0) -> tuple[ThreadingHTTPServer, int]:
    lock = threading.Lock()

    def log(rec: dict) -> None:
        with lock, open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # no default access log (it would print the path only, but keep one log)
            pass

        def _do(self):
            t0 = time.time()
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else None
            if (self.command, self.path.split("?")[0]) not in ALLOWED:
                log({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "method": self.command,
                     "path": self.path.split("?")[0], "host": None, "status": 403, "refused": True, "attempts": 0, "ms": 0})
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                return
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            if kind == "oauth":
                headers["Authorization"] = f"Bearer {secret}"
            else:
                headers["x-api-key"] = secret
            if body is not None:
                headers["Content-Length"] = str(len(body))
            attempts, resp, conn, held = 0, None, None, None
            while True:
                attempts += 1
                conn = http.client.HTTPSConnection(UPSTREAM, timeout=900)
                try:
                    conn.request(self.command, self.path, body=body, headers=headers)
                    resp = conn.getresponse()
                except OSError as e:
                    conn.close()
                    if attempts < 4:
                        time.sleep(5 * attempts)
                        continue
                    log({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "method": self.command,
                         "path": self.path.split("?")[0], "host": UPSTREAM, "status": None, "error": type(e).__name__,
                         "attempts": attempts, "ms": int((time.time() - t0) * 1000)})
                    self.send_error(502)
                    return
                if resp.status in (429, 529):
                    held = resp.read()
                    if attempts < 7 and not any(w in held.lower() for w in USAGE_LIMIT):
                        ra = resp.getheader("retry-after")
                        wait = min(120.0, float(ra) if ra and ra.replace(".", "").isdigit() else 5 * 2 ** (attempts - 1))
                        conn.close()
                        time.sleep(wait)
                        held = None
                        continue
                break
            log({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "method": self.command,
                 "path": self.path.split("?")[0], "host": UPSTREAM, "status": resp.status, "attempts": attempts,
                 "ms": int((time.time() - t0) * 1000)})
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                if held is not None:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(held), held) if held else b"")
                while held is None:
                    chunk = resp.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                conn.close()
                self.close_connection = True

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = _do

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]
