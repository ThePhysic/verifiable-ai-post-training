"""HTTP lease transport for trusted workers over a private tunnel."""
from __future__ import annotations

import hmac
import json
from http.server import ThreadingHTTPServer
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .serving import JsonHandler


def handler(queue, token: str):
    if len(token) < 24:
        raise ValueError("worker token must be at least 24 characters")

    class Handler(JsonHandler):
        def do_POST(self):
            presented = self.headers.get("Authorization", "").encode()
            if not hmac.compare_digest(presented, f"Bearer {token}".encode()):
                self.respond(401, {"error": "unauthorized worker"})
                return
            if self.path not in ("/claim", "/finish"):
                self.respond(404, {"error": "unknown endpoint"})
                return
            try:
                data = self.body(2_000_000)
                if self.path == "/claim":
                    result = queue.claim(data["lane"], data["lease_seconds"])
                else:
                    result = queue.finish(data["job"], data["lease"], data["result"], data["error"])
                self.respond(200, result)
            except (KeyError, TypeError, ValueError):
                self.respond(400, {"error": "invalid request"})
    return Handler


def serve(queue, token: str, port: int):
    with ThreadingHTTPServer(("127.0.0.1", port), handler(queue, token)) as server:
        server.serve_forever()


class RemoteQueue:
    def __init__(self, url: str, token: str):
        from urllib.parse import urlsplit

        parsed = urlsplit(url)
        if parsed.scheme != "https" and not (
                parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1")):
            raise ValueError("use HTTPS or a loopback tunnel")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("worker endpoint must omit credentials, query and fragment")
        self.url, self.token = url.rstrip("/"), token
        self.opener = build_opener(_FixedEndpoint())

    def call(self, path, payload):
        request = Request(self.url + path, data=json.dumps(payload).encode(),
                          headers={"Authorization": "Bearer " + self.token,
                                   "Content-Type": "application/json"})
        with self.opener.open(request, timeout=30) as response:
            return json.load(response)

    def claim(self, lane: str, lease_seconds: float):
        return self.call("/claim", {"lane": lane, "lease_seconds": lease_seconds})

    def finish(self, job, lease, result, error):
        return self.call("/finish", {"job": job, "lease": lease, "result": result, "error": error})


class _FixedEndpoint(HTTPRedirectHandler):
    """A lease-token request belongs only at its configured coordinator."""

    def redirect_request(self, *args, **kwargs):
        return None

