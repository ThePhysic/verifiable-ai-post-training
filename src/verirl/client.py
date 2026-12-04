"""A policy adapter for inference servers implementing the public /action contract."""

import json
import math
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class FixedEndpoint(HTTPRedirectHandler):
    """Keep each model or lease request at its configured endpoint."""

    def redirect_request(self, *args, **kwargs):
        return None


class HTTPPolicy:
    def __init__(self, endpoint, timeout=30):
        parsed = urlsplit(endpoint)
        if parsed.scheme != "https" and not (
            parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")
        ):
            raise ValueError("use HTTPS or a loopback model server")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("model endpoint must omit credentials, query and fragment")
        if not parsed.hostname or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid model endpoint or timeout")
        self.endpoint, self.timeout = endpoint.rstrip("/") + "/action", timeout
        self.model = self.version = None
        self.opener = build_opener(FixedEndpoint())

    def __call__(self, obs):
        req = Request(
            self.endpoint,
            data=json.dumps(obs).encode(),
            headers={"Content-Type": "application/json"},
        )
        with self.opener.open(req, timeout=self.timeout) as reply:
            data = reply.read(65537)
        if len(data) > 65536:
            raise ValueError("action response exceeds 64 KiB")
        result = json.loads(data)
        if not isinstance(result, dict) or "action" not in result:
            raise ValueError("invalid action response from model server")
        identity = result.get("model"), result.get("model_version", result.get("version"))
        if not all(isinstance(field, str) and field for field in identity):
            raise ValueError("model server omitted model identity or version")
        if self.model is not None and identity != (self.model, self.version):
            raise RuntimeError("model revision changed during collection")
        self.model, self.version = identity
        return result["action"]
