"""A policy adapter for inference servers implementing the public /action contract."""
import json
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


class HTTPPolicy:
    def __init__(self, endpoint, timeout=30):
        parsed = urlsplit(endpoint)
        if parsed.scheme != "https" and not (
                parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")):
            raise ValueError("use HTTPS or a loopback model server")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("model endpoint must omit credentials, query and fragment")
        self.endpoint, self.timeout = endpoint.rstrip("/") + "/action", timeout
        self.model = self.version = None

    def __call__(self, obs):
        req = Request(self.endpoint, data=json.dumps(obs).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=self.timeout) as reply:
            result = json.load(reply)
        identity = result["model"], result.get("version", result.get("model_version"))
        if self.model is not None and identity != (self.model, self.version):
            raise RuntimeError("model revision changed during collection")
        self.model, self.version = identity
        return result["action"]

