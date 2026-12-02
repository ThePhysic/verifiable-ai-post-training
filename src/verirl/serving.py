"""Bounded local HTTP action inference with a warm, restartable model process."""
from __future__ import annotations

import json
import multiprocessing as mp
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def validate_observation(obs: dict) -> None:
    if not isinstance(obs, dict) or set(obs) != {"instruction", "context", "actions"}:
        raise ValueError("expected instruction, context and actions")
    if not all(isinstance(obs[k], str) and len(obs[k]) <= 65536 for k in ("instruction", "context")):
        raise ValueError("invalid text")
    actions = obs["actions"]
    if not isinstance(actions, list) or not 1 <= len(actions) <= 26 or not all(
            isinstance(s, str) and 0 < len(s) <= 8192 for s in actions):
        raise ValueError("invalid action menu")


def _child(conn, variant: str, study: str, device: str):
    try:
        if variant == "first-action":
            policy = lambda obs: 0
        else:
            from .learning.policy import load_policy
            policy = load_policy(variant, study_dir=study, device=device)
        conn.send(("ready", None))
        while True:
            obs = conn.recv()
            try:
                action = policy(obs)
            except ValueError:
                conn.send(("invalid", None))
                continue
            if type(action) is not int or not 0 <= action < len(obs["actions"]):
                raise ValueError("invalid model action")
            conn.send(("action", action))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        conn.send(("error", type(exc).__name__))
    finally:
        conn.close()


class Engine:
    def __init__(self, variant: str, study: str, device: str, timeout: float):
        if timeout <= 0:
            raise ValueError("invalid inference timeout")
        self.variant, self.study, self.device, self.timeout = variant, study, device, timeout
        self.lock = threading.Lock()
        self.process = self.conn = None
        self.stats = {"requests": 0, "errors": 0, "inference_seconds": 0.0}
        self.stats_lock = threading.Lock()

    def start(self):
        self.close()
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.process = ctx.Process(target=_child, args=(child, self.variant, self.study, self.device),
                                   daemon=True)
        self.process.start()
        child.close()
        try:
            if not self.conn.poll(self.timeout) or self.conn.recv()[0] != "ready":
                raise RuntimeError("model startup failed")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.conn is not None:
            self.conn.close()
        if self.process is not None:
            if self.process.is_alive():
                self.process.kill()
            self.process.join()
            self.process.close()
        self.conn = self.process = None

    def ready(self):
        process = self.process
        try:
            return process is not None and process.is_alive()
        except ValueError:
            return False

    def predict(self, obs: dict):
        validate_observation(obs)
        if not self.lock.acquire(blocking=False):
            raise BlockingIOError("model busy")
        start = time.monotonic()
        try:
            if not self.ready():
                self.start()
            self.conn.send(obs)
            if not self.conn.poll(self.timeout):
                raise TimeoutError("model timeout")
            status, value = self.conn.recv()
            if status == "invalid":
                raise ValueError("observation exceeded the model budget")
            if status != "action":
                raise RuntimeError("model failed")
            return {"action": value, "model": self.variant}
        except Exception as exc:
            if not isinstance(exc, ValueError):
                self.close()
            with self.stats_lock:
                self.stats["errors"] += 1
            raise
        finally:
            with self.stats_lock:
                self.stats["requests"] += 1
                self.stats["inference_seconds"] += time.monotonic() - start
            self.lock.release()


class JsonHandler(BaseHTTPRequestHandler):
    server_version = "VeriRL/1"

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, *args):
        # No request paths, prompts or records in access logs.
        pass

    def respond(self, status: int, payload):
        data = json.dumps(payload, ensure_ascii=True, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def body(self, limit: int):
        length = int(self.headers.get("Content-Length", "-1"))
        if not 0 <= length <= limit:
            raise ValueError("invalid request size")
        return json.loads(self.rfile.read(length))


def handler(engine: Engine):
    class Handler(JsonHandler):
        def do_GET(self):
            if self.path == "/health":
                self.respond(200, {"alive": True})
            elif self.path == "/ready":
                ready = engine.ready()
                self.respond(200 if ready else 503, {"ready": ready, "model": engine.variant})
            elif self.path == "/metrics":
                with engine.stats_lock:
                    stats = dict(engine.stats)
                self.respond(200, {"model": engine.variant, **stats})
            else:
                self.respond(404, {"error": "unknown endpoint"})

        def do_POST(self):
            if self.path != "/action":
                self.respond(404, {"error": "unknown endpoint"})
                return
            try:
                prediction = engine.predict(self.body(262144))
                self.respond(200, prediction)
            except ValueError:
                self.respond(400, {"error": "invalid observation"})
            except BlockingIOError:
                self.respond(429, {"error": "model busy"})
            except TimeoutError:
                self.respond(504, {"error": "inference timed out"})
            except (RuntimeError, OSError, EOFError):
                self.respond(503, {"error": "model unavailable"})
    return Handler


def serve(variant: str, study: str, device: str, port: int, timeout: float):
    engine = Engine(variant, study, device, timeout)
    try:
        engine.start()
        with ThreadingHTTPServer(("127.0.0.1", port), handler(engine)) as server:
            server.serve_forever()
    finally:
        engine.close()

