"""Bounded local HTTP action inference with a warm, restartable model process."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import TypedDict


def validate_observation(obs: dict) -> None:
    if not isinstance(obs, dict) or set(obs) != {"instruction", "context", "actions"}:
        raise ValueError("expected instruction, context and actions")
    if not all(
        isinstance(obs[k], str) and len(obs[k]) <= 65536 for k in ("instruction", "context")
    ):
        raise ValueError("invalid text")
    actions = obs["actions"]
    if (
        not isinstance(actions, list)
        or not 1 <= len(actions) <= 26
        or not all(isinstance(s, str) and 0 < len(s) <= 8192 for s in actions)
    ):
        raise ValueError("invalid action menu")


def _first_action(_observation):
    return 0


def _child(conn, variant: str, study: str, device: str):
    try:
        if variant == "first-action":
            policy = _first_action
            version = "first-action-v1"
        else:
            from .learning.policy import load_policy

            policy = load_policy(variant, study_dir=study, device=device)
            version = policy.release_version
        model_device = getattr(policy, "device", "cpu")
        memory_allocated = None
        if model_device.startswith("cuda"):
            from torch.cuda import max_memory_allocated

            memory_allocated = max_memory_allocated
        conn.send(("ready", version))
        while True:
            obs = conn.recv()
            try:
                start_tokens = getattr(policy, "tokens", 0)
                action = policy(obs)
                tokens = getattr(policy, "tokens", 0) - start_tokens
            except ValueError:
                conn.send(("invalid", None))
                continue
            if type(action) is not int or not 0 <= action < len(obs["actions"]):
                raise ValueError("invalid model action")
            peak = memory_allocated(model_device) if memory_allocated is not None else None
            conn.send(("action", (action, tokens, peak)))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:  # noqa: BLE001 - send only the exception category across the worker boundary.
        conn.send(("error", type(exc).__name__))
    finally:
        conn.close()


class InferenceStats(TypedDict):
    requests: int
    errors: int
    input_tokens: int
    cuda_peak_allocated_bytes: int | None
    inference_seconds: float
    busy_requests: int
    invalid_observations: int


class Engine:
    def __init__(self, variant: str, study: str, device: str, timeout: float):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid inference timeout")
        self.variant, self.study, self.device, self.timeout = variant, study, device, timeout
        self.lock = threading.RLock()
        self.process: BaseProcess | None = None
        self.conn: Connection | None = None
        self.version: str | None = None
        self.stats: InferenceStats = {
            "requests": 0,
            "errors": 0,
            "input_tokens": 0,
            "cuda_peak_allocated_bytes": None,
            "inference_seconds": 0.0,
            "busy_requests": 0,
            "invalid_observations": 0,
        }
        self.stats_lock = threading.Lock()

    def start(self):
        with self.lock:
            self.close()
            ctx = mp.get_context("spawn")
            self.conn, child = ctx.Pipe()
            self.process = ctx.Process(
                target=_child, args=(child, self.variant, self.study, self.device), daemon=True
            )
            try:
                try:
                    self.process.start()
                finally:
                    child.close()
                if not self.conn.poll(self.timeout):
                    raise TimeoutError("model startup timed out")
                status, version = self.conn.recv()
                if status != "ready" or not isinstance(version, str):
                    raise RuntimeError("model startup failed")
                self.version = version
            except BaseException:
                self.close()
                raise

    def close(self):
        with self.lock:
            self.version = None
            if self.conn is not None:
                self.conn.close()
            if self.process is not None:
                if self.process.pid is not None:
                    if self.process.is_alive():
                        self.process.kill()
                    self.process.join()
                self.process.close()
            self.conn = None
            self.process = None

    def ready(self):
        process = self.process
        try:
            return self.version is not None and process is not None and process.is_alive()
        except ValueError:
            return False

    def predict(self, obs: dict):
        try:
            validate_observation(obs)
        except ValueError:
            with self.stats_lock:
                self.stats["invalid_observations"] += 1
            raise
        if not self.lock.acquire(blocking=False):
            with self.stats_lock:
                self.stats["busy_requests"] += 1
            raise BlockingIOError("model busy")
        start = time.monotonic()
        try:
            if not self.ready():
                self.start()
            conn = self.conn
            if conn is None:
                raise RuntimeError("model connection unavailable")
            conn.send(obs)
            if not conn.poll(self.timeout):
                raise TimeoutError("model timeout")
            status, value = conn.recv()
            if status == "invalid":
                raise ValueError("observation exceeded the model budget")
            if status != "action":
                raise RuntimeError("model failed")
            action, tokens, peak = value
            with self.stats_lock:
                self.stats["input_tokens"] += tokens
                if peak is not None:
                    self.stats["cuda_peak_allocated_bytes"] = max(
                        self.stats["cuda_peak_allocated_bytes"] or 0, peak
                    )
            return {
                "action": action,
                "model": self.variant,
                "model_version": self.version,
                "input_tokens": tokens,
            }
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
                self.respond(
                    200 if ready else 503,
                    {"ready": ready, "model": engine.variant, "model_version": engine.version},
                )
            elif self.path == "/metrics":
                with engine.stats_lock:
                    stats = dict(engine.stats)
                self.respond(
                    200, {"model": engine.variant, "model_version": engine.version, **stats}
                )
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
