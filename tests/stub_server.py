"""A local HTTP server that speaks vLLM's chat completions format, for client tests.

`script(body) -> (reasoning, content)` decides the output. With `parser=True` reasoning is
sent as `reasoning` deltas, as vLLM does with a reasoning parser. One token is one
space-separated word, and `tokens_per_chunk` packs several into each streamed chunk.

Failures: the first `fail_first` requests get a 503. The first `drop_first` streams break off
after `drop_after` tokens, either with a clean close (`drop="close"`), a connection reset
(`"reset"`), or vLLM's own abort (`"abort"`).
"""

from __future__ import annotations

import json
import socket
import struct
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class StubServer:
    def __init__(
        self,
        script: Callable[[dict[str, Any]], tuple[str, str]],
        parser: bool = False,
        tokens_per_chunk: int = 1,
        fail_first: int = 0,
        drop: str | None = None,
        drop_after: int = 3,
        drop_first: int = 0,
        max_model_len: int = 8192,
    ) -> None:
        self.script = script
        self.requests: list[dict[str, Any]] = []
        self.failures_left = fail_first
        self.drops_left = drop_first
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def _json(self, status: int, obj: Any) -> None:
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/version":
                    self._json(200, {"version": "0.0-stub"})
                else:
                    self._json(
                        200, {"data": [{"id": "served-model", "max_model_len": max_model_len}]}
                    )

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append(body)
                if stub.failures_left > 0:
                    stub.failures_left -= 1
                    self._json(503, {"error": "busy"})
                    return
                reasoning, content = stub.script(body)
                key = "reasoning" if parser else "content"
                toks = [(key, w) for w in reasoning.split(" ") if w]
                toks += [("content", w) for w in content.split(" ") if w]
                finish = "length" if len(toks) > body["max_tokens"] else "stop"
                toks = toks[: body["max_tokens"]]
                if not body.get("stream"):
                    msg = {k: " ".join(w for kk, w in toks if kk == k) for k in ("content", key)}
                    usage = {"prompt_tokens": 7, "completion_tokens": len(toks)}
                    self._json(
                        200,
                        {"choices": [{"message": msg, "finish_reason": finish}], "usage": usage},
                    )
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                broken = stub.drops_left > 0
                stub.drops_left -= broken
                try:
                    for i in range(0, len(toks), tokens_per_chunk):
                        if broken and i >= drop_after:
                            self._break_off(i)
                            return
                        group = toks[i : i + tokens_per_chunk]
                        delta: dict[str, str] = {}
                        for k, w in group:
                            delta[k] = delta.get(k, "") + w + " "
                        self._event({"delta": delta, "finish_reason": None}, i + len(group))
                    self._event({"delta": {}, "finish_reason": finish}, len(toks))
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    pass  # the client closed the stream, as it does at the cap

            def _break_off(self, used: int) -> None:
                if drop == "abort":
                    self._event({"delta": {}, "finish_reason": "abort"}, used)
                    self.wfile.write(b"data: [DONE]\n\n")
                elif drop == "reset":
                    linger = struct.pack("hh" if sys.platform == "win32" else "ii", 1, 0)
                    self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
                    self.connection.close()

            def _event(self, choice: dict[str, Any], used: int) -> None:
                usage = {"prompt_tokens": 7, "completion_tokens": used}
                data = json.dumps({"choices": [choice], "usage": usage})
                self.wfile.write(f"data: {data}\n\n".encode())
                self.wfile.flush()

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self.base_url = f"http://127.0.0.1:{self._httpd.server_port}/v1"

    def __enter__(self) -> StubServer:
        threading.Thread(target=self._httpd.serve_forever, args=(0.02,), daemon=True).start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
