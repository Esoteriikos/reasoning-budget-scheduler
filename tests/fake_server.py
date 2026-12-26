"""A tiny OpenAI-compatible server for tests. Streams one token per SSE chunk."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any


class FakeServer:
    """Serves /v1/chat/completions. `script(messages) -> (reasoning, content)` decides output.

    `reasoning` is sent as `reasoning_content` deltas when `field=True`, otherwise it is
    inlined into content. Every request body is kept in `requests` for assertions.
    """

    def __init__(self, script: Any, field: bool = False) -> None:
        self.script = script
        self.field = field
        self.requests: list[dict[str, Any]] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n))
                server.requests.append(body)
                reasoning, content = server.script(body["messages"])
                max_tokens = int(body.get("max_tokens", 10**9))
                if body.get("stream"):
                    self._stream(reasoning, content, max_tokens)
                else:
                    text = (reasoning + content) if not server.field else content
                    toks = text.split(" ")[:max_tokens]
                    out = {
                        "choices": [{"message": {"role": "assistant", "content": " ".join(toks)}}],
                        "usage": {"prompt_tokens": 7, "completion_tokens": len(toks)},
                    }
                    data = json.dumps(out).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            def _chunk(self, delta: dict[str, Any], finish: str | None = None) -> None:
                obj = {"choices": [{"delta": delta, "finish_reason": finish}]}
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
                self.wfile.flush()

            def _stream(self, reasoning: str, content: str, max_tokens: int) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                sent = 0
                try:
                    if server.field:
                        for tok in reasoning.split(" "):
                            if sent >= max_tokens:
                                break
                            self._chunk({"reasoning_content": tok + " "})
                            sent += 1
                        stream_text = content
                    else:
                        stream_text = reasoning + content
                    for tok in stream_text.split(" "):
                        if sent >= max_tokens:
                            break
                        self._chunk({"content": tok + " "})
                        sent += 1
                    self._chunk({}, "length" if sent >= max_tokens else "stop")
                    usage = {
                        "choices": [],
                        "usage": {"prompt_tokens": 7, "completion_tokens": sent},
                    }
                    self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass  # the client closed the stream early, as the cap path does

        self._httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_port}/v1"

    def __enter__(self) -> FakeServer:
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
