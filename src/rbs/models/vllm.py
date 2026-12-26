"""Streaming client for a vLLM server, over its OpenAI-compatible chat API.

The reasoning segment is found in one of three ways:

- `field`: the server runs a reasoning parser and streams `reasoning` deltas.
- `tags`: the content starts with `<think>` and reasoning ends at `</think>`.
- `plain`: an instruct model; reasoning is everything before the answer marker.

When the reasoning cap is reached or a stop rule fires, the stream is closed, which makes
vLLM abort the request. A short second request then asks for the answer.

A stream that ends without a finish reason was cut by the server or a proxy. It is retried,
never read as a finished answer.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import httpx

from rbs.answers import extract_answer, has_answer, split_marker
from rbs.core import ANSWER_MARKER, Generation, Item, Rating, Request, UsageError
from rbs.prompts import FORCE_ANSWER, SELF_ESTIMATE, system_prompt

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
MODES = ("auto", "field", "tags", "plain")
FORCE_MODES = ("followup", "continue")
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
CLOSING_ALLOWANCE = 64  # tokens vLLM may add to end a thinking block at its budget
PROMPT_ALLOWANCE = 1024  # context reserved for the system prompt and question


@dataclass
class _Chunk:
    reasoning: str = ""
    content: str = ""
    finish: str | None = None
    completion_tokens: int | None = None
    prompt_tokens: int | None = None


@dataclass
class _Counts:
    used: int = 0
    reasoning: int = 0
    prompt: int = 0
    stop_reason: str = "eos"
    truncated: bool = False


class _Segments:
    """Splits a stream into reasoning and answer text."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.reasoning = ""
        self.answer = ""
        self.in_answer = False
        self._content = ""

    def feed(self, chunk: _Chunk) -> None:
        if chunk.reasoning:
            if self.mode == "auto":
                self.mode = "field"
            self.reasoning += chunk.reasoning
        if not chunk.content:
            return
        if self.in_answer:
            self.answer += chunk.content
            return
        if self.mode == "field":
            self.in_answer = True
            self.answer += chunk.content
            return
        # Look for the end of reasoning only where it can be new: in this chunk, and in as much
        # text before it as the end mark is long. Searching all of the text for every chunk
        # would make the cost of a stream grow with the square of its length.
        seen = len(self._content)
        self._content += chunk.content
        if self.mode == "auto":
            text = self._content.lstrip()
            if len(text) < len(THINK_OPEN) and THINK_OPEN.startswith(text):
                return  # too little text to tell tags from plain
            self.mode = "tags" if text.startswith(THINK_OPEN) else "plain"
            seen = 0
        if self.mode == "tags":
            end = self._content.find(THINK_CLOSE, max(0, seen - len(THINK_CLOSE)))
            self.reasoning = self._content if end < 0 else self._content[:end]
            if end >= 0:
                self.in_answer = True
                self.answer = self._content[end + len(THINK_CLOSE) :]
        else:
            self.reasoning, line = split_marker(self._content, seen - len(ANSWER_MARKER))
            if line is not None:
                self.in_answer = True
                self.answer = self._content[len(self.reasoning) :]


class VLLMModel:
    """`model=None` uses the first model the server lists."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        think: str = "auto",
        force: str = "followup",
        temperature: float = 0.0,
        timeout: float = 600.0,
        max_tries: int = 6,
        backoff: float = 0.5,
    ) -> None:
        if think not in MODES:
            raise ValueError(f"think must be one of {MODES}")
        if force not in FORCE_MODES:
            raise ValueError(f"force must be one of {FORCE_MODES}")
        url = base_url or os.environ.get("RBS_BASE_URL") or "http://127.0.0.1:8000/v1"
        self.base_url = url.rstrip("/")
        key = api_key or os.environ.get("RBS_API_KEY")
        self.think = think
        self.force = force
        self.temperature = temperature
        self.max_tries = max_tries
        self.backoff = backoff
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=30.0),
            verify=self.base_url.startswith("https"),  # loading certificates is slow
            headers={"Authorization": f"Bearer {key}"} if key else {},
        )
        served = self._served_models()
        self.name = model or os.environ.get("RBS_MODEL") or next(iter(served))
        if self.name not in served:
            raise UsageError(f"the server has no model {self.name!r}, only {', '.join(served)}")
        self.context: int | None = served[self.name]

    def config(self) -> dict[str, Any]:
        return {"think": self.think, "force": self.force, "temperature": self.temperature}

    def check_fits(self, cap: int, answer_cap: int = 128) -> None:
        """Refuse a cap the server's context cannot hold, before any request is sent."""
        need = PROMPT_ALLOWANCE + cap + 2 * answer_cap
        if self.context is not None and need > self.context:
            raise UsageError(
                f"a reasoning cap of {cap} needs {need} tokens of context, but the server has "
                f"{self.context}. Raise --max-model-len on the server or lower the cap."
            )

    # --- transport ------------------------------------------------------------------------

    def _served_models(self) -> dict[str, int | None]:
        """Model names the server offers, with their context length."""
        r = self._client.get(f"{self.base_url}/models")
        self._check(r)
        return {m["id"]: m.get("max_model_len") for m in r.json()["data"]}

    def server_version(self) -> str | None:
        """The vLLM version, from the server root. None if the server does not say."""
        r = self._client.get(f"{self.base_url.removesuffix('/v1')}/version")
        return r.json().get("version") if r.is_success else None

    def _body(self, messages: list[dict[str, str]], max_tokens: int, **extra: Any) -> dict:
        return {
            "model": self.name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            **extra,
        }

    def _retry(self, call: Any) -> Any:
        """Call until it works, waiting twice as long each time. Bad requests are not retried."""
        for attempt in range(self.max_tries):
            try:
                return call()
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                status = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else None
                if status not in {None, *RETRY_STATUS} or attempt == self.max_tries - 1:
                    raise
                # The jitter keeps requests that failed together from returning together.
                time.sleep(self.backoff * 2**attempt * random.uniform(0.5, 1.0))

    def _check(self, r: httpx.Response) -> None:
        if r.status_code >= 400:
            r.read()
            raise httpx.HTTPStatusError(
                f"{r.status_code} from {r.request.url}: {r.text[:500]}",
                request=r.request,
                response=r,
            )

    def _direct(self, messages: list[dict[str, str]], max_tokens: int, **extra: Any):
        """One non-streamed call with thinking switched off. Returns (text, completion, prompt)."""

        def call() -> dict[str, Any]:
            body = self._body(
                messages, max_tokens, chat_template_kwargs={"enable_thinking": False}, **extra
            )
            r = self._client.post(f"{self.base_url}/chat/completions", json=body)
            self._check(r)
            return r.json()

        obj = self._retry(call)
        msg = obj["choices"][0]["message"]
        # A reasoning parser may file short output that has no closing tag under `reasoning`.
        text = msg.get("content") or msg.get("reasoning") or ""
        usage = obj["usage"]
        return text, usage["completion_tokens"], usage["prompt_tokens"]

    def _stream(self, body: dict[str, Any]) -> Iterator[_Chunk]:
        # continuous_usage_stats puts the running token count on every chunk. Counting chunks
        # would undercount, because one chunk can carry several tokens.
        options = {"include_usage": True, "continuous_usage_stats": True}
        body = {**body, "stream": True, "stream_options": options}
        with self._client.stream("POST", f"{self.base_url}/chat/completions", json=body) as r:
            self._check(r)
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    return
                obj = json.loads(payload)
                if "error" in obj:
                    raise httpx.RemoteProtocolError(f"error in stream: {obj['error']}")
                usage = obj.get("usage") or {}
                chunk = _Chunk(
                    completion_tokens=usage.get("completion_tokens"),
                    prompt_tokens=usage.get("prompt_tokens"),
                )
                if obj.get("choices"):
                    choice = obj["choices"][0]
                    delta = choice.get("delta") or {}
                    chunk.reasoning = delta.get("reasoning") or ""
                    chunk.content = delta.get("content") or ""
                    chunk.finish = choice.get("finish_reason")
                yield chunk

    # --- generation -----------------------------------------------------------------------

    def _messages(self, item: Item) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system_prompt(item)},
            {"role": "user", "content": item.question},
        ]

    def generate(self, request: Request) -> Generation:
        t0 = time.perf_counter()
        streamed: list[int] = []  # tokens of each attempt, including ones that broke off
        out = self._retry(lambda: self._reason(request, streamed))
        gen = self._finish(request, *out)
        gen.latency_s = time.perf_counter() - t0
        gen.retries = len(streamed) - 1
        gen.wasted_tokens = sum(streamed[:-1])
        return gen

    def _reason(self, request: Request, streamed: list[int]) -> tuple[_Segments, _Counts]:
        """Stream one attempt until it finishes, reaches a cap, or a stop rule fires."""
        seg = _Segments(self.think)
        n = _Counts()
        streamed.append(0)
        stop = request.new_stop() if request.new_stop else None
        cap, extra = request.reasoning_cap, {}
        if request.server_cap:
            extra["thinking_token_budget"] = cap
            cap += CLOSING_ALLOWANCE
        body = self._body(self._messages(request.item), cap + request.answer_cap, **extra)
        stream = self._stream(body)
        finish = None
        try:
            for chunk in stream:
                if chunk.completion_tokens is not None:
                    n.used = chunk.completion_tokens
                elif chunk.reasoning or chunk.content:
                    n.used += 1
                streamed[-1] = n.used
                n.prompt = chunk.prompt_tokens or n.prompt
                finish = chunk.finish or finish
                was_in_answer = seg.in_answer
                seg.feed(chunk)
                if seg.in_answer:
                    if not was_in_answer:
                        n.stop_reason = "finished"
                        # The chunk that opens the answer already holds answer text.
                        n.reasoning = max(n.reasoning, n.used - 1)
                    if n.used - n.reasoning >= request.answer_cap or finish == "length":
                        n.truncated = True
                        break
                    continue
                n.reasoning = n.used
                if finish:
                    continue
                if n.used >= cap:
                    n.stop_reason = "cap"
                    break
                reason = stop(seg.reasoning, n.used) if stop else None
                if reason:
                    n.stop_reason = reason
                    break
            else:
                if finish not in {"stop", "length"}:
                    raise httpx.RemoteProtocolError(
                        f"stream ended after {n.used} tokens with finish reason {finish}"
                    )
        finally:
            stream.close()  # aborts the request on the server when leaving early
        if request.server_cap and n.reasoning >= request.reasoning_cap:
            n.stop_reason = "cap"
        if seg.mode == "tags":
            seg.reasoning = seg.reasoning.lstrip().removeprefix(THINK_OPEN)
        return seg, n

    def _finish(self, request: Request, seg: _Segments, n: _Counts) -> Generation:
        """Read the answer, asking for it in a second request if the first gave none."""
        item = request.item
        numeric = item.meta.get("answer_format") != "latex"
        answer_text = seg.answer
        answer_tokens = n.used - n.reasoning
        prompt_tokens = n.prompt
        if n.stop_reason == "eos" and seg.mode == "plain" and has_answer(seg.reasoning, numeric):
            answer_text = seg.reasoning  # ended without the marker; read the answer from the text
            forced = False
        elif seg.in_answer:
            forced = n.truncated and not has_answer(seg.answer, numeric=False)
        else:
            forced = True
        if forced:
            answer_text, extra, extra_prompt = self._force_answer(
                item, seg.reasoning + seg.answer, request.answer_cap, seg.mode
            )
            answer_tokens += extra
            prompt_tokens += extra_prompt

        return Generation(
            reasoning=seg.reasoning,
            answer=extract_answer(answer_text, numeric),
            reasoning_tokens=n.reasoning,
            answer_tokens=answer_tokens,
            prompt_tokens=prompt_tokens,
            stop_reason=n.stop_reason,
            forced=forced,
        )

    def _force_answer(
        self, item: Item, reasoning: str, answer_cap: int, mode: str
    ) -> tuple[str, int, int]:
        messages = self._messages(item)
        if self.force == "continue":
            text = reasoning.strip()
            if mode in {"tags", "field"}:
                text = f"{THINK_OPEN}\n{text}\n{THINK_CLOSE}"
            messages.append({"role": "assistant", "content": f"{text}\n\n{ANSWER_MARKER}"})
            out, tokens, prompt = self._direct(
                messages, answer_cap, add_generation_prompt=False, continue_final_message=True
            )
            return f"{ANSWER_MARKER} {out.strip()}", tokens, prompt
        messages.append({"role": "assistant", "content": reasoning})
        messages.append({"role": "user", "content": FORCE_ANSWER})
        return self._direct(messages, answer_cap)

    # --- difficulty self-estimate ---------------------------------------------------------

    def estimate_difficulty(self, item: Item) -> Rating:
        text, tokens, _ = self._direct(
            [{"role": "user", "content": SELF_ESTIMATE + item.question}], 8
        )
        digit = next((c for c in text if c in "12345"), None)
        return Rating(value=float(digit) if digit else None, tokens=tokens)
