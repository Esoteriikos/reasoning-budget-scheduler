"""Streaming client for a vLLM server, over its OpenAI-compatible chat API.

The reasoning segment is found in one of three ways:

- `field`: the server runs a reasoning parser and streams `reasoning` deltas.
- `tags`: the content starts with `<think>` and reasoning ends at `</think>`.
- `plain`: an instruct model; reasoning is everything before the answer marker.

When the reasoning cap is reached or a stop rule fires, the stream is closed, which makes
vLLM abort the request. A short second request then asks for the answer.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import httpx

from rbs.answers import extract_answer, has_answer, split_marker
from rbs.core import ANSWER_MARKER, Generation, Item, Rating, Request
from rbs.prompts import FORCE_ANSWER, SELF_ESTIMATE, system_prompt

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
MODES = ("auto", "field", "tags", "plain")
FORCE_MODES = ("followup", "continue")


@dataclass
class _Chunk:
    reasoning: str = ""
    content: str = ""
    finish: str | None = None
    completion_tokens: int | None = None
    prompt_tokens: int | None = None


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
        self._content += chunk.content
        text = self._content.lstrip()
        if self.mode == "auto":
            if len(text) < len(THINK_OPEN) and THINK_OPEN.startswith(text):
                return  # too little text to tell tags from plain
            self.mode = "tags" if text.startswith(THINK_OPEN) else "plain"
        if self.mode == "tags":
            text = text.removeprefix(THINK_OPEN)
            self.reasoning, close, after = text.partition(THINK_CLOSE)
            if close:
                self.in_answer = True
                self.answer = after
        else:
            before, line = split_marker(self._content)
            self.reasoning = before
            if line is not None:
                self.in_answer = True
                self.answer = self._content[len(before) :]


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
        max_retries: int = 3,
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
        self.max_retries = max_retries
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=30.0),
            verify=self.base_url.startswith("https"),  # loading certificates is slow
            headers={"Authorization": f"Bearer {key}"} if key else {},
        )
        self.name = model or os.environ.get("RBS_MODEL") or self._first_model()

    # --- transport ------------------------------------------------------------------------

    def _first_model(self) -> str:
        r = self._client.get(f"{self.base_url}/models")
        r.raise_for_status()
        return r.json()["data"][0]["id"]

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
        """Retry on connection errors and 5xx. A 4xx is a bad request and raises at once."""
        for attempt in range(1, self.max_retries + 1):
            try:
                return call()
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                bad_request = isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 500
                if bad_request or attempt == self.max_retries:
                    raise
                time.sleep(0.5 * attempt)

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
        gen = self._retry(lambda: self._generate(request))
        gen.latency_s = time.perf_counter() - t0
        return gen

    def _generate(self, request: Request) -> Generation:
        item = request.item
        numeric = item.meta.get("answer_format") != "latex"
        seg = _Segments(self.think)
        used = 0
        reasoning_tokens = 0
        prompt_tokens = 0
        stop_reason = "eos"
        truncated = False

        body = self._body(self._messages(item), request.reasoning_cap + request.answer_cap)
        stream = self._stream(body)
        try:
            for chunk in stream:
                if chunk.completion_tokens is not None:
                    used = chunk.completion_tokens
                elif chunk.reasoning or chunk.content:
                    used += 1
                prompt_tokens = chunk.prompt_tokens or prompt_tokens
                was_in_answer = seg.in_answer
                seg.feed(chunk)
                if seg.in_answer:
                    if not was_in_answer:
                        stop_reason = "finished"
                        # In field mode this chunk is already answer text.
                        reasoning_tokens = max(reasoning_tokens, used - 1)
                    if used - reasoning_tokens >= request.answer_cap or chunk.finish == "length":
                        truncated = True
                        break
                    continue
                reasoning_tokens = used
                if chunk.finish:
                    continue
                if used >= request.reasoning_cap:
                    stop_reason = "cap"
                    break
                reason = request.stop(seg.reasoning, used) if request.stop else None
                if reason:
                    stop_reason = reason
                    break
        finally:
            stream.close()  # aborts the request on the server when leaving early

        answer_text = seg.answer
        answer_tokens = used - reasoning_tokens
        if stop_reason == "eos" and seg.mode == "plain" and has_answer(seg.reasoning, numeric):
            answer_text = seg.reasoning  # ended without the marker; read the answer from the text
            forced = False
        elif seg.in_answer:
            forced = truncated and not has_answer(seg.answer, numeric=False)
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
            reasoning_tokens=reasoning_tokens,
            answer_tokens=answer_tokens,
            prompt_tokens=prompt_tokens,
            stop_reason=stop_reason,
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
