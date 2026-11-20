"""One small client per model family. Standard library only (urllib), so there is nothing to install.

Every client has the same method:  ask(prompt, frames, video_path) -> Reply
  frames      list of JPEG bytes, in time order (what GPT, Claude and Llama receive)
  video_path  path of a silent mp4 (what Gemini can receive natively)
"""
from __future__ import annotations

import base64
import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class Reply:
    text: str
    latency_s: float
    in_tokens: int | None = None
    out_tokens: int | None = None


class ApiError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status


def post_json(url: str, headers: dict, body: dict, timeout: float = 120, retries: int = 4) -> dict:
    """POST JSON. Retries rate limits (429), server errors (5xx) and network drops with growing waits."""
    data = json.dumps(body).encode()
    # A plain Python User-Agent is blocked by some hosts' firewalls (Groq answers "403 error code 1010").
    req_headers = {"Content-Type": "application/json", "User-Agent": "ramz-models-comparison/1.0", **headers}
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 ** (attempt + 1))
                continue
            raise ApiError(e.code, text) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < min(retries, 1):  # a dead connection is retried once only, so one bad provider cannot stall a batch
                time.sleep(2 ** (attempt + 1))
                continue
            raise ApiError(0, f"network error: {e}") from None
    raise ApiError(0, "unreachable")


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def subsample(items: list, k: int) -> list:
    """Keep k items spread evenly over the list (first and last included)."""
    if k >= len(items) or k <= 0:
        return items
    if k == 1:
        return [items[len(items) // 2]]
    return [items[round(i * (len(items) - 1) / (k - 1))] for i in range(k)]


class OpenAIChat:
    """OpenAI chat completions with image inputs. Also used for Llama through any OpenAI-compatible host."""
    takes_video = False

    def __init__(self, name: str, model: str, api_key: str, base_url: str, max_images: int | None = None):
        self.name, self.model, self.api_key = name, model, api_key
        self.base_url = base_url.rstrip("/")
        self.max_images = max_images

    def ask(self, prompt, frames, video_path=None) -> Reply:
        imgs = subsample(frames, self.max_images) if self.max_images else frames
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _b64(f)}} for f in imgs
        ]
        body = {"model": self.model, "messages": [{"role": "user", "content": content}], "max_completion_tokens": 1500}
        t0 = time.time()
        out = post_json(f"{self.base_url}/chat/completions", {"Authorization": f"Bearer {self.api_key}"}, body)
        usage = out.get("usage", {})
        text = (out.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        return Reply(text, time.time() - t0, usage.get("prompt_tokens"), usage.get("completion_tokens"))


class AnthropicMessages:
    takes_video = False

    def __init__(self, name: str, model: str, api_key: str):
        self.name, self.model, self.api_key = name, model, api_key

    def ask(self, prompt, frames, video_path=None) -> Reply:
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _b64(f)}} for f in frames
        ] + [{"type": "text", "text": prompt}]
        body = {"model": self.model, "max_tokens": 1000, "messages": [{"role": "user", "content": content}]}
        t0 = time.time()
        out = post_json("https://api.anthropic.com/v1/messages",
                        {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}, body)
        usage = out.get("usage", {})
        text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
        return Reply(text, time.time() - t0, usage.get("input_tokens"), usage.get("output_tokens"))


class GeminiGenerate:
    """Gemini can read a video file directly (inline up to about 20 MB). With use_video=False it gets the same frames as the others."""

    def __init__(self, name: str, model: str, api_key: str, use_video: bool = True):
        self.name, self.model, self.api_key = name, model, api_key
        self.takes_video = use_video

    def ask(self, prompt, frames, video_path=None) -> Reply:
        if self.takes_video and video_path:
            with open(video_path, "rb") as fh:
                parts = [{"inline_data": {"mime_type": "video/mp4", "data": _b64(fh.read())}}]
        else:
            parts = [{"inline_data": {"mime_type": "image/jpeg", "data": _b64(f)}} for f in frames]
        parts.append({"text": prompt})
        body = {"contents": [{"parts": parts}], "generationConfig": {"temperature": 0, "maxOutputTokens": 4000}}
        t0 = time.time()
        out = post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            {"x-goog-api-key": self.api_key}, body)
        cand = (out.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
        usage = out.get("usageMetadata", {})
        return Reply(text, time.time() - t0, usage.get("promptTokenCount"), usage.get("candidatesTokenCount"))


class DryRun:
    """Answers at random. Makes no network call and needs no video: for testing the pipeline and the metrics only."""
    takes_video = False
    model = "random-guess"

    def __init__(self, name: str, candidate_ids: list[str], seed: int = 0):
        self.name = name
        self.ids = candidate_ids
        self.rng = random.Random(seed)

    def ask(self, prompt, frames, video_path=None) -> Reply:
        pid = self.rng.choice(self.ids)
        return Reply(json.dumps({"phrase_id": pid, "confidence": round(self.rng.random(), 2)}), 0.0)


def build_providers(selected: list[str], frames_for_gemini_video: bool) -> tuple[list, list[str]]:
    """Create the clients whose API keys are present. Returns (clients, warnings)."""
    clients, warns = [], []
    env = os.environ.get
    for name in selected:
        if name == "openai":
            key = env("OPENAI_API_KEY")
            if key:
                clients.append(OpenAIChat("openai", env("OPENAI_MODEL", "gpt-4o"), key, "https://api.openai.com/v1"))
            else:
                warns.append("openai: OPENAI_API_KEY not set, skipped")
        elif name == "claude":
            key = env("ANTHROPIC_API_KEY")
            if key:
                clients.append(AnthropicMessages("claude", env("ANTHROPIC_MODEL", "claude-sonnet-5-5"), key))
            else:
                warns.append("claude: ANTHROPIC_API_KEY not set, skipped")
        elif name == "llama":
            key = env("LLAMA_API_KEY")
            if key:
                clients.append(OpenAIChat(
                    env("LLAMA_LABEL", "llama"), env("LLAMA_MODEL", "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"), key,
                    env("LLAMA_BASE_URL", "https://api.together.xyz/v1"), int(env("LLAMA_MAX_IMAGES", "5"))))
            else:
                warns.append("llama: LLAMA_API_KEY not set, skipped")
        elif name == "gemini":
            key = env("GEMINI_API_KEY")
            if key:
                clients.append(GeminiGenerate("gemini", env("GEMINI_MODEL", "gemini-2.5-pro"), key, frames_for_gemini_video))
            else:
                warns.append("gemini: GEMINI_API_KEY not set, skipped")
        else:
            warns.append(f"unknown provider '{name}' ignored")
    return clients, warns
