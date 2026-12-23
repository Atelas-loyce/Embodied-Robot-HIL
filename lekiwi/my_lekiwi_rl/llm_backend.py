"""Unified local LLM/VLM backend supporting Basalt (OpenAI API) and Ollama.

Supports native multi-turn tool calling + multimodal image input (base64 JPEG)
for genuine Perception-Decision ReAct without hardcoded state-machine routing.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import time
import urllib.request

DEFAULT_BASALT_URL = os.getenv("LEKIWI_BASALT_URL", "http://127.0.0.1:18081/v1")
DEFAULT_OLLAMA_URL = os.getenv("LEKIWI_OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("LEKIWI_OLLAMA_MODEL", "qwen2.5vl:7b")

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _read_image_b64(image_path: str | Path | None) -> str | None:
    if not image_path:
        return None
    p = Path(image_path)
    for delay in (0.0, 0.01, 0.02, 0.05, 0.1):
        if delay:
            time.sleep(delay)
        try:
            data = p.read_bytes()
            if data:
                return base64.b64encode(data).decode("ascii")
        except (PermissionError, FileNotFoundError):
            continue
    return None


def _split_think(text: str) -> tuple[str, str]:
    thoughts = [m.strip() for m in _THINK_RE.findall(text or "") if m.strip()]
    clean = _THINK_RE.sub("", text or "").strip()
    return "\n".join(thoughts), clean


def _http_json(url: str, payload: dict | None = None, timeout: float = 90.0) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url,
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            {"Content-Type": "application/json"},
            method="POST",
        )
    with opener.open(req, timeout=timeout) as res:
        return json.loads(res.read().decode("utf-8"))


def detect_backend(preferred: str = "auto") -> tuple[str, str]:
    """Return (backend_name, model_name). 'auto' prefers running Basalt, then Ollama."""
    if preferred in ("auto", "basalt"):
        try:
            info = _http_json(f"{DEFAULT_BASALT_URL}/models", timeout=2.5)
            models = info.get("data") or []
            if models:
                return "basalt", str(models[0].get("id") or "Qwen4-35B-A3B")
            if preferred == "basalt":
                return "basalt", "Qwen4-35B-A3B"
        except Exception:
            if preferred == "basalt":
                raise RuntimeError(
                    f"Basalt 服务未在 {DEFAULT_BASALT_URL} 运行，请先启动 D:\\Basalt\\Start-Basalt.ps1"
                )
    if preferred in ("auto", "ollama"):
        try:
            tags = _http_json(f"{DEFAULT_OLLAMA_URL}/api/tags", timeout=2.5)
            names = [m.get("name", "") for m in (tags.get("models") or [])]
            if DEFAULT_OLLAMA_MODEL in names:
                return "ollama", DEFAULT_OLLAMA_MODEL
            for n in names:
                if "vl" in n.lower() or "qwen" in n.lower():
                    return "ollama", n
            if names:
                return "ollama", names[0]
        except Exception:
            pass
        if preferred == "ollama":
            return "ollama", DEFAULT_OLLAMA_MODEL
    return "ollama", DEFAULT_OLLAMA_MODEL


def react_step(
    messages: list[dict],
    tools: list[dict],
    backend: str,
    model: str,
    image_path: str | Path | None = None,
    temperature: float = 0.15,
    max_tokens: int = 512,
    timeout: float = 90.0,
) -> dict:
    """Run one free Perception-Decision ReAct step.

    Returns:
        {
            "thought": str,
            "content": str,
            "tool_calls": [{"id": str, "name": str, "arguments": dict}, ...],
            "raw_message": dict,
        }
    """
    b64 = _read_image_b64(image_path)
    if backend == "basalt":
        return _basalt_chat(messages, tools, model, b64, temperature, max_tokens, timeout)
    return _ollama_chat(messages, tools, model, b64, temperature, max_tokens, timeout)


def _basalt_chat(messages, tools, model, b64, temperature, max_tokens, timeout):
    oai_msgs = []
    last_user_idx = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    for i, m in enumerate(messages):
        item = dict(m)
        if i == last_user_idx and b64 and isinstance(item.get("content"), str):
            item["content"] = [
                {"type": "text", "text": item["content"]},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]
        oai_msgs.append(item)
    payload = {
        "model": model,
        "messages": oai_msgs,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    res = _http_json(f"{DEFAULT_BASALT_URL}/chat/completions", payload, timeout=timeout)
    msg = (res.get("choices") or [{}])[0].get("message") or {}
    reasoning = (msg.get("reasoning_content") or "").strip()
    think_in_text, clean = _split_think(msg.get("content") or "")
    thought = "\n".join(x for x in (reasoning, think_in_text) if x)
    calls = []
    for idx, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        if name:
            calls.append({"id": str(tc.get("id") or f"call_{idx}"), "name": name, "arguments": args})
    return {"thought": thought, "content": clean, "tool_calls": calls, "raw_message": msg}


def _ollama_chat(messages, tools, model, b64, temperature, max_tokens, timeout):
    ol_msgs = []
    last_user_idx = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    for i, m in enumerate(messages):
        item = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_calls"):
            item["tool_calls"] = m["tool_calls"]
        if i == last_user_idx and b64:
            item["images"] = [b64]
        ol_msgs.append(item)
    payload = {
        "model": model,
        "messages": ol_msgs,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192},
    }
    if tools:
        payload["tools"] = tools
    res = _http_json(f"{DEFAULT_OLLAMA_URL}/api/chat", payload, timeout=timeout)
    msg = res.get("message") or {}
    reasoning = (msg.get("thinking") or "").strip()
    think_in_text, clean = _split_think(msg.get("content") or "")
    thought = "\n".join(x for x in (reasoning, think_in_text) if x)
    calls = []
    for idx, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                args = {}
        elif not isinstance(args, dict):
            args = {}
        if name:
            calls.append({"id": str(tc.get("id") or f"call_{idx}"), "name": name, "arguments": args})
    return {"thought": thought, "content": clean, "tool_calls": calls, "raw_message": msg}
