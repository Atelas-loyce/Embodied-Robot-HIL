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
import urllib.error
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


def _ollama_schema_fallback(ol_msgs, tools, model, temperature, max_tokens, timeout):
    """Fallback for Ollama vision models (e.g. qwen2.5vl:7b) without native `tools` support."""
    tool_names = [t["function"]["name"] for t in tools]
    tool_desc = "\n".join(
        f"- {t['function']['name']}: {t['function']['description']}" for t in tools
    )
    schema = {
        "type": "object",
        "properties": {
            "thought": {"type": "string"},
            "tool": {"type": "string", "enum": ["none"] + tool_names},
            "object_id": {"type": "integer"},
            "direction": {"type": "string", "enum": ["forward", "backward", "left", "right"]},
            "distance_m": {"type": "number"},
            "x": {"type": "number"},
            "y": {"type": "number"},
            "reply": {"type": "string"},
        },
        "required": ["thought", "tool", "object_id", "direction", "distance_m", "x", "y", "reply"],
        "additionalProperties": False,
    }
    msgs = [dict(m) for m in ol_msgs]
    # Convert any OpenAI-style tool role messages into plain user observations for Ollama VL
    norm_msgs = []
    for m in msgs:
        role = m.get("role", "user")
        if role == "tool":
            norm_msgs.append({"role": "user", "content": f"[工具返回] {m.get('content', '')}"})
        elif role == "assistant":
            txt = m.get("content") or ""
            if m.get("tool_calls"):
                calls_s = ", ".join(
                    f"{tc['function']['name']}({tc['function'].get('arguments', '')})"
                    for tc in m["tool_calls"]
                )
                txt = (txt + f" [调用工具: {calls_s}]").strip()
            norm_msgs.append({"role": "assistant", "content": txt})
        else:
            norm_msgs.append(m)
    instr = (
        "\n\n【当前可用工具（JSON格式调用）】\n"
        + tool_desc
        + "\n若需要调用工具，将 tool 设为对应工具名并填写所需参数（不需要的参数填 0 或 forward）；"
        "若任务已完成或只需回答用户，将 tool 设为 \"none\" 并在 reply 写中文回复。"
    )
    if norm_msgs and norm_msgs[0]["role"] == "system":
        norm_msgs[0] = dict(norm_msgs[0], content=norm_msgs[0]["content"] + instr)
    payload = {
        "model": model,
        "messages": norm_msgs,
        "stream": False,
        "format": schema,
        "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192},
    }
    res = _http_json(f"{DEFAULT_OLLAMA_URL}/api/chat", payload, timeout=timeout)
    raw = (res.get("message") or {}).get("content") or "{}"
    ans = json.loads(raw)
    tname = ans.get("tool", "none")
    calls = []
    if tname in tool_names:
        args = {}
        if tname in ("grasp_object", "recycle_object"):
            args["object_id"] = int(ans.get("object_id") or 0)
        elif tname == "move_relative":
            args["direction"] = ans.get("direction") or "forward"
            args["distance_m"] = float(ans.get("distance_m") or 0.4)
        elif tname == "navigate_to":
            args["x"] = float(ans.get("x") or 0.0)
            args["y"] = float(ans.get("y") or 0.0)
        calls.append({"id": f"ol_call_{int(time.time() * 1000)}", "name": tname, "arguments": args})
    return {
        "thought": str(ans.get("thought") or ""),
        "content": str(ans.get("reply") or ""),
        "tool_calls": calls,
        "raw_message": ans,
    }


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
    try:
        res = _http_json(f"{DEFAULT_OLLAMA_URL}/api/chat", payload, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and tools:
            return _ollama_schema_fallback(ol_msgs, tools, model, temperature, max_tokens, timeout)
        raise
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
