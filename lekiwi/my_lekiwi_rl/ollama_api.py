"""Shared local Ollama JSON-schema and multimodal vision transport."""
import base64
import json
from pathlib import Path
import time
import urllib.request

MODEL = "qwen2.5vl:3b"


def ask(prompt, fields):
    props = {k: {"enum": values, "type": {str:"string", int:"integer", bool:"boolean"}[type(values[0])]}
             for k, values in fields.items()}
    schema = dict(type="object", properties=props, required=list(props), additionalProperties=False)
    payload = dict(model=MODEL, prompt=prompt, stream=False, format=schema,
                   options=dict(temperature=0, num_predict=96, num_ctx=2048))
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                 json.dumps(payload).encode(), {"Content-Type":"application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=30) as res:
        answer = json.loads(json.load(res)["response"])
    if not isinstance(answer, dict) or answer.keys() != fields.keys() or any(
            type(answer[k]) != type(v[0]) or answer[k] not in v for k,v in fields.items()):
        raise ValueError("invalid tool response")
    return answer


def chat_json(messages, schema, num_predict=256, num_ctx=4096, timeout=45):
    payload = dict(model=MODEL, messages=messages, stream=False, format=schema,
                   options=dict(temperature=0, num_predict=num_predict, num_ctx=num_ctx))
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat",
                                 json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as res:
        raw = json.load(res)["message"]["content"]
    answer = json.loads(raw)
    required = set(schema.get("required", ()))
    if not isinstance(answer, dict) or not required.issubset(answer.keys()):
        raise ValueError("invalid structured chat response")
    return answer


def chat_vision(system_prompt, user_prompt, image_path, num_predict=220, num_ctx=4096, timeout=45):
    """Ask local qwen2.5vl:3b to inspect a live camera JPEG and reply in natural language."""
    p = Path(image_path)
    raw_bytes = None
    for delay in (0.0, .01, .02, .05, .1):
        if delay:
            time.sleep(delay)
        try:
            raw_bytes = p.read_bytes()
            break
        except (PermissionError, FileNotFoundError):
            continue
    if not raw_bytes:
        raise FileNotFoundError(f"camera image unavailable: {image_path}")
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt, "images": [b64]},
    ]
    payload = dict(model=MODEL, messages=messages, stream=False,
                   options=dict(temperature=0.1, num_predict=num_predict, num_ctx=num_ctx))
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat",
                                 json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as res:
        text = json.load(res)["message"]["content"].strip()
    if not text:
        raise ValueError("empty vision response")
    return text


def chat_text(system_prompt, user_prompt, num_predict=260, num_ctx=4096, timeout=45):
    """Plain natural-language reply via /api/chat (no rigid tool-call JSON schema)."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    payload = dict(model=MODEL, messages=messages, stream=False,
                   options=dict(temperature=0.1, num_predict=num_predict, num_ctx=num_ctx))
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat",
                                 json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as res:
        text = json.load(res)["message"]["content"].strip()
    if not text:
        raise ValueError("empty text response")
    return text
