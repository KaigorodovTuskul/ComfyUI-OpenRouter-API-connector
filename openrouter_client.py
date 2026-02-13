import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib import error, request


OPENROUTER_BASE = "https://openrouter.ai/api/v1"


class OpenRouterError(Exception):
    pass


@dataclass
class ChatResult:
    text: str
    raw_json: str
    model: str
    usage_json: str


def _headers(api_key: str, title: str = "ComfyUI OpenRouter Node") -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/comfyanonymous/ComfyUI",
        "X-Title": title,
    }


def _request_json(url: str, headers: Dict[str, str], payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with request.urlopen(req, timeout=60) as response:
            raw = response.read().decode("utf-8")
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        raise OpenRouterError(f"HTTP {exc.code}: {body}")
    except error.URLError as exc:
        raise OpenRouterError(f"Network error: {exc}")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise OpenRouterError(f"Invalid JSON response: {exc}")


def list_models(api_key: str) -> List[Dict[str, Any]]:
    payload = _request_json(f"{OPENROUTER_BASE}/models", _headers(api_key))
    data = payload.get("data")
    if not isinstance(data, list):
        raise OpenRouterError("Invalid models response")
    return data


def filter_models(models: List[Dict[str, Any]], tier: str, modality: str) -> List[Dict[str, Any]]:
    tier = (tier or "all").strip().lower()
    modality = (modality or "text").strip().lower()

    def has_input_type(model: Dict[str, Any], wanted: str) -> bool:
        architecture = model.get("architecture") or {}
        input_modalities = architecture.get("input_modalities") or []
        if not isinstance(input_modalities, list):
            return False
        if wanted == "text":
            return "text" in input_modalities
        if wanted == "vision":
            return "image" in input_modalities
        return True

    def is_free(model: Dict[str, Any]) -> bool:
        pricing = model.get("pricing") or {}
        prompt_price = pricing.get("prompt")
        completion_price = pricing.get("completion")
        try:
            return float(prompt_price or 0.0) == 0.0 and float(completion_price or 0.0) == 0.0
        except (TypeError, ValueError):
            return False

    filtered = []
    for model in models:
        model_id = model.get("id", "")
        if not model_id:
            continue
        if not has_input_type(model, "vision" if modality == "vision" else "text"):
            continue
        model_free = is_free(model)
        if tier == "free" and not model_free:
            continue
        if tier == "paid" and model_free:
            continue
        filtered.append(model)
    return filtered


def choose_model(
    api_key: str,
    manual_model: str,
    select_mode: str,
    tier_filter: str,
    modality: str,
) -> Tuple[str, str]:
    manual_model = (manual_model or "").strip()
    select_mode = (select_mode or "manual").strip().lower()
    tier_filter = (tier_filter or "all").strip().lower()

    models = list_models(api_key)
    filtered = filter_models(models, tier_filter, modality)
    available = [m.get("id") for m in filtered if m.get("id")]

    if select_mode == "manual":
        if not manual_model:
            raise OpenRouterError("Model selection is manual but model id is empty")
        return manual_model, "\n".join(available[:200])

    if not available:
        raise OpenRouterError(f"No models found for filter '{tier_filter}' and modality '{modality}'")
    return available[0], "\n".join(available[:200])


def chat_completion(api_key: str, payload: Dict[str, Any]) -> ChatResult:
    response = _request_json(f"{OPENROUTER_BASE}/chat/completions", _headers(api_key), payload=payload)
    choices = response.get("choices") or []
    if not choices:
        raise OpenRouterError("No choices in completion response")
    message = (choices[0] or {}).get("message") or {}
    text = message.get("content", "")
    if isinstance(text, list):
        chunks = []
        for item in text:
            if isinstance(item, dict) and item.get("type") == "text":
                chunks.append(str(item.get("text", "")))
        text = "\n".join(chunks).strip()
    if not isinstance(text, str):
        text = str(text)
    model = response.get("model", payload.get("model", "unknown"))
    usage = response.get("usage") or {}
    return ChatResult(
        text=text.strip(),
        raw_json=json.dumps(response, ensure_ascii=False, indent=2),
        model=str(model),
        usage_json=json.dumps(usage, ensure_ascii=False, indent=2),
    )
