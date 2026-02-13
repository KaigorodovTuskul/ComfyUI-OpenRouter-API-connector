import base64
import io
import json
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from .openrouter_client import OpenRouterError, chat_completion, choose_model
from .openrouter_secure_cache import CacheError, load_api_key, save_api_key


def _as_string(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _first_image_to_base64_png(image_tensor: Any) -> str:
    arr = image_tensor
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "numpy"):
        arr = arr.numpy()
    arr = np.asarray(arr)

    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError("IMAGE tensor must have shape [B,H,W,C] or [H,W,C] with C=3/4")

    if arr.dtype.kind in ("f",):
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.shape[2] == 4:
        mode = "RGBA"
    else:
        mode = "RGB"
    image = Image.fromarray(arr, mode=mode)

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_text_messages(system_prompt: str, user_prompt: str) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    system_prompt = (system_prompt or "").strip()
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def _vision_instruction(mode: str, custom_instruction: str) -> str:
    mode = (mode or "brief").strip().lower()
    if mode == "brief":
        return "Describe this image briefly in 3-5 concise bullet points."
    if mode == "detailed":
        return (
            "Provide a detailed analysis of this image: scene, objects, composition, text, style, "
            "and likely context."
        )
    if mode == "prompt_fix":
        return (
            "Analyze the image and produce an improved generation prompt that preserves key visual features. "
            "Include: main subject, style, lighting, camera/framing, and negative prompt suggestions."
        )
    text = (custom_instruction or "").strip()
    if not text:
        return "Describe this image."
    return text


class OpenRouterInitApiNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {"multiline": False, "default": ""}),
                "cache_filename": ("STRING", {"multiline": False, "default": ".openrouter_api.cache"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("status", "cache_path")
    FUNCTION = "init_api"
    CATEGORY = "OpenRouter"

    def init_api(self, api_key: str, cache_filename: str):
        try:
            result = save_api_key(_as_string(api_key), _as_string(cache_filename))
            return (result.message, result.path)
        except CacheError as exc:
            return (f"ERROR: {exc}", "")


class OpenRouterTextLLMNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cache_filename": ("STRING", {"multiline": False, "default": ".openrouter_api.cache"}),
                "model_select_mode": (["manual", "auto_by_filter"],),
                "model_id": ("STRING", {"multiline": False, "default": "openai/gpt-4o-mini"}),
                "model_tier_filter": (["all", "free", "paid"],),
                "system_prompt": ("STRING", {"multiline": True, "default": ""}),
                "user_prompt": ("STRING", {"multiline": True, "default": "Hello"}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.01}),
                "top_p": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "max_tokens": ("INT", {"default": 512, "min": 1, "max": 8192, "step": 1}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("response_text", "resolved_model", "available_models", "raw_json")
    FUNCTION = "run_text_llm"
    CATEGORY = "OpenRouter"

    def run_text_llm(
        self,
        cache_filename: str,
        model_select_mode: str,
        model_id: str,
        model_tier_filter: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ):
        try:
            api_key = load_api_key(_as_string(cache_filename))
            resolved_model, models_list = choose_model(
                api_key=api_key,
                manual_model=_as_string(model_id),
                select_mode=_as_string(model_select_mode),
                tier_filter=_as_string(model_tier_filter),
                modality="text",
            )
            payload = {
                "model": resolved_model,
                "messages": _build_text_messages(_as_string(system_prompt), _as_string(user_prompt)),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "max_tokens": int(max_tokens),
            }
            result = chat_completion(api_key, payload)
            return (result.text, result.model, models_list, result.raw_json)
        except (CacheError, OpenRouterError, ValueError) as exc:
            err = f"ERROR: {exc}"
            return (err, "", "", json.dumps({"error": err}, ensure_ascii=False))


class OpenRouterVisionLLMNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "cache_filename": ("STRING", {"multiline": False, "default": ".openrouter_api.cache"}),
                "model_select_mode": (["manual", "auto_by_filter"],),
                "model_id": ("STRING", {"multiline": False, "default": "nvidia/nemotron-nano-12b-v2-vl:free"}),
                "model_tier_filter": (["all", "free", "paid"],),
                "mode": (["brief", "detailed", "prompt_fix", "custom"],),
                "custom_instruction": ("STRING", {"multiline": True, "default": ""}),
                "system_prompt": ("STRING", {"multiline": True, "default": ""}),
                "temperature": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 2.0, "step": 0.01}),
                "top_p": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "max_tokens": ("INT", {"default": 512, "min": 1, "max": 8192, "step": 1}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("response_text", "resolved_model", "available_models", "raw_json")
    FUNCTION = "run_vision_llm"
    CATEGORY = "OpenRouter"

    def run_vision_llm(
        self,
        image: Any,
        cache_filename: str,
        model_select_mode: str,
        model_id: str,
        model_tier_filter: str,
        mode: str,
        custom_instruction: str,
        system_prompt: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ):
        try:
            api_key = load_api_key(_as_string(cache_filename))
            resolved_model, models_list = choose_model(
                api_key=api_key,
                manual_model=_as_string(model_id),
                select_mode=_as_string(model_select_mode),
                tier_filter=_as_string(model_tier_filter),
                modality="vision",
            )

            image_b64 = _first_image_to_base64_png(image)
            user_instruction = _vision_instruction(_as_string(mode), _as_string(custom_instruction))

            messages = []
            sp = _as_string(system_prompt).strip()
            if sp:
                messages.append({"role": "system", "content": sp})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_instruction},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                    ],
                }
            )

            payload = {
                "model": resolved_model,
                "messages": messages,
                "temperature": float(temperature),
                "top_p": float(top_p),
                "max_tokens": int(max_tokens),
            }
            result = chat_completion(api_key, payload)
            return (result.text, result.model, models_list, result.raw_json)
        except (CacheError, OpenRouterError, ValueError) as exc:
            err = f"ERROR: {exc}"
            return (err, "", "", json.dumps({"error": err}, ensure_ascii=False))


NODE_CLASS_MAPPINGS = {
    "OpenRouterInitApiNode": OpenRouterInitApiNode,
    "OpenRouterTextLLMNode": OpenRouterTextLLMNode,
    "OpenRouterVisionLLMNode": OpenRouterVisionLLMNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OpenRouterInitApiNode": "OpenRouter API Init",
    "OpenRouterTextLLMNode": "OpenRouter Text LLM",
    "OpenRouterVisionLLMNode": "OpenRouter Vision LLM",
}
