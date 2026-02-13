# ComfyUI OpenRouter Connector Node

Custom nodes for ComfyUI to work with OpenRouter:

- `OpenRouter API Init`: saves API key into encrypted local cache file.
- `OpenRouter Text LLM`: text-only chat completion node with manual model or auto-select by filter (`all/free/paid`).
- `OpenRouter Vision LLM`: multimodal node for image + instruction with modes: `brief`, `detailed`, `prompt_fix`, `custom`.

## Install

1. Put this folder into `ComfyUI/custom_nodes/`.
2. Restart ComfyUI.
3. In ComfyUI, add node `OpenRouter API Init` and save your key.

## API key cache

- Default cache file: `.openrouter_api.cache` in this node folder.
- On Windows: key is encrypted with DPAPI (bound to current OS/user context).
- On non-Windows: encrypted with local fallback key file `.openrouter_fallback.key`.

## Notes

- `available_models` output returns up to first 200 model IDs for the selected filter.
- `auto_by_filter` selects the first model from filtered list returned by OpenRouter API.
- For manual mode, set `model_id` explicitly (e.g. `openai/gpt-4o-mini`).
