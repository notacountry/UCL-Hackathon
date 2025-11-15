from typing import Dict, List

AI_PROVIDERS: Dict[str, List[str]] = {
    "holistic_bedrock": [
        "claude-3-5-sonnet",
        "claude-3-5-haiku",
        "claude-3-opus",
        "claude-3-sonnet",
        "claude-3-haiku",
        "llama3-2-90b",
        "llama3-2-11b",
        "llama3-2-3b",
        "nova-pro",
        "nova-lite",
    ],
    "openai": [
        "gpt-5-nano",
        "gpt-5-mini",
        "gpt-5",
    ],
    "ollama": [
        "gpt-oss",
        "llama3.1:8b",
        "qwen2.5:7b",
        "qwen3",
    ],
    "open_weight_examples": [
        "gpt-oss",
        "llama3.1:8b",
    ],
}


def available_providers() -> List[str]:
    """Return provider keys available in the mapping."""
    return list(AI_PROVIDERS.keys())


def get_models(provider: str) -> List[str]:
    """Return model list for a provider key. Raises KeyError if not found."""
    return AI_PROVIDERS[provider]


def default_model_for(provider: str) -> str:
    """Return a sensible default model name for a provider."""
    models = get_models(provider)
    return models[0] if models else ""