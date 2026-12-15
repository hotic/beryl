"""Zero-fork out-of-tree vLLM plugin for Beryl BGA v1-v3 conditional steering."""

from beryl_vllm.plugin import (
    CACHE_SALT_GATE0,
    CACHE_SALT_GATE1,
    attach_beryl_to_model,
    build_vllm_token_gates,
    discover_decoder_layers,
    env_bga_path,
    env_default_gate,
    env_per_request,
    get_or_create_sidecar,
    register,
)

__all__ = [
    "CACHE_SALT_GATE0",
    "CACHE_SALT_GATE1",
    "attach_beryl_to_model",
    "build_vllm_token_gates",
    "discover_decoder_layers",
    "env_bga_path",
    "env_default_gate",
    "env_per_request",
    "get_or_create_sidecar",
    "register",
]
