"""Zero-fork Apple Silicon MLX backend for Beryl (mlx-lm, mlx-vlm, and oMLX)."""

from .bop_sidecar import MLXOverthinkSidecar
from .hooks import (
    attach_mlx_model,
    auto_attach_loaded_model,
    detach_mlx_model,
    find_decoder_layers,
    install_mlx_hooks,
    parse_bga_map,
    resolve_sidecar_for_model,
)
from .kernel import apply_site, apply_site_metal, apply_site_pure_mlx
from .lowrank import (
    MLXLowRankSidecar,
    apply_lowrank_silu_metal,
    apply_lowrank_silu_pure,
    apply_ortho_rot_metal,
    apply_ortho_rot_pure,
)
from .omlx_integration import (
    BerylOMLXMiddleware,
    bootstrap_from_env,
    install_omlx_hooks,
)
from .sidecar import (
    MLXBgaSidecar,
    get_batch_row_in_think,
    get_request_gate,
    reset_batch_row_gates,
    reset_batch_row_in_think,
    reset_request_gate,
    reset_request_in_think,
    reset_request_prefill_tail_tokens,
    set_batch_row_gates,
    set_batch_row_in_think,
    set_request_gate,
    set_request_in_think,
    set_request_prefill_tail_tokens,
)

__all__ = [
    "BerylOMLXMiddleware",
    "MLXBgaSidecar",
    "MLXLowRankSidecar",
    "MLXOverthinkSidecar",
    "apply_lowrank_silu_metal",
    "apply_lowrank_silu_pure",
    "apply_ortho_rot_metal",
    "apply_ortho_rot_pure",
    "apply_site",
    "apply_site_metal",
    "apply_site_pure_mlx",
    "attach_mlx_model",
    "auto_attach_loaded_model",
    "bootstrap_from_env",
    "detach_mlx_model",
    "find_decoder_layers",
    "get_batch_row_in_think",
    "get_request_gate",
    "install_mlx_hooks",
    "install_omlx_hooks",
    "parse_bga_map",
    "reset_batch_row_gates",
    "reset_batch_row_in_think",
    "reset_request_gate",
    "reset_request_in_think",
    "reset_request_prefill_tail_tokens",
    "resolve_sidecar_for_model",
    "set_batch_row_gates",
    "set_batch_row_in_think",
    "set_request_gate",
    "set_request_in_think",
    "set_request_prefill_tail_tokens",
]
