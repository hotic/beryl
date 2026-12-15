#!/usr/bin/env bash
# Helper to launch Ollama (or install a Linux systemd drop-in) with Beryl zero-fork ggml preloading.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  ollama-beryl.sh serve --lib /path/to/libberyl_llama_preload.so [--bga /path/to/model.bga | --map SPEC]
  ollama-beryl.sh install-systemd --lib /path/to/libberyl_llama_preload.so [--bga /path/to/model.bga | --map SPEC]

Examples:
  # Foreground Ollama server with one sidecar (auto-matches model geometry):
  ./ollama-beryl.sh serve \
      --lib /opt/beryl/libberyl_llama_preload.so \
      --bga /opt/sidecars/qwen3-35b-bga3.bga

  # Linux systemd drop-in for /etc/systemd/system/ollama.service.d/beryl.conf:
  sudo ./ollama-beryl.sh install-systemd \
      --lib /opt/beryl/libberyl_llama_preload.so \
      --map "/opt/sidecars/qwen3-35b.bga,/opt/sidecars/nemotron-74b.bga"
EOF
    exit 1
}

CMD="${1:-}"
shift || true

LIB_PATH=""
BGA_PATH=""
BGA_MAP=""
HOT_RELOAD="0"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --lib) LIB_PATH="$2"; shift 2 ;;
        --bga) BGA_PATH="$2"; shift 2 ;;
        --map) BGA_MAP="$2"; shift 2 ;;
        --hot-reload) HOT_RELOAD="1"; shift 1 ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1" >&2; usage ;;
    esac
done

[[ -n "$CMD" && -n "$LIB_PATH" ]] || usage
[[ -f "$LIB_PATH" ]] || { echo "Error: preload library not found: $LIB_PATH" >&2; exit 1; }
[[ -n "$BGA_PATH" || -n "$BGA_MAP" ]] || { echo "Error: provide --bga or --map" >&2; exit 1; }

OS="$(uname -s)"

case "$CMD" in
    serve)
        export BERYL_BGA_HOT_RELOAD="$HOT_RELOAD"
        [[ -n "$BGA_PATH" ]] && export BERYL_BGA_PATH="$BGA_PATH"
        [[ -n "$BGA_MAP" ]] && export BERYL_BGA_MAP="$BGA_MAP"
        if [[ "$OS" == "Darwin" ]]; then
            export DYLD_INSERT_LIBRARIES="$LIB_PATH"
            export DYLD_FORCE_FLAT_NAMESPACE=1
        else
            export LD_PRELOAD="$LIB_PATH"
        fi
        exec ollama serve
        ;;
    install-systemd)
        [[ "$OS" == "Linux" ]] || { echo "install-systemd is only supported on Linux" >&2; exit 1; }
        DROPIN_DIR="/etc/systemd/system/ollama.service.d"
        DROPIN_FILE="$DROPIN_DIR/beryl.conf"
        mkdir -p "$DROPIN_DIR"
        {
            echo "[Service]"
            echo "Environment=\"LD_PRELOAD=${LIB_PATH}\""
            [[ -n "$BGA_PATH" ]] && echo "Environment=\"BERYL_BGA_PATH=${BGA_PATH}\""
            [[ -n "$BGA_MAP" ]] && echo "Environment=\"BERYL_BGA_MAP=${BGA_MAP}\""
            [[ "$HOT_RELOAD" == "1" ]] && echo "Environment=\"BERYL_BGA_HOT_RELOAD=1\""
        } > "$DROPIN_FILE"
        echo "Wrote $DROPIN_FILE"
        echo "Reload and restart Ollama with:"
        echo "  sudo systemctl daemon-reload && sudo systemctl restart ollama"
        ;;
    *)
        usage
        ;;
esac
