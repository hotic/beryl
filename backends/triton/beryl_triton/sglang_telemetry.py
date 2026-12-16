"""Optional Unix-socket telemetry listener and prefill activation capture for SGLang."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import threading
from typing import Any

import torch

from beryl_triton.sglang_protocol import env_capture_dir, env_telemetry_sock


def maybe_capture_last_token(
    state: dict[str, Any],
    hidden_states: torch.Tensor,
    site: int,
    forward_batch: Any,
) -> None:
    """Capture last prefill token hidden state per site when BERYL_CAPTURE_DIR is set."""
    if not env_capture_dir():
        return
    if hidden_states.ndim < 2 or hidden_states.shape[0] == 0:
        return
    if hidden_states.is_cuda and torch.cuda.is_current_stream_capturing():
        return
    fwd_mode = getattr(forward_batch, "forward_mode", None)
    if fwd_mode is None or not hasattr(fwd_mode, "is_extend") or not fwd_mode.is_extend():
        return
    state["capture_buf"][int(site)] = hidden_states[-1].detach().to(torch.float32).cpu().numpy()


def start_telemetry_server_once(state: dict[str, Any]) -> None:
    """Start an optional Unix-socket telemetry listener inside the model worker process."""
    sock_path = env_telemetry_sock()
    if not sock_path or state["telemetry_started"]:
        return
    state["telemetry_started"] = True

    def _serve() -> None:
        p = Path(sock_path)
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            srv.bind(sock_path)
            srv.listen(8)
        except OSError as exc:
            print(f"[beryl-sglang] telemetry socket bind failed ({sock_path}): {exc}", flush=True)
            return
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            with conn:
                try:
                    raw = conn.recv(512).decode("utf-8", errors="replace").strip()
                    cmd = raw.upper()
                    if cmd == "RESET":
                        for sc in list(state["sidecars"].values()):
                            sc.reset_telemetry()
                        state["capture_buf"].clear()
                        resp: dict[str, Any] = {"ok": True}
                    elif cmd.startswith("CAPTURE_SAVE "):
                        import numpy as np

                        out_name = raw.split(" ", 1)[1].strip()
                        cap_dir = env_capture_dir()
                        if not cap_dir:
                            resp = {"ok": False, "error": "BERYL_CAPTURE_DIR not set"}
                        else:
                            buf = state["capture_buf"]
                            if not buf:
                                resp = {"ok": False, "error": "capture buffer empty"}
                            else:
                                max_site = max(buf.keys()) + 1
                                dim = next(iter(buf.values())).shape[0]
                                arr = np.zeros((max_site, dim), dtype=np.float32)
                                for s_idx, vec in buf.items():
                                    arr[s_idx] = vec
                                out_p = Path(cap_dir) / out_name
                                out_p.parent.mkdir(parents=True, exist_ok=True)
                                np.save(out_p, arr)
                                n_cap = len(buf)
                                buf.clear()
                                resp = {
                                    "ok": True,
                                    "path": str(out_p),
                                    "shape": list(arr.shape),
                                    "sites": n_cap,
                                }
                    else:
                        snap = {k: sc.get_telemetry() for k, sc in list(state["sidecars"].items())}
                        resp = {"ok": True, "devices": snap}
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                except Exception as exc:
                    try:
                        conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
                    except OSError:
                        pass

    t = threading.Thread(target=_serve, name="beryl-telemetry", daemon=True)
    t.start()
