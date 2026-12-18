"""Setuptools build hook installing top-level `beryl_mlx_autoload.pth` into site-packages."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.editable_wheel import editable_wheel as _editable_wheel
except Exception:  # pragma: no cover - fallback for older setuptools
    _editable_wheel = None

_PTH_NAME = "beryl_mlx_autoload.pth"
_PTH_CONTENT = (
    'import os; (os.environ.get("BERYL_BGA_PATH") or os.environ.get("BERYL_BGA_MAP") '
    'or os.environ.get("BERYL_PER_REQUEST", "").strip().lower() in ("1", "true", "yes", "on") '
    'or (os.environ.get("BERYL_MODE", "").strip().lower() not in ("", "0", "false", "off", "disabled", "none"))) '
    'and __import__("beryl_mlx.omlx_integration", fromlist=["bootstrap_from_env"]).bootstrap_from_env()\n'
)


def _ensure_pth_source() -> Path:
    src = Path(__file__).resolve().parent / _PTH_NAME
    if not src.is_file():
        src.write_text(_PTH_CONTENT, encoding="utf-8")
    return src


def _copy_pth_into(target_dir: str | Path) -> Path:
    dst = Path(target_dir) / _PTH_NAME
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_ensure_pth_source(), dst)
    return dst


class build_py(_build_py):
    """Copy top-level `.pth` autoloader into `build_lib` so wheels install it into site-packages."""

    def run(self) -> None:
        super().run()
        _copy_pth_into(self.build_lib)

    def get_outputs(self, include_bytecode: int = 1) -> list[str]:
        outputs = list(super().get_outputs(include_bytecode=include_bytecode))
        dst = os.path.join(self.build_lib, _PTH_NAME)
        if dst not in outputs:
            outputs.append(dst)
        return outputs

    def get_output_mapping(self) -> dict[str, str]:
        mapping = dict(super().get_output_mapping())
        mapping[os.path.join(self.build_lib, _PTH_NAME)] = str(_ensure_pth_source())
        return mapping


cmdclass: dict[str, type] = {"build_py": build_py}

if _editable_wheel is not None:

    class editable_wheel(_editable_wheel):
        """Also include `beryl_mlx_autoload.pth` at site-packages top level in editable installs."""

        def _run_build_commands(self, dist_name, unpacked_wheel, build_lib, tmp_dir):
            files, mapping = super()._run_build_commands(dist_name, unpacked_wheel, build_lib, tmp_dir)
            _copy_pth_into(unpacked_wheel)
            return files, mapping

    cmdclass["editable_wheel"] = editable_wheel


setup(cmdclass=cmdclass)
