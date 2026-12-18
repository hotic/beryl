"""Setuptools build shim to install beryl_trtllm_autoload.pth into site-packages root."""

from __future__ import annotations

from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

_PTH_NAME = "beryl_trtllm_autoload.pth"


class _BuildPyWithPth(_build_py):
    def run(self) -> None:
        super().run()
        src = Path(__file__).resolve().parent / _PTH_NAME
        if src.is_file():
            dst = Path(self.build_lib) / _PTH_NAME
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    def get_outputs(self, include_bytecode: bool = True) -> list[str]:
        outputs = list(super().get_outputs(include_bytecode=include_bytecode))
        src = Path(__file__).resolve().parent / _PTH_NAME
        if src.is_file():
            dst = str(Path(self.build_lib) / _PTH_NAME)
            if dst not in outputs:
                outputs.append(dst)
        return outputs


setup(cmdclass={"build_py": _BuildPyWithPth})
