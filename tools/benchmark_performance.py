"""Benchmark the five paper inference paths in separate CUDA processes."""
from __future__ import annotations

import sys
import types
from importlib import import_module
from pathlib import Path

if __package__ in (None, ""):
    name = "_reca_benchmark"
    package = types.ModuleType(name)
    package.__path__ = [str(Path(__file__).resolve().parents[1])]
    sys.modules[name] = package
    main = import_module(f"{name}.utils.performance_benchmark").main
else:
    from ..utils.performance_benchmark import main

if __name__ == "__main__":
    raise SystemExit(main())
