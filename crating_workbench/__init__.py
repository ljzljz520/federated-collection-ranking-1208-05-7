"""兼容性别名包：工作台的全部实现位于 :mod:`crate_workbench`。

外部验收/集成脚本若按业务叫法导入本包，公开 API 与各子模块都会原样可用，
例如 ``from crating_workbench.api import create_app``、
``crating_workbench.equivalence_report()``。
"""
from __future__ import annotations

import sys as _sys

import crate_workbench as _cw
from crate_workbench import *  # noqa: F401,F403

for _sub in (
    "model",
    "photos",
    "update",
    "ledger",
    "packing",
    "manifest",
    "service",
    "acceptance",
    "api",
):
    _mod = __import__(f"crate_workbench.{_sub}", fromlist=[_sub])
    _sys.modules[f"{__name__}.{_sub}"] = _mod

__version__ = _cw.__version__
