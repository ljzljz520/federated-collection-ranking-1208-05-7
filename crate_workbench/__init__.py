"""按货照编箱工作台（crate_workbench）。

巡展场景：到站货照导入 -> 封签照模型更新（集中 vs 两馆分片等价）->
模型认货号分组装箱 -> 低置信强制人工复核 -> 落签箱单不可变、勘误另开补正。

公开入口：

* :class:`CrateWorkbench` 工作台服务（导入/回执幂等/版本更新/核验/封箱/补正）；
* :func:`build_world` 确定性验收世界；
* :func:`equivalence_report` / :func:`calibration_sealing_report` /
  :func:`performance_report` / :func:`run_all_acceptance` 验收场景；
* :func:`create_app` FastAPI 工作台。
"""
from __future__ import annotations

__version__ = "1.0.0"

from .manifest import (
    CorrectionOrder,
    CrateManifest,
    ManifestRegistry,
    ManifestSealedError,
    recompute_signable_manifest,
)
from .model import (
    REVIEW_THRESHOLD,
    FrozenModel,
    PhotoModel,
    standalone_predict,
)
from .photos import CrateWorld, Photo, Receipt, build_world
from .packing import PackingPlan, SlotVerdict, build_packing_plan
from .service import CrateWorkbench
from .update import ShardResult, centralized_update, sharded_update, build_base_model

__all__ = [
    "__version__",
    "CrateWorkbench",
    "CrateWorld",
    "Photo",
    "Receipt",
    "build_world",
    "PhotoModel",
    "FrozenModel",
    "REVIEW_THRESHOLD",
    "standalone_predict",
    "centralized_update",
    "sharded_update",
    "ShardResult",
    "build_base_model",
    "PackingPlan",
    "SlotVerdict",
    "build_packing_plan",
    "CrateManifest",
    "CorrectionOrder",
    "ManifestRegistry",
    "ManifestSealedError",
    "recompute_signable_manifest",
    "create_app",
    "equivalence_report",
    "calibration_sealing_report",
    "performance_report",
    "run_all_acceptance",
]


def create_app(service: "CrateWorkbench | None" = None):
    from .api import create_app as _create_app

    return _create_app(service)


def equivalence_report(**kwargs):
    from .acceptance import equivalence_report as _f

    return _f(**kwargs)


def calibration_sealing_report(**kwargs):
    from .acceptance import calibration_sealing_report as _f

    return _f(**kwargs)


def performance_report(**kwargs):
    from .acceptance import performance_report as _f

    return _f(**kwargs)


def run_all_acceptance(artifact_dir=None):
    from .acceptance import run_all as _run

    return _run(artifact_dir=artifact_dir)
