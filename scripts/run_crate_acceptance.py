#!/usr/bin/env python3
"""巡展按货照编箱工作台：一键验收入口。

依次执行：
  1. 分片更新 vs 集中更新等价性（容差 0.0003 + 名单完全一致 + 冻结独推）；
  2. 两件错封签先后校准 / 旧模型货号晚交拒收 / 封箱前后两时点 / 补正单；
  3. 80 站 15 万事件 4 核按实物重算箱单（预算 2500ms）。

产物写入仓库根目录 ``acceptance_artifacts/``，任一检查失败则退出码 1。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from crate_workbench import run_all_acceptance  # noqa: E402

OUT = ROOT / "acceptance_artifacts"


def _print_checks(title: str, checks: dict) -> bool:
    print(f"== {title} ==")
    ok = True
    for name, passed in checks.items():
        flag = "通过" if passed else "失败"
        print(f"  [{flag}] {name}")
        ok = ok and bool(passed)
    return ok


def main() -> int:
    print(f"巡展按货照编箱工作台验收（产物目录：{OUT}）\n")
    result = run_all_acceptance(OUT)
    eq = result["equivalence"]
    cal = result["calibration"]
    perf = result["performance"]

    ok = True
    ok &= _print_checks("验收一：两馆分片更新 vs 集中更新", eq["checks"])
    print(
        f"  每件实物置信度最大差 = {eq['max_item_confidence_err']:.3e} "
        f"（容差 {eq['tolerance']:.0e}）；照片级预测不一致数 = "
        f"{eq['photo_prediction_mismatches']}；原型逐位相等 = {eq['prototypes_bitwise_equal']}"
    )
    print(f"  待复核池（两路径一致）= {eq['review_pool_central']}")
    print(f"  可直接封箱货号数 = {eq['sealable_count_central']}")
    print(f"  分片批次 = {eq['routing']['batch_sizes']}；单图尾批 = "
          f"{eq['routing']['singleton_tail_photo_id']}")
    print()

    ok &= _print_checks("验收二：错封签先后校准 + 版本守卫 + 封箱两时点 + 补正", cal["checks"])
    for c in cal["calibrations"]:
        print(f"  校准#{c['sequence']} {c['victim_item_id']} -> v{c['to_version']}，"
              f"实质变化货号 {c['materially_changed_items']}，"
              f"作废回执 {c['voided_wrong_receipt_ids']}")
    stale = cal["stale_submission"]
    print(f"  晚交进程 v{stale['submitted_model_version']} 货号在 v{stale['latest_model_version']} "
          f"下被拒收：accepted={stale['accepted']}（{stale['reason']}）")
    print(f"  封箱前待核 = {cal['timepoint_pre_seal']['review_pool']}；"
          f"误装 = {[m['slot_item_id'] + '->' + m['recognized_id'] for m in cal['timepoint_pre_seal']['mispacks']]}")
    print(f"  封箱后：已落签 {cal['timepoint_post_seal']['counts']['crates_sealed']} 箱 / "
          f"{cal['timepoint_post_seal']['counts']['sealed_items']} 件；补正单 "
          f"{len(cal['corrections'])} 张；子进程冻结独推 = "
          f"{(cal.get('subprocess_standalone') or {}).get('standalone_pred_matches_live_v3')}")
    print()

    ok &= _print_checks("验收三：80 站 / 150000 事件 / 4 核重算可签发箱单", perf["checks"])
    print(
        f"  三次耗时 ms = {perf['elapsed_ms_runs']}；最大 = {perf['elapsed_ms_max']:.1f}ms "
        f"（预算 {perf['config']['limit_ms']:.0f}ms）；核验阶段最大 = "
        f"{max(perf['verify_ms_runs']):.1f}ms；CPU 亲和 = {perf['config']['cpu_affinity_pinned']}"
    )
    ms = perf["manifest_summary"]
    print(f"  箱单 {ms['manifest_id']}：当前在箱 {ms['boxed_items']} 件，"
          f"其中通过核验 {ms['verified_boxed_items']} 件，待复核池 {ms['review_pool_size']} 件，"
          f"{ms['crates_with_items']} 个箱均有实物记录")
    print()

    all_passed = result["summary"]["all_passed"] and ok
    print(f"报告已写入 {OUT}")
    print(f"\n总判定：{'全部通过' if all_passed else '存在失败项'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
