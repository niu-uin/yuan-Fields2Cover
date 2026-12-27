#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算法级基准评测 (benchmark)
==========================
本脚本是数据集级批量评测的唯一命令行入口(webapp 是交互式单地块/批量可视化
工具, run_my_fields.py 仅作为共享函数模块被复用)。

解决的问题: 单地块指标只能回答"这块地规划得好不好", 无法回答
"这个算法整体好不好"。本脚本:

1. 在一批地块上批量运行覆盖规划(route 规划一次, 再基于该 route 规划 path);
2. 每个地块记录一行: 几何形态描述 + 单地块评价指标 + 是否成功 + 规划耗时;
3. 汇总为算法级统计: 成功率、分布(中位数/P05/P95)、面积加权均值、
   按复杂度/面积分层的中位数、达标率、最差地块;
4. 支持 --compare 对两次基准结果做逐地块配对比较(赢/输/持平、
   中位差、符号检验 p 值), 用于算法 A/B 或参数敏感性分析。

用法
----
# 跑一个数据集(默认 data/实验地块数据 下的全部地块, 递归包含各分类子目录)
python3 benchmark.py

# 只跑有障碍物 / 无障碍物 分类
python3 benchmark.py --dataset 实验地块数据/有障碍物
python3 benchmark.py --dataset 实验地块数据/无障碍物

# 只跑指定地块
python3 benchmark.py --fields 00015,00038

# 固定作业角度作为基线(不搜索最佳角度)
python3 benchmark.py --sg-alg given --sg-angle 0 --tag baseline_fixed0

# 换转弯算法
python3 benchmark.py --pp-alg reeds_shepp --tag rs

# 对比两次结果(字段名以 CSV 为准; 只比较两边都成功的地块)
python3 benchmark.py --compare \
    my_results/benchmark/baseline_fixed0_xxx/benchmark_rows.csv \
    my_results/benchmark/rs_xxx/benchmark_rows.csv

指标方向约定: 覆盖率越高越好; 重叠率/非作业占比/路径长度指数/
转弯次数/单位面积时间/规划耗时越低越好。

路径长度指数 = 路径总长度 / (参考作业区面积 / 机具幅宽)
  1.0 表示作业段刚好铺满作业区, 没有绕行; 越大说明作业带角度/地头
  造成的额外行程越多。它是跨地块可比的绝对效率指标。
"""

import argparse
import csv
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

# 确保 venv 也能找到 fields2cover
_SITE = "/usr/lib/python3/dist-packages"
if os.path.exists(os.path.join(_SITE, "fields2cover.py")):
    sys.path.insert(0, _SITE)

import fields2cover as f2c

from field_analysis import resolve_headland_width
from planner_core import (
    PP_TURN_CHOICES,
    ROUTE_ALG_CHOICES,
    SG_OBJ_CHOICES,
    build_robot as build_core_robot,
    plan_core,
)
from run_my_fields import csv_to_field

TUTORIALS_DIR = Path(__file__).resolve().parent
DATA_ROOT = TUTORIALS_DIR.parent.parent / "data"

# 指标: (字段名, 中文名, 方向 up/down, 格式 pct/num/int)
METRIC_SPECS = [
    ("coverage_rate", "覆盖率", "up", "pct"),
    ("coverage_work", "覆盖率(作业区)", "up", "pct"),
    ("coverage_field", "覆盖率(全地块)", "up", "pct"),
    ("headland_coverage", "地头覆盖率", "up", "pct"),
    ("overlap_rate", "重叠率(占覆盖)", "down", "pct"),
    ("overlap_of_field_rate", "重叠率(占作业区)", "down", "pct"),
    ("nonwork_ratio", "非作业行程占比", "down", "pct"),
    ("path_length_index", "路径长度指数", "down", "num"),
    ("n_turns", "转弯次数", "down", "int"),
    ("turns_per_ha", "每公顷转弯", "down", "num"),
    ("time_per_ha_h", "单位面积时间(h/ha)", "down", "num"),
    ("planning_time_s", "规划耗时(s)", "down", "num"),
]
METRIC_KEYS = [m[0] for m in METRIC_SPECS]
METRIC_BY_KEY = {m[0]: m for m in METRIC_SPECS}

# 达标阈值(可按实际作业要求修改)
THRESHOLDS = {
    "coverage_rate": (">=", 0.99),
    "coverage_field": (">=", 0.99),
    "overlap_rate": ("<=", 0.01),
    "nonwork_ratio": ("<=", 0.10),
    "planning_time_s": ("<=", 60.0),
}

SG_ALGS = ("brute", "given")

OUT_COLUMNS = [
    "fid", "dataset", "headland_width_m", "area_ha", "complex",
    "fill_ratio", "holes", "thin_loss", "mid_parts", "main_parts",
    "main_ratio", "success", "error",
    "coverage_rate", "coverage_work", "coverage_field",
    "headland_coverage",
    "overlap_rate", "overlap_of_field_rate",
    "nonwork_ratio", "n_turns", "turns_per_ha",
    "n_swaths", "route_length_m", "path_length_m",
    "work_length_m", "nonwork_length_m", "total_length_m",
    "path_length_index", "time_per_ha_h", "work_time_per_ha_h",
    "total_time_s", "planning_time_s",
]


class FieldTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise FieldTimeout("超过单地块耗时上限")


# ---------------------------------------------------------------------------
# 数据集 / 单地块运行
# ---------------------------------------------------------------------------
def find_fields(dataset, fields=None):
    """在 data/<dataset> 下递归查找 <field>/<field>bdypt.csv 地块。

    同时支持 <dataset>/<field>/... 和 <dataset>/<分类>/<field>/...
    (如 实验地块数据/无障碍物、实验地块数据/有障碍物) 两种结构。
    """
    base = DATA_ROOT / dataset
    if not base.exists():
        raise SystemExit(f"数据集不存在: {base}")
    wanted = None if not fields else {f.strip() for f in fields.split(",")}
    out = []
    for p in sorted(base.rglob("*bdypt.csv")):
        fid = p.parent.name
        if p.name != f"{fid}bdypt.csv":
            continue
        if wanted is None or fid in wanted:
            out.append((fid, p))
    if wanted:
        found = {fid for fid, _ in out}
        missing = wanted - found
        if missing:
            print(f"警告: 未找到地块 {sorted(missing)}", file=sys.stderr)
    return out


def build_robot(args):
    return build_core_robot(
        args.robot_width, args.cov_width, args.min_radius,
        args.max_diff_curv, args.cruise_vel, args.turn_vel)


def headland_plan(args, robot):
    """按统一规则(resolve_headland_width)计算地头圈数与实际宽度。"""
    try:
        return resolve_headland_width(
            args.headland_width, robot.getCovWidth(),
            robot.getMinTurningRadius())
    except ValueError as exc:
        raise SystemExit(str(exc))


def run_one(fid, csv_path, dataset, robot, params, timeout,
            headland_width=None):
    """运行一个地块, 返回一行结果 dict; 异常/超时记为失败而不中断基准。"""
    row = {k: None for k in OUT_COLUMNS}
    row.update(fid=fid, dataset=dataset, headland_width_m=headland_width,
               success=0, error="", complex=0)
    old_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(int(timeout))
    try:
        field = csv_to_field(str(csv_path))
        u = field.clone()
        f2c.Transform.transformToUTM(u)
        cells = u.getCellsAbsPosition()

        core = plan_core(robot, cells, params)
        analysis = core["analysis"]
        metrics = core["metrics"]
        headland = core["headland"]

        area_ha = analysis["area_ha"]
        work_area = metrics["field_area_m2"]
        min_len = (work_area / robot.getCovWidth()
                   if robot.getCovWidth() > 0.0 else 0.0)
        total_len = metrics["total_length_m"]

        row.update({
            "headland_width_m": headland["actual_m"],
            "area_ha": area_ha,
            "complex": int(analysis["complex"]),
            "fill_ratio": analysis["fill_ratio"],
            "holes": analysis["holes"],
            "thin_loss": analysis["thin_loss"],
            "mid_parts": analysis["mid_parts"],
            "main_parts": analysis["main_parts"],
            "main_ratio": analysis["main_ratio"],
            "turns_per_ha": metrics["n_turns"] / area_ha if area_ha > 0 else 0.0,
            "path_length_index": total_len / min_len if min_len > 0 else 0.0,
            "n_swaths": int(core["n_swaths"]),
            "route_length_m": round(core["route_len"], 1),
            "path_length_m": round(core["path_len"], 1),
            "success": 1,
        })
        for key in ("coverage_rate", "coverage_work", "coverage_field",
                    "headland_coverage", "overlap_rate",
                    "overlap_of_field_rate", "nonwork_ratio", "n_turns",
                    "work_length_m", "nonwork_length_m", "total_length_m",
                    "time_per_ha_h", "work_time_per_ha_h", "total_time_s",
                    "planning_time_s"):
            row[key] = metrics[key]
        for key in ("coverage_rate", "coverage_work", "coverage_field",
                    "headland_coverage"):
            row[key] = round(metrics[key], 4)
    except FieldTimeout:
        row["error"] = f"超时 > {timeout}s"
    except Exception as exc:  # noqa: BLE001 - 基准需要记录任何失败
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
    return row


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------
def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def quantile(values, q):
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def describe(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0}
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    return {
        "n": len(vals), "mean": mean, "median": quantile(vals, 0.5),
        "std": math.sqrt(var), "p05": quantile(vals, 0.05),
        "p25": quantile(vals, 0.25), "p75": quantile(vals, 0.75),
        "p95": quantile(vals, 0.95), "min": min(vals), "max": max(vals),
    }


def weighted_mean(values, weights):
    pairs = [(v, w) for v, w in zip(values, weights)
             if v is not None and w is not None and w > 0.0]
    if not pairs:
        return None
    return sum(v * w for v, w in pairs) / sum(w for _, w in pairs)


def fmt(value, kind):
    if value is None:
        return "--"
    if kind == "pct":
        return f"{value * 100:.2f}%"
    if kind == "int":
        return f"{value:.0f}"
    return f"{value:.3f}"


def summarize(rows):
    ok = [r for r in rows if int(r["success"]) == 1]
    n = len(rows)
    print()
    print("=" * 78)
    print(f"基准汇总  成功 {len(ok)}/{n} ({len(ok) / n * 100:.1f}%)" if n else "无数据")
    print("=" * 78)
    if not ok:
        for r in rows:
            print(f"  失败 {r['fid']}: {r['error']}")
        return

    header = (f"{'指标':<22}{'中位数':>10}{'P05':>10}{'P95':>10}"
              f"{'面积加权':>10}{'最差':>10}")
    print(header)
    print("-" * len(header))
    for key, label, direction, kind in METRIC_SPECS:
        vals = [_num(r.get(key)) for r in ok]
        st = describe(vals)
        if not st["n"]:
            continue
        wm = weighted_mean(vals, [_num(r.get("area_ha")) for r in ok])
        worst = st["min"] if direction == "up" else st["max"]
        print(f"{label:<22}{fmt(st['median'], kind):>10}"
              f"{fmt(st['p05'], kind):>10}{fmt(st['p95'], kind):>10}"
              f"{fmt(wm, kind):>10}{fmt(worst, kind):>10}")

    # 达标率
    print("\n达标率(阈值见 benchmark.py 中 THRESHOLDS):")
    all_pass = 0
    for key, (op, thr) in THRESHOLDS.items():
        _, label, _, kind = METRIC_BY_KEY[key]
        passed = sum(1 for r in ok
                     if _num(r.get(key)) is not None
                     and ((_num(r[key]) >= thr) if op == ">="
                          else (_num(r[key]) <= thr)))
        spec = "≥" if op == ">=" else "≤"
        print(f"  {label:<22}{spec} {fmt(thr, kind):<8}"
              f"{passed}/{len(ok)} ({passed / len(ok) * 100:.1f}%)")
    passed_all = 0
    for r in ok:
        good = True
        for key, (op, thr) in THRESHOLDS.items():
            v = _num(r.get(key))
            if v is None or (v < thr if op == ">=" else v > thr):
                good = False
                break
        passed_all += int(good)
    print(f"  {'全部达标':<22}{'':<12}"
          f"{passed_all}/{len(ok)} ({passed_all / len(ok) * 100:.1f}%)")

    # 分层中位数
    groups = [
        ("简单地块", [r for r in ok if int(r["complex"]) == 0]),
        ("复杂地块", [r for r in ok if int(r["complex"]) == 1]),
        ("面积 <5 ha", [r for r in ok if (_num(r["area_ha"]) or 0) < 5]),
        ("面积 5-20 ha", [r for r in ok
                          if 5 <= (_num(r["area_ha"]) or 0) <= 20]),
        ("面积 >20 ha", [r for r in ok if (_num(r["area_ha"]) or 0) > 20]),
    ]
    strat_keys = ["coverage_rate", "coverage_work", "coverage_field",
                  "headland_coverage", "overlap_rate", "nonwork_ratio",
                  "path_length_index", "planning_time_s"]
    print("\n分层中位数:")
    head = f"{'分组':<14}{'n':>4}" + "".join(
        f"{METRIC_BY_KEY[k][1]:>16}" for k in strat_keys)
    print(head)
    for name, sub in groups:
        if not sub:
            continue
        cells = []
        for key in strat_keys:
            st = describe([_num(r.get(key)) for r in sub])
            cells.append(fmt(st.get("median"), METRIC_BY_KEY[key][3]).rjust(16))
        print(f"{name:<14}{len(sub):>4}" + "".join(cells))

    failed = [r for r in rows if int(r["success"]) != 1]
    if failed:
        print("\n失败地块:")
        for r in failed:
            print(f"  {r['fid']}: {r['error']}")

    worst_cov = min(ok, key=lambda r: _num(r.get("coverage_rate")) or 0.0)
    worst_nonwork = max(ok, key=lambda r: _num(r.get("nonwork_ratio")) or 0.0)
    slowest = max(ok, key=lambda r: _num(r.get("planning_time_s")) or 0.0)
    print("\n最差个案(用于排查, 不是平均水平的代表):")
    print(f"  最低覆盖率      {worst_cov['fid']}: "
          f"{fmt(_num(worst_cov['coverage_rate']), 'pct')}")
    print(f"  最高非作业占比  {worst_nonwork['fid']}: "
          f"{fmt(_num(worst_nonwork['nonwork_ratio']), 'pct')}")
    print(f"  最长规划耗时    {slowest['fid']}: "
          f"{fmt(_num(slowest['planning_time_s']), 'num')} s")


# ---------------------------------------------------------------------------
# 配对比较
# ---------------------------------------------------------------------------
def sign_test_p(wins, losses):
    """双侧符号检验 p 值(不依赖 scipy)。"""
    n = wins + losses
    if n == 0:
        return 1.0
    k = max(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def compare_runs(path_a, path_b, label_a="A", label_b="B"):
    def load(path):
        with open(path, newline="", encoding="utf-8") as f:
            out = {}
            for r in csv.DictReader(f):
                # 不同数据集可能存在同名地块(如 00012 同时出现在第2批数据
                # 和实验地块数据), 必须用 dataset/fid 作为配对 key。
                ds = (r.get("dataset") or "").strip()
                out[f"{ds}/{r['fid']}" if ds else r["fid"]] = r
            return out

    a, b = load(path_a), load(path_b)
    common = sorted(set(a) & set(b))
    pairs = [(key, a[key], b[key]) for key in common
             if int(a[key]["success"]) == 1 and int(b[key]["success"]) == 1]
    if not pairs:
        print("两次结果没有共同成功的地块, 无法配对比较。")
        return

    print("=" * 92)
    print(f"配对比较: {label_a}  vs  {label_b}   "
          f"共同成功地块 {len(pairs)}/{len(common)}")
    print("=" * 92)
    head = (f"{'指标':<22}{'方向':>4}{label_a + '中位数':>12}"
            f"{label_b + '中位数':>12}{'中位差(B-A)':>13}"
            f"{'B好/差/平':>12}{'相对变化':>10}{'p值':>8}")
    print(head)
    print("-" * len(head))
    b_better_metrics = 0
    for key, label, direction, kind in METRIC_SPECS:
        av = [_num(x.get(key)) for _, x, _ in pairs]
        bv = [_num(y.get(key)) for _, _, y in pairs]
        deltas = [(y - x) for x, y in zip(av, bv)
                  if x is not None and y is not None]
        if not deltas:
            continue
        med_a, med_b = quantile(av, 0.5), quantile(bv, 0.5)
        med_delta = quantile(deltas, 0.5)
        if direction == "up":
            wins = sum(1 for d in deltas if d > 1e-12)
            losses = sum(1 for d in deltas if d < -1e-12)
        else:
            wins = sum(1 for d in deltas if d < -1e-12)
            losses = sum(1 for d in deltas if d > 1e-12)
        ties = len(deltas) - wins - losses
        rel = quantile([(y - x) / abs(x) for x, y in zip(av, bv)
                        if x not in (None, 0.0) and y is not None], 0.5)
        p = sign_test_p(wins, losses)
        b_better_metrics += int(med_delta > 0) if direction == "up" \
            else int(med_delta < 0)
        arrow = "↑" if direction == "up" else "↓"
        print(f"{label:<22}{arrow:>4}{fmt(med_a, kind):>12}"
              f"{fmt(med_b, kind):>12}{fmt(med_delta, kind):>13}"
              f"{f'{wins}/{losses}/{ties}':>12}"
              f"{('--' if rel is None else f'{rel * 100:+.1f}%'):>10}"
              f"{p:>8.4f}")
    print(f"\n按中位数判断, {label_b} 在 {b_better_metrics}/{len(METRIC_SPECS)} "
          f"个指标上优于 {label_a}。p<0.05 表示差异不太可能由偶然波动造成。")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def default_tag(args, headland_width):
    parts = [args.sg_alg]
    if args.sg_alg == "given":
        parts.append(f"{args.sg_angle:g}deg")
    parts.append(args.sg_obj)
    parts.append(args.pp_alg)
    parts.append(f"hw{headland_width:g}")
    return "_".join(parts)


def main():
    ap = argparse.ArgumentParser(
        description="Fields2Cover 算法级基准评测",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--dataset", default="实验地块数据",
                    help="data/ 下的数据集目录名")
    ap.add_argument("--fields", default=None,
                    help="只跑这些地块, 逗号分隔; 默认全部")
    ap.add_argument("--tag", default=None, help="本次运行标签(输出目录名)")
    ap.add_argument("--output-dir", default=None,
                    help="结果输出目录; 默认 my_results/benchmark/<tag>_<时间>")
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="单地块规划超时(秒)")
    # 机器人参数
    ap.add_argument("--robot-width", type=float, default=2.0)
    ap.add_argument("--cov-width", type=float, default=6.0)
    ap.add_argument("--min-radius", type=float, default=0.5)
    ap.add_argument("--max-diff-curv", type=float, default=0.2)
    ap.add_argument("--cruise-vel", type=float, default=1.0)
    ap.add_argument("--turn-vel", type=float, default=1.0)
    # 算法参数
    ap.add_argument("--headland-width", type=float, default=None,
                    help="请求地头宽度(米); 未填写默认取 max(幅宽, 最小转弯半径); "
                         "圈数=max(1,ceil(地头宽/幅宽)), 实际地头宽=圈数×幅宽, "
                         "每圈间距=幅宽")
    ap.add_argument("--sg-alg", choices=sorted(SG_ALGS), default="brute")
    ap.add_argument("--sg-angle", type=float, default=0.0,
                    help="--sg-alg given 时的固定作业角度(度)")
    ap.add_argument("--sg-obj", choices=sorted(SG_OBJ_CHOICES),
                    default="n_swath",
                    help="自动角度搜索目标(默认与 webapp 一致)")
    ap.add_argument("--route-alg", choices=ROUTE_ALG_CHOICES,
                    default="boustrophedon",
                    help="覆盖顺序算法(默认与 webapp 一致)")
    ap.add_argument("--pp-alg", choices=PP_TURN_CHOICES,
                    default="reeds_shepp",
                    help="转弯路径算法(默认与 webapp 一致)")
    ap.add_argument("--compare", nargs=2, metavar=("A.csv", "B.csv"),
                    help="不运行规划, 直接配对比较两次基准结果")
    args = ap.parse_args()

    if args.compare:
        compare_runs(args.compare[0], args.compare[1])
        return

    robot = build_robot(args)
    requested_hw, n_rings, headland_width = headland_plan(args, robot)
    params = {
        "headland_width": args.headland_width,
        "swath_angle_mode": "auto" if args.sg_alg == "brute" else "manual",
        "swath_angle": args.sg_angle,
        "sg_obj": args.sg_obj,
        "route_algorithm": args.route_alg,
        "path_turn_type": args.pp_alg,
    }

    tag = args.tag or default_tag(args, requested_hw)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) if args.output_dir else \
        TUTORIALS_DIR / "my_results" / "benchmark" / f"{tag}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    fields = find_fields(args.dataset, args.fields)
    if not fields:
        raise SystemExit(f"未找到地块: {DATA_ROOT / args.dataset}")

    config = {
        "dataset": args.dataset, "fields": [fid for fid, _ in fields],
        "robot_width": args.robot_width, "cov_width": args.cov_width,
        "min_radius": args.min_radius, "max_diff_curv": args.max_diff_curv,
        "cruise_vel": args.cruise_vel, "turn_vel": args.turn_vel,
        "headland_width_requested_m": requested_hw,
        "headland_width_m": headland_width,
        "headland_rings": n_rings,
        "sg_alg": args.sg_alg,
        "sg_angle_deg": args.sg_angle, "sg_obj": args.sg_obj,
        "route_alg": args.route_alg, "pp_alg": args.pp_alg,
        "timestamp": stamp, "tag": tag,
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"数据集: {args.dataset}  地块数: {len(fields)}  标签: {tag}")
    print(f"地头宽度: 请求 {requested_hw:g} m -> 实际 {headland_width:g} m "
          f"({n_rings} 圈, 每圈间距 {robot.getCovWidth():g} m)")
    rows = []
    for i, (fid, path) in enumerate(fields, 1):
        t0 = time.perf_counter()
        row = run_one(fid, path, args.dataset, robot, params,
                      args.timeout, headland_width)
        elapsed = time.perf_counter() - t0
        rows.append(row)
        state = "OK " if int(row["success"]) else "FAIL"
        extra = "" if int(row["success"]) else f"  {row['error']}"
        cov = (fmt(_num(row.get("coverage_rate")), "pct")
               if int(row["success"]) else "--")
        print(f"  [{i:>2}/{len(fields)}] {state} {fid:<32} "
              f"{_num(row.get('area_ha')) or 0:>7.2f} ha  "
              f"覆盖率 {cov:>8}  用时 {elapsed:>6.2f}s{extra}")

    csv_path = out_dir / "benchmark_rows.csv"
    write_csv(csv_path, rows)
    summarize(rows)
    summary_txt = out_dir / "benchmark_summary.txt"
    with open(summary_txt, "w", encoding="utf-8") as f:
        old_stdout = sys.stdout
        sys.stdout = f
        try:
            summarize(rows)
        finally:
            sys.stdout = old_stdout
    print(f"\n结果: {csv_path}")
    print(f"汇总: {summary_txt}")


if __name__ == "__main__":
    main()
