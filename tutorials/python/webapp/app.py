#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fields2Cover 地块路径规划 —— Flask 网页后端
=============================================
把 tutorials/python/run_my_fields.py 的命令行流程(读取地块边界 CSV →
Fields2Cover 规划覆盖路径 → matplotlib 出图)包装成 HTTP 接口。

直接复用 run_my_fields.py 中的函数(csv_to_field / field_centroid_utm /
plot_route / plot_path 等), 不重写规划和绘图逻辑。

启动(WSL):
    cd /home/jiao/Fields2Cover/tutorials/python/webapp
    python app.py
然后在 Windows 浏览器打开 http://localhost:5000
"""

import copy
import csv
import re
import statistics
import sys
import threading
import time
import json
import math
import subprocess
import uuid
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
WEBAPP_DIR = Path(__file__).resolve().parent          # tutorials/python/webapp/
TUTORIALS_DIR = WEBAPP_DIR.parent                     # tutorials/python/
PROJECT_ROOT = TUTORIALS_DIR.parent.parent            # /home/jiao/Fields2Cover/

# 让 tutorials/python 可被 import, 复用 run_my_fields 的函数
sys.path.insert(0, str(TUTORIALS_DIR))

import matplotlib
matplotlib.use("Agg")  # 无头渲染; 需先于 matplotlib.pyplot 使用
import matplotlib.pyplot as plt

from run_my_fields import (
    FIELD_COLOR,
    SWATH_COLOR,
    LINE_COLOR,
    csv_to_field,
    field_centroid_utm,
    cells_to_rings,
    route_swaths,
    route_xy,
    path_segments,
    plot_route,
    plot_path,
)
from field_analysis import (
    analyze_field,
    split_headland_plan,
    resolve_headland_width,
)
from evaluation_metrics import evaluate_plan, format_metrics
import fields2cover as f2c

from werkzeug.utils import secure_filename
from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_from_directory,
    url_for,
)

# ---------------------------------------------------------------------------
# 数据 / 输出 / 上传目录
# ---------------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data" / "实验地块数据"
if not DATA_DIR.exists():
    DATA_DIR = Path("/home/jiao/Fields2Cover/data/实验地块数据")

RESULTS_DIR = TUTORIALS_DIR / "my_results"
UPLOAD_DIR = WEBAPP_DIR / "uploads"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# 规划 + 出图在独立子进程 worker.py 中执行:
# Fields2Cover 内部 C++ 路由库在某些"地块 + 参数"组合下会 abort(),
# 用子进程隔离后崩溃不会拖垮 Flask 服务器。
WORKER = WEBAPP_DIR / "worker.py"

app = Flask(__name__)


def _sanitize_id(name):
    """地块编号 / 输出文件名前缀: 只保留字母数字、下划线、横线、点。"""
    return re.sub(r"[^\w.\-]", "_", name)


def _find_field_csv(fid):
    """按地块编号递归查找 <fid>/<fid>bdypt.csv (兼容 有障碍物/无障碍物 分类)。"""
    if DATA_DIR.is_dir():
        for csvp in DATA_DIR.rglob("*bdypt.csv"):
            if csvp.parent.name == fid and csvp.name == f"{fid}bdypt.csv":
                return csvp
    return None


def _safe_upload_name(name):
    """上传文件名安全化; 空/中文名回退为带时间戳的名字。"""
    safe = secure_filename(name)
    if not safe:
        safe = f"field_{int(time.time())}.csv"
    if not safe.lower().endswith(".csv"):
        safe += ".csv"
    return safe


def _bool_field(name):
    """多选框字段: 'true'/'1'/'yes'/'on' 视为真, 缺省为真(与脚本默认一致)。"""
    v = request.form.get(name)
    if v is None:
        return True
    return v.strip().lower() in ("true", "1", "yes", "on")


# ---------------------------------------------------------------------------
# 分步规划: 绘图函数(风格与 run_my_fields.py 完全一致)
# ---------------------------------------------------------------------------
HEADLAND_COLOR = (0.90, 0.45, 0.13)   # 橙色虚线: 内部作业区


def swaths_xy(swaths):
    """F2CSwaths -> [(xs, ys), ...] 每条作业带一条完整线段。"""
    out = []
    for i in range(swaths.size()):
        ls = swaths.at(i).getPath()
        xs = [ls.getGeometry(k).getX() for k in range(ls.size())]
        ys = [ls.getGeometry(k).getY() for k in range(ls.size())]
        out.append((xs, ys))
    return out


def _axes(origin):
    """返回 (ox, oy, xlabel, ylabel, tag): 绝对UTM 或 局部米制。"""
    ox, oy = (0.0, 0.0) if origin is None else origin
    if origin is None:
        return ox, oy, "Easting (m)", "Northing (m)", "UTM m"
    return (ox, oy, "x (m)", "y (m)",
            f"local m, origin UTM (E {ox:.2f}, N {oy:.2f})")


def plot_field(fid, cells, outfile, origin=None):
    """原始地块: 只画蓝色地块边界多边形。"""
    ox, oy, lx, ly, tag = _axes(origin)
    plt.figure(figsize=(8, 6))
    for xs, ys in cells_to_rings(cells):
        plt.plot([x - ox for x in xs], [y - oy for y in ys],
                 color=FIELD_COLOR, linewidth=1.2)
    plt.axis("equal")
    plt.xlabel(lx)
    plt.ylabel(ly)
    plt.title(f"{fid} field ({tag})")
    plt.savefig(outfile, dpi=110)
    plt.close()


def plot_headland(fid, cells_outer, cells_inner, outfile, origin=None):
    """地头: 原地块外边界(蓝实线) + 扣除地头后的内部区域(橙虚线)。"""
    ox, oy, lx, ly, tag = _axes(origin)
    plt.figure(figsize=(8, 6))
    for xs, ys in cells_to_rings(cells_outer):
        plt.plot([x - ox for x in xs], [y - oy for y in ys],
                 color=FIELD_COLOR, linewidth=1.2)
    for xs, ys in cells_to_rings(cells_inner):
        plt.plot([x - ox for x in xs], [y - oy for y in ys],
                 color=HEADLAND_COLOR, linestyle="--", linewidth=1.4)
    plt.axis("equal")
    plt.xlabel(lx)
    plt.ylabel(ly)
    plt.title(f"{fid} headland ({tag})")
    plt.savefig(outfile, dpi=110)
    plt.close()


def plot_swaths(fid, cells, swaths, angle, outfile, origin=None):
    """作业带: 内部区域边界 + 绿色作业带线段(无箭头、无连接段)。"""
    ox, oy, lx, ly, tag = _axes(origin)
    plt.figure(figsize=(8, 6))
    for xs, ys in cells_to_rings(cells):
        plt.plot([x - ox for x in xs], [y - oy for y in ys],
                 color=FIELD_COLOR, linewidth=1.2)
    for xs, ys in swaths_xy(swaths):
        plt.plot([x - ox for x in xs], [y - oy for y in ys],
                 color=SWATH_COLOR, linewidth=1.4)
    plt.axis("equal")
    plt.xlabel(lx)
    plt.ylabel(ly)
    plt.title(f"{fid} swaths (angle {angle:.0f}°, {tag})")
    plt.savefig(outfile, dpi=110)
    plt.close()


def plot_best_angle(fid, angles, values, best_angle, outfile):
    """最佳角度搜索曲线: X 0-180°, Y 目标值, 红色竖线标出最优角度。"""
    plt.figure(figsize=(8, 6))
    plt.plot(angles, values, color=FIELD_COLOR, linewidth=1.5,
             marker="o", markersize=2)
    plt.axvline(best_angle, color="red", linestyle="--", linewidth=1.2)
    try:
        bi = angles.index(best_angle)
        plt.plot([angles[bi]], [values[bi]], "ro", markersize=6)
    except ValueError:
        pass
    plt.xlabel("Angle (deg)")
    plt.ylabel("Objective value (n_swaths)")
    plt.title(f"{fid} best angle search (opt: {best_angle}°)")
    plt.grid(True, alpha=0.3)
    plt.savefig(outfile, dpi=110)
    plt.close()


def plot_decomposition(fid, cells, decomp, work, tol, outfile, origin=None):
    """区域分解: 地块外边界 + 各子区域边界(不同颜色) + 扣除转弯通道后的作业区(虚线)。"""
    ox, oy, lx, ly, tag = _axes(origin)
    plt.figure(figsize=(8, 6))
    cmap = plt.get_cmap("tab10")
    for i in range(decomp.size()):
        # 子区域可能是 MultiPolygon, 用 Cells 拆开再画
        parts = f2c.Cells(decomp.getGeometry(i))
        col = cmap(i % 10)
        for p in range(parts.size()):
            sub = parts.getGeometry(p)
            for j in range(sub.size()):
                ring = sub.getGeometry(j)
                xs = [ring.getGeometry(k).getX() - ox for k in range(ring.size())]
                ys = [ring.getGeometry(k).getY() - oy for k in range(ring.size())]
                # 外环着色, 孔洞用背景色覆盖
                plt.fill(xs, ys, color=col if j == 0 else "white",
                         alpha=0.18 if j == 0 else 1.0,
                         edgecolor=col, linewidth=1.2)
    for xs, ys in cells_to_rings(work):
        plt.plot([x - ox for x in xs], [y - oy for y in ys],
                 color=HEADLAND_COLOR, linestyle="--", linewidth=1.2)
    # 地块外边界最后画, 保证清晰
    for xs, ys in cells_to_rings(cells):
        plt.plot([x - ox for x in xs], [y - oy for y in ys],
                 color=FIELD_COLOR, linewidth=1.6)
    plt.axis("equal")
    plt.xlabel(lx)
    plt.ylabel(ly)
    plt.title(f"{fid} decomposition: {decomp.size()} subregions "
              f"(tol {tol:.1f} m, {tag})")
    plt.savefig(outfile, dpi=110)
    plt.close()


def _make_sorter(route_algorithm):
    """覆盖顺序算法 -> (sorter对象, 显示名)。未知值降级为牛耕。"""
    a = (route_algorithm or "boustrophedon").lower()
    if a == "spiral":
        return f2c.RP_Spiral(6), "螺旋 (Spiral)"
    if a == "snake":
        return f2c.RP_Snake(), "蛇形 (Snake)"
    return f2c.RP_Boustrophedon(), "牛耕 (Boustrophedon)"


def _make_turn(path_turn_type):
    """转弯类型 -> (pathPlanner对象, 显示名)。未知值降级为 Reeds-Shepp。"""
    t = (path_turn_type or "reeds_shepp").lower()
    if t == "dubins":
        return f2c.PP_DubinsCurves(), "Dubins"
    if t == "dubins_cc":
        return f2c.PP_DubinsCurvesCC(), "Dubins-CC"
    if t == "reeds_shepp_hc":
        return f2c.PP_ReedsSheppCurvesHC(), "Reeds-Shepp-HC"
    return f2c.PP_ReedsSheppCurves(), "Reeds-Shepp"


STEP_NAMES = {
    "field": "原始地块",
    "headland": "地头生成",
    "decomposition": "区域分解",
    "swaths": "作业带",
    "best_angle": "最佳角度搜索",
    "route": "覆盖顺序 Route",
    "path": "转弯路径 Path",
}


def plan_field(cfg):
    """完整分步规划流程(底层 API)。

    cfg: csv_path / fid / robot_width / headland_width /
         swath_angle_mode / swath_angle / route_algorithm / path_turn_type /
         output_steps / output_utm / output_local / results_dir

    返回结果 dict(steps/stats/best_angle/log 等), 并把各步骤 PNG 写入 results_dir。
    """
    csv_path = cfg["csv_path"]
    fid = cfg["fid"]
    results_dir = Path(cfg["results_dir"])
    split_coord_dirs = bool(cfg.get("split_coord_dirs", False))
    dir_utm = results_dir / "绝对UTM" if split_coord_dirs else results_dir
    dir_local = results_dir / "局部米制" if split_coord_dirs else results_dir
    robot_width = float(cfg["robot_width"])
    swath_angle_mode = cfg.get("swath_angle_mode", "auto")
    swath_angle = float(cfg.get("swath_angle", 0.0))
    route_algorithm = cfg.get("route_algorithm", "boustrophedon")
    path_turn_type = cfg.get("path_turn_type", "reeds_shepp")
    output_steps = cfg.get("output_steps") or []
    output_utm = bool(cfg.get("output_utm", True))
    output_local = bool(cfg.get("output_local", True))

    log = []
    stage_times = {}  # 各规划阶段耗时(s), 用于评价指标中的"计算耗时"

    # ---- 1. 读取与坐标转换 ----
    field = csv_to_field(csv_path)
    u = field.clone()
    f2c.Transform.transformToUTM(u)
    cells = u.getCellsAbsPosition()
    cx, cy = field_centroid_utm(cells)
    area_ha = u.area() / 10000.0

    robot = f2c.Robot(robot_width, robot_width * 3)
    robot.setMinTurningRadius(0.5)  # m (构造函数第3参是最大曲率, 不是半径)
    robot.setMaxDiffCurv(0.2)
    hg = f2c.HG_Const_gen()

    try:
        hw_requested, hw_rings, headland_width = resolve_headland_width(
            cfg.get("headland_width"), robot.getCovWidth(),
            robot.getMinTurningRadius())
    except ValueError as exc:
        raise ValueError(str(exc))

    # ---- 2. 地头生成 ----
    plan_t0 = time.perf_counter()
    _t0 = time.perf_counter()
    # 每圈间距 = 幅宽(cov_width), 圈数 = max(1, ceil(请求地头宽 / 幅宽))
    mainland = hg.generateHeadlandArea(cells, robot.getCovWidth(), hw_rings)
    if mainland.size() == 0 or mainland.area() <= 1e-6:
        raise ValueError("地头宽度过大: 扣除地头后内部作业区域为空, "
                         "请减小地头宽度或车宽。")
    hl_swaths = hg.generateHeadlandSwaths(cells, robot.getCovWidth(), hw_rings)
    fast_hl = hl_swaths[int(math.floor(0.5 * hw_rings))]
    stage_times["headland"] = time.perf_counter() - _t0
    log.append(f"地头宽度: 请求 {hw_requested:g} m → 实际 {headland_width:g} m "
               f"({hw_rings} 圈, 每圈间距 {robot.getCovWidth():g} m)")
    log.append(f"地头生成: 原始 {cells.area()/10000:.2f} ha → "
               f"内部作业区 {mainland.area()/10000:.2f} ha "
               f"(地头宽度 {headland_width:g} m, {hw_rings} 圈)")

    # ---- 3. 作业角度 ----
    # 不规则地块扣除地头后可能被切成多个互不相连的子区域(mainland 含多个 cell)。
    # 角度与作业带都必须对所有子区域计算, 只取 getGeometry(0) 会漏掉整块地。
    bf = f2c.SG_BruteForce()
    mainland_cells = [mainland.getGeometry(i) for i in range(mainland.size())]
    angles_deg = values = None
    _t0 = time.perf_counter()
    if swath_angle_mode == "auto":
        obj = f2c.OBJ_NSwath()
        angles_deg = list(range(0, 181))
        values = [sum(bf.computeCostOfAngle(obj, math.radians(a),
                                            robot.getCovWidth(), c)
                      for c in mainland_cells)
                  for a in angles_deg]
        bi = min(range(len(values)), key=lambda i: values[i])
        best_angle = float(angles_deg[bi])
        log.append(f"最佳角度搜索: 最优 {best_angle:.0f}° (目标值 {values[bi]:.0f}, "
                   f"{len(mainland_cells)} 个子区域)")
    else:
        best_angle = float(swath_angle)
        log.append(f"作业角度(手动): {best_angle:.0f}°")
    stage_times["angle_search"] = time.perf_counter() - _t0

    # ---- 4. 几何形态分析 + 规划策略选择 ----
    # 简单地块(边界规则、无明显凹陷/狭窄通道): 沿用原有流程, 不做分解。
    # 复杂地块: 中层地头(H/2)分解 -> 子区域各留 H/2 转弯通道 -> 分别生成作业带,
    #           Route 在中层地头走廊中规划(内部共享边界只预留 H, 不重复预留)。
    _t0 = time.perf_counter()
    analysis = analyze_field(cells, headland_width)
    stage_times["analysis"] = time.perf_counter() - _t0
    strategy_type = "simple"
    decomp_info = None
    decomp_fallback = None
    work_cells_obj = mainland
    route_cells = fast_hl

    log.append(f"几何分析: 凸包填充率 {analysis['fill_ratio']:.2f}, "
               f"孔洞 {analysis['holes']} 个, "
               f"内缩 {headland_width/2:.1f} m 后 {analysis['mid_parts']} 块, "
               f"内缩 {headland_width:.1f} m 后 {analysis['main_parts']} 块")

    _t0 = time.perf_counter()
    if analysis["complex"]:
        log.append(f"→ 判定为复杂地块: {'; '.join(analysis['reasons'])}")
        info = split_headland_plan(cells, hg, headland_width,
                                   math.radians(best_angle))
        decomp_fallback = info.get("fallback")
        if not decomp_fallback and info["work_cells"].size() <= 1:
            decomp_fallback = "分解后仅剩 1 个可作业子区域, 无分解收益"
        if not decomp_fallback and info["work_area"] < 0.70 * mainland.area():
            decomp_fallback = (
                f"分解后作业面积 {info['work_area']/10000:.2f} ha 仅为简单流程 "
                f"{mainland.area()/10000:.2f} ha 的 "
                f"{info['work_area']/mainland.area()*100:.0f}%")
        if decomp_fallback:
            log.append(f"→ 不采用分解: {decomp_fallback}; 回退到原有简单流程")
        else:
            strategy_type = "decomposed"
            decomp_info = info
            work_cells_obj = info["work_cells"]
            route_cells = info["mid_hl"]
            log.append(f"→ 区域分解: {info['decomp_cells'].size()} 个子区域 "
                       f"(Boustrophedon, 分割角 {info['split_angle']:.0f}°, "
                       f"作业角 {best_angle:.0f}°, "
                       f"边界简化容差 {info['tol']:.1f} m)")
            if info["vanished"]:
                log.append(f"   内缩后消失的狭窄子区域 {len(info['vanished'])} 个 "
                           f"(合计 {sum(v['area_ha'] for v in info['vanished']):.2f} ha), "
                           f"仅作为转弯通道")
            log.append(f"   作业区: 简单流程 {mainland.area()/10000:.2f} ha → "
                       f"分解后 {info['work_area']/10000:.2f} ha "
                       f"(保留 {info['work_area']/mainland.area()*100:.0f}%, "
                       f"内部边界每侧预留 {headland_width/2:.1f} m)")
    else:
        log.append("→ 判定为简单地块, 采用原有流程(不做区域分解)")
    stage_times["decomposition"] = time.perf_counter() - _t0

    work_cells = [work_cells_obj.getGeometry(i) for i in range(work_cells_obj.size())]

    # ---- 5. 作业带生成 ----
    sorter, sorter_name = _make_sorter(route_algorithm)
    sbc = f2c.SwathsByCells()
    swaths = f2c.Swaths()  # 所有子区域的作业带合并, 仅用于出图/统计
    n_swaths = 0
    _t0 = time.perf_counter()
    for c in work_cells:
        sw = bf.generateSwaths(math.radians(best_angle), robot.getCovWidth(), c)
        n_swaths += sw.size()
        swaths.append(sw)
        sbc.push_back(sorter.genSortedSwaths(sw))
    stage_times["swaths"] = time.perf_counter() - _t0
    log.append(f"作业带生成: {n_swaths} 条 (角度 {best_angle:.0f}°, "
               f"{len(work_cells)} 个作业子区域)")

    # ---- 6. 覆盖顺序 Route ----
    # 简单地块: 中层地头环; 分解地块: 中层地头走廊(连通所有子区域)。
    _t0 = time.perf_counter()
    route = f2c.RP_RoutePlannerBase().genRoute(route_cells, sbc)
    route_len = route.asLineString().length()
    stage_times["route"] = time.perf_counter() - _t0
    log.append(f"覆盖顺序 Route: {sorter_name} 排序, 总长度 {route_len:.1f} m")

    # ---- 7. 转弯路径 Path ----
    turn, turn_name = _make_turn(path_turn_type)
    _t0 = time.perf_counter()
    path = f2c.PP_PathPlanning.planPath(robot, route, turn)
    path_len = f2c.OBJ_PathLength().computeCost(path)
    stage_times["path"] = time.perf_counter() - _t0
    log.append(f"转弯路径 Path: {turn_name}, 总长度 {path_len:.1f} m")

    # ---- 7b. 评价指标 ----
    # 地头 = 原地块 − 简单流程 mainland(只含真实外边界地头环和障碍环);
    # 分解产生的内部走廊 = mainland − work_cells, 只做面积统计,
    # 不计入 headland_coverage 分母。
    headland_cells = cells.difference(mainland)
    corridor_cells = mainland.difference(work_cells_obj)
    corridor_area_m2 = (corridor_cells.area()
                        if corridor_cells.size() > 0 else 0.0)
    corridor_ha = corridor_area_m2 / 10000.0
    mainland_area_m2 = mainland.area()
    corridor_ratio = (corridor_area_m2 / mainland_area_m2
                      if mainland_area_m2 > 0.0 else 0.0)
    planning_time_s = time.perf_counter() - plan_t0
    plan_metrics = evaluate_plan(work_cells_obj, swaths, path,
                                 field_all=cells,
                                 headland=headland_cells,
                                 cov_width=robot.getCovWidth(),
                                 planning_time_s=planning_time_s)
    log.append(format_metrics(plan_metrics))
    log.append("   行程拆分: 作业 {:.1f} m / {:.1f} s, 非作业 {:.1f} m / {:.1f} s; "
               "阶段耗时 地头 {:.2f}s 角度 {:.2f}s 分析 {:.2f}s 分解 {:.2f}s "
               "作业带 {:.2f}s Route {:.2f}s Path {:.2f}s".format(
                   plan_metrics["work_length_m"], plan_metrics["work_time_s"],
                   plan_metrics["nonwork_length_m"], plan_metrics["nonwork_time_s"],
                   stage_times.get("headland", 0.0),
                   stage_times.get("angle_search", 0.0),
                   stage_times.get("analysis", 0.0),
                   stage_times.get("decomposition", 0.0),
                   stage_times.get("swaths", 0.0),
                   stage_times.get("route", 0.0),
                   stage_times.get("path", 0.0)))

    # ---- 8. 按勾选步骤出图 ----
    if output_steps:
        results_dir.mkdir(parents=True, exist_ok=True)
        if split_coord_dirs:
            dir_utm.mkdir(parents=True, exist_ok=True)
            dir_local.mkdir(parents=True, exist_ok=True)

    steps = []

    def _append_step(step_id, imgs):
        if imgs:
            images = []
            for label, filename in imgs:
                relpath = filename
                if split_coord_dirs and label in ("绝对UTM", "局部米制"):
                    relpath = f"{label}/{filename}"
                images.append({
                    "label": label,
                    "filename": filename,
                    "relpath": relpath,
                })
            steps.append({"id": step_id, "name": STEP_NAMES[step_id],
                          "images": images})

    # 每张图的文件名带两位流水号, 使文件按程序实际处理(出图)顺序排列。
    # 各输出目录(绝对UTM / 局部米制 / 图表根目录)独立从 01 开始编号。
    seq_by_dir = {"utm": 0, "local": 0, "root": 0}

    def _out_name(step_part, target, is_local=False):
        seq_by_dir[target] += 1
        suffix = "_local" if is_local else ""
        return f"{seq_by_dir[target]:02d}_{fid}_{step_part}{suffix}.png"

    for step_id in STEP_NAMES:
        if step_id not in output_steps:
            continue
        imgs = []
        if step_id == "field":
            if output_utm:
                fn = _out_name("field", "utm")
                plot_field(fid, cells, str(dir_utm / fn))
                imgs.append(("绝对UTM", fn))
            if output_local:
                fn = _out_name("field", "local", True)
                plot_field(fid, cells, str(dir_local / fn),
                           origin=(cx, cy))
                imgs.append(("局部米制", fn))
        elif step_id == "headland":
            # 分解地块的内层是各子区域的实际作业区(含内部转弯通道)
            if output_utm:
                fn = _out_name("headland", "utm")
                plot_headland(fid, cells, work_cells_obj, str(dir_utm / fn))
                imgs.append(("绝对UTM", fn))
            if output_local:
                fn = _out_name("headland", "local", True)
                plot_headland(fid, cells, work_cells_obj,
                              str(dir_local / fn),
                              origin=(cx, cy))
                imgs.append(("局部米制", fn))
        elif step_id == "decomposition":
            if decomp_info is not None:
                if output_utm:
                    fn = _out_name("decomposition", "utm")
                    plot_decomposition(fid, cells, decomp_info["decomp_cells"],
                                       work_cells_obj, decomp_info["tol"],
                                       str(dir_utm / fn))
                    imgs.append(("绝对UTM", fn))
                if output_local:
                    fn = _out_name("decomposition", "local", True)
                    plot_decomposition(fid, cells, decomp_info["decomp_cells"],
                                       work_cells_obj, decomp_info["tol"],
                                       str(dir_local / fn),
                                       origin=(cx, cy))
                    imgs.append(("局部米制", fn))
        elif step_id == "swaths":
            if output_utm:
                fn = _out_name("swaths", "utm")
                plot_swaths(fid, work_cells_obj, swaths, best_angle,
                            str(dir_utm / fn))
                imgs.append(("绝对UTM", fn))
            if output_local:
                fn = _out_name("swaths", "local", True)
                plot_swaths(fid, work_cells_obj, swaths, best_angle,
                            str(dir_local / fn),
                            origin=(cx, cy))
                imgs.append(("局部米制", fn))
        elif step_id == "best_angle":
            # 仅自动搜索时输出; 曲线图为非空间图, 只有一张
            if swath_angle_mode == "auto":
                fn = _out_name("best_angle", "root")
                plot_best_angle(fid, angles_deg, values, best_angle,
                                str(results_dir / fn))
                imgs.append(("角度曲线", fn))
        elif step_id == "route":
            if output_utm:
                fn = _out_name("route", "utm")
                plot_route(fid, cells, route, str(dir_utm / fn))
                imgs.append(("绝对UTM", fn))
            if output_local:
                fn = _out_name("route", "local", True)
                plot_route(fid, cells, route, str(dir_local / fn),
                           origin=(cx, cy))
                imgs.append(("局部米制", fn))
        elif step_id == "path":
            if output_utm:
                fn = _out_name("path", "utm")
                plot_path(fid, cells, path, str(dir_utm / fn))
                imgs.append(("绝对UTM", fn))
            if output_local:
                fn = _out_name("path", "local", True)
                plot_path(fid, cells, path, str(dir_local / fn),
                          origin=(cx, cy))
                imgs.append(("局部米制", fn))
        _append_step(step_id, imgs)

    return {
        "success": True,
        "field_id": fid,
        "area_ha": area_ha,
        "centroid_utm": {"e": round(cx, 2), "n": round(cy, 2)},
        "best_angle": best_angle,
        "headland": {
            "requested_m": round(hw_requested, 4),
            "actual_m": round(headland_width, 4),
            "rings": int(hw_rings),
            "spacing_m": round(robot.getCovWidth(), 4),
        },
        "strategy": {
            "type": strategy_type,
            "complex_detected": analysis["complex"],
            "reasons": analysis["reasons"],
            "fallback": decomp_fallback,
            "n_subregions": (decomp_info["decomp_cells"].size()
                             if decomp_info is not None else 1),
            "split_angle": (decomp_info.get("split_angle")
                            if decomp_info is not None else None),
            "work_area_ha": round(work_cells_obj.area() / 10000.0, 3),
            "fill_ratio": round(analysis["fill_ratio"], 3),
        },
        "stats": {
            "n_swaths": int(n_swaths),
            "route_length_m": round(route_len, 1),
            "path_length_m": round(path_len, 1),
            "work_area_ha": round(work_cells_obj.area() / 10000.0, 3),
            "headland_width_requested_m": round(hw_requested, 4),
            "headland_width_m": round(headland_width, 4),
            "headland_rings": int(hw_rings),
            # ---- 评价指标 ----
            "coverage_rate": round(plan_metrics["coverage_rate"], 4),
            "coverage_work": round(plan_metrics["coverage_work"], 4),
            "coverage_field": round(plan_metrics["coverage_field"], 4),
            "headland_coverage": round(plan_metrics["headland_coverage"], 4),
            "corridor_ha": round(corridor_ha, 4),
            "corridor_ratio": round(corridor_ratio, 4),
            "covered_area_ha": round(plan_metrics["covered_area_m2"] / 10000.0, 3),
            "overlap_rate": round(plan_metrics["overlap_rate"], 6),
            "overlap_area_m2": round(plan_metrics["overlap_area_m2"], 1),
            "nonwork_ratio": round(plan_metrics["nonwork_ratio"], 4),
            "n_turns": int(plan_metrics["n_turns"]),
            "work_length_m": round(plan_metrics["work_length_m"], 1),
            "nonwork_length_m": round(plan_metrics["nonwork_length_m"], 1),
            "total_time_s": round(plan_metrics["total_time_s"], 1),
            "time_per_ha_h": round(plan_metrics["time_per_ha_h"], 4),
            "work_time_per_ha_h": round(plan_metrics["work_time_per_ha_h"], 4),
            "planning_time_s": round(planning_time_s, 3),
            "stage_times_s": {k: round(v, 3) for k, v in stage_times.items()},
        },
        "steps": steps,
        "log": log,
    }


# ---------------------------------------------------------------------------
# 批量处理: 后台任务
# ---------------------------------------------------------------------------
BATCH_FIELD_TIMEOUT = 600.0  # 单地块超时(秒)
BATCH_JOBS = {}
BATCH_LOCK = threading.Lock()

BATCH_CSV_COLUMNS = [
    "field_id", "category", "success", "error", "area_ha", "work_area_ha",
    "headland_width_requested_m", "headland_width_m", "headland_rings",
    "best_angle", "strategy_type", "n_subregions",
    "coverage_rate", "coverage_work", "coverage_field",
    "headland_coverage", "corridor_ha", "corridor_ratio",
    "overlap_rate", "nonwork_ratio", "path_length_index",
    "n_swaths", "n_turns", "turns_per_ha",
    "work_length_m", "nonwork_length_m", "path_length_m", "route_length_m",
    "time_per_ha_h", "work_time_per_ha_h", "planning_time_s", "wall_time_s",
]

BATCH_CSV_LABELS = {
    "field_id": "地块编号",
    "category": "分类",
    "success": "是否成功",
    "error": "错误信息",
    "area_ha": "地块面积(ha)",
    "work_area_ha": "作业区面积(ha)",
    "headland_width_requested_m": "地头宽度请求(m)",
    "headland_width_m": "地头宽度实际(m)",
    "headland_rings": "地头圈数",
    "best_angle": "最佳作业角度(°)",
    "strategy_type": "规划策略",
    "n_subregions": "子区域数量",
    "coverage_rate": "覆盖率(%)",
    "coverage_work": "覆盖率(作业区%)",
    "coverage_field": "覆盖率(全地块%)",
    "headland_coverage": "地头覆盖率(%)",
    "corridor_ha": "走廊面积(ha)",
    "corridor_ratio": "走廊占比(%)",
    "overlap_rate": "重叠率(占覆盖%)",
    "nonwork_ratio": "非作业行程占比(%)",
    "path_length_index": "路径长度指数",
    "n_swaths": "作业带数量",
    "n_turns": "转弯次数",
    "turns_per_ha": "每公顷转弯次数",
    "work_length_m": "作业长度(m)",
    "nonwork_length_m": "非作业长度(m)",
    "path_length_m": "路径总长度(m)",
    "route_length_m": "路线总长度(m)",
    "time_per_ha_h": "单位面积时间(h/ha)",
    "work_time_per_ha_h": "单位面积纯作业时间(h/ha)",
    "planning_time_s": "规划耗时(s)",
    "wall_time_s": "实际耗时(s)",
}

BATCH_SUMMARY_KEYS = [
    "coverage_rate", "coverage_work", "coverage_field",
    "headland_coverage", "corridor_ha", "corridor_ratio",
    "overlap_rate", "nonwork_ratio", "path_length_index",
    "n_turns", "turns_per_ha", "time_per_ha_h", "planning_time_s",
]


def _parse_headland_width(form, robot_width):
    """解析表单里的 headland_width(米), 并用统一换算函数得到圈数/实际宽度。"""
    raw = form.get("headland_width")
    try:
        value = None if raw is None or str(raw).strip() == "" else float(raw)
        if value is not None and value <= 0:
            value = None
    except (TypeError, ValueError):
        value = None
    # 网页端机器人幅宽固定为 车宽 × 3, 最小转弯半径固定 0.5 m
    cov_width = robot_width * 3.0
    try:
        requested, rings, actual = resolve_headland_width(
            value, cov_width, 0.5)
    except ValueError:
        value = None
        requested, rings, actual = resolve_headland_width(
            None, cov_width, 0.5)
    return {
        "headland_width": value,
        "headland_width_requested_m": requested,
        "headland_width_m": actual,
        "headland_rings": rings,
    }


def _parse_plan_params(form):
    """从表单解析单地块/批量共用的规划参数。"""
    try:
        robot_width = max(0.5, float(form.get("robot_width", "2.0")))
    except (TypeError, ValueError):
        robot_width = 2.0
    headland_params = _parse_headland_width(form, robot_width)
    swath_angle_mode = (form.get("swath_angle_mode", "auto") or "auto").lower()
    if swath_angle_mode not in ("auto", "manual"):
        swath_angle_mode = "auto"
    try:
        swath_angle = max(0.0, min(180.0,
                                    float(form.get("swath_angle", "0"))))
    except (TypeError, ValueError):
        swath_angle = 0.0
    route_algorithm = (form.get("route_algorithm", "boustrophedon")
                       or "boustrophedon")
    path_turn_type = (form.get("path_turn_type", "reeds_shepp")
                      or "reeds_shepp")
    output_steps = [s for s in form.getlist("output_steps")
                    if s in STEP_NAMES]

    def _flag(name):
        v = form.get(name)
        if v is None:
            return True
        return str(v).strip().lower() in ("true", "1", "yes", "on")

    return {
        "robot_width": robot_width,
        **headland_params,
        "swath_angle_mode": swath_angle_mode,
        "swath_angle": swath_angle,
        "route_algorithm": route_algorithm,
        "path_turn_type": path_turn_type,
        "output_steps": output_steps,
        "output_utm": _flag("output_utm"),
        "output_local": _flag("output_local"),
    }


def _invoke_worker(cfg, timeout=BATCH_FIELD_TIMEOUT):
    """调用 worker.py 子进程执行单地块规划。

    返回 (result, error, extra_log)。成功时 result 为子进程返回的 dict,
    error 为 None; 失败时 result 为 None。
    """
    try:
        proc = subprocess.run(
            [sys.executable, str(WORKER)],
            input=json.dumps(cfg).encode("utf-8"),
            capture_output=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, f"规划超时(超过 {timeout:.0f} 秒)", []
    except OSError as e:
        return None, f"无法启动规划子进程: {e}", []

    out = proc.stdout.decode("utf-8", errors="replace").strip()
    parsed = None
    if out:
        try:
            parsed = json.loads(out)
        except ValueError:
            parsed = None
    if proc.returncode != 0 or not out:
        # worker.py 捕获 Python 异常后会退出码 1 并输出 {"success": false, ...}
        if isinstance(parsed, dict) and not parsed.get("success"):
            return (None, parsed.get("error", "规划失败"),
                    parsed.get("log", []))
        crash = proc.stderr.decode("utf-8", errors="replace").strip()
        extra = [f"Fields2Cover 内部错误(子进程退出码 {proc.returncode})"]
        if crash:
            extra.append(crash[-800:])
        return (None,
                "规划失败: Fields2Cover 内部崩溃(请减小地头宽度或车宽后重试)",
                extra)
    if parsed is None:
        return None, "规划子进程返回了无法解析的结果", []
    if not isinstance(parsed, dict) or not parsed.get("success"):
        err = (parsed.get("error", "规划失败")
               if isinstance(parsed, dict) else "规划失败")
        log = parsed.get("log", []) if isinstance(parsed, dict) else []
        return None, err, log
    return parsed, None, []


def _run_one_batch_field(fid, csv_path, category, params, batch_dir):
    """后台线程中处理单个地块, 返回统一格式的结果 dict。"""
    t0 = time.perf_counter()
    category_dir = _sanitize_id(category or "未分类")
    field_dir = Path(batch_dir) / category_dir / fid
    cfg = {
        "csv_path": str(csv_path),
        "fid": fid,
        "robot_width": params["robot_width"],
        "headland_width": params.get("headland_width"),
        "swath_angle_mode": params["swath_angle_mode"],
        "swath_angle": params["swath_angle"],
        "route_algorithm": params["route_algorithm"],
        "path_turn_type": params["path_turn_type"],
        "output_steps": list(params["output_steps"]),
        "output_utm": params["output_utm"],
        "output_local": params["output_local"],
        "results_dir": str(field_dir),
        "split_coord_dirs": True,
    }
    result, err, extra_log = _invoke_worker(cfg)
    wall = round(time.perf_counter() - t0, 3)
    if result is None:
        return {
            "field_id": fid, "category": category, "success": False,
            "error": err or "规划失败", "log": extra_log,
            "area_ha": None, "best_angle": None, "strategy": {},
            "stats": {}, "steps": [], "wall_time_s": wall,
        }

    stats = dict(result.get("stats") or {})
    area_ha = result.get("area_ha")
    try:
        area_ha = float(area_ha) if area_ha is not None else None
    except (TypeError, ValueError):
        area_ha = None
    if area_ha and area_ha > 0:
        stats["turns_per_ha"] = round(stats.get("n_turns", 0) / area_ha, 4)
        work_ha = stats.get("work_area_ha") or 0.0
        cov_width = params["robot_width"] * 3
        path_len = stats.get("path_length_m")
        if work_ha > 0 and cov_width > 0 and path_len is not None:
            stats["path_length_index"] = round(
                float(path_len) / (work_ha * 10000.0 / cov_width), 4)
    result["category"] = category
    result["success"] = True
    result["error"] = ""
    result["stats"] = stats
    result["wall_time_s"] = wall
    return result


def _quantile(values, q):
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _metric_summary(ok_results, key):
    pairs = []
    for r in ok_results:
        st = r.get("stats") or {}
        v = st.get(key)
        if v is None:
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        try:
            w = float(r.get("area_ha") or 0.0)
        except (TypeError, ValueError):
            w = 0.0
        pairs.append((v, w))
    if not pairs:
        return None
    vals = [v for v, _ in pairs]
    wsum = sum(w for _, w in pairs)
    return {
        "n": len(vals),
        "median": round(statistics.median(vals), 6),
        "mean": round(sum(vals) / len(vals), 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
        "p05": round(_quantile(vals, 0.05), 6),
        "p95": round(_quantile(vals, 0.95), 6),
        "area_weighted": (round(sum(v * w for v, w in pairs) / wsum, 6)
                          if wsum > 0 else None),
    }


def _batch_summary(results):
    """计算批量结果汇总(含全部已处理地块与分类小计)。"""
    total = len(results)
    ok = [r for r in results if r.get("success")]
    summary = {
        "total": total,
        "success": len(ok),
        "failed": total - len(ok),
        "success_rate": round(len(ok) / total, 4) if total else 0.0,
        "metrics": {k: _metric_summary(ok, k) for k in BATCH_SUMMARY_KEYS},
        "by_category": {},
    }
    cats = {}
    for r in results:
        cats.setdefault(r.get("category") or "未分类", []).append(r)
    for name, items in cats.items():
        iok = [r for r in items if r.get("success")]
        summary["by_category"][name] = {
            "total": len(items),
            "success": len(iok),
            "coverage_rate": _metric_summary(iok, "coverage_rate"),
            "nonwork_ratio": _metric_summary(iok, "nonwork_ratio"),
            "planning_time_s": _metric_summary(iok, "planning_time_s"),
        }
    return summary


def _round_or_none(v, ndigits=4):
    if v is None or v == "":
        return None
    try:
        return round(float(v), ndigits)
    except (TypeError, ValueError):
        return None


def _pct_or_none(v, ndigits=2):
    if v is None or v == "":
        return None
    try:
        return round(float(v) * 100.0, ndigits)
    except (TypeError, ValueError):
        return None


BATCH_OVERALL_METRICS = [
    ("coverage_rate", "覆盖率(%)", True, 2, "up", "%"),
    ("coverage_work", "覆盖率(作业区%)", True, 2, "up", "%"),
    ("coverage_field", "覆盖率(全地块%)", True, 2, "up", "%"),
    ("headland_coverage", "地头覆盖率(%)", True, 2, "up", "%"),
    ("corridor_ha", "走廊面积(ha)", False, 4, "down", "ha"),
    ("corridor_ratio", "走廊占比(%)", True, 2, "down", "%"),
    ("overlap_rate", "重叠率(占覆盖%)", True, 4, "down", "%"),
    ("nonwork_ratio", "非作业行程占比(%)", True, 2, "down", "%"),
    ("path_length_index", "路径长度指数", False, 4, "down", "-"),
    ("n_turns", "转弯次数", False, 0, "down", "次"),
    ("turns_per_ha", "每公顷转弯次数", False, 4, "down", "次/ha"),
    ("time_per_ha_h", "单位面积时间(h/ha)", False, 4, "down", "h/ha"),
    ("planning_time_s", "规划耗时(s)", False, 2, "down", "s"),
]

BATCH_THRESHOLDS = [
    ("coverage_rate", ">=", 0.99, "覆盖率≥99%"),
    ("overlap_rate", "<=", 0.01, "重叠率≤1%"),
    ("nonwork_ratio", "<=", 0.10, "非作业占比≤10%"),
    ("planning_time_s", "<=", 60.0, "规划耗时≤60s"),
]


def _metric_value(r, key):
    v = (r.get("stats") or {}).get(key)
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _fmt_metric_value(v, is_pct, ndigits):
    if v is None:
        return ""
    val = float(v) * 100.0 if is_pct else float(v)
    if ndigits == 0:
        return int(round(val))
    return round(val, ndigits)


def _write_overall_evaluation_csv(path, results):
    """生成批量处理的总体评价 CSV(总览 + 指标统计 + 分类统计)。"""
    ok = [r for r in results if r.get("success")]
    total = len(results)
    n_ok = len(ok)
    total_area = sum(float(r.get("area_ha") or 0.0) for r in ok)
    work_area = sum(float((r.get("stats") or {}).get("work_area_ha") or 0.0)
                    for r in ok)

    rows = [
        ["总体评价", ""],
        ["项目", "数值"],
        ["地块总数", total],
        ["成功数量", n_ok],
        ["失败数量", total - n_ok],
        ["成功率(%)", round(n_ok / total * 100, 2) if total else 0.0],
        ["成功地块总面积(ha)", round(total_area, 4)],
        ["成功地块作业区面积(ha)", round(work_area, 4)],
    ]
    for key, op, thr, label in BATCH_THRESHOLDS:
        passed = 0
        for r in ok:
            v = _metric_value(r, key)
            if v is None:
                continue
            if (v >= thr) if op == ">=" else (v <= thr):
                passed += 1
        rows.append([f"达标率 {label}",
                     round(passed / n_ok * 100, 2) if n_ok else 0.0])
    all_pass = 0
    for r in ok:
        good = True
        for key, op, thr, _ in BATCH_THRESHOLDS:
            v = _metric_value(r, key)
            if v is None or (v < thr if op == ">=" else v > thr):
                good = False
                break
        all_pass += int(good)
    rows.append(["全部指标达标率(%)",
                 round(all_pass / n_ok * 100, 2) if n_ok else 0.0])
    rows.append([])

    rows.append(["指标统计"])
    rows.append(["指标", "样本数", "中位数", "平均值", "面积加权平均",
                 "P05", "P95", "最差值", "单位"])
    for key, label, is_pct, ndigits, direction, unit in BATCH_OVERALL_METRICS:
        st = _metric_summary(ok, key)
        if not st:
            continue
        worst = st["min"] if direction == "up" else st["max"]
        cv = lambda x: _fmt_metric_value(x, is_pct, ndigits)  # noqa: E731
        rows.append([
            label, st["n"], cv(st["median"]), cv(st["mean"]),
            cv(st["area_weighted"]), cv(st["p05"]), cv(st["p95"]),
            cv(worst), unit,
        ])
    rows.append([])

    rows.append(["分类统计"])
    rows.append(["分类", "地块数", "成功数", "成功率(%)", "覆盖率中位数(%)",
                 "非作业占比中位数(%)", "单位面积时间中位数(h/ha)",
                 "规划耗时中位数(s)"])

    def category_row(name, items):
        iok = [r for r in items if r.get("success")]

        def med(key, is_pct=False, ndigits=2):
            st = _metric_summary(iok, key)
            if not st:
                return ""
            return _fmt_metric_value(st["median"], is_pct, ndigits)

        return [
            name, len(items), len(iok),
            round(len(iok) / len(items) * 100, 2) if items else 0.0,
            med("coverage_rate", True),
            med("nonwork_ratio", True),
            med("time_per_ha_h", False, 4),
            med("planning_time_s", False, 2),
        ]

    rows.append(category_row("全部", results))
    cats = {}
    for r in results:
        cats.setdefault(r.get("category") or "未分类", []).append(r)
    for name in sorted(cats):
        rows.append(category_row(name, cats[name]))

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)


def _batch_csv_row(res):
    st = res.get("stats") or {}
    strat = res.get("strategy") or {}
    strategy_map = {"simple": "简单流程", "decomposed": "区域分解"}
    return {
        "field_id": res.get("field_id", ""),
        "category": res.get("category", ""),
        "success": "是" if res.get("success") else "否",
        "error": res.get("error", "") or "",
        "area_ha": _round_or_none(res.get("area_ha"), 4),
        "work_area_ha": _round_or_none(st.get("work_area_ha"), 4),
        "headland_width_requested_m": _round_or_none(
            st.get("headland_width_requested_m"), 4),
        "headland_width_m": _round_or_none(st.get("headland_width_m"), 4),
        "headland_rings": st.get("headland_rings", ""),
        "best_angle": _round_or_none(res.get("best_angle"), 2),
        "strategy_type": strategy_map.get(strat.get("type", ""),
                                          strat.get("type", "") or ""),
        "n_subregions": strat.get("n_subregions", ""),
        "coverage_rate": _pct_or_none(st.get("coverage_rate"), 2),
        "coverage_work": _pct_or_none(st.get("coverage_work"), 2),
        "coverage_field": _pct_or_none(st.get("coverage_field"), 2),
        "headland_coverage": _pct_or_none(st.get("headland_coverage"), 2),
        "corridor_ha": _round_or_none(st.get("corridor_ha"), 4),
        "corridor_ratio": _pct_or_none(st.get("corridor_ratio"), 2),
        "overlap_rate": _pct_or_none(st.get("overlap_rate"), 4),
        "nonwork_ratio": _pct_or_none(st.get("nonwork_ratio"), 2),
        "path_length_index": _round_or_none(st.get("path_length_index"), 4),
        "n_swaths": st.get("n_swaths", ""),
        "n_turns": st.get("n_turns", ""),
        "turns_per_ha": _round_or_none(st.get("turns_per_ha"), 4),
        "work_length_m": _round_or_none(st.get("work_length_m"), 1),
        "nonwork_length_m": _round_or_none(st.get("nonwork_length_m"), 1),
        "path_length_m": _round_or_none(st.get("path_length_m"), 1),
        "route_length_m": _round_or_none(st.get("route_length_m"), 1),
        "time_per_ha_h": _round_or_none(st.get("time_per_ha_h"), 4),
        "work_time_per_ha_h": _round_or_none(st.get("work_time_per_ha_h"), 4),
        "planning_time_s": _round_or_none(st.get("planning_time_s"), 3),
        "wall_time_s": _round_or_none(res.get("wall_time_s"), 3),
    }


def _write_batch_summary_csv(path, results):
    """写出批量汇总 CSV(无结果时也写出表头)。"""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([BATCH_CSV_LABELS[k] for k in BATCH_CSV_COLUMNS])
        for r in results:
            row = _batch_csv_row(r)
            writer.writerow([row.get(k, "") for k in BATCH_CSV_COLUMNS])


def _write_batch_outputs(batch_dir, results, params):
    """把当前批量结果写入汇总 CSV 与 JSON(每完成一块都更新)。

    除合并输出外, 还按"有障碍物"/"无障碍物"分类分别生成
    batch_summary_<分类>.csv 与 batch_overall_evaluation_<分类>.csv。
    """
    batch_dir = Path(batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    _write_batch_summary_csv(batch_dir / "batch_summary.csv", results)
    payload = {
        "params": params,
        "summary": _batch_summary(results),
        "results": results,
    }
    (batch_dir / "batch_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_overall_evaluation_csv(
        batch_dir / "batch_overall_evaluation.csv", results)

    # 按有障碍物/无障碍物分文件夹输出, 每个分类文件夹内含该分类的汇总与评价 CSV
    grouped = {"有障碍物": [], "无障碍物": []}
    for r in results:
        cat = r.get("category") or "未分类"
        grouped.setdefault(cat, []).append(r)
    for cat, items in grouped.items():
        if not items and cat not in ("有障碍物", "无障碍物"):
            continue
        cat_dir = batch_dir / _sanitize_id(cat)
        cat_dir.mkdir(parents=True, exist_ok=True)
        _write_batch_summary_csv(cat_dir / "batch_summary.csv", items)
        _write_overall_evaluation_csv(
            cat_dir / "batch_overall_evaluation.csv", items)


def _run_batch_job(job_id, items, params, batch_dir):
    with BATCH_LOCK:
        job = BATCH_JOBS.get(job_id)
    if job is None:
        return
    try:
        for idx, (fid, csv_path, category) in enumerate(items):
            with BATCH_LOCK:
                if job.get("cancel_requested"):
                    job["status"] = "cancelled"
                    break
                job["current"] = fid
                job["current_index"] = idx + 1
            try:
                result = _run_one_batch_field(
                    fid, csv_path, category, params, batch_dir)
            except Exception as e:  # noqa: BLE001 - 单块失败不中断批量
                import traceback
                result = {
                    "field_id": fid, "category": category, "success": False,
                    "error": f"{type(e).__name__}: {e}",
                    "log": [traceback.format_exc()],
                    "area_ha": None, "best_angle": None, "strategy": {},
                    "stats": {}, "steps": [], "wall_time_s": 0.0,
                }
            with BATCH_LOCK:
                job["results"].append(result)
                job["completed"] = len(job["results"])
            try:
                _write_batch_outputs(batch_dir, job["results"], params)
            except Exception:
                pass
    finally:
        with BATCH_LOCK:
            if job.get("status") == "running":
                job["status"] = ("cancelled" if job.get("cancel_requested")
                                 else "done")
            job["current"] = None
            job["finished_at"] = time.time()
        try:
            _write_batch_outputs(batch_dir, job["results"], params)
        except Exception:
            pass


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/fields")
def list_fields():
    """递归扫描 data/实验地块数据/ , 返回已有地块列表(含分类)。"""
    out = []
    if DATA_DIR.is_dir():
        for csvp in sorted(DATA_DIR.rglob("*bdypt.csv")):
            fid = csvp.parent.name
            if csvp.name != f"{fid}bdypt.csv":
                continue
            category = (csvp.parent.parent.name
                        if csvp.parent.parent != DATA_DIR else "")
            out.append({"id": fid, "category": category,
                        "csv_path": str(csvp)})
    return jsonify({"fields": out})


@app.route("/api/plan", methods=["POST"])
def plan():
    """核心规划接口: 上传 CSV 或选择已有地块 → 规划 → 出图。"""
    log = []
    try:
        # ---------------- 1. 确定 CSV 来源 ----------------
        up = request.files.get("file")
        csv_path = None
        if up is not None and up.filename:
            fname = _safe_upload_name(up.filename)
            save_to = UPLOAD_DIR / fname
            up.save(str(save_to))
            csv_path = save_to
            log.append(f"使用上传文件: {fname}")
        else:
            fid = _sanitize_id((request.form.get("field_id") or "").strip())
            if not fid:
                return jsonify({"success": False,
                                "error": "请选择上传文件或已有地块"}), 400
            p = _find_field_csv(fid)
            if p is None:
                return jsonify({"success": False,
                                "error": f"未找到地块 {fid} 的 CSV"}), 400
            csv_path = p
            log.append(f"使用已有地块: {fid}  →  {p}")
        fid = _sanitize_id(Path(csv_path).stem.replace("bdypt", ""))

        # ---------------- 2. 规划参数 ----------------
        try:
            robot_width = max(0.5, float(request.form.get("robot_width", "2.0")))
        except ValueError:
            robot_width = 2.0
        headland_params = _parse_headland_width(request.form, robot_width)
        swath_angle_mode = (request.form.get("swath_angle_mode", "auto") or "auto").lower()
        try:
            swath_angle = max(0.0, min(180.0, float(request.form.get("swath_angle", "0"))))
        except ValueError:
            swath_angle = 0.0
        route_algorithm = request.form.get("route_algorithm", "boustrophedon") or "boustrophedon"
        path_turn_type = request.form.get("path_turn_type", "reeds_shepp") or "reeds_shepp"
        # 勾选的步骤: 多个同名 form 字段 -> getlist; 缺省给全部步骤
        output_steps = [s for s in request.form.getlist("output_steps") if s in STEP_NAMES]
        if not output_steps:
            output_steps = list(STEP_NAMES.keys())
        output_utm = _bool_field("output_utm")
        output_local = _bool_field("output_local")
        if not output_steps:
            return jsonify({"success": False,
                            "error": "请至少勾选一个输出步骤"}), 400

        # ---------------- 3. 规划 + 出图(独立子进程, 防 C++ 崩溃拖垮服务器) ----------------
        cfg = {
            "csv_path": str(csv_path),
            "fid": fid,
            "robot_width": robot_width,
            "headland_width": headland_params["headland_width"],
            "swath_angle_mode": swath_angle_mode,
            "swath_angle": swath_angle,
            "route_algorithm": route_algorithm,
            "path_turn_type": path_turn_type,
            "output_steps": output_steps,
            "output_utm": output_utm,
            "output_local": output_local,
            "results_dir": str(RESULTS_DIR),
        }
        try:
            proc = subprocess.run(
                [sys.executable, str(WORKER)],
                input=json.dumps(cfg).encode("utf-8"),
                capture_output=True, timeout=600,
            )
        except subprocess.TimeoutExpired:
            return jsonify({"success": False,
                            "error": "规划超时(超过 600 秒), 请缩小地块或调整参数",
                            "log": log}), 400
        except OSError as e:
            return jsonify({"success": False,
                            "error": f"无法启动规划子进程: {e}",
                            "log": log}), 500

        out = proc.stdout.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0 or not out:
            crash = proc.stderr.decode("utf-8", errors="replace").strip()
            log.append(f"Fields2Cover 内部错误(子进程退出码 {proc.returncode})")
            if crash:
                log.append(crash[-800:])  # 截断, 只保留关键信息
            log.append("该地块与当前参数组合可能触发了 Fields2Cover C++ "
                       "路由库的崩溃, 请尝试减小地头宽度或降低车宽后再试。")
            return jsonify({"success": False, "error": "规划失败: Fields2Cover "
                           "内部崩溃(请减小地头宽度或车宽后重试)",
                            "log": log}), 400

        try:
            result = json.loads(out)
        except ValueError:
            return jsonify({"success": False,
                            "error": "规划子进程返回了无法解析的结果",
                            "log": log}), 500

        if not result.get("success"):
            return jsonify({"success": False,
                            "error": result.get("error", "规划失败"),
                            "log": log}), 400

        # 子进程只返回文件名/标签, 这里补上可访问的 URL
        for step in result.get("steps", []):
            for img in step.get("images", []):
                img["url"] = url_for("serve_image", filename=img["filename"])
        log.extend(result.get("log", []))

        return jsonify({
            "success": True,
            "field_id": result["field_id"],
            "area_ha": result["area_ha"],
            "centroid_utm": result["centroid_utm"],
            "best_angle": result.get("best_angle"),
            "strategy": result.get("strategy", {}),
            "stats": result.get("stats", {}),
            "steps": result.get("steps", []),
            "robot_width": robot_width,
            "headland": result.get("headland", {}),
            "headland_width": headland_params["headland_width"],
            "headland_width_requested_m":
                headland_params["headland_width_requested_m"],
            "headland_width_m": headland_params["headland_width_m"],
            "headland_rings": headland_params["headland_rings"],
            "log": log,
            "output_dir": str(RESULTS_DIR),
        })

    except Exception as e:
        import traceback
        log.append("错误: " + traceback.format_exc().strip())
        return jsonify({"success": False,
                        "error": f"{type(e).__name__}: {e}",
                        "log": log}), 400


@app.route("/api/batch/start", methods=["POST"])
def batch_start():
    """启动批量规划任务(后台线程依次处理多个已有地块)。"""
    try:
        raw_ids = request.form.getlist("field_ids")
        if not raw_ids:
            raw = request.form.get("field_ids", "")
            raw_ids = [x for x in re.split(r"[,\s]+", raw) if x]
        field_ids = []
        seen = set()
        for raw in raw_ids:
            fid = _sanitize_id(str(raw).strip())
            if fid and fid not in seen:
                seen.add(fid)
                field_ids.append(fid)
        if not field_ids:
            return jsonify({"success": False,
                            "error": "请至少选择一个地块"}), 400

        items = []
        missing = []
        for fid in field_ids:
            p = _find_field_csv(fid)
            if p is None:
                missing.append(fid)
                continue
            category = (p.parent.parent.name
                        if p.parent.parent != DATA_DIR else "")
            items.append((fid, p, category))
        if missing:
            return jsonify({"success": False,
                            "error": "未找到地块: " + ", ".join(missing)}), 400

        params = _parse_plan_params(request.form)
        metrics_only = str(request.form.get("metrics_only", "0")).strip().lower() \
            in ("1", "true", "yes", "on")
        if metrics_only:
            params["output_steps"] = []
        elif not params["output_steps"]:
            params["output_steps"] = list(STEP_NAMES.keys())

        job_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4]
        batch_dir = RESULTS_DIR / f"batch_{job_id}"
        batch_dir.mkdir(parents=True, exist_ok=True)

        job = {
            "id": job_id,
            "status": "running",
            "created_at": time.time(),
            "finished_at": None,
            "total": len(items),
            "completed": 0,
            "current": None,
            "current_index": 0,
            "params": params,
            "metrics_only": metrics_only,
            "field_ids": [fid for fid, _, _ in items],
            "results": [],
            "cancel_requested": False,
            "output_dir": str(batch_dir),
            "output_subdir": batch_dir.name,
        }
        with BATCH_LOCK:
            BATCH_JOBS[job_id] = job
        thread = threading.Thread(
            target=_run_batch_job,
            args=(job_id, items, params, batch_dir),
            daemon=True)
        thread.start()
        return jsonify({
            "success": True,
            "job_id": job_id,
            "total": len(items),
            "metrics_only": metrics_only,
            "headland_width": params.get("headland_width"),
            "headland_width_requested_m": params.get("headland_width_requested_m"),
            "headland_width_m": params.get("headland_width_m"),
            "headland_rings": params.get("headland_rings"),
            "output_dir": str(batch_dir),
            "output_subdir": batch_dir.name,
        })
    except Exception as e:
        import traceback
        return jsonify({
            "success": False,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
        }), 500


@app.route("/api/batch/status/<job_id>")
def batch_status(job_id):
    """查询批量任务进度与结果(轮询接口)。"""
    with BATCH_LOCK:
        job = BATCH_JOBS.get(job_id)
        if job is None:
            return jsonify({"success": False, "error": "任务不存在"}), 404
        snapshot = {
            "id": job["id"],
            "status": job["status"],
            "total": job["total"],
            "completed": job["completed"],
            "current": job["current"],
            "current_index": job["current_index"],
            "field_ids": list(job["field_ids"]),
            "metrics_only": job["metrics_only"],
            "cancel_requested": job["cancel_requested"],
            "output_dir": job["output_dir"],
            "output_subdir": job["output_subdir"],
            "results": copy.deepcopy(job["results"]),
        }
    results = snapshot["results"]
    for r in results:
        if r.get("success"):
            r.pop("log", None)
        fid = r.get("field_id") or ""
        cat_dir = _sanitize_id(r.get("category") or "未分类")
        for step in r.get("steps", []) or []:
            for img in step.get("images", []) or []:
                rel = img.get("relpath") or img["filename"]
                img["url"] = url_for(
                    "serve_image",
                    filename=f"{snapshot['output_subdir']}/{cat_dir}/{fid}/{rel}")
    snapshot["summary"] = _batch_summary(results)
    snapshot["success"] = True
    return jsonify(snapshot)


@app.route("/api/batch/cancel/<job_id>", methods=["POST"])
def batch_cancel(job_id):
    """请求停止批量任务(当前地块完成后不再继续)。"""
    with BATCH_LOCK:
        job = BATCH_JOBS.get(job_id)
        if job is None:
            return jsonify({"success": False, "error": "任务不存在"}), 404
        if job["status"] == "running":
            job["cancel_requested"] = True
        status = job["status"]
    return jsonify({"success": True, "status": status,
                    "cancel_requested": True})


@app.route("/api/batch/download/<job_id>")
def batch_download(job_id):
    """下载批量汇总 CSV; 可选 ?category=有障碍物/无障碍物 下载分类文件。"""
    with BATCH_LOCK:
        job = BATCH_JOBS.get(job_id)
        if job is None:
            return jsonify({"success": False, "error": "任务不存在"}), 404
        batch_dir = Path(job["output_dir"])
    category = (request.args.get("category") or "").strip()
    if category:
        target_dir = batch_dir / _sanitize_id(category)
        filename = "batch_summary.csv"
    else:
        target_dir = batch_dir
        filename = "batch_summary.csv"
    if not (target_dir / filename).exists():
        return jsonify({"success": False,
                        "error": "汇总文件尚未生成, 请等待至少一块地处理完成"}), 404
    tag = f"_{category}" if category else ""
    return send_from_directory(
        str(target_dir), filename,
        as_attachment=True,
        download_name=f"batch_{job_id}_summary{tag}.csv")


@app.route("/api/batch/download-overall/<job_id>")
def batch_download_overall(job_id):
    """下载批量处理总体评价 CSV; 可选 ?category=有障碍物/无障碍物 下载分类文件。"""
    with BATCH_LOCK:
        job = BATCH_JOBS.get(job_id)
        if job is None:
            return jsonify({"success": False, "error": "任务不存在"}), 404
        batch_dir = Path(job["output_dir"])
    category = (request.args.get("category") or "").strip()
    target_dir = batch_dir / _sanitize_id(category) if category else batch_dir
    filename = "batch_overall_evaluation.csv"
    if not (target_dir / filename).exists():
        return jsonify({"success": False,
                        "error": "总体评价文件尚未生成, 请等待至少一块地处理完成"}), 404
    tag = f"_{category}" if category else ""
    return send_from_directory(
        str(target_dir), filename,
        as_attachment=True,
        download_name=f"batch_{job_id}_overall_evaluation{tag}.csv")


@app.route("/api/image/<path:filename>")
def serve_image(filename):
    """从 my_results/ 目录返回指定 PNG。"""
    return send_from_directory(str(RESULTS_DIR), filename)


@app.route("/api/open-folder", methods=["POST"])
def open_folder():
    """尝试用 Windows 资源管理器打开输出目录(WSL→explorer.exe)。"""
    data = request.get_json(silent=True) or {}
    sub = str(data.get("subdir") or "").strip()
    root = RESULTS_DIR.resolve()
    target = (root / sub).resolve() if sub else root
    try:
        target.relative_to(root)
    except ValueError:
        return jsonify({"success": False,
                        "message": "非法目录"}), 400
    path = str(target)
    try:
        w = subprocess.run(["wslpath", "-w", path],
                           capture_output=True, text=True, timeout=10)
        if w.returncode == 0:
            subprocess.Popen(["explorer.exe", w.stdout.strip()])
            return jsonify({"success": True,
                            "message": "已尝试在 Windows 资源管理器中打开输出目录",
                            "path": path})
        subprocess.Popen(["xdg-open", path])
        return jsonify({"success": True, "message": "已尝试打开输出目录", "path": path})
    except Exception as e:
        return jsonify({"success": False,
                        "message": f"无法打开目录: {e}",
                        "path": path})


if __name__ == "__main__":
    print("Fields2Cover 地块路径规划工具")
    print(f"  数据目录: {DATA_DIR}")
    print(f"  输出目录: {RESULTS_DIR}")
    print("  请在 Windows 浏览器打开 http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
