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

import re
import sys
import time
import json
import math
import subprocess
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
from field_analysis import analyze_field, split_headland_plan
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

    cfg: csv_path / fid / robot_width / headland_multiplier /
         swath_angle_mode / swath_angle / route_algorithm / path_turn_type /
         output_steps / output_utm / output_local / results_dir

    返回结果 dict(steps/stats/best_angle/log 等), 并把各步骤 PNG 写入 results_dir。
    """
    csv_path = cfg["csv_path"]
    fid = cfg["fid"]
    results_dir = Path(cfg["results_dir"])
    robot_width = float(cfg["robot_width"])
    headland_multiplier = int(cfg["headland_multiplier"])
    swath_angle_mode = cfg.get("swath_angle_mode", "auto")
    swath_angle = float(cfg.get("swath_angle", 0.0))
    route_algorithm = cfg.get("route_algorithm", "boustrophedon")
    path_turn_type = cfg.get("path_turn_type", "reeds_shepp")
    output_steps = cfg.get("output_steps") or []
    output_utm = bool(cfg.get("output_utm", True))
    output_local = bool(cfg.get("output_local", True))

    log = []

    # ---- 1. 读取与坐标转换 ----
    field = csv_to_field(csv_path)
    u = field.clone()
    f2c.Transform.transformToUTM(u)
    cells = u.getCellsAbsPosition()
    cx, cy = field_centroid_utm(cells)
    area_ha = u.area() / 10000.0

    robot = f2c.Robot(robot_width, robot_width * 3, 0.5, 0.2)
    hg = f2c.HG_Const_gen()

    # ---- 2. 地头生成 ----
    mainland = hg.generateHeadlandArea(cells, robot.getWidth(), headland_multiplier)
    if mainland.size() == 0 or mainland.area() <= 1e-6:
        raise ValueError("地头宽度过大: 扣除地头后内部作业区域为空, "
                         "请减小地头宽度倍数或车宽。")
    hl_swaths = hg.generateHeadlandSwaths(cells, robot.getWidth(), headland_multiplier)
    fast_hl = hl_swaths[int(math.floor(0.5 * headland_multiplier))]
    log.append(f"地头生成: 原始 {cells.area()/10000:.2f} ha → "
               f"内部作业区 {mainland.area()/10000:.2f} ha "
               f"(地头宽度 = 车宽×{headland_multiplier} = {robot_width*headland_multiplier:.0f} m)")

    # ---- 3. 作业角度 ----
    # 不规则地块扣除地头后可能被切成多个互不相连的子区域(mainland 含多个 cell)。
    # 角度与作业带都必须对所有子区域计算, 只取 getGeometry(0) 会漏掉整块地。
    bf = f2c.SG_BruteForce()
    mainland_cells = [mainland.getGeometry(i) for i in range(mainland.size())]
    angles_deg = values = None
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

    # ---- 4. 几何形态分析 + 规划策略选择 ----
    # 简单地块(边界规则、无明显凹陷/狭窄通道): 沿用原有流程, 不做分解。
    # 复杂地块: 中层地头(H/2)分解 -> 子区域各留 H/2 转弯通道 -> 分别生成作业带,
    #           Route 在中层地头走廊中规划(内部共享边界只预留 H, 不重复预留)。
    headland_width = robot_width * headland_multiplier
    analysis = analyze_field(cells, headland_width)
    strategy_type = "simple"
    decomp_info = None
    decomp_fallback = None
    work_cells_obj = mainland
    route_cells = fast_hl

    log.append(f"几何分析: 凸包填充率 {analysis['fill_ratio']:.2f}, "
               f"孔洞 {analysis['holes']} 个, "
               f"内缩 {headland_width/2:.1f} m 后 {analysis['mid_parts']} 块, "
               f"内缩 {headland_width:.1f} m 后 {analysis['main_parts']} 块")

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

    work_cells = [work_cells_obj.getGeometry(i) for i in range(work_cells_obj.size())]

    # ---- 5. 作业带生成 ----
    sorter, sorter_name = _make_sorter(route_algorithm)
    sbc = f2c.SwathsByCells()
    swaths = f2c.Swaths()  # 所有子区域的作业带合并, 仅用于出图/统计
    n_swaths = 0
    for c in work_cells:
        sw = bf.generateSwaths(math.radians(best_angle), robot.getCovWidth(), c)
        n_swaths += sw.size()
        swaths.append(sw)
        sbc.push_back(sorter.genSortedSwaths(sw))
    log.append(f"作业带生成: {n_swaths} 条 (角度 {best_angle:.0f}°, "
               f"{len(work_cells)} 个作业子区域)")

    # ---- 6. 覆盖顺序 Route ----
    # 简单地块: 中层地头环; 分解地块: 中层地头走廊(连通所有子区域)。
    route = f2c.RP_RoutePlannerBase().genRoute(route_cells, sbc)
    route_len = route.asLineString().length()
    log.append(f"覆盖顺序 Route: {sorter_name} 排序, 总长度 {route_len:.1f} m")

    # ---- 7. 转弯路径 Path ----
    turn, turn_name = _make_turn(path_turn_type)
    path = f2c.PP_PathPlanning.planPath(robot, route, turn)
    path_len = f2c.OBJ_PathLength().computeCost(path)
    log.append(f"转弯路径 Path: {turn_name}, 总长度 {path_len:.1f} m")

    # ---- 8. 按勾选步骤出图 ----
    steps = []

    def _append_step(step_id, imgs):
        if imgs:
            steps.append({"id": step_id, "name": STEP_NAMES[step_id],
                          "images": [{"label": l, "filename": f} for l, f in imgs]})

    for step_id in STEP_NAMES:
        if step_id not in output_steps:
            continue
        imgs = []
        if step_id == "field":
            if output_utm:
                plot_field(fid, cells, str(results_dir / f"{fid}_field.png"))
                imgs.append(("绝对UTM", f"{fid}_field.png"))
            if output_local:
                plot_field(fid, cells, str(results_dir / f"{fid}_field_local.png"),
                           origin=(cx, cy))
                imgs.append(("局部米制", f"{fid}_field_local.png"))
        elif step_id == "headland":
            # 分解地块的内层是各子区域的实际作业区(含内部转弯通道)
            if output_utm:
                plot_headland(fid, cells, work_cells_obj,
                              str(results_dir / f"{fid}_headland.png"))
                imgs.append(("绝对UTM", f"{fid}_headland.png"))
            if output_local:
                plot_headland(fid, cells, work_cells_obj,
                              str(results_dir / f"{fid}_headland_local.png"),
                              origin=(cx, cy))
                imgs.append(("局部米制", f"{fid}_headland_local.png"))
        elif step_id == "decomposition":
            if decomp_info is not None:
                if output_utm:
                    plot_decomposition(fid, cells, decomp_info["decomp_cells"],
                                       work_cells_obj, decomp_info["tol"],
                                       str(results_dir / f"{fid}_decomposition.png"))
                    imgs.append(("绝对UTM", f"{fid}_decomposition.png"))
                if output_local:
                    plot_decomposition(fid, cells, decomp_info["decomp_cells"],
                                       work_cells_obj, decomp_info["tol"],
                                       str(results_dir / f"{fid}_decomposition_local.png"),
                                       origin=(cx, cy))
                    imgs.append(("局部米制", f"{fid}_decomposition_local.png"))
        elif step_id == "swaths":
            if output_utm:
                plot_swaths(fid, work_cells_obj, swaths, best_angle,
                            str(results_dir / f"{fid}_swaths.png"))
                imgs.append(("绝对UTM", f"{fid}_swaths.png"))
            if output_local:
                plot_swaths(fid, work_cells_obj, swaths, best_angle,
                            str(results_dir / f"{fid}_swaths_local.png"),
                            origin=(cx, cy))
                imgs.append(("局部米制", f"{fid}_swaths_local.png"))
        elif step_id == "best_angle":
            # 仅自动搜索时输出; 曲线图为非空间图, 只有一张
            if swath_angle_mode == "auto":
                fn = f"{fid}_best_angle.png"
                plot_best_angle(fid, angles_deg, values, best_angle,
                                str(results_dir / fn))
                imgs.append(("角度曲线", fn))
        elif step_id == "route":
            if output_utm:
                plot_route(fid, cells, route, str(results_dir / f"{fid}_route.png"))
                imgs.append(("绝对UTM", f"{fid}_route.png"))
            if output_local:
                plot_route(fid, cells, route,
                           str(results_dir / f"{fid}_route_local.png"),
                           origin=(cx, cy))
                imgs.append(("局部米制", f"{fid}_route_local.png"))
        elif step_id == "path":
            if output_utm:
                plot_path(fid, cells, path, str(results_dir / f"{fid}_path.png"))
                imgs.append(("绝对UTM", f"{fid}_path.png"))
            if output_local:
                plot_path(fid, cells, path,
                          str(results_dir / f"{fid}_path_local.png"),
                          origin=(cx, cy))
                imgs.append(("局部米制", f"{fid}_path_local.png"))
        _append_step(step_id, imgs)

    return {
        "success": True,
        "field_id": fid,
        "area_ha": area_ha,
        "centroid_utm": {"e": round(cx, 2), "n": round(cy, 2)},
        "best_angle": best_angle,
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
        },
        "steps": steps,
        "log": log,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/fields")
def list_fields():
    """扫描 data/实验地块数据/ 下各子目录, 返回已有地块列表。"""
    out = []
    if DATA_DIR.is_dir():
        for d in sorted(DATA_DIR.iterdir()):
            if not d.is_dir():
                continue
            csvp = d / f"{d.name}bdypt.csv"
            if csvp.exists():
                out.append({"id": d.name, "csv_path": str(csvp)})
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
            p = DATA_DIR / fid / f"{fid}bdypt.csv"
            if not p.exists():
                return jsonify({"success": False,
                                "error": f"未找到地块 {fid} 的 CSV: {p}"}), 400
            csv_path = p
            log.append(f"使用已有地块: {fid}  →  {p}")
        fid = _sanitize_id(Path(csv_path).stem.replace("bdypt", ""))

        # ---------------- 2. 规划参数 ----------------
        try:
            robot_width = max(0.5, float(request.form.get("robot_width", "2.0")))
        except ValueError:
            robot_width = 2.0
        try:
            headland = max(1, int(float(request.form.get("headland_multiplier", "3"))))
        except ValueError:
            headland = 3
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
            "headland_multiplier": headland,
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
                       "路由库的崩溃, 请尝试减小地头宽度倍数或降低车宽后再试。")
            return jsonify({"success": False, "error": "规划失败: Fields2Cover "
                           "内部崩溃(请减小地头宽度倍数或车宽后重试)",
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
            "headland_multiplier": headland,
            "log": log,
            "output_dir": str(RESULTS_DIR),
        })

    except Exception as e:
        import traceback
        log.append("错误: " + traceback.format_exc().strip())
        return jsonify({"success": False,
                        "error": f"{type(e).__name__}: {e}",
                        "log": log}), 400


@app.route("/api/image/<path:filename>")
def serve_image(filename):
    """从 my_results/ 目录返回指定 PNG。"""
    return send_from_directory(str(RESULTS_DIR), filename)


@app.route("/api/open-folder", methods=["POST"])
def open_folder():
    """尝试用 Windows 资源管理器打开输出目录(WSL→explorer.exe)。"""
    path = str(RESULTS_DIR)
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
