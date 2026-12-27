#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
地块几何形态分析与区域分解
===========================
规划前先判断地块是否"简单":
  - 边界规则、没有明显凹陷、没有狭窄通道/细长突出部 -> 沿用原有流程;
  - 有明显凹陷/孔洞/狭窄通道/细长突出部 -> 先分解成较简单的子区域再规划。

复杂地块采用 Fields2Cover 官方的"中层地头"做法(tutorial 7.2):
  mid_hl   = 原地块内缩 H/2  (H = 地头总宽度)
  对 mid_hl 做 Boustrophedon 分解
  work     = 每个子区域再内缩 H/2
于是:
  - 外边界处共预留 H (H/2 + H/2), 与原流程一致;
  - 内部共享边界两侧各留 H/2, 合计 H 的转弯通道, 而不是每侧 H (2H);
  - 子区域之间不会重复预留整个地头, 作业面积损失可控。

注意: 真实 GPS 边界有大量细小锯齿, 直接分解会产生上百个碎片。
所以分解前先用 Douglas-Peucker 简化边界(自适应容差)。
"""

import math

import fields2cover as f2c


# ---------------------------------------------------------------------------
# 地头宽度换算(与幅宽取整)
# ---------------------------------------------------------------------------
def resolve_headland_width(requested_width, cov_width,
                           min_turning_radius=0.0):
    """把请求地头宽度换算成 F2C 地头环参数。

    规则:
      圈数 = max(1, ceil(请求地头宽 / 幅宽))
      实际地头宽 = 圈数 * 幅宽
    未填写(requested_width 为 None 或空字符串)时, 请求地头宽默认取
    max(幅宽, 最小转弯半径)。

    参数:
      requested_width: 用户请求的地头宽度(米), None/"" 表示未填写
      cov_width:       机具幅宽(米), 同时作为每圈地头间距
      min_turning_radius: 机器人最小转弯半径(米), 仅用于默认值

    返回 (requested_m, rings, actual_m), 单位均为米。
    """
    cov_width = float(cov_width)
    if not math.isfinite(cov_width) or cov_width <= 0.0:
        raise ValueError("幅宽必须大于 0")
    blank = (requested_width is None
             or (isinstance(requested_width, str)
                 and requested_width.strip() == ""))
    if blank:
        requested = max(cov_width, float(min_turning_radius or 0.0))
    else:
        requested = float(requested_width)
        if not math.isfinite(requested) or requested <= 0.0:
            raise ValueError("地头宽度必须大于 0")
    rings = max(1, int(math.ceil(requested / cov_width - 1e-9)))
    return requested, rings, rings * cov_width


# ---------------------------------------------------------------------------
# 基础几何工具
# ---------------------------------------------------------------------------
def _ring_xy(ring):
    """F2CLinearRing -> [(x, y), ...]"""
    return [(ring.getGeometry(k).getX(), ring.getGeometry(k).getY())
            for k in range(ring.size())]


def _signed_area(pts):
    """闭合环的有向面积(鞋带公式)。"""
    s = 0.0
    for i in range(len(pts) - 1):
        s += pts[i][0] * pts[i + 1][1] - pts[i + 1][0] * pts[i][1]
    return 0.5 * s


def _open_ring(pts):
    """去掉闭合重复点, 返回开放折线。"""
    if len(pts) > 1 and pts[0] == pts[-1]:
        return pts[:-1]
    return pts


def _douglas_peucker(pts, tol):
    """Douglas-Peucker 折线简化(开放折线)。"""
    n = len(pts)
    if n < 3:
        return list(pts)
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        ax, ay = pts[i]
        bx, by = pts[j]
        dx, dy = bx - ax, by - ay
        dmax, idx = -1.0, -1
        for k in range(i + 1, j):
            px, py = pts[k]
            if dx == 0.0 and dy == 0.0:
                d = math.hypot(px - ax, py - ay)
            else:
                t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
                t = max(0.0, min(1.0, t))
                d = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
            if d > dmax:
                dmax, idx = d, k
        if dmax > tol:
            keep[idx] = True
            stack.append((i, idx))
            stack.append((idx, j))
    return [p for p, k in zip(pts, keep) if k]


def _simplify_ring(pts, tol):
    """闭合环简化, 保持首尾闭合。退化时返回原环。"""
    closed = len(pts) > 1 and pts[0] == pts[-1]
    if not closed:
        return list(pts)
    simple = _douglas_peucker(pts[:-1], tol)
    if len(simple) < 3:
        return list(pts)
    simple.append(simple[0])
    return simple


def _cell_from_rings(rings):
    """把若干闭合环组成 Cell(面积最大的作为外环, 其余作为孔洞)。"""
    if not rings:
        return None
    outer = max(rings, key=lambda r: abs(_signed_area(r)))
    if len(outer) < 4:
        return None
    try:
        cell = f2c.Cell(f2c.LinearRing(f2c.VectorPoint(
            [f2c.Point(x, y) for x, y in outer])))
        for ring in rings:
            if ring is outer or len(ring) < 4:
                continue
            cell.addRing(f2c.LinearRing(f2c.VectorPoint(
                [f2c.Point(x, y) for x, y in ring])))
        return cell
    except Exception:
        return None


def simplify_cells(cells, tol):
    """对 Cells 的每条边(含孔洞)做 Douglas-Peucker 简化。

    任何一条外环退化(<3 个点)时保留原始 cell, 保证结果非空。
    """
    out = f2c.Cells()
    for i in range(cells.size()):
        cell = cells.getGeometry(i)
        rings = []
        for j in range(cell.size()):
            rings.append(_simplify_ring(_ring_xy(cell.getGeometry(j)), tol))
        simplified = _cell_from_rings(rings)
        if simplified is None or simplified.area() <= 0.0:
            out.addGeometry(cell)
        else:
            out.addGeometry(simplified)
    return out


def erode_cells(cells, width):
    """向内缓冲 width(米); width<=0 返回原样克隆。"""
    if width <= 0.0:
        return cells.clone()
    return f2c.Cells.buffer(cells, -width)


def _safe_area(cells):
    try:
        return cells.area()
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# 几何形态分析
# ---------------------------------------------------------------------------
def analyze_field(cells, headland_width):
    """分析地块几何形态, 判断 simple / complex。

    headland_width: 地头总宽度 H (车宽 × 地头倍数)。

    返回 dict:
      complex / reasons / fill_ratio / holes / thin_loss /
      mid_parts / main_parts / main_ratio
    """
    area = cells.area()
    try:
        hull_area = _safe_area(cells.convexHull())
    except Exception:
        hull_area = 0.0
    fill_ratio = area / hull_area if hull_area > 0.0 else 1.0
    holes = sum(1 for i in range(cells.size())
                if cells.getGeometry(i).size() > 1)

    # 内缩 H/2 后是否分裂 -> 狭窄通道(宽度 < H)
    mid = erode_cells(cells, 0.5 * headland_width)
    main = erode_cells(cells, headland_width)
    mid_parts = mid.size()
    main_parts = main.size()
    main_ratio = main.area() / area if area > 0.0 else 0.0

    # 形态学开运算: 去掉宽度 < H 的细长突出部/毛刺后损失的面积
    thin_loss = 0.0
    try:
        opened = f2c.Cells.buffer(
            f2c.Cells.buffer(cells, -0.5 * headland_width),
            0.5 * headland_width)
        if area > 0.0:
            thin_loss = max(0.0, 1.0 - opened.area() / area)
    except Exception:
        pass

    reasons = []
    if fill_ratio < 0.90:
        reasons.append(f"凸包填充率 {fill_ratio:.2f} < 0.90(明显凹陷)")
    if holes:
        reasons.append(f"{holes} 个内部孔洞/障碍")
    if mid_parts > 1:
        reasons.append(f"内缩 {0.5 * headland_width:.1f} m 后分裂为 "
                       f"{mid_parts} 块(狭窄通道)")
    if main_parts > 1:
        reasons.append(f"内缩 {headland_width:.1f} m 后分裂为 "
                       f"{main_parts} 块(狭窄通道)")
    if thin_loss > 0.05:
        reasons.append(f"细长突出部占 {thin_loss * 100:.0f}%(宽度 < "
                       f"{headland_width:.1f} m)")

    return {
        "complex": bool(reasons),
        "reasons": reasons,
        "area_ha": area / 10000.0,
        "fill_ratio": fill_ratio,
        "holes": holes,
        "thin_loss": thin_loss,
        "mid_parts": mid_parts,
        "main_parts": main_parts,
        "main_ratio": main_ratio,
    }


# ---------------------------------------------------------------------------
# 区域分解
# ---------------------------------------------------------------------------
def decompose_cells(mid_cells, split_angle, headland_width, hg,
                    tolerances=(0.5, 1.0, 2.0, 3.0, 5.0), max_cells=25):
    """对中层地头 mid_cells 做 Boustrophedon 分解。

    真实 GPS 边界直接分解会产生大量碎片, 因此先按不同容差简化。
    选择规则: 在子区域数 2..max_cells 的候选中, 取保留作业面积最大的方案;
    若多个方案面积接近(>= 最优的 97%), 取简化容差最小的(边界更真实)。
    返回 (tolerance, decomposed_cells, work_cells)。
    """
    candidates = []
    for tol in tolerances:
        simplified = simplify_cells(mid_cells, tol)
        decomp = f2c.DECOMP_Boustrophedon()
        decomp.setSplitAngle(split_angle)
        try:
            dec = decomp.decompose(simplified)
        except Exception:
            continue
        if dec.size() == 0:
            continue
        work = hg.generateHeadlandArea(dec, 0.5 * headland_width, 1)
        candidates.append((tol, dec, work))

    if not candidates:
        return 0.0, f2c.Cells(), f2c.Cells()

    usable = [c for c in candidates
              if 2 <= c[1].size() <= max_cells and c[2].size() > 0]
    if usable:
        best_area = max(c[2].area() for c in usable)
        chosen = min((c for c in usable if c[2].area() >= 0.97 * best_area),
                     key=lambda c: c[0])
        return chosen
    # 没有可用的分解: 返回子区域最少的结果, 由调用方决定是否回退
    return min(candidates, key=lambda c: c[1].size())


def split_headland_plan(cells, hg, headland_width, split_angle,
                        angle_step=15):
    """复杂地块的分解方案。

    分解方向不必与作业角度相同: Boustrophedon 的分割线垂直于分割角,
    不同分割角会切出不同形状的子区域, 保留的作业面积也不同。
    这里按 15° 网格搜索分割角, 取"可作业子区域面积最大"的方案,
    作业带角度仍使用原最佳角度。
    """
    mid_hl = hg.generateHeadlandArea(cells, 0.5 * headland_width, 1)
    if mid_hl.size() == 0 or mid_hl.area() <= 1e-6:
        return {"fallback": "地头过大, 中层地头区域为空"}

    best_deg = math.degrees(split_angle) % 180.0
    angle_set = sorted({round(a % 180.0, 6)
                        for a in range(0, 180, angle_step)} |
                       {round(best_deg, 6), round((best_deg + 90.0) % 180.0, 6)})

    candidates = []
    for deg in angle_set:
        tol, dec, work = decompose_cells(mid_hl, math.radians(deg),
                                         headland_width, hg)
        if dec.size() == 0 or work.size() == 0:
            continue
        diff = abs((deg - best_deg + 90.0) % 180.0 - 90.0)
        candidates.append({
            "angle": deg, "diff": diff, "tol": tol,
            "decomp_cells": dec, "work_cells": work,
            "work_area": work.area(),
        })

    if not candidates:
        return {"fallback": "分解失败", "mid_hl": mid_hl}

    # 至少要有 2 个可作业子区域才有分解收益
    usable = [c for c in candidates
              if c["decomp_cells"].size() >= 2 and c["work_cells"].size() >= 2]
    if not usable:
        c = min(candidates, key=lambda x: x["decomp_cells"].size())
        return {"fallback": "分解后仍为单一子区域", "mid_hl": mid_hl,
                "tol": c["tol"], "decomp_cells": c["decomp_cells"]}

    # 作业面积最大者优先; 面积接近(97%)时取分割角更接近作业角度的方案
    max_area = max(c["work_area"] for c in usable)
    near_best = [c for c in usable if c["work_area"] >= 0.97 * max_area]
    chosen = min(near_best, key=lambda c: (c["diff"], c["tol"]))
    decomp = chosen["decomp_cells"]

    # 检查内缩后消失的狭窄子区域(分解出来但不足以作业, 只能当转弯通道)
    vanished = []
    for i in range(decomp.size()):
        sub = decomp.getGeometry(i)
        try:
            # 用 Cells 缓冲: 分解产生的子区域可能是 MultiPolygon, Cell.buffer 不支持
            core = f2c.Cells.buffer(f2c.Cells(sub), -0.5 * headland_width)
            core_area = core.area()
        except Exception:
            core_area = 0.0
        if core_area <= 1e-6:
            vanished.append({"index": i, "area_ha": sub.area() / 10000.0})

    return {
        "decomp_cells": decomp,
        "work_cells": chosen["work_cells"],
        "mid_hl": mid_hl,
        "tol": chosen["tol"],
        "split_angle": chosen["angle"],
        "vanished": vanished,
        "work_area": chosen["work_area"],
    }