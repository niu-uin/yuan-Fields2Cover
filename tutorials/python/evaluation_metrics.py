#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
覆盖路径规划评价指标
====================
对一次规划结果(作业带 + 完整路径)计算以下 6 个指标:

1. 覆盖率(作业区) coverage_work / coverage_rate
   作业带按机具幅宽覆盖到的面积 / 参考地块(作业区)面积。
   参考区通常传入扣除地头后的作业区 mainland/work_cells。
   coverage_work 与 coverage_rate 等价(保留旧键兼容)。

   另给出两个范围覆盖率:
   - coverage_field: 全地块覆盖率
       分母 = 地块 − 障碍(field_all 的面积, 障碍为内环);
       分子 = 作业行覆盖 ∪ 地头路径(TURN / HL_SWATH 段)压过的并集,
              与全地块求交后的面积。
   - headland_coverage: 地头覆盖率
       分母 = 地头区域(field_all − 作业区);
       分子 = 地头路径(TURN / HL_SWATH 段)按幅宽/2 缓冲后与地头求交的面积。

2. 重叠率 overlap_rate
   重复作业面积 / 覆盖面积。
   重复作业面积 = Σ(单条作业带在参考区内的覆盖面积) − 覆盖并集面积,
   即每条作业带被重复压过的总面积(同一点被 3 条带覆盖会计 2 次)。
   它与覆盖率互补: 覆盖率衡量"漏不漏", 重叠率衡量"多不多"。

3. 非作业行程占比 nonwork_ratio
   路径中 TURN 段(转弯 + 作业带之间的连接段)长度 / 路径总长度。
   作业段为 SWATH(作业带)和 HL_SWATH(地头作业带)。

4. 转弯次数 n_turns
   路径中连续 TURN 段的数量。每次从一个作业段进入下一段, 至少发生一次转弯。

5. 单位面积作业时间 time_per_ha_h
   路径总时间 / 参考区面积, 单位 h/ha。
   同时给出仅作业段的时间 work_time_per_ha_h, 以及作业/非作业时间拆分。

6. 计算耗时 planning_time_s
   由调用方用 time.perf_counter() 测量规划算法本身的墙钟时间后传入;
   本模块提供 Timer 上下文管理器简化测量。

约定
----
- 所有几何坐标必须使用米制(UTM 或局部米制), 面积单位为 m^2。
- 覆盖率/重叠率基于作业带幅宽, 假设所有作业带幅宽相同(与
  f2c.OBJ_FieldCoverage 的假设一致)。
- 时间计算默认使用 Path 中每个 PathState.velocity(作业段 =
  Robot.getCruiseVel(), 转弯段 = Robot.getTurnVel()); 也可用
  work_speed / turn_speed 覆盖为统一速度。
"""

import time

import fields2cover as f2c


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
class Timer:
    """测量算法耗时的上下文管理器。

    with Timer() as t:
        result = plan(...)
    print(t.elapsed)   # 秒
    """

    def __init__(self):
        self.start = 0.0
        self.elapsed = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed = time.perf_counter() - self.start
        return False


def _is_turn(state):
    return state.type == f2c.PathSectionType_TURN


def _safe_area(cells):
    if cells is None:
        return 0.0
    try:
        return float(cells.area())
    except Exception:
        return 0.0


def _as_cells(field):
    """统一成 F2CCells(部分几何运算只接受 Cells)。"""
    if isinstance(field, f2c.Cell):
        return f2c.Cells(field)
    return field


def _empty_metrics():
    """无作业带/无路径时的零值指标, 保证返回字段稳定。"""
    return {
        "coverage_rate": 0.0,
        "coverage_work": 0.0,
        "coverage_field": 0.0,
        "headland_coverage": 0.0,
        "covered_area_m2": 0.0,
        "overlap_rate": 0.0,
        "overlap_area_m2": 0.0,
        "nonwork_ratio": 0.0,
        "work_length_m": 0.0,
        "nonwork_length_m": 0.0,
        "total_length_m": 0.0,
        "n_turns": 0,
        "work_time_s": 0.0,
        "nonwork_time_s": 0.0,
        "total_time_s": 0.0,
        "time_per_ha_h": 0.0,
        "work_time_per_ha_h": 0.0,
        "field_area_m2": 0.0,
        "planning_time_s": None,
    }


# ---------------------------------------------------------------------------
# 1. 覆盖率
# ---------------------------------------------------------------------------
def coverage_metrics(field, swaths):
    """计算覆盖率。

    field:  F2CCell / F2CCells, 参考地块(通常为作业区)
    swaths: F2CSwaths, 规划出的作业带

    返回 dict: coverage_rate / covered_area_m2 / field_area_m2
    """
    field = _as_cells(field)
    field_area = _safe_area(field)
    if field_area <= 0.0 or swaths is None or swaths.size() == 0:
        return {"coverage_rate": 0.0, "covered_area_m2": 0.0,
                "field_area_m2": field_area}

    # 与 f2c.OBJ_FieldCoverage 相同的定义:
    # 所有作业带中心线按幅宽/2 缓冲后, 与参考地块求交的面积。
    rate = float(f2c.OBJ_FieldCoverage().computeCost(field, swaths))
    rate = min(1.0, max(0.0, rate))
    return {
        "coverage_rate": rate,
        "covered_area_m2": rate * field_area,
        "field_area_m2": field_area,
    }


def _coverage_rate(cells, swaths):
    """按 f2c.OBJ_FieldCoverage 定义计算覆盖并集占 cells 面积的比例。"""
    if _safe_area(cells) <= 0.0 or swaths is None or swaths.size() == 0:
        return 0.0
    rate = float(f2c.OBJ_FieldCoverage().computeCost(cells, swaths))
    return min(1.0, max(0.0, rate))


def _headland_path_swaths(path, width, min_step=0.1):
    """提取 path 中的地头路径(TURN / HL_SWATH 段), 每段连续折线构成一个 Swath。

    转弯曲线通常以 0.01 m 离散, 点数很多; 按 min_step 抽稀(远小于幅宽/2)
    后再缓冲, 几何误差可忽略且显著降低缓冲耗时。
    用 Swath 承载只是为了复用 OBJ_FieldCoverage 的多折线一次性缓冲求并集,
    width 取机具幅宽。
    """
    swaths = f2c.Swaths()
    if path is None or path.size() == 0 or width <= 0.0:
        return swaths

    pts = []
    last_end = None
    section_end = None

    def flush():
        nonlocal section_end
        if (pts and section_end is not None
                and pts[-1].distance(section_end) > 1e-9):
            pts.append(section_end)
        if len(pts) >= 2:
            line = f2c.LineString(f2c.VectorPoint(pts))
            if line.length() > 1e-9:
                swaths.append(line, width)
        pts.clear()
        section_end = None

    for i in range(path.size()):
        state = path.getState(i)
        # SWATH 是作业行本身; 其余(TURN / HL_SWATH)属于地头路径
        if state.type == f2c.PathSectionType_SWATH:
            flush()
            last_end = None
            continue
        start, end = state.point, state.atEnd()
        if pts and start.distance(last_end) > 1e-3:
            # 与上一段地头路径不连续: 拆成独立折线
            flush()
            last_end = None
        if not pts:
            pts.append(start)
        last_end = end
        section_end = end
        if end.distance(pts[-1]) >= min_step:
            pts.append(end)
    flush()
    return swaths


def full_field_coverage_metrics(field, swaths, path, field_all=None,
                                headland=None, cov_width=None):
    """计算全地块覆盖率 coverage_field 与地头覆盖率 headland_coverage。

    field:     参考作业区(通常为 mainland / 分解后的作业子区域并集)
    swaths:    作业区内的作业带
    path:      完整路径(从中提取地头路径 TURN / HL_SWATH 段)
    field_all: 完整地块(障碍已作为内环扣除, 即 地块 − 障碍);
               省略时退化为 field, 此时 headland 为空
    headland:  地头区域; 省略时取 field_all − field
    cov_width: 机具幅宽(米); 省略时取 swaths 第一条的宽度
    """
    work_cells = _as_cells(field)
    full_cells = _as_cells(field_all) if field_all is not None else work_cells

    if cov_width is None or cov_width <= 0.0:
        cov_width = (swaths.at(0).getWidth()
                     if swaths is not None and swaths.size() > 0 else 0.0)

    hl_swaths = _headland_path_swaths(path, cov_width)

    # coverage_field 分子 = 作业行 ∪ 地头路径压过的并集
    combined = swaths.clone() if swaths is not None else f2c.Swaths()
    if hl_swaths.size() > 0:
        combined.append(hl_swaths)
    coverage_field = _coverage_rate(full_cells, combined)

    # headland_coverage 分母 = 地块 − 作业区; 分子 = 地头路径覆盖
    if headland is not None:
        hl_cells = _as_cells(headland)
    elif _safe_area(full_cells) > 0.0 and _safe_area(work_cells) > 0.0:
        try:
            hl_cells = full_cells.difference(work_cells)
        except Exception:
            hl_cells = f2c.Cells()
    else:
        hl_cells = f2c.Cells()
    headland_coverage = _coverage_rate(hl_cells, hl_swaths)

    return {
        "coverage_field": min(1.0, max(0.0, coverage_field)),
        "headland_coverage": min(1.0, max(0.0, headland_coverage)),
    }


# ---------------------------------------------------------------------------
# 2. 重叠率
# ---------------------------------------------------------------------------
def overlap_metrics(field, swaths, covered_area_m2=None):
    """计算重叠率。

    field:  F2CCell / F2CCells, 参考地块(通常为作业区)
    swaths: F2CSwaths, 规划出的作业带
    covered_area_m2: 已算好的覆盖并集面积(可省略, 内部重算)

    重复作业面积 = Σ单条作业带覆盖面积 − 覆盖并集面积。
    返回 dict: overlap_rate(相对覆盖面积) / overlap_area_m2 /
                overlap_of_field_rate(相对参考区面积)
    """
    field = _as_cells(field)
    field_area = _safe_area(field)
    if field_area <= 0.0 or swaths is None or swaths.size() == 0:
        return {"overlap_rate": 0.0, "overlap_area_m2": 0.0,
                "overlap_of_field_rate": 0.0, "field_area_m2": field_area}

    if covered_area_m2 is None:
        covered_area_m2 = coverage_metrics(field, swaths)["covered_area_m2"]

    # 每条作业带单独与参考区求交后再求和: 并集之外的部分即重复覆盖。
    area_sum = 0.0
    for i in range(swaths.size()):
        area_sum += _safe_area(swaths.at(i).areaCovered(field))

    overlap_area = max(0.0, area_sum - covered_area_m2)
    return {
        "overlap_rate": (overlap_area / covered_area_m2
                         if covered_area_m2 > 0.0 else 0.0),
        "overlap_area_m2": overlap_area,
        "overlap_of_field_rate": overlap_area / field_area,
        "field_area_m2": field_area,
    }


# ---------------------------------------------------------------------------
# 3 & 4. 非作业行程占比 / 转弯次数
# ---------------------------------------------------------------------------
def path_metrics(path):
    """从完整 Path 统计作业/非作业行程与转弯次数。

    PathSectionType:
      SWATH / HL_SWATH -> 作业段
      TURN             -> 非作业段(转弯 + 作业带间连接)

    返回 dict: work_length_m / nonwork_length_m / total_length_m /
                nonwork_ratio / n_turns
    """
    if path is None or path.size() == 0:
        return {"work_length_m": 0.0, "nonwork_length_m": 0.0,
                "total_length_m": 0.0, "nonwork_ratio": 0.0, "n_turns": 0}

    work_len = 0.0
    nonwork_len = 0.0
    n_turns = 0
    prev_turn = False

    for i in range(path.size()):
        state = path.getState(i)
        length = abs(float(state.len))
        if _is_turn(state):
            nonwork_len += length
            if not prev_turn:
                n_turns += 1
            prev_turn = True
        else:
            work_len += length
            prev_turn = False

    total = work_len + nonwork_len
    return {
        "work_length_m": work_len,
        "nonwork_length_m": nonwork_len,
        "total_length_m": total,
        "nonwork_ratio": nonwork_len / total if total > 0.0 else 0.0,
        "n_turns": n_turns,
    }


# ---------------------------------------------------------------------------
# 5. 单位面积作业时间
# ---------------------------------------------------------------------------
def time_metrics(path, area_m2, work_speed=None, turn_speed=None):
    """按路径速度模型计算时间及单位面积作业时间。

    path:       完整 Path
    area_m2:    参考区面积(通常为作业区面积)
    work_speed: 作业段统一速度(m/s); None 表示使用 PathState.velocity
    turn_speed: 非作业段统一速度(m/s); None 表示使用 PathState.velocity

    返回 dict: work_time_s / nonwork_time_s / total_time_s /
                time_per_ha_h(总时间/面积) / work_time_per_ha_h(仅作业时间/面积)
    """
    work_time = 0.0
    nonwork_time = 0.0

    if path is not None:
        for i in range(path.size()):
            state = path.getState(i)
            length = abs(float(state.len))
            is_turn = _is_turn(state)
            speed = turn_speed if is_turn else work_speed
            if speed is None or speed <= 0.0:
                speed = float(state.velocity)
                if speed <= 0.0:
                    speed = 1.0
            duration = length / speed
            if is_turn:
                nonwork_time += duration
            else:
                work_time += duration

    total_time = work_time + nonwork_time
    area_ha = area_m2 / 10000.0
    return {
        "work_time_s": work_time,
        "nonwork_time_s": nonwork_time,
        "total_time_s": total_time,
        "time_per_ha_h": (total_time / 3600.0 / area_ha
                          if area_ha > 0.0 else 0.0),
        "work_time_per_ha_h": (work_time / 3600.0 / area_ha
                               if area_ha > 0.0 else 0.0),
    }


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def evaluate_plan(field, swaths, path, work_speed=None, turn_speed=None,
                  planning_time_s=None, field_all=None, headland=None,
                  cov_width=None):
    """计算一次规划结果的全部评价指标。

    field:   F2CCell / F2CCells, 参考地块(通常为扣除地头后的作业区)
    swaths:  F2CSwaths, 规划出的作业带
    path:    F2CPath, 完整可行驶路径
    planning_time_s: 规划算法耗时(秒), 可用 Timer 测量后传入
    field_all: 完整地块(地块 − 障碍), 用于 coverage_field /
               headland_coverage; 省略时退化为 field
    headland:  地头区域; 省略时取 field_all − field
    cov_width: 机具幅宽(米), 用于缓冲地头路径; 省略时取 swaths 宽度

    返回 dict, 字段见模块文档。新增:
      coverage_work     = 现有 coverage_rate(作业区覆盖率)
      coverage_field    = 全地块覆盖率
      headland_coverage = 地头覆盖率
    """
    metrics = _empty_metrics()

    cov = coverage_metrics(field, swaths)
    ov = overlap_metrics(field, swaths, cov["covered_area_m2"])
    pm = path_metrics(path)
    tm = time_metrics(path, cov["field_area_m2"], work_speed, turn_speed)
    fc = full_field_coverage_metrics(
        field, swaths, path, field_all=field_all, headland=headland,
        cov_width=cov_width)

    metrics.update(cov)
    metrics.update(ov)
    metrics.update(pm)
    metrics.update(tm)
    metrics.update(fc)
    metrics["coverage_work"] = metrics["coverage_rate"]
    metrics["planning_time_s"] = planning_time_s
    return metrics


def format_metrics(metrics, area_label="作业区"):
    """把指标 dict 格式化为一行中文日志。"""
    if not metrics:
        return ""
    time_txt = ("--" if metrics.get("planning_time_s") is None
                else f"{metrics['planning_time_s']:.2f} s")
    return (
        f"评价指标: 覆盖率({area_label}) "
        f"{metrics.get('coverage_work', metrics['coverage_rate']) * 100:.2f}% | "
        f"全地块覆盖率 {metrics.get('coverage_field', 0.0) * 100:.2f}% | "
        f"地头覆盖率 {metrics.get('headland_coverage', 0.0) * 100:.2f}% | "
        f"重叠率(占覆盖) {metrics['overlap_rate'] * 100:.2f}% | "
        f"非作业行程 {metrics['nonwork_ratio'] * 100:.2f}% | "
        f"转弯 {metrics['n_turns']} 次 | "
        f"单位面积作业时间 {metrics['time_per_ha_h']:.3f} h/ha | "
        f"计算耗时 {time_txt}"
    )
