#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
共享规划核心 (planner_core)
===========================
从 webapp 的 plan_field 抽出的完整规划流程, 供 webapp 与 benchmark 共用:

地头生成 → 角度搜索 → 几何形态分析 → (复杂地块)区域分解
→ 作业带生成 + 排序 → Route → Path → 评价指标。

规划参数(params) 约定:
  headland_width:   请求地头宽度(米), None 表示默认
  swath_angle_mode: "auto" 或 "manual"
  swath_angle:      手动作业角度(度)
  sg_obj:           自动角度搜索目标, 默认 "n_swath"(与 webapp 一致)
  route_algorithm:  覆盖顺序算法, 默认 "boustrophedon"
  path_turn_type:   转弯模型, 默认 "reeds_shepp"
"""

import math
import time

import fields2cover as f2c

from field_analysis import (
    analyze_field,
    resolve_headland_width,
    split_headland_plan,
)
from evaluation_metrics import evaluate_plan, format_metrics

ROUTE_ALG_CHOICES = ("boustrophedon", "spiral", "snake")
PP_TURN_CHOICES = ("dubins", "dubins_cc", "reeds_shepp", "reeds_shepp_hc")
SG_OBJ_CHOICES = (
    "n_swath_mod",
    "n_swath",
    "swath_length",
    "field_cov",
    "overlaps",
)
SG_OBJ_CLASSES = {
    "n_swath_mod": f2c.OBJ_NSwathModified,
    "n_swath": f2c.OBJ_NSwath,
    "swath_length": f2c.OBJ_SwathLength,
    "field_cov": f2c.OBJ_FieldCoverage,
    "overlaps": f2c.OBJ_Overlaps,
}


def build_robot(robot_width, cov_width, min_radius=0.5,
                max_diff_curv=0.2, cruise_vel=1.0, turn_vel=1.0):
    """按统一参数构造机器人(第3参必须用 setMinTurningRadius 设置半径)。"""
    robot = f2c.Robot(robot_width, cov_width)
    robot.setMinTurningRadius(min_radius)
    robot.setMaxDiffCurv(max_diff_curv)
    robot.setCruiseVel(cruise_vel)
    robot.setTurnVel(turn_vel)
    return robot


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


def plan_core(robot, cells, params):
    """完整规划流程(地头→角度→分解→作业带→Route→Path→指标)。

    robot:  F2CRobot(由调用方按同一套参数构造)
    cells:  地块 F2CCells(UTM 米制, 障碍为内环)
    params: 规划参数字典, 见模块文档

    返回 dict, 含:
      route / path / swaths / mainland / work_cells_obj /
      strategy / decomp_info / stage_times / metrics
    以及 webapp/benchmark 输出需要的附加字段(best_angle、headland、
    corridor_ha、corridor_ratio、n_swaths、route_len、path_len、log 等)。
    """
    params = params or {}
    swath_angle_mode = params.get("swath_angle_mode", "auto")
    swath_angle = float(params.get("swath_angle", 0.0))
    sg_obj_name = params.get("sg_obj", "n_swath")
    route_algorithm = params.get("route_algorithm", "boustrophedon")
    path_turn_type = params.get("path_turn_type", "reeds_shepp")

    log = []
    stage_times = {}  # 各规划阶段耗时(s), 用于评价指标中的"计算耗时"
    hg = f2c.HG_Const_gen()

    try:
        hw_requested, hw_rings, headland_width = resolve_headland_width(
            params.get("headland_width"), robot.getCovWidth(),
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
        obj = SG_OBJ_CLASSES.get(sg_obj_name, f2c.OBJ_NSwath)()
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

    work_cells = [work_cells_obj.getGeometry(i)
                  for i in range(work_cells_obj.size())]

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

    strategy = {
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
    }
    headland = {
        "requested_m": round(hw_requested, 4),
        "actual_m": round(headland_width, 4),
        "rings": int(hw_rings),
        "spacing_m": round(robot.getCovWidth(), 4),
    }
    return {
        "route": route,
        "path": path,
        "swaths": swaths,
        "mainland": mainland,
        "work_cells_obj": work_cells_obj,
        "strategy": strategy,
        "decomp_info": decomp_info,
        "stage_times": stage_times,
        "metrics": plan_metrics,
        # 附加输出字段(webapp / benchmark 共用)
        "analysis": analysis,
        "best_angle": best_angle,
        "angles_deg": angles_deg,
        "values": values,
        "headland": headland,
        "hw_requested": hw_requested,
        "hw_rings": hw_rings,
        "headland_width": headland_width,
        "corridor_ha": corridor_ha,
        "corridor_ratio": corridor_ratio,
        "n_swaths": int(n_swaths),
        "route_len": route_len,
        "path_len": path_len,
        "planning_time_s": planning_time_s,
        "log": log,
    }
