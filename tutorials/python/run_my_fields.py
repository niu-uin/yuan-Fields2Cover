#!/usr/bin/env python3
#=============================================================================
#    Copyright (C) 2021-2024 Wageningen University - All Rights Reserved
#                     Author: Gonzalo Mier
#                        BSD-3 License
#=============================================================================
# 说明: 本环境(matplot++ 无头渲染)画不了上万点的大路径,
#       所以这里用 matplotlib 复刻 f2c.Visualizer 的样式(蓝地块+绿作业带+箭头)。
#       输入的 WGS84 lon/lat 经 f2c.Transform.transformToUTM 转成 UTM 投影
#       (Fields2Cover 当前的方式, 核心计算/规划/数据结构全部不变)。
#       每类图输出两个版本:
#         *_route.png / *_path.png          — 绝对 UTM, 真实 Easting(m)/Northing(m),
#                                             与原始 GPS 及 GIS 中的实际位置一一对应。
#         *_route_local.png / *_path_local.png — 局部米制, 以地块质心(面积加权)为
#                                             参考原点, 原点真实 UTM 保留在图标题里,
#                                             可与绝对 UTM 双向换算。

import os, sys, csv, json, tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 确保 venv 也能找到 fields2cover
_SITE = "/usr/lib/python3/dist-packages"
if os.path.exists(os.path.join(_SITE, "fields2cover.py")):
    sys.path.insert(0, _SITE)

import fields2cover as f2c

from evaluation_metrics import Timer, evaluate_plan, format_metrics

# 颜色取自 f2c.Visualizer 实际输出(00015_route.png): 蓝地块 / 绿作业带
FIELD_COLOR = (0.40, 0.66, 0.84)   # ~(102,168,214)
SWATH_COLOR = (0.20, 0.74, 0.11)   # ~(50,189,27)
LINE_COLOR  = (0.50, 0.50, 0.50)   # route 整条骨架(含连接段)


def csv_to_field(csv_path):
    points = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            points.append([float(row['lon']), float(row['lat'])])
    if points and points[0] != points[-1]:
        points.append(points[0].copy())
    rings = [points]
    # 可选内环(洞): 由 import_geojson_fields.py 生成, 放在同名 holes.json
    holes_path = Path(csv_path).with_name(
        Path(csv_path).stem.replace("bdypt", "") + "holes.json")
    if holes_path.exists():
        for hole in json.loads(holes_path.read_text(encoding="utf-8")):
            hole = [[float(pt[0]), float(pt[1])] for pt in hole]
            if hole and hole[0] != hole[-1]:
                hole.append(hole[0].copy())
            if len(hole) >= 4:
                rings.append(hole)
    name = Path(csv_path).stem.replace("bdypt", "")
    geojson = {"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {"Name": name},
        "geometry": {"type": "Polygon", "coordinates": rings}}]}
    tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False)
    json.dump(geojson, tmp); tmp.close()
    fields = f2c.Fields()
    f2c.Parser().importJson(tmp.name, fields)
    os.unlink(tmp.name)
    return fields.front()


def cells_to_rings(cells):
    """F2CCells(绝对UTM米) -> [(xs, ys), ...] 每圈一个多边形。"""
    rings = []
    for c in range(cells.size()):
        cell = cells.getGeometry(c)
        for r in range(cell.size()):
            ring = cell.getGeometry(r)
            xs = [ring.getGeometry(i).getX() for i in range(ring.size())]
            ys = [ring.getGeometry(i).getY() for i in range(ring.size())]
            rings.append((xs, ys))
    return rings


def _ring_signed_area(xs, ys):
    """鞋带公式带符号面积; 取 max(abs) 的一圈即外环(孔洞面积更小)。"""
    return 0.5 * sum(xs[i] * ys[i + 1] - xs[i + 1] * ys[i]
                     for i in range(len(xs) - 1))


def field_centroid_utm(cells):
    """地块外环(绝对UTM)的面积加权质心 = 局部坐标的参考原点(有实际意义)。

    返回 (E, N): 该质心在真实 UTM 下的 Easting / Northing。
    局部坐标 = 绝对 UTM − 质心; 因原点 UTM 已知, 两套坐标可双向换算。
    """
    xs, ys = max(cells_to_rings(cells),
                 key=lambda r: abs(_ring_signed_area(r[0], r[1])))
    a2 = _ring_signed_area(xs, ys)
    cx = sum((xs[i] + xs[i + 1]) * (xs[i] * ys[i + 1] - xs[i + 1] * ys[i])
             for i in range(len(xs) - 1))
    cy = sum((ys[i] + ys[i + 1]) * (xs[i] * ys[i + 1] - xs[i + 1] * ys[i])
             for i in range(len(xs) - 1))
    return (cx / (6.0 * a2), cy / (6.0 * a2))


def route_swaths(route):
    """Route -> 每条作业带的 (起点x,y, 终点x,y)。"""
    out = []
    for i in range(route.sizeVectorSwaths()):
        sws = route.getSwaths(i)
        for j in range(sws.size()):
            p0, p1 = sws.at(j).startPoint(), sws.at(j).endPoint()
            out.append(((p0.getX(), p0.getY()), (p1.getX(), p1.getY())))
    return out


def route_all_swaths(route):
    """Route 中所有作业组合并为一个 F2CSwaths, 用于评价指标。"""
    swaths = f2c.Swaths()
    for i in range(route.sizeVectorSwaths()):
        swaths.append(route.getSwaths(i))
    return swaths


def route_xy(route):
    """Route 整条线(作业带+连接段) -> (xs, ys)。"""
    ls = route.asLineString()
    return ([ls.getGeometry(i).getX() for i in range(ls.size())],
            [ls.getGeometry(i).getY() for i in range(ls.size())])


def path_segments(path):
    """复刻 f2c.Visualizer: 每状态画 point→atEnd 两点, 按 type/dir 变化分段。

    返回 [(xs, ys), ...], 每段是连续 type+dir 相同的状态组。
    path.size()<=1 时返回空列表(原版直接不画线)。
    """
    segments, cur_x, cur_y = [], [], []
    prev = None
    for i in range(path.size()):
        s = path.getState(i)
        key = (s.type, s.dir)
        if prev is not None and key != prev and len(cur_x) >= 2:
            segments.append((cur_x, cur_y))
            cur_x, cur_y = [], []
        cur_x.append(s.point.getX()); cur_y.append(s.point.getY())
        e = s.atEnd()
        cur_x.append(e.getX()); cur_y.append(e.getY())
        prev = key
    if len(cur_x) >= 2:
        segments.append((cur_x, cur_y))
    return segments


def _seg_color(i, n):
    """同 f2c.Visualizer color_linspace: 绿(0,255,0) -> 深(21,15,11)。"""
    t = i / n if n > 0 else 0.0
    return tuple(round((a + (b - a) * t) / 255.0, 3)
                 for a, b in zip((0, 255, 0), (21, 15, 11)))


def plot_route(fid, cells, route, outfile, origin=None):
    """复刻 f2c.Visualizer 的 route 图: 蓝地块 + 灰骨架 + 绿作业带 + 箭头。

    origin=None            → 绝对 UTM Easting/Northing 坐标轴(真实位置, 与 GIS 一致)。
    origin=(E, N)          → 局部坐标: 所有坐标减去该参考原点(地块质心),
                              原点真实 UTM 保留在标题中, 可与绝对坐标双向换算。
    """
    ox, oy = (0.0, 0.0) if origin is None else origin
    if origin is None:
        lx, ly = "Easting (m)", "Northing (m)"
        tag = "UTM m"
    else:
        lx, ly = "x (m)", "y (m)"
        tag = f"local m, origin UTM (E {ox:.2f}, N {oy:.2f})"
    plt.figure(figsize=(8, 6))
    for xs, ys in cells_to_rings(cells):
        plt.plot([x - ox for x in xs], [y - oy for y in ys],
                 color=FIELD_COLOR, linewidth=1.2)
    rx, ry = route_xy(route)
    plt.plot([x - ox for x in rx], [y - oy for y in ry],
             color=LINE_COLOR, linewidth=1.0, zorder=1)
    for (x0, y0), (x1, y1) in route_swaths(route):
        x0, y0 = x0 - ox, y0 - oy
        x1, y1 = x1 - ox, y1 - oy
        plt.plot([x0, x1], [y0, y1], color=SWATH_COLOR, linewidth=1.4, zorder=2)
        dx, dy = x1 - x0, y1 - y0
        L = (dx * dx + dy * dy) ** 0.5
        if L > 0.01:
            ux, uy = dx / L, dy / L
            hl = max(1.5, 0.05 * L)   # 箭头长度(米)
            hw = max(1.0, 0.04 * L)   # 箭头宽度(米)
            plt.arrow(x1 - ux * hl, y1 - uy * hl, ux * hl, uy * hl,
                      head_width=hw, head_length=hl, fc=SWATH_COLOR,
                      ec=SWATH_COLOR, length_includes_head=True, zorder=3)
    plt.axis("equal")
    plt.xlabel(lx)
    plt.ylabel(ly)
    plt.title(f"{fid} route ({tag})")
    plt.savefig(outfile, dpi=110)
    plt.close()


def plot_path(fid, cells, path, outfile, origin=None):
    """复刻 f2c.Visualizer 的 path 图: 蓝地块 + 绿→深渐变路径(按作业/转弯分段)。

    origin=None            → 绝对 UTM Easting/Northing 坐标轴(真实位置)。
    origin=(E, N)          → 局部坐标: 所有坐标减去该参考原点(地块质心),
                              原点真实 UTM 保留在标题中, 可与绝对坐标双向换算。
    """
    ox, oy = (0.0, 0.0) if origin is None else origin
    if origin is None:
        lx, ly = "Easting (m)", "Northing (m)"
        tag = "UTM m"
    else:
        lx, ly = "x (m)", "y (m)"
        tag = f"local m, origin UTM (E {ox:.2f}, N {oy:.2f})"
    plt.figure(figsize=(8, 6))
    for xs, ys in cells_to_rings(cells):
        plt.plot([x - ox for x in xs], [y - oy for y in ys],
                 color=FIELD_COLOR, linewidth=1.2)
    segs = path_segments(path)
    for i, (xs, ys) in enumerate(segs):
        plt.plot([x - ox for x in xs], [y - oy for y in ys],
                 color=_seg_color(i, len(segs) - 1), linewidth=1.2)
    plt.axis("equal")
    plt.xlabel(lx)
    plt.ylabel(ly)
    plt.title(f"{fid} path ({tag})")
    plt.savefig(outfile, dpi=110)
    plt.close()


def find_field_csvs(data_dir):
    """递归查找 <field>/<field>bdypt.csv (兼容 有障碍物/无障碍物 分类子目录)。"""
    return [p for p in sorted(data_dir.rglob("*bdypt.csv"))
            if p.name == f"{p.parent.name}bdypt.csv"]


def main():
    data_dir = Path(__file__).parent / ".." / ".." / "data" / "实验地块数据"
    if not data_dir.exists():
        data_dir = Path("/home/jiao/Fields2Cover/data/实验地块数据")
    # 输出固定到脚本所在目录的 my_results/ (tutorials/python/my_results/)
    output = str(Path(__file__).parent / "my_results")
    target = None
    for i, a in enumerate(sys.argv[1:]):
        if a == "--field" and i + 2 < len(sys.argv): target = sys.argv[i + 2]
        elif a == "--output" and i + 2 < len(sys.argv): output = sys.argv[i + 2]
    out_path = Path(output); out_path.mkdir(parents=True, exist_ok=True)

    csv_files = []
    if target:
        p = data_dir / target / f"{target}bdypt.csv"
        if p.exists(): csv_files.append(str(p))
        else:
            for cand in find_field_csvs(data_dir):
                if cand.parent.name == target:
                    csv_files.append(str(cand))
                    break
    else:
        csv_files = [str(p) for p in find_field_csvs(data_dir)]
    if not csv_files: print(f"未找到CSV: {data_dir}"); return

    for csv_path in csv_files:
        fid = Path(csv_path).stem.replace("bdypt", "")
        field = csv_to_field(csv_path)

        u = field.clone()
        f2c.Transform.transformToUTM(u)

        robot = f2c.Robot(2.0, 6.0, 0.5, 0.2)
        opt = f2c.Options()
        opt.hg_swaths = 3  # 固定地头宽度 = 车宽 × 3 = 6m

        # 在 UTM 米制坐标系下规划(绝对坐标, 单位: 米)
        cells = u.getCellsAbsPosition()
        with Timer() as plan_timer:
            cov_route = f2c.planCovRoute(robot, cells, opt)
            cov_path = f2c.planCovPath(robot, cells, opt)
        planning_time_s = plan_timer.elapsed

        # 评价指标: 参考区 = 扣除地头后的内部作业区(planCovRoute 内部同样使用)
        mainland = f2c.HG_Const_gen().generateHeadlandArea(
            cells, robot.getWidth(), opt.hg_swaths)
        plan_metrics = evaluate_plan(
            mainland, route_all_swaths(cov_route), cov_path,
            planning_time_s=planning_time_s)

        # 局部坐标参考原点 = 地块质心(其真实 UTM 坐标保留, 可双向换算)
        cx, cy = field_centroid_utm(cells)

        # 每种图出两个版本: 真实 UTM(绝对) + 局部米制(以质心为原点)
        plot_route(fid, cells, cov_route, str(out_path / f"{fid}_route.png"))
        plot_route(fid, cells, cov_route, str(out_path / f"{fid}_route_local.png"),
                   origin=(cx, cy))
        plot_path(fid, cells, cov_path, str(out_path / f"{fid}_path.png"))
        plot_path(fid, cells, cov_path, str(out_path / f"{fid}_path_local.png"),
                  origin=(cx, cy))

        print(f"  [{fid}]  {u.area()/10000:.1f}ha  → {out_path}/{fid}_*.png")
        print(f"        局部坐标参考原点(地块质心) UTM(E,N)=({cx:.2f}, {cy:.2f})  "
              f"local = UTM − 原点")
        print(f"        {format_metrics(plan_metrics)}")

    print(f"\n✓ 结果: {out_path.resolve()}/")


if __name__ == "__main__":
    main()