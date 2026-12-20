#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 data/地块轨迹geojson/ 下的 GeoJSON 地块/轨迹数据导入现有目录结构。

输入(每个作业日一对文件):
    <ID>_<日期>_<设备>_polygon.geojson   WGS84 经纬度多边形(一个文件可含多块地)
    <ID>_<日期>_<设备>_track.geojson     WGS84 轨迹点(properties: time/is_work/speed)

输出(与实验地块数据一致, 网页工具可直接识别; 按是否有内环自动分类):
    data/实验地块数据/<有障碍物|无障碍物>/<字段名>/<字段名>bdypt.csv   id,lon,lat,x,y
    data/实验地块数据/<有障碍物|无障碍物>/<字段名>/<字段名>holes.json   可选: 内环(洞)
    data/实验地块数据/<有障碍物|无障碍物>/<字段名>/<字段名>track.csv    可选: 作业轨迹点

字段名 = polygon 文件名去掉 _polygon 后加 _p<序号>, 例如:
    SA22024188_2026-03-10_8_p0

坐标: CSV 中 lon/lat 为 WGS84; x/y 为 Web Mercator 米(与已有 bdypt.csv 一致)。

用法:
    python import_geojson_fields.py                     # 全量导入(含轨迹)
    python import_geojson_fields.py --no-tracks         # 只导入地块边界
    python import_geojson_fields.py --dry-run           # 只打印, 不写文件
    python import_geojson_fields.py --src <目录> --dst <目录>
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

WEB_MERCATOR_R = 20037508.342789244

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent          # tutorials/python/
PROJECT_ROOT = SCRIPT_DIR.parent.parent               # /home/jiao/Fields2Cover/
DEFAULT_SRC = PROJECT_ROOT / "data" / "地块轨迹geojson"
DEFAULT_DST = PROJECT_ROOT / "data" / "实验地块数据"


# ---------------------------------------------------------------------------
# 几何 / 坐标工具
# ---------------------------------------------------------------------------
def lonlat_to_web_mercator(lon, lat):
    """WGS84 经纬度 -> Web Mercator 米(epsg:3857)。"""
    x = lon * WEB_MERCATOR_R / 180.0
    y = math.log(math.tan((90.0 + lat) * math.pi / 360.0)) * WEB_MERCATOR_R / math.pi
    return x, y


def clean_ring(ring):
    """去掉连续重复点(保留首尾闭合), 返回 [[lon,lat], ...]。"""
    pts = []
    for p in ring:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            continue
        ll = [float(p[0]), float(p[1])]
        if not pts or ll != pts[-1]:
            pts.append(ll)
    if len(pts) >= 2 and pts[0] != pts[-1]:
        pts.append(pts[0][:])
    return pts


def ring_area_m2(ring):
    """球的近似面积(米^2), 只用于统计/过滤退化环。"""
    if len(ring) < 4:
        return 0.0
    lat0 = sum(p[1] for p in ring) / (len(ring) - 1)
    mx = 111320.0 * math.cos(math.radians(lat0))
    my = 110540.0
    s = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        s += (x1 * mx) * (y2 * my) - (x2 * mx) * (y1 * my)
    return abs(s) / 2.0


def point_in_rings(pt, outer, holes):
    """射线法判断点是否在外环内且不在任何内环内。"""
    def inside(ring):
        x, y = pt
        res = False
        for i, (x1, y1) in enumerate(ring):
            x2, y2 = ring[(i + 1) % len(ring)]
            if (y1 > y) != (y2 > y) and \
                    x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                res = not res
        return res

    return inside(outer) and not any(inside(h) for h in holes)


def iter_polygons(geometry):
    """GeoJSON 几何 -> 逐个 Polygon 的 rings 列表(外环 + 内环)。"""
    if not geometry:
        return
    t = geometry.get("type")
    if t == "Polygon":
        yield geometry.get("coordinates") or []
    elif t == "MultiPolygon":
        for poly in geometry.get("coordinates") or []:
            yield poly


# ---------------------------------------------------------------------------
# 写出
# ---------------------------------------------------------------------------
def write_boundary_csv(path, outer, holes):
    """写 <字段名>bdypt.csv; 有洞时同时写 <字段名>holes.json。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "lon", "lat", "x", "y"])
        for i, (lon, lat) in enumerate(outer, 1):
            x, y = lonlat_to_web_mercator(lon, lat)
            w.writerow([i, f"{lon:.8f}", f"{lat:.8f}",
                        f"{x:.2f}", f"{y:.3f}"])

    holes_path = path.with_name(path.name.replace("bdypt.csv", "holes.json"))
    if holes:
        with open(holes_path, "w", encoding="utf-8") as f:
            json.dump(holes, f, ensure_ascii=False)
    elif holes_path.exists():
        holes_path.unlink()  # 旧洞文件残留会误导 csv_to_field


def write_track_csv(path, points):
    """写作业轨迹点(time,lon,lat,x,y), 按时间排序。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", "lon", "lat", "x", "y"])
        for t, lon, lat in points:
            x, y = lonlat_to_web_mercator(lon, lat)
            w.writerow([t, f"{lon:.8f}", f"{lat:.8f}",
                        f"{x:.2f}", f"{y:.3f}"])


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def import_field(polygon_file, dst_dir, with_tracks, dry_run, summary):
    base = polygon_file.name.replace("_polygon.geojson", "")
    doc = json.loads(polygon_file.read_text(encoding="utf-8"))

    parcels = []  # [{name, outer, holes}]
    for feature in doc.get("features", []):
        for poly in iter_polygons(feature.get("geometry")):
            if not poly:
                continue
            outer = clean_ring(poly[0])
            holes = [r for r in (clean_ring(h) for h in poly[1:]) if len(r) >= 4]
            if len(outer) < 4 or ring_area_m2(outer) < 1.0:
                summary["skipped_rings"].append(
                    f"{base}: 退化多边形({len(outer)} 点)")
                continue
            parcels.append({"outer": outer, "holes": holes,
                            "area_ha": ring_area_m2(outer) / 10000.0})

    if not parcels:
        summary["skipped_files"].append(polygon_file.name)
        return []

    # 轨迹: 读取作业点并分配到各多边形
    track_by_parcel = [[] for _ in parcels]
    unassigned = 0
    if with_tracks:
        track_file = polygon_file.with_name(base + "_track.geojson")
        if track_file.exists():
            tdoc = json.loads(track_file.read_text(encoding="utf-8"))
            work = []
            for ft in tdoc.get("features", []):
                g = ft.get("geometry") or {}
                if g.get("type") != "Point":
                    continue
                props = ft.get("properties") or {}
                if props.get("is_work") != 1:
                    continue
                c = g.get("coordinates") or []
                if len(c) < 2:
                    continue
                work.append((str(props.get("time", "")), float(c[0]), float(c[1])))
            work.sort(key=lambda p: p[0])

            for t, lon, lat in work:
                hit = -1
                for i, p in enumerate(parcels):
                    if point_in_rings((lon, lat), p["outer"], p["holes"]):
                        hit = i
                        break
                if hit >= 0:
                    track_by_parcel[hit].append((t, lon, lat))
                else:
                    unassigned += 1
        else:
            summary["warnings"].append(f"{base}: 未找到轨迹文件 {track_file.name}")

    made = []
    for i, p in enumerate(parcels):
        fid = f"{base}_p{i}"
        category = "有障碍物" if p["holes"] else "无障碍物"
        fdir = dst_dir / category / fid
        csv_path = fdir / f"{fid}bdypt.csv"
        made.append(fid)
        summary["fields"].append({
            "field": fid,
            "category": category,
            "area_ha": round(p["area_ha"], 4),
            "points": len(p["outer"]),
            "holes": len(p["holes"]),
            "track_points": len(track_by_parcel[i]),
        })
        if dry_run:
            continue
        write_boundary_csv(csv_path, p["outer"], p["holes"])
        if with_tracks and track_by_parcel[i]:
            write_track_csv(fdir / f"{fid}track.csv", track_by_parcel[i])

    if with_tracks:
        summary["tracks"].append({
            "source": base,
            "assigned": sum(len(t) for t in track_by_parcel),
            "unassigned": unassigned,
        })
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(description="导入 GeoJSON 地块/轨迹数据")
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="GeoJSON 源目录")
    ap.add_argument("--dst", default=str(DEFAULT_DST), help="实验地块数据输出目录")
    ap.add_argument("--no-tracks", action="store_true", help="不导入作业轨迹")
    ap.add_argument("--dry-run", action="store_true", help="只统计, 不写文件")
    ap.add_argument("--only", default="", help="只处理文件名包含该字符串的文件")
    args = ap.parse_args(argv)

    src = Path(args.src)
    dst = Path(args.dst)
    if not src.is_dir():
        print(f"错误: 源目录不存在: {src}", file=sys.stderr)
        return 1

    files = sorted(src.glob("*_polygon.geojson"))
    if args.only:
        files = [f for f in files if args.only in f.name]
    if not files:
        print(f"错误: {src} 下没有 *_polygon.geojson", file=sys.stderr)
        return 1

    summary = {"fields": [], "tracks": [], "skipped_rings": [],
               "skipped_files": [], "warnings": []}
    with_tracks = not args.no_tracks

    print(f"源目录: {src}")
    print(f"输出目录: {dst}{'  (dry-run, 不写文件)' if args.dry_run else ''}")
    print(f"轨迹导入: {'是' if with_tracks else '否'}\n")

    for f in files:
        made = import_field(f, dst, with_tracks, args.dry_run, summary)
        print(f"{f.name}: {len(made)} 块地")

    print("\n--- 导入明细 ---")
    print(f"{'字段名':<40} {'面积(ha)':>10} {'边界点':>6} {'洞':>3} {'轨迹点':>7}")
    for r in summary["fields"]:
        print(f"{r['field']:<40} {r['area_ha']:>10.3f} {r['points']:>6} "
              f"{r['holes']:>3} {r['track_points']:>7}")
    total = sum(r["area_ha"] for r in summary["fields"])
    print(f"\n共 {len(summary['fields'])} 块地, 总面积 {total:.2f} ha")

    for r in summary["tracks"]:
        print(f"轨迹 {r['source']}: 分配 {r['assigned']} 点, "
              f"未落入任何地块 {r['unassigned']} 点")
    for w in summary["warnings"]:
        print("⚠ " + w)
    for s in summary["skipped_rings"]:
        print("跳过: " + s)
    for s in summary["skipped_files"]:
        print("跳过文件(无有效多边形): " + s)

    return 0


if __name__ == "__main__":
    sys.exit(main())