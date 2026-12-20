#=============================================================================
#    Copyright (C) 2021-2024 Wageningen University - All Rights Reserved
#                     Author: Gonzalo Mier
#                        BSD-3 License
#=============================================================================


import math, os, sys, csv, json, tempfile
import fields2cover as f2c

# --- 从 CSV 导入你的地块数据 (00137) ---
csv_path = os.path.join(
    os.path.dirname(os.path.realpath(__file__)),
    "..", "..", "data", "实验地块数据", "无障碍物", "00137", "00137bdypt.csv")
points = []
with open(csv_path) as f:
    for row in csv.DictReader(f):
        points.append([float(row['lon']), float(row['lat'])])
if points and points[0] != points[-1]:
    points.append(points[0].copy())
geojson = {"type": "FeatureCollection", "features": [{
    "type": "Feature", "properties": {"Name": "00137"},
    "geometry": {"type": "Polygon", "coordinates": [points]}}]}
tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False)
json.dump(geojson, tmp); tmp.close()
fields = f2c.Fields()
f2c.Parser().importJson(tmp.name, fields)
os.unlink(tmp.name)
field = fields.front()
# --- 导入完成 ---

f2c.Transform.transformToUTM(field)
cells = field.getField()

robot = f2c.Robot(2.0, 6.0)

print("####### Tutorial 3.1 Constant width headland generator ######")
print(f"地块 00137, 面积: {cells.area():.0f} m²")

const_hl = f2c.HG_Const_gen()
# 地头宽度固定为 3×车宽 = 6.0m, 与 run_my_fields.py 的 hg_swaths=3 一致
hl_width = 3.0 * robot.getWidth()
no_hl = const_hl.generateHeadlands(cells, hl_width)
print("完整面积: ", cells.area(), f", 地头宽度: {hl_width:.1f}m",
    ", 去除地头后: ", no_hl.area())

f2c.Visualizer.figure()
f2c.Visualizer.plot(cells)
f2c.Visualizer.plot(no_hl)
f2c.Visualizer.axis_equal()
f2c.Visualizer.save("Tutorial_3_1_00137.png")