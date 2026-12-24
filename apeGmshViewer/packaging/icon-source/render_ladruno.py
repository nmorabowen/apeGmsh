"""Render the Ladruño STL in perspective, from above, looking onto its twisted top.

usage: render_ladruno.py STL OUT.png COLOR AZ EL [--mesh] [--size N]
AZ: degrees around z (0 = camera on +x side), EL: degrees above the horizon.
Transparent background; the model fills most of the frame.
"""
import math
import sys

import numpy as np
import pyvista as pv

stl, out, color, az, el = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
mesh_lines = "--mesh" in sys.argv
size = int(sys.argv[sys.argv.index("--size") + 1]) if "--size" in sys.argv else 1024

m = pv.read(stl)
m = m.translate(-np.array(m.center), inplace=False)
p = pv.Plotter(off_screen=True, window_size=(size, size), lighting="none")
p.add_mesh(m, color=color, smooth_shading=True, split_sharp_edges=True, feature_angle=25,
           ambient=0.28, diffuse=0.8, specular=0.18, specular_power=18)
if mesh_lines:
    # a structured grid laid on the twisted top: its straight rulings, drawn as a light mesh
    b = m.bounds
    x0, x1, y0, y1, z1 = b[0], b[1], b[2], b[3], b[5]
    h = z1 - b[4]
    lines = []
    n = 8
    for i in range(n + 1):
        for along_x in (True, False):
            pts = []
            for s in np.linspace(0, 1, 30):
                u, v = (s, i / n) if along_x else (i / n, s)
                x = x0 + u * (x1 - x0); y = y0 + v * (y1 - y0)
                z = b[4] + h - h * u * (1 - v) + h * 0.004
                pts.append((x, y, z))
            lines.append(pv.lines_from_points(np.array(pts)))
    grid = lines[0].merge(lines[1:])
    p.add_mesh(grid, color="#ffffff", opacity=0.35, line_width=max(1, size // 512))

L = m.length
r = L * 2.2
a, e = math.radians(az), math.radians(el)
cam = (r * math.cos(e) * math.cos(a), r * math.cos(e) * math.sin(a), r * math.sin(e))
p.camera_position = [cam, (0, 0, -L * 0.04), (0, 0, 1)]
p.camera.view_angle = 30
p.add_light(pv.Light(position=(cam[0] * .3 - L, cam[1] * .3 + L * .6, L * 3), focal_point=(0, 0, 0), intensity=0.95))
p.add_light(pv.Light(position=(cam[0], cam[1], cam[2] * .6), focal_point=(0, 0, 0), intensity=0.35))
p.screenshot(out, transparent_background=True)
p.close()
print(out)
