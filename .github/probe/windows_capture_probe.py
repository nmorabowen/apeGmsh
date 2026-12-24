"""V5 gate (windows-latest): can the built apeGmshViewer draw WebGL2 stills on a
GitHub Windows runner? Loads agent_view.py by path (no apeGmsh install), renders
a mesh and a contour shot of the committed ladruno_quad2d pair, and reports each
PNG's size and distinct colours. Exit 0 only when both PNGs are non-blank."""
import importlib.util
import json
import sys
from pathlib import Path

from PIL import Image

root = Path(__file__).resolve().parents[2]
spec_ = importlib.util.spec_from_file_location("agent_view", root / "src" / "apeGmsh" / "agent_view.py")
agent_view = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(agent_view)

fx = root / "apeGmshViewer" / "fixtures"
out = Path(sys.argv[1])
spec = {
    "spec": "apegmsh-view/1", "chrome": "model", "size": [640, 360],
    "files": {"model": str(fx / "ladruno_quad2d.h5"), "results": str(fx / "ladruno_quad2d.ladruno")},
    "shots": [
        {"name": "mesh", "camera": "top"},
        {"name": "contour", "camera": "top", "stage": 0, "step": "last",
         "contour": {"field": "DISPLACEMENT", "component": "x"}},
    ],
}
manifest = agent_view.render_stills(spec, out, timeout=600)
ok = True
for shot in manifest["shots"]:
    png = out / shot["png"]
    distinct = len(set(Image.open(png).convert("RGB").getdata()))
    print(f"{shot['name']}: {png.stat().st_size} bytes, {distinct} distinct colours")
    ok &= distinct > 8
print(json.dumps([s.get("contour") for s in manifest["shots"]], indent=1)[:2000])
sys.exit(0 if ok else 1)
