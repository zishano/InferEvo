"""Build explorer.html: embed model.json into explorer.src.html (one
self-contained, offline page).

    python outlook/O008_explorer/build.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
model = json.loads((HERE / "model.json").read_text())
page = (HERE / "explorer.src.html").read_text()
assert page.count("/*MODEL*/null") == 1
(HERE / "explorer.html").write_text(page.replace("/*MODEL*/null", json.dumps(model, ensure_ascii=False)))
print("wrote", HERE / "explorer.html")
