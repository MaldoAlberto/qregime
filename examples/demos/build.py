"""Put data.json inside template.html and write index.html, a page that works offline.

    python examples/demos/build.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "data.json")) as f:
    data = json.dumps(json.load(f), separators=(",", ":")).replace("</", "<\\/")
with open(os.path.join(HERE, "template.html")) as f:
    page = f.read()
with open(os.path.join(HERE, "index.html"), "w") as f:
    f.write(page.replace("/*DATA*/", data))
