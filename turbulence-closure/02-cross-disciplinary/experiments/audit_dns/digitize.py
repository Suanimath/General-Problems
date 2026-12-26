"""Read bar heights, not raw data, from Fig. 2 of the arXiv main PDF."""
import re
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import sys
from xml.etree import ElementTree


def heights(pdf):
    with TemporaryDirectory() as folder:
        file = Path(folder) / "bars.svg"
        run(["pdftocairo", "-f", "4", "-l", "4", "-svg", str(pdf), str(file)], check=True)
        root = ElementTree.parse(file)
    bars = []
    for node in root.iter():
        if not node.tag.endswith("}path") or node.attrib.get("fill-rule") != "nonzero":
            continue
        coords = re.findall(r"[ML]\s+([-\d.]+)\s+([-\d.]+)", node.attrib["d"])
        if len(coords)<4:
            continue
        x, y = map(float, coords[0])
        width = float(coords[1][0])-x
        if 186.6 < y < 186.8 and 5.6 < width < 5.8:
            bars.append((x, y-float(coords[2][1])))
    for name, left in [("tau12", 117), ("P", 192), ("Z", 380)]:
        heights = {round((x-left)/7.11): h for x,h in bars if left < x < left+29}
        print(name, *[f"NGM{m*2} ≈ {heights[m]/heights[0]:.4f}" for m in [2, 3]])


if __name__ == "__main__":
    heights(sys.argv[1])
