"""Validate local evidence before packaging. Requires only the Python standard library."""
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote


def read_json(path):
    return json.loads(Path(path).read_text())


def validate():
    rows = list(csv.DictReader(Path('runs/eligible.csv').open()))
    assert rows and rows[0]["name"] == "plane"
    delta = []
    for row in rows:
        name = row["name"]
        lens = Path("models/" + name + ".optiland.json")
        report = read_json("models/" + name + ".report.json")
        audit = read_json("runs/independent_" + name + ".json")
        score = float(row["score"])
        assert report["official"] and report["eligible"] and not report["violations"]
        assert report["score"] == score
        assert report["evaluator_version"] == "2.1.0" and report["challenge"] == "doublet"
        assert abs(float(row["EPD_mm"]) - 12.5) < 1.e-10
        assert hashlib.sha256(lens.read_bytes()).hexdigest() == row["sha256"]
        assert abs(audit["independent_score"] - score) < 5.e-13
        assert audit["locked_score"] == score and len(audit["fields"]) == 3
        assert audit["min_travel_mm"] > -1.e-8 and audit["min_radial_margin_mm"] > -1.e-8
        assert len(list(csv.DictReader(Path("runs/independent_" + name + ".csv").open()))) == 25
        delta.append(abs(audit["independent_score"] - score))
    atlas = read_json("runs/atlas.json")
    assert atlas["complete"] and atlas["unordered_pairs"] == 1124250
    board = read_json("runs/finalboard.json")
    for name in ("plane", "margin"):
        assert read_json("models/" + name + ".report.json")["score"] < board["rows"][0]["score"]
    for file in Path(".").glob("*.md"):
        for link in re.findall(r'\]\(([^)\s]+)\)', file.read_text()):
            if link.startswith(("https:", "http:", "#")):
                continue
            assert Path(unquote(link)).is_file(), (file, link)
    print("validated", len(rows), "eligible files and dense independent checks")
    print("worst delta", max(delta), "published design", rows[0]["name"], rows[0]["score"])


if __name__ == "__main__":
    validate()
