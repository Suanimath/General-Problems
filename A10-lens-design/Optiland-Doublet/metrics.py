"""Read only saved results. Export a prescription table and cross-checked metric summaries."""
from pathlib import Path
import csv
import hashlib
import json
import math


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def report():
    baseline = read("runs/leaderboard.json")
    best = min(r["score"] for r in baseline["rows"])
    rows = []
    for path in sorted(Path("models").glob("*.report.json")):
        label = path.name.split(".")[0]
        r = read(path)
        if not (r["eligible"] and r["official"] and r["score"] is not None):
            continue
        scores = r["field_metrics"]
        a = r["paraxial"]
        g = r["geometry"]
        vals = {item["name"]: item["value"] for item in r["constraints"]}
        m = sum(item["rms_mm"]**2 for item in scores) / (3 * 0.020**2)
        assert abs(r["score"] - m) < 1.0e-13
        row = dict(name=label, score=m, rms_um=20 * math.sqrt(m),
                   field0_um=scores[0]["rms_mm"] * 1000,
                   field15_um=scores[1]["rms_mm"] * 1000,
                   field3_um=scores[2]["rms_mm"] * 1000,
                   EFL_mm=a["efl_mm"], EPD_mm=a["entrance_pupil_diameter_mm"],
                   FC_mm=a["axial_FC_mm"], F_number=a["f_number"],
                   track_mm=g["total_track_mm"], BFD_mm=g["bfd_mm"],
                   max_distortion_pct=vals["maximum_absolute_distortion_fraction"] * 100,
                   sha256=digest("models/" + label + ".optiland.json"))
        row["score"] = r["score"]
        rows.append(row)
    rows.sort(key=lambda q: q["score"])
    with Path("runs/eligible.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    winner = rows[0]
    label = winner["name"]
    rx = read("models/" + label + ".report.json")["prescription"]
    with Path("runs/prescription_" + label + ".csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["surface", "stop", "radius_mm", "thickness_after_mm",
                         "material_after", "clear_radius_mm"])
        for j, surface in enumerate(rx["surfaces"]):
            mat = surface["material_after"]
            if isinstance(mat, dict):
                mat = mat["catalog"] + ":" + mat["name"]
            writer.writerow([j, j == rx["stop_surface"], surface["radius_mm"] or "plane",
                             surface["thickness_after_mm"], mat, surface["clear_radius_mm"]])
    summary = dict(best_local=winner, source=baseline["url"], read_utc=baseline["read_utc"],
                   best_public=best, delta=winner["score"] - best,
                   relative_gain_percent=(1 - winner["score"] / best) * 100,
                   submitted_by_agent=False)
    Path("runs/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    report()
