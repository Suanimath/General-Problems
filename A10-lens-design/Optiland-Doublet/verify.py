"""Export Optiland JSON. Re-open that file before invoking the pinned evaluator."""
import json
import sys
from pathlib import Path

from base import load, measure, names
from examples.make_optiland_exports import _relative_glass_paths
from optiland.fileio import save_optiland_file
from prescription import build_optic
from challenge_evaluator import evaluate_design


def spec(name):
    z, indices, mode = load(name)
    doc = json.loads(Path("models/" + name + ".json").read_text())
    rms, _, state = measure(z, indices, mode, 5, doc["eps"])
    front = mode in (10, 15)
    back = mode in (11, 16)
    bonded = 5 <= mode <= 8 or mode >= 15
    slot = 3 if back else mode % 5

    def material(idx):
        catalog, key = names[idx].split(":", 1)
        return dict(name=key, catalog=catalog)

    def air_stop(thickness):
        return dict(material_after="AIR", radius_mm=None,
                    thickness_after_mm=thickness, clear_radius_mm=state[8])

    rows = []
    stop = -1
    for j in range(4):
        if bonded and j == 1:
            continue
        if j == slot or (bonded and slot == 1 and j == 2):
            stop = len(rows)
        split = slot == 4 and j == 1
        rows.append(dict(
            material_after=material(indices[j // 2]) if j % 2 == 0 else "AIR",
            radius_mm=1.0 / state[j] if state[j] else None,
            thickness_after_mm=state[4 + j] * (state[11] if split else 1.0),
            clear_radius_mm=state[12 + j // 2],
        ))
        if split:
            stop = len(rows)
            rows.append(air_stop(state[5] * (1 - z[7])))

    if front:
        assert state[0] > 0 and slot == 0
        rows.insert(0, air_stop(0.0))
        stop = 0
    if back:
        assert state[3] < 0 and slot == 3
        rows[-1]["thickness_after_mm"] = 0.0
        stop = len(rows)
        rows.append(air_stop(state[7]))

    assert stop >= 0
    rows[stop]["clear_radius_mm"] = state[8]
    return dict(name="Achromatic doublet " + name, surfaces=rows,
                stop_surface=stop, stop_radius_mm=state[8]), rms


def write_lens(name, path):
    prescription, rms = spec(name)
    lens = build_optic(prescription, (0, 1.5, 3))
    for j, surface in enumerate(lens.surfaces.surfaces[1:-1]):
        if j != prescription["stop_surface"]:
            surface.aperture = None

    save_optiland_file(lens, str(path))
    payload = json.loads(path.read_text())
    _relative_glass_paths(payload)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return rms


def export(name):
    path = Path("models/" + name + ".optiland.json")
    rms = write_lens(name, path)
    print(name, "native", rms, (rms / 20.0) ** 2)

    report = evaluate_design(json.loads(path.read_text()), challenge="doublet")
    report_path = Path("models/" + name + ".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(name, report["status"], "locked", report["official"], "score",
          report["score"], str(report["violations"])[:500])
    if report["score"] is not None:
        radii = [field["rms_mm"] * 1.e3 for field in report["field_metrics"]]
        print("difference", report["score"] - (rms / 20.0) ** 2, "rms", radii)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        export(name)
