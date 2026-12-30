"""Independent physical checks for the only exact three-Petzval solutions.
Gaps are assessed at the radii required by the new beams, with all
cemented caps sharing a common radius. These are trial geometries, not
submission files. The diagnostic does not borrow the old clear apertures.
"""

import sys, json
from pathlib import Path
import numpy as np
from r5ast_module import G, catalogue, Module, assess, au, save
from r5ast_inc import critical
from r5ast_lines import catalog


def mechanics(report, fields=np.arange(15), nr=16, nt=64):
    model = au.System(report)
    pupil, weight = au.pupil(nr, nt, True)
    radii = np.zeros(len(model.R))
    distance, cos2, dist, aim = np.inf, np.inf, [], 0.0
    for t in fields:
        for j in range(3):
            pt, rad, dt, ct, err = model.trace(t, j, pupil)
            radii = np.maximum(radii, rad)
            distance = min(distance, dt)
            cos2 = min(cos2, ct)
            aim = max(aim, err)
            if j == 1:
                dist.append(float(pt[1, 0] / (model.efl * np.tan(np.deg2rad(t))) - 1.0) if t else 0.0)
    caps = radii.copy()
    # Connected components of the lens graph.
    for e in report["geometry"]["elements"] * 2:
        sl = slice(e["front_surface"], e["back_surface"] + 1)
        caps[sl] = caps[sl].max()
    c = np.array([0 if not r else 1.0 / r for r in model.R])
    cut = abs(c) * caps
    assert np.max(cut) < 1.0, cut

    def sag(i, r):
        return c[i] * r * r / (1.0 + np.sqrt(1.0 - (c[i] * r) ** 2))

    live = [(i, j) for i in range(len(c)) for j in range(i + 1, len(c))]
    contacts = []
    for i, j in live:
        a = min(caps[i], caps[j])
        dz = model.z[j] - model.z[i]
        edge = dz + sag(j, a) - sag(i, a)
        contacts.append((float(min(dz, edge)), i + 1, j + 1, float(edge), float(dz), float(a)))
    w = np.array([min(j[-2], j[-3]) for j in contacts if j[2] - j[1] == 1])
    # CT, edge and air clearances for the actual groups.
    front = {e["front_surface"] for e in report["geometry"]["elements"]}
    front_mask = np.array([k in front for k in range(len(c) - 1)])
    d = np.diff(model.z)
    sep = np.where(front_mask, np.minimum(w - 1.0, d[:-1] - 2.0), w)
    return dict(
        max_cap=float(cut.max()),
        max_dist=float(np.max(abs(np.array(dist)))),
        min_t=float(distance),
        cos2=float(cos2),
        max_miss=float(aim),
        radii=radii.tolist(),
        common_radius=caps.tolist(),
        BFD=float(d[-1]),
        track=float(model.z[-1]),
        least_contact=sorted(contacts)[:5],
        clearance=sep.tolist(),
        min_sep=float(sep.min()),
        n_rays_per_field_color=int(len(weight)),
        fields=list(map(float, fields)),
    )


def run(tag="r5ast_support"):
    B = Module()
    raw = json.loads(Path("runs/r5ast_lines.json").read_bytes())
    spec, aliases = catalog()
    assert np.array_equal(np.asarray(spec, float), G[catalogue])
    rows = []
    for item in raw["cases"]:
        I = catalogue[[item["i"], item["j"]]]
        for sol in item["solutions"]:
            array = np.asarray(sol["shape"], float)
            c7, c8, c10, t4, t5 = array
            y = np.array([t4 / G[I[0], 1], c8, 0.0, 0.0])
            c, d = B.form(G[I], y)
            assert (
                np.max(abs(c - [c7, c8, c8, c10])) < 5.0e-13 and np.max(abs(d - [t4, 0.0, t5])) < 1.0e-11
            )
            rep = B.direct(I, y, True)
            rec = dict(ordered=item["glass"], sign=sol["sign"], control=y.tolist(), shape=array.tolist())
            try:
                rec["score16"] = assess(rep)
                rec["score32"] = assess(rep, 32, 128)
                rec["mech"] = mechanics(rep)
                rec["critical"] = critical(rep)
                print(
                    "support",
                    sol["sign"],
                    rec["score16"]["score"],
                    rec["score32"]["score"],
                    rec["score32"]["blue_red_um"][-1],
                    rec["mech"]["min_sep"],
                    rec["mech"]["track"],
                    rec["mech"]["max_dist"],
                    rec["critical"]["peak"],
                    flush=True,
                )
            except (ValueError, AssertionError) as e:
                print("unphysical", e, flush=True)
                rec["failed"] = str(e)
            rows.append(rec)
    save(tag, dict(src="r5ast_lines", cases=rows))


if __name__ == "__main__":
    run(*sys.argv[1:])
