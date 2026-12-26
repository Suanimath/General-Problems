"""No GPU or raw data needed. Test planning, identities and all published signed results."""
import ast
import csv
import math

from audit_extra import ROOT, DATA, ORDER, RKDIR, NAME, read, digest, verify


def test_registered_order_and_partition():
    tree = ast.parse((ROOT/"extend.py").read_text())
    assignments = {stmt.targets[0].id:stmt.value for stmt in tree.body
                   if isinstance(stmt,ast.Assign) and isinstance(stmt.targets[0],ast.Name)}
    order = ast.literal_eval(assignments["ORDER"])
    assert order==ORDER and len(set(order))==17
    assert sorted((*order,0,9,19))==list(range(20))
    assert "、".join(str(j) for j in order) in (ROOT/"PLAN.md").read_text()


def test_prior_archives_intact():
    expected = {0:"b31d9ae9c812c40e1b55006e7832ce7176295cc24b74223f71c2b04e9ec1179c",
                9:"4ed53c5c08e042be7af5927d275d24c059a4d81497c2e2dc7985d611eaab5a2e",
                19:"846c88cabdb64ad766a3883ab54bf13188e699f7387af89c7e6c5920180e8144"}
    for j,h in expected.items():
        marker = RKDIR/"data"/(NAME(j)+".complete.json")
        assert digest(marker)==h
        seal = read(marker)
        assert seal["status"]=="complete" and seal["valid_rows"]==201
        assert all(digest(marker.parent/k)==v for k,v in seal["files"].items())


def test_cache_bound():
    fields = 2*(201*128*65*16+128)
    endpoint = 1024*513*16+4096
    spectra = 201*2*(2*92+725)*8
    checkpoint = endpoint+spectra+2**20
    # Allow one additional atomic checkpoint and a separate allowance for logs.
    assert 17*(fields+endpoint+checkpoint)+checkpoint+10*2**20<1.7*2**30


def test_published_audits():
    runs = [j for j in ORDER if (DATA/(NAME(j)+".audit.json")).exists()]
    assert runs==list(ORDER[:len(runs)])
    if not runs:
        return
    summary = read(DATA/"summary.json")
    assert summary["audited"]==len(runs)
    rows = list(csv.DictReader((DATA/"summary.csv").read_text().splitlines()))
    assert [int(r["frame"]) for r in rows]==runs
    for row in rows:
        j = int(row["frame"])
        info = verify(j)
        audit = read(DATA/(NAME(j)+".audit.json"))
        assert audit["cache_checked"] and all(digest(ROOT/p)==h for p,h in audit["sources"].items())
        for k,v in info.items():
            if isinstance(v,float):
                assert math.isclose(v,audit["result"][k],abs_tol=1e-14,rel_tol=1e-12)
            else:
                assert audit["result"][k]==v
        assert row["seal"]==info["seal"]
    assert math.fsum(float(r["gpu_s"]) for r in rows)==summary["gpu_s"]
    assert sum(int(r["rhs"]) for r in rows)==summary["rhs"]
    assert sum(int(r["rows"]) for r in rows)==summary["snapshots"]
    assert summary["pending"]==list(ORDER[len(runs):])
    for line in (DATA/"checksums.sha256").read_text().splitlines():
        h,k = line.split()
        assert digest(ROOT/k)==h
