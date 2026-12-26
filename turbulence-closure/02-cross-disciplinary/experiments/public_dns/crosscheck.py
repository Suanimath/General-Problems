"""Compare saved numbers, not code paths, against the independent solver."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from summarize import read,save

SCORES={"pt_cc":"cc_P","pz_cc":"cc_Z","t12_cc":"cc_tau12",
        "pt_rel":"rel_P","pz_rel":"rel_Z","pt_mean":"P","pz_mean":"Z",
        "pt_true":"P_ref","pz_true":"Z_ref","res_rel":"resid_rel",
        "res_cc":"resid_cc","pt_abs":"mae_P"}
PARAMS={"mu":"mu","nu":"nu","e":"E_after","z":"Z_after"}
REQUIRED=("NGM4","NGM6","LL","patch","band","compact","tight")


def compare(main,audit,cases):
    fields=defaultdict(list)
    for c in cases:
        a=read(main/f"case{c}-test.csv")
        b=read(audit/f"Case{c}-test.csv")
        orig={(r["model"],int(r["index"])):r for r in a if r["mode"]=="point"}
        other={(r["model"],int(r["frame"])):r for r in b}
        if len(other)!=len(b):
            raise ValueError("repeated independent rows")
        params={int(r["frame"]):r for r in read(audit/f"Case{c}-test-coefficients.csv")}
        common=sorted(set(r[0] for r in orig)&set(r[0] for r in other))
        if set(REQUIRED)-set(common):
            raise ValueError("missing required models")
        for m in common:
            for j in range(20):
                p,q=orig[m,j],other[m,j]
                if p["raw_sha256"]!=q["frame_sha256"]:
                    raise ValueError("frame mismatch")
                for ka,kb in SCORES.items():
                    if (m,ka) in (("NGM2","pt_cc"),("LL","res_cc")):
                        continue
                    fields[c,m,ka].append(abs(float(p[ka])-float(q[kb])))
                if m=="band":
                    for ka,kb in PARAMS.items():
                        fields[c,m,ka].append(abs(float(p[ka])-float(params[j][kb])))
    checks=[]
    for (case,name,key),v in sorted(fields.items()):
        if not np.isfinite(v).all() or max(v)>1.e-8 or len(v)!=20:
            raise ValueError((case,name,key,max(v)))
        checks.append(dict(case=case,model=name,field=key,frames=len(v),
                           max_abs=max(v),avg_abs=np.mean(v)))
    return checks


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("main",type=Path)
    p.add_argument("audit",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=compare(args.main,args.audit,(1,2,3,4))
    save(args.output,result)
    print("Checked",sum(v["frames"] for v in result),"scalar records")
    for key in ("pt_cc","pt_rel","pt_mean","pz_cc","t12_cc","nu","all"):
        print(key,max(v["max_abs"] for v in result if v["field"]==key or key=="all"))
