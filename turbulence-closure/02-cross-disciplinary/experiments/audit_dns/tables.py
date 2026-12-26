"""Print Markdown-ready result tables from this directory's own CSVs."""
from summarize import load, OUTPUT


def report(root):
    def table(row,keys):
        return " | ".join(f"{float(row[key]):.6f}" for key in keys.split())
    summary = load(root,"overall.csv")
    print("model | CC_P | rel_P | ratio_P | ratio_Z | mean absolute case bias in Z | CC_tau | CC_Z | resid_cc | resid_rel | sign_P")
    for row in summary:
        print(f'| {row["model"]} | {table(row, "cc_P rel_P ratio_P ratio_Z abs_case_ratio_bias_Z cc_tau12 cc_Z resid_cc resid_rel sign_P")} |')
    print("\nBy case CC_P and band/patch mean transfer")
    cases = load(root,"metrics_per_case.csv")
    for k in range(1,5):
        matching = {r["model"]: r for r in cases if int(r["case"])==k}
        print(f'| {k} | '+" | ".join(table(matching[m],"cc_P") for m in
              ("NGM4","NGM6","LL","patch","band"))+" | "+
              " | ".join(table(matching[m],"ratio_P ratio_Z") for m in ("patch","band"))+" |")
        print("  FDNS",matching["FDNS"]["avg_P"],matching["FDNS"]["avg_Z"])
    print("\nBlock length 4 paired CC_P")
    pairs = load(root,"paired.csv")
    for row in pairs:
        if row["block"]!="4" or row["reference"] not in ("NGM4","NGM6","NGM12","LL","tight","patch","patch9"):
            continue
        print(f'| {row["model"]} − {row["reference"]} | {float(row["mean"]):.6f} | {row["wins"]}/{row["losses"]} | '+
              f'{float(row["p025"]):.6f}, {float(row["p975"]):.6f} | '+
              f'{float(row["without_min"]):.6f}, {float(row["without_max"]):.6f} |')
    print("\nCohort range of all intervals")
    for model in ("patch","band"):
        for ref in ("NGM6", "LL"):
            selected = [r for r in pairs if r["reference"]==ref and r["model"]==model]
            print(model,ref,min(float(r["p025"]) for r in selected), max(float(r["p975"]) for r in selected))
    print("\nBalances")
    rows = load(root,"coefficients.csv")
    for key in ("mu","nu","E_after","Z_after","cone_after"):
        vals = [float(row[key]) for row in rows]
        print(key,min(vals),max(vals),sum(x>0 for x in vals))
    for case in range(1,5):
        vals = [r for r in rows if int(r["case"])==case]
        print("Case",case, "Z boundary",sum(abs(float(r["Z_after"]))<1.e-12 for r in vals),
              "slope boundary",sum(abs(float(r["cone_after"]))<1.e-12 for r in vals),
              "floor",sum((float(r["b6"])-float(r["b7"]))/float(r["M"])<=1/64 for r in vals),
              "cap",sum(float(r["mu"])==.75 for r in vals))
    print("\nGlobal transfer ratios mean-absolute deviation")
    for name in ("NGM4","NGM6","LL","patch","band"):
        row = next(r for r in summary if r["model"]==name)
        print(name,table(row,"abs_case_ratio_bias_P abs_case_ratio_bias_Z ratio_Zcurl mean_ratio_P mean_ratio_Z"))
    frames = load(root,"frames.csv")
    for name in ("NGM4","NGM6","LL","patch","band"):
        selected = [row for row in frames if row["model"]==name]
        print(name, "opposite signed transfer",
              sum(float(r["ratio_P"])<0 for r in selected),
              sum(float(r["ratio_Z"])<0 for r in selected))
    for case in range(1,5):
        selected = [r for r in frames if int(r["case"])==case and r["model"]=="FDNS"]
        print("FDNS",case,"P positive",sum(float(r["P"])>0 for r in selected),
              "Z positive",sum(float(r["Z"])>0 for r in selected))


if __name__=="__main__":
    report(OUTPUT)
