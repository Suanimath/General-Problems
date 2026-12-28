"""Match the submitted Optiland files to v2.1.0 reports. No Optiland dependency.
 --judge PATH also runs the unmodified release CLI. Works in the extracted submission kit.
"""
from pathlib import Path
import os,sys,math,json,hashlib,statistics,subprocess,tempfile,argparse
CHALLENGES={"rms":(5,45,.025),"wide_angle":(4,93,0.),"doublet":(3,39,.020)}
COMMIT="61f096bbf038b29a19681aabda5a061bf839b40c"
GLASS="5a8a03cfbda3392360375865a6483d752edf80711a9edd46bbedb084b6fde603"
def sha(b):return hashlib.sha256(b).hexdigest()
def check(ok,detail):
 if not ok:raise ValueError(detail)
def compare(c,b,r):
 x=json.loads(b);d=json.loads(r)
 e=d["engine"];K,N,den=CHALLENGES[c]
 check(d["challenge"]==c and d["evaluator_version"]=="2.1.0",c+" version")
 check(d["eligible"] and d["official"] and d["status"]=="eligible" and not d["violations"] and not d["environment_warnings"],c+" eligibility")
 check(e["source_catalog_sha256"]==GLASS and e["expected_commit"]==COMMIT and not e["mismatch"],c+" engine")
 check(all(m["passed"] for m in d["constraints"]),c+" constraints")
 check(len(d["field_metrics"])==K and len(d["ray_checks"])==N,c+" samples")
 check(d["rms_convergence"]["passed"] and d["rms_convergence"]["dense_rings"]==32,c+" convergence")
 allrays=d["ray_checks"]+d.get("fft_ray_checks",[])
 for q in allrays:
  check(q["launched_rays"]==q["valid_rays"]>0 and q["failed_rays"]==q["backward_rays"]==q["wrong_spherical_cap_rays"]==0,c+" ray failure")
  check(q["maximum_stop_aim_residual_mm"]<=1.e-7,c+" aim")
 p=d["prescription"]
 s=x["surface_group"]["surfaces"][1:-1]
 check(len(s)==len(p["surfaces"]) and [j for j,t in enumerate(s)if t["is_stop"]]==[p["stop_surface"]],c+" stop")
 check(x["aperture"]["type"]=="float_by_stop_size" and x["aperture"]["value"]==2*p["stop_radius_mm"],c+" stop diameter")
 for j,(u,v)in enumerate(zip(s,p["surfaces"])):
  rad=float(u["geometry"].get("radius",math.inf))
  check((None if math.isinf(rad)else rad)==v["radius_mm"] and float(u["thickness"])==v["thickness_after_mm"],c+" surface "+str(j))
  g=u["material_post"]
  if g["type"]=="IdealMaterial":
   check(float(g["index"])==1. and not g.get("absorp"),c+" air")
   material="AIR"
  else:material={"name":g["name"],"catalog":(g.get("catalog") or g["reference"]).upper()}
  check(material==v["material_after"],c+" glass "+str(j))
  if u.get("aperture"):check(u["aperture"]["r_max"]==v["clear_radius_mm"],c+" aperture "+str(j))
 if c=="wide_angle":
  m=d["mtf"];dense=d["mtf_convergence"]
  check(m["frequency_lpmm"]==20. and m["pupil_samples"]==256 and m["fft_size"]==1024,c+" settings")
  check(dense["passed"] and dense["dense_pupil_samples"]==512 and len(d["fft_ray_checks"])==24,c+" FFT")
  vals=m["tangential"]+m["sagittal"]
  check(len(vals)==2*K,c+" OTF")
  calc=statistics.fmean((1-v)**2 for v in vals)
 else:
  calc=statistics.fmean((f["rms_mm"]/den)**2 for f in d["field_metrics"])
  if c=="doublet":
   epd=next(t["value"] for t in d["constraints"]if t["name"]=="EPD_mm")
   check(abs(epd-12.5)<1.e-10,c+" exact EPD")
 check(math.isclose(calc,d["score"],rel_tol=2.e-12,abs_tol=1.e-17),c+" mismatch")
 return d["score"],sum(q["valid_rays"] for q in allrays),sha(b)
def main():
 a=argparse.ArgumentParser()
 a.add_argument("--judge",type=Path,help="Path to the official release directory")
 a.add_argument("--only",choices=CHALLENGES)
 a=a.parse_args()
 here=Path(__file__).resolve().parent
 for line in (here/"SHA256SUMS").read_text().splitlines():
  expected,name=line.split("  ",1)
  check(sha((here/name).read_bytes())==expected,"checksum "+name)
 for c in CHALLENGES:
  if a.only and c!=a.only:continue
  lens=here/"submit"/(c+".optiland.json")
  b=lens.read_bytes()
  r=(here/"reports"/(c+".report.json")).read_bytes()
  val,count,digest=compare(c,b,r)
  print(c,"eligible report, score",val,"checked validation and FFT rays",count,"sha256",digest,flush=True)
  if a.judge:
   with tempfile.TemporaryDirectory()as tmp:
    target=Path(tmp)/"report.json"
    cmd=[sys.executable,str(a.judge/"challenge_evaluator.py"),str(lens),"--challenge",c,"--output",str(target)]
    subprocess.run(cmd,check=True,env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"))
    again=compare(c,b,target.read_bytes())[0]
    check(math.isclose(val,again,rel_tol=1.e-10,abs_tol=1.e-15),c+" re-score "+str(again))
    print(c,"fresh judge score",again,flush=True)
if __name__=="__main__":main()

