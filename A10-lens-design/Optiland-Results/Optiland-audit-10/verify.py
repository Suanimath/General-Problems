"""Match the submitted Optiland files to v2.1.0 reports. No Optiland dependency.
 --judge PATH also runs the unmodified release CLI. Works in the extracted submission kit.
"""
from pathlib import Path
import os,sys,math,json,hashlib,statistics,subprocess,tempfile,argparse
CHALLENGES={"rms":(5,45,.025),"wide_angle":(4,93,0.),"doublet":(3,39,.020)}
FIELDS={"rms":[0,7,10,12,14],"doublet":[0,1.5,3],"wide_angle":[0,10,20,30]}
LINES=[.4861327,.5875618,.6562725]
COMMIT="61f096bbf038b29a19681aabda5a061bf839b40c"
GLASS="5a8a03cfbda3392360375865a6483d752edf80711a9edd46bbedb084b6fde603"
def sha(b):return hashlib.sha256(b).hexdigest()
def check(ok,detail):
 if not ok:raise ValueError(detail)
def check_grid(c,d):
 s=d["settings"];fields=FIELDS[c]
 step=.25 if c=="doublet" else 1.
 angles=[j*step for j in range(int(fields[-1]/step)+1)]
 check(s['wavelengths_um']==LINES and s['spectral_weights']==[1/3]*3,c+' wavelengths')
 check(s['fields_deg']==fields and s['field_weights']==[1/len(fields)]*len(fields),c+' fields')
 check(s['verification_fields_deg']==angles,c+' verification grid')
 check((s['pupil_rings'],s['pupil_spokes'],s['verification_rim_spokes'],s['verification_rim_radius'])==(16,64,256,.999999),c+' pupil')
 check([f['field_deg'] for f in d['field_metrics']]==fields,c+' field correspondence')
 check({(q['field_deg'],q['wavelength_um'])for q in d['ray_checks']}=={(v,w)for v in angles for w in LINES},c+' field wavelength coverage')
 check(all(q['launched_rays']==1281 for q in d['ray_checks']),c+' pupil ray count')
 for f in d['field_metrics']:
  # Law of total variance about a single shared three-colour centroid.
  m=f['monochromatic_centroid_xy_mm'];a=f['monochromatic_rms_about_own_centroid_mm']
  check(len(m)==len(a)==3,c+' three-colour data')
  b=[statistics.fmean(u)for u in zip(*m,strict=True)]
  check(math.dist(b,f['centroid_xy_mm'])<2.e-10,c+' common centroid')
  var=statistics.fmean(t*t+math.dist(u,b)**2 for t,u in zip(a,m,strict=True))
  check(math.isclose(f['rms_mm'],math.sqrt(var),rel_tol=1.e-8,abs_tol=5.e-12),c+' variance decomposition')
def check_limits(c,d):
 e,n,k,b,t={"rms":((49.5,50.5),(3.92,4.08),(3,6),10.,.02),"wide_angle":((23.52,24.48),(3.8,4.2),(5,8),12.,.02),"doublet":((99.,101.),(7.84,8.16),(2,2),60.,.005)}[c]
 limits=dict(EFL_mm=e,F_number=n,element_count=k,BFD_mm=(b,None),minimum_center_thickness_mm=(2.,None),minimum_edge_thickness_mm=(1.,None),maximum_absolute_distortion_fraction=(0.,t))
 if c=='doublet':limits.update(EPD_mm=(12.5,12.5),axial_FC_mm=(0,.1))
 else:limits['total_track_mm']=(0.,80.)
 rows=d['constraints']
 check(len(rows)==len(limits) and {q['name']for q in rows}==set(limits),c+' required constraints')
 for q in rows:
  lo,hi=limits[q['name']]
  check((q['minimum'],q['maximum'])==(lo,hi) and q['passed'] and math.isfinite(q['value']),c+' limits '+q['name'])
  check(q['value']>=lo-1.e-9 and (hi is None or q['value']<=hi+1.e-9),c+' out of range '+q['name'])
def compare(c,b,r):
 x=json.loads(b);d=json.loads(r)
 e=d["engine"];K,N,den=CHALLENGES[c]
 check(d["challenge"]==c and d["evaluator_version"]=="2.1.0",c+" version")
 check(d["eligible"] and d["official"] and d["status"]=="eligible" and not d["violations"] and not d["environment_warnings"],c+" eligibility")
 check(e["source_catalog_sha256"]==GLASS and e["expected_commit"]==COMMIT and not e["mismatch"],c+" engine")
 check(e["hashed_files"]==3889,c+" source file count")
 check_limits(c,d)
 check(len(d["field_metrics"])==K and len(d["ray_checks"])==N,c+" samples")
 check_grid(c,d)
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
  check(len(vals)==2*K and all(0.<=x<=1. for x in vals),c+" OTF")
  check(sorted(q["launched_rays"] for q in d["fft_ray_checks"])==[51040]*12+[205012]*12,c+" FFT ray count")
  diff=max(abs(x-y)for x,y in zip(vals,dense["dense_tangential"]+dense["dense_sagittal"],strict=True))
  check(abs(dense["maximum_absolute_change"]-diff)<=1.e-12 and diff<=.005,c+" FFT convergence")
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
  dist=here/"reports"/(c+"_enclosure.json")
  if dist.is_file():
   ca=json.loads((here/"reports"/(c+"_chief.json")).read_bytes())
   bd=json.loads(dist.read_bytes())
   check(bd["sha256"]==ca["sha256"]==digest and bd["challenge"]==c,c+" continuous field identity")
   check(bd["limit_ppm"]==(5000 if c=="doublet" else 20000),c+" distortion limits")
   if bd['result']=='enclosed':
    check(bd['accepted']==bd['splits']+1 and bd['boxes']==bd['accepted']+bd['splits'],c+" subdivision record")
    check(bd['lower_d_slope_dp']>0 and bd['end_slope'][0]>bd['required_slope'][1],c+" field coverage")
    check(ca['peak_percent']<=bd['limit_ppm']*1.e-4,c+" peak distortion")
   else:
    check(bd['result']=='counterexample' and abs(bd['forward_value'])*1.e6>bd['limit_ppm'],c+" counterexample")
    print(c,"warning: an off-grid distortion violation is documented")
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

