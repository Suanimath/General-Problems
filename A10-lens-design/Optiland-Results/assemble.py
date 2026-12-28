"""Build a portable three-file submission kit. The official evaluator stays external."""
from verify import *
from zipfile import ZipFile,ZIP_DEFLATED
import io,csv
HOME=Path(__file__).resolve().parent
ROOT=HOME.parent
SOURCES={"rms":"Optiland-RMS/round3","wide_angle":"Optiland-WideAngle","doublet":"Optiland-Doublet"}
TITLE={"rms":"多色 RMS","wide_angle":"广角 MTF","doublet":"消色差双片"}
def kit(label,lenses,reference="20261227T1004Z"):
 snap=(HOME/"snapshots"/(reference+".json")).read_bytes()
 data=json.loads(snap);name="Optiland-"+label
 base=HOME/name
 report=["# Optiland 三题提交包","", "解压后，从 `submit` 子目录逐题上传对应的 `.optiland.json` 文件。每题只传一个镜头文件。", "", "评分来自本机锁定环境的 v2.1.0 官方评测器。三题分数均越低越好。下表比较 "+data["retrieved_utc_minute"]+" 的[公开榜单](https://www.optiland.org/competitions)快照。榜首值按网页数据保留十位小数，差值是近似量。未代为提交，在线结果以赛方实测为准。","",
  "| 比赛 | 提交文件 | 本地分数 | 榜首快照 | 分数降低 |","|---|---|---:|---:|---:|"]
 files={"leaderboard.json":snap,"verify.py":(HOME/"verify.py").read_bytes()}
 desc=[];rows=[]
 for c,src in zip(CHALLENGES,lenses,strict=True):
  d=ROOT/SOURCES[c]/"models"
  b=(d/(src+".optiland.json")).read_bytes()
  r=(d/(src+".report.json")).read_bytes()
  val,count,digest=compare(c,b,r)
  files["submit/"+c+".optiland.json"]=b;files["reports/"+c+".report.json"]=r
  q=json.loads(r)
  target=data[c]["scores"][0];red=100*(1-val/target)
  url="https://www.optiland.org/competitions/"+data[c]["slug"]
  row=f"| [{TITLE[c]}]({url}) | [{c}.optiland.json](submit/{c}.optiland.json) | {val:.13g} | {target:.10f} | {red:.5f}% |"
  print(row);report.append(row)
  desc.extend(["","## "+TITLE[c],""])
  v={a["name"]:a["value"]for a in q["constraints"]}
  desc.append(f"本地候选为 `{src}`，{v['element_count']} 片，焦距 {v['EFL_mm']:.8g} mm，f/{v['F_number']:.7g}，后焦距 {v['BFD_mm']:.8g} mm。验证和 FFT 检查中记录的 {count:,} 条光线均有效。")
  chief=HOME/"runs"/(src+"_chief.json");bound=HOME/"runs"/(src+"_enclosure.json")
  if chief.exists() and bound.exists():
   ca,bd=map(lambda p:json.loads(p.read_bytes()),(chief,bound))
   check(ca["sha256"]==bd["sha256"]==digest,c+" chief checksum")
   for suffix,doc in [('chief',chief),('enclosure',bound)]:files["reports/"+c+"_"+suffix+".json"]=doc.read_bytes()
   result='通过' if bd["result"]=="enclosed" else '找到超限点'
   desc+=["",f"额外检验在 {ca['peak_deg']:.6f}° 附近找到 d 线主光线畸变绝对值峰值约 {ca['peak_percent']:.7f}%。连续视场区间计算对 {ca['limit_percent']:g}% 限值的结论为{result}。这项计算限于标称主光线，不包含全光瞳公差。"]
  fields=q['settings']['fields_deg']
  if c=="wide_angle":
   mtf=q["mtf"]
   desc+=["", "| 半视场 | 子午 MTF @ 20 lp/mm | 弧矢 MTF @ 20 lp/mm |","|---:|---:|---:|"]
   for t,a,h in zip(fields,mtf["tangential"],mtf["sagittal"]):desc.append(f"| {t:g}° | {a:.8f} | {h:.8f} |")
   desc+=["",f"256 到 512 光瞳采样的最大 MTF 变化为 {q['mtf_convergence']['maximum_absolute_change']:.7g}。原评分使用 256 光瞳采样。"]
  else:
   u=[x['rms_mm']*1000 for x in q['field_metrics']]
   mean=math.sqrt(statistics.fmean(x*x for x in u))
   desc+=["",f"综合 RMS 为 {mean:.10f} µm。","", "| 半视场 | 多色 RMS 半径（µm） |","|---:|---:|"]
   for t,a in zip(fields,u):desc.append(f"| {t:g}° | {a:.9f} |")
  air=[a["thickness_after_mm"]for a in q["prescription"]["surfaces"][:-1] if a['material_after']=='AIR' and a["thickness_after_mm"]>0]
  if air:desc+=["",f"最小正空气段轴向长度为 {min(air)*1000:.7g} µm，含独立光阑分隔的空气段。"]
  if c=="wide_angle":
   surf=q["prescription"]["surfaces"];stop=q["prescription"]["stop_surface"]
   if stop>0 and surf[stop-1]['material_after']=='AIR' and surf[stop]['material_after']=='AIR':
    inter=[x['thickness_after_mm'] for i,x in enumerate(surf[:-1]) if x['material_after']=='AIR' and i not in (stop-1,stop)]
    inter.append(surf[stop-1]['thickness_after_mm']+surf[stop]['thickness_after_mm'])
    desc+=["",f"相邻玻璃片的最小轴向气隙为 {min(inter)*1000:.6g} µm。平面光阑与下一面顶点相距 {surf[stop]['thickness_after_mm']*1000:.6g} µm。光阑在模型中没有厚度。"]
    ring=ROOT/SOURCES[c]/'runs'/(src+'_mount.json')
    if ring.is_file():
     extra=json.loads(ring.read_bytes());mag=extra['minimum_mm']
     files['reports/wide_angle_mount.json']=ring.read_bytes()
     support=ring.with_name(src+'_support.json')
     if mag<0 and support.is_file():
      q0=json.loads(support.read_bytes())
      check(q0['submission_sha256']==digest and min(q0[k]for k in ('previous_lower_bound','next_lower_bound','other_caps_lower_bound'))>0.,'bevel')
      files['reports/wide_angle_support.json']=support.read_bytes()
      pic=support.with_suffix('.svg')
      if pic.is_file():files['reports/wide_angle_support.svg']=pic.read_bytes()
      desc+=["",f"若沿光阑面放置普通平垫圈，将与相邻玻璃干涉约 {-mag:.5f} mm。配套斜面挡圈只在通光半径之外占据空间。前侧和后侧的几何净空下界分别为 {1000*q0['previous_lower_bound']:.5g} 和 {1000*q0['next_lower_bound']:.5g} µm。参见[斜面截面参数](reports/wide_angle_support.json)。挡圈从理想薄刃开始，实物仍需验算厚度、热膨胀、杂散光和装配公差。"]
     elif mag<0:desc+=["",f"若将光阑平面一直延伸到相邻镜坯的外径，会有约 {-mag:.5f} mm 的干涉。用于实际装配时须重新设计挡圈，该项不计入比赛。"]
     else:desc+=["",f"将光阑平面延伸到相邻镜坯的外径，最小轴向余量约 {mag*1000:.4g} µm。实际挡圈厚度和装配公差仍须另行设计。"]
  if c=="wide_angle" and (src.startswith('edge') or (ROOT/SOURCES[c]/'runs'/(src+'_support.json')).is_file()):
   diagnostics=ROOT/SOURCES[c]/'runs'
   auto=json.loads((diagnostics/('auto_'+src+'_256.json')).read_bytes())
   sweep=json.loads((diagnostics/(src+'_sweep_256.json')).read_bytes())
   audit=json.loads((diagnostics/(src+'_audit.json')).read_bytes())
   check(abs(auto['score'][0]-val)<1.e-11 and audit['sha256']==digest,'independent source')
   check(sweep['count']==241 and sweep['official_fields_vs_cpp_max_error']<1.e-9,'angle sweep')
   for label0,p0 in [('audit',src+'_audit.json'),('angle_sweep',src+'_sweep_256.csv'),('absorption','auto_'+src+'_256.json')]:
    files['reports/wide_angle_'+label0+Path(p0).suffix]=(diagnostics/p0).read_bytes()
   low=min(q[0]for q in auto['absorption_only_transmission'])
   desc+=["",f"以 0.125° 步长额外追迹 241 个半视场，平均对比损失 {sweep['angle_uniform_loss']:.10g}，最低切向 MTF 为 {sweep['min_T']:.7f}，位于 {sweep['min_T_angle']:.3f}°。这组数据未用于替换比赛的四个计分视场。","",f"在四个计分视场内，蓝色 F 线的最低光瞳平均材料透过率约 {100*low:.2f}%。此处只计算玻璃的内部吸收，不含表面反射、镀膜和传感器响应。比赛以各波长归一化后的复 OTF 计分。"]
   if src=='edgemix2':
    desc+=["","与 04 版相比，前两片换成 K-LaFK58 与 LASF35，焦距与 F 数更靠近允许下端。蓝光透过率低于 04 版约 2.08 个百分点。RMS 和双片镜头文件与 04 版完全相同。"]
   if src=='edgetint32':
    desc+=["","第一片采用比赛固定材料目录中的 Rubin-grey 灰色玻璃。与 05 版相比，四个指定视场的分数降低约 0.18%，但蓝光最低材料透过率从约 86% 降至约 41%，241 个视场的平均损失也增大了。此处方适用于追求赛题分数，实际成像还需权衡透光量、离轴表现和公差。RMS 和双片的镜头文件与 05 版相同。"]
   if src!='edgetint32' and any('Rubin-grey' in str(el['material']) for el in q['geometry']['elements']):
    desc+=["","首片为固定目录的 Rubin-grey 灰色玻璃。这一版追求赛题分数。低透过率会影响实际曝光和信噪比，微小间距也增加装调难度。建议同时查看研究报告中保留 50 µm 气隙的高透过率候选。"]
  if c=="doublet":
   length=sum(a["thickness_after_mm"]for a in q["prescription"]["surfaces"])
   desc+=["",f"入瞳直径 {v['EPD_mm']:.9g} mm，轴向 F-C 焦差 {v['axial_FC_mm']:.9g} mm，全长 {length:.6f} mm。"]
  if src=="plane":desc+=["","独立平面光阑在第一凸面的顶点处，与其相切。该空气段轴向厚度为 0。此题领先幅度很小。"]
  if src=="r2edge":
   desc+=["","光阑在首个凸面顶点处，与其相切。独立区间追迹证实仅改变最后曲率并联动后焦距可以降低评分，幅度约 5.96×10⁻¹¹。焦距距允许上限仅约 0.02 nm。该更新不代表人眼可辨的成像提升。"]
   for part in ['r2_path','r2_certexact']:
    files['reports/doublet_'+part+'.json']=(ROOT/SOURCES[c]/'runs'/(part+'.json')).read_bytes()
  if c=="rms":desc+=["","此设计贴近几何约束，装配公差很窄。微小的几何分数提升不能证明衍射成像显著改善。"]
  rows.append(dict(challenge=c,candidate=src,local_score=val,leader_snapshot=target,reduction_percent=red,official_environment=True,eligible=True,verification_and_fft_rays=count,sha256=digest,url=url))
 report+=desc+["","## 复核方法","","运行 `python verify.py` 检查文件摘要、处方、约束、光线以及总分计算。此项只需要 Python 3.10 或更新版本。","","在[赛事评测器 v2.1.0](https://github.com/optiland/challenges-eval/tree/v2.1.0) 的锁定环境执行下列命令，可从提交文件重新追迹。可加 `--only rms`、`--only wide_angle` 或 `--only doublet` 单独复测。","","```bash","python verify.py --judge /path/to/challenges-eval","```","","[赛题规则](https://github.com/optiland/challenges-eval/blob/v2.1.0/RULES.md)规定曲面、玻璃、轴向位置及全光瞳通过条件。这里的结果仅对应标称设计，不构成制造、装调或实物像质保证。",""]
 files["README.md"]="\n".join(report).encode()
 s=io.StringIO();out=csv.DictWriter(s,list(rows[0]));out.writeheader();out.writerows(rows)
 files["scores.csv"]=s.getvalue().encode()
 files["SHA256SUMS"]="".join(sha(b)+"  "+key+"\n" for key,b in sorted(files.items())).encode()
 base.mkdir(parents=True,exist_ok=True)
 for k,b in files.items():
  path=base/k;path.parent.mkdir(parents=True,exist_ok=True)
  if path.exists():check(path.read_bytes()==b,"Existing kit differs. Choose another label.")
  else:path.write_bytes(b)
 subprocess.run([sys.executable,str(base/"verify.py")],check=True)
 zipfile=HOME/(name+".zip")
 with ZipFile(zipfile,"w",compression=ZIP_DEFLATED,compresslevel=9)as z:
  for k in sorted(files):z.write(base/k,k)
 with ZipFile(zipfile)as z:
  check(z.testzip()is None and set(z.namelist())==set(files),"invalid archive")
  for k,b in files.items():check(z.read(k)==b,"changed file "+k)
 out=sha(zipfile.read_bytes())+"  "+zipfile.name
 (HOME/(zipfile.name+".sha256")).write_text(out+"\n");print(out)
if __name__=='__main__':kit(sys.argv[1],sys.argv[2:5],*sys.argv[5:])

