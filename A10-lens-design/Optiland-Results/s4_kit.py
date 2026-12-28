"""Create a two-file upload directory and a separate v2.1.0 audit bundle."""
from pathlib import Path
from verify import sha,compare
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import json,sys,io

home=Path(__file__).resolve().parent
root=home.parent
sources={'rms':root/'Optiland-RMS'/'round3','wide_angle':root/'Optiland-WideAngle'}
def publish(label,files):
    folder=home/label
    folder.mkdir(exist_ok=True)
    existing={p.relative_to(folder).as_posix():p.read_bytes()for p in folder.rglob('*')if p.is_file()}
    if existing and existing!=files:raise FileExistsError('Never replace a different submission '+label)
    archive=io.BytesIO()
    with ZipFile(archive,'w',ZIP_DEFLATED)as z:
        for name,data in sorted(files.items()):
            entry=ZipInfo(name,(2026,12,28,0,0,0))
            entry.compress_type=ZIP_DEFLATED
            entry.external_attr=0o100644<<16
            z.writestr(entry,data)
    blobs=archive.getvalue()
    data=home/(label+'.zip')
    h=data.with_suffix('.zip.sha256')
    manifest=(sha(blobs)+'  '+data.name+'\n').encode()
    for path,a in [(data,blobs),(h,manifest),*((folder/n,b)for n,b in files.items())]:
        if path.exists():
            assert path.read_bytes()==a
        else:
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(a)
    with ZipFile(data)as z:
        assert z.testzip()is None and len(z.namelist())==len(files)
        assert {k:z.read(k)for k in z.namelist()}==files
    print(label,len(files),len(blobs),sha(blobs))
def kit(num,snapshot,rms,wide):
    ref=(home/'snapshots'/(snapshot+'.json')).read_bytes()
    snap=json.loads(ref)
    export={};proof={'leaderboard.json':ref,'verify.py':(home/'verify.py').read_bytes()}
    rows=[]
    for problem,key in zip(sources,(rms,wide)):
        src=sources[problem]
        file=problem+'.optiland.json'
        b=(src/'models'/(key+'.optiland.json')).read_bytes()
        r=(home/'runs'/('s4_'+key+'_judge.json')).read_bytes()
        assert json.loads(r)==json.loads((src/'models'/(key+'.report.json')).read_bytes())
        m,n,h=compare(problem,b,r)
        current=snap[problem]['scores'][0]
        if problem=='rms':
            a=json.loads((src/'runs'/(key+'_verified.json')).read_bytes())
            assert h==a['file'] and a['same_report']
            result=a['independent'][-1]['score']
            keys=['verified.json','rim.csv']

        else:
            a=json.loads((src/'runs'/(key+'_audit.json')).read_bytes())
            assert h==a['sha256'] and a['eligible']
            result=a['autocorrelation']
            keys=['audit.json','face.json','fixed_rim.json','ray_audit.json','reverse.json','fresnel.json']
        assert abs(m-result)<1.e-10
        export[file]=b
        proof['submit/'+file]=b
        proof['reports/'+problem+'.report.json']=r
        for suffix in keys:
            blob=(src/'runs'/(key+'_'+suffix)).read_bytes()
            proof['checks/'+problem+'_'+suffix]=blob
        entry=dict(problem=problem,file=file,key=key,score=m,independent=result,absolute_difference=abs(m-result),
                   rays=n,sha256=h,top_displayed=current,change_percent=100*(m/current-1.))
        rows.append(entry);print(entry)
    proof['comparison.json']=(json.dumps(rows,indent=2,allow_nan=False)+'\n').encode()
    f=json.loads(proof['checks/wide_angle_fresnel.json'])
    r,w=rows
    readme=f"""# Optiland 第一题和第二题

把 submit 里的两个镜头文件分别上传给对应题目。保留原有的第三题文件。所有结果均来自本机，未向网站提交。

| 题目 | 文件 | v2.1.0 原版 | 独立重追 | 公开榜首 |
| --- | --- | ---: | ---: | ---: |
| [多色 RMS](https://www.optiland.org/competitions/minimize-rms-spot-size) | rms.optiland.json | {r['score']:.17g} | {r['independent']:.17g} | {r['top_displayed']:.10f} |
| [广角 MTF](https://www.optiland.org/competitions/wide-angle-lens-optimization) | wide_angle.optiland.json | {w['score']:.17g} | {w['independent']:.17g} | {w['top_displayed']:.10f} |

榜单读取于 {snap['retrieved_utc_minute']}。两题得分都越低越好，网站数据只保留十位小数。第一题须结合显示精度判断，不能从相同显示值推出排名。第二题相对榜首显示分变化为 {w['change_percent']:+.4f}%。

第一题的最小气隙接近零，只适用于名义几何光学计算。第二题使用有吸收的目录玻璃，按四个视场、三个波长，计入体吸收后最低瞳平均透过率约为 {f['minimum_bulk']:.2%}。另按无镀膜、非偏振逐界面相乘的近似计算，最低值约为 {f['minimum_uncoated']:.2%}。这项估算不进入竞赛计分。


在本目录用 Python 3 依次运行以下命令，核对校验值、镜头、档案报告及约束。

    python3 verify.py --only rms
    python3 verify.py --only wide_angle

如需重新运行官方命令行，可给以上命令加上 --judge 和外部评测器目录路径。需要 [v2.1.0 固定环境](https://github.com/optiland/challenges-eval/tree/v2.1.0)。压缩包没有内置第三方引擎。
"""
    proof['README.md']=readme.encode()
    proof['SHA256SUMS']=''.join(sha(a)+'  '+name+'\n' for name,a in sorted(proof.items())).encode()
    publish('Optiland-submit-'+num,export)
    publish('Optiland-audit-'+num,proof)
if __name__=='__main__':kit(*sys.argv[1:])

