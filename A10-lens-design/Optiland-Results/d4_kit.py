"""Pin all three judge inputs, independent reports and the observed public board."""
from s4_kit import home,root,sources,publish,sha,compare,json,sys
def build(num,snapshot,rms,wide,ach):
    f=home/'snapshots'/(snapshot+'.json')
    snap=json.loads(f.read_bytes())
    proof={'leaderboard.json':f.read_bytes(),'verify.py':(home/'verify.py').read_bytes()}
    sources3={**sources,'doublet':root/'Optiland-Doublet'}
    out={};summary=[]
    for (problem,src),key in zip(sources3.items(),[rms,wide,ach]):
        file=problem+'.optiland.json'
        b=(src/'models'/(key+'.optiland.json')).read_bytes()
        rep=(src/'models'/(key+'.report.json')).read_bytes()
        if problem!='doublet':
            assert json.loads(rep)==json.loads((home/'runs'/('s4_'+key+'_judge.json')).read_bytes())
        m,n,h=compare(problem,b,rep)
        out[file]=b
        proof['submit/'+file]=b
        proof['reports/'+problem+'.report.json']=rep
        if problem=='rms':
            extra=['verified.json','rim.csv']
        elif problem=='wide_angle':
            extra=['audit.json','256.json','512.json','face.json','fixed_rim.json','ray_audit.json','reverse.json','fresnel.json']
        else:extra=['checked.json']
        for suffix in extra:proof['checks/'+problem+'_'+suffix]=(src/'runs'/(key+'_'+suffix)).read_bytes()
        q=json.loads(proof['checks/'+problem+'_'+extra[0]])
        if problem=='rms':
            assert q['file']==h and q['same_report']
            independent=q['independent'][-1]['score']
            finer=None
        elif problem=='wide_angle':
            assert q['sha256']==h and q['eligible']
            independent=q['autocorrelation']
            finer=json.loads(proof['checks/wide_angle_512.json'])['score'][0]
        else:
            assert q['sha256']==h and q['official_cli']==m and q['equal_record']
            independent=q['independent']['16']['score']
            finer=q['independent']['32']['score']
            proof['checks/doublet_detailed.json']=(src/'runs'/('independent_'+key+'.json')).read_bytes()
        assert abs(independent-m)<1.e-10
        local=round(m,10)
        current=snap[problem]['scores'][0]
        summary.append(dict(problem=problem,key=key,file=file,score=m,independent=independent,finer=finer,rays=n,sha256=h,
           top=current,local_display=local,display_change_percent=100*(local/current-1.)))

    proof['comparison.json']=(json.dumps(summary,indent=2,allow_nan=False)+'\n').encode()
    f=json.loads(proof['checks/wide_angle_fresnel.json'])
    lines=['# Optiland 三题处方和复核记录','',
     'submit 目录只含三份镜头 JSON，分别对应下表的三个链接。只有新文件优于你现有提交时才需要更新。此包未代为提交。','',
     '| 比赛 | 文件 | 模型 | v2.1.0 原版反读 | 独立重追 | 榜首显示 |','|---|---|---|---:|---:|---:|']
    for v,name in zip(summary,['多色 RMS','广角 MTF','消色差双片']):
        u='https://www.optiland.org/competitions/'+snap[v['problem']]['slug']
        lines.append(f"| [{name}]({u}) | {v['file']} | {v['key']} | {v['score']:.17g} | {v['independent']:.17g} | {v['top']:.10f} |")
    r,w,d=summary
    lines+=['',f"榜单取自 {snap['retrieved_utc_minute']} 的公开页面。分数越低越好。官网只展示十位小数，显示相同不代表内部得分完全一致。",
      '',"第一题为名义设计，最小空气隙约为十亿分之一毫米。工程可制造性需另行评估。",
      '',f"第二题在独立 512 网格下为 {w['finer']:.13f}，不参与原版排名。最低瞳平均体透射率 {f['minimum_bulk']:.3%}。不镀膜时，按非偏振逐界面单程透射相乘估计最低约 {f['minimum_uncoated']:.3%}。",
      '',f"第三题独立 32×128 结果为 {d['finer']:.17g}，与 r3limit 只差浮点尾数。首面顶点切平面光阑合法，文件没有使用外置光阑。",
      '',"在解压目录运行 python3 verify.py 复核校验值、材料、规则和评测记录。给命令加上 --judge 和外部原版 v2.1.0 评测目录，可重新计算三题。包内未含第三方引擎。"]
    proof['README.md']=('\n'.join(lines)+'\n').encode()
    proof['SHA256SUMS']=''.join(sha(a)+'  '+k+'\n' for k,a in sorted(proof.items())).encode()
    publish('Optiland-submit-'+num,out)
    publish('Optiland-audit-'+num,proof)
if __name__=='__main__':build(*sys.argv[1:])

