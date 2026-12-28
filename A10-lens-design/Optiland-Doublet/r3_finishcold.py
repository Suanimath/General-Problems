"""Rebuild from anonymous dispersion spectra, without observed designs or ranks."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import sys,json,tempfile,subprocess,os,importlib.util
from r3_cold import functions,program
import numpy as np


GUIDE="""# 三场等权的球面双片反设计

本包独立于主工程。只给定求解程序、匿名的 F/d/C 折射率表和通用的光瞳矩公式。镜头结构固定为两片分离的球面镜片，平面光阑位于第一面前顶点。角度为 0、1.5、3 度，入瞳直径 12.5 mm。输出列为模型内的连续参数和玻璃编号。只有经原始比赛评价器复评的结果才是正式的本地分数。

在带 CUDA 的环境中安装 NumPy、SciPy 和匹配的 CuPy。在解压目录运行

    mkdir -p runs
    RMS_DUTY=.17 DEVICE_RMS=gpu RMS_CORE=0 python guard.py demo solve.py demo

guard.py 需要 Linux、NVML、可读的 CPU 温度传感器，并且 RMS_CORE 应当指定进程可用的一个核心。程序可能因资源门槛等待。只需检查候选玻璃排序时，可使用 python solve.py prepare。直接运行 python solve.py demo 不启动硬件监控。

solve.py 的可选参数在输出名之后依次为片序、物理目标、反解模式、随机种子和末段优化方案，默认 0 0 0 23567 3。末段方案 0 和 1 保留 0.000003 mm 焦距余量，2 和 3 保留 0.0000000002 mm。奇数方案把末段预算分配给三轮晋级，偶数方案统一迭代。各方案的初始追迹域与追迹次数上限相同。

结果写在 runs/demo.npz 及 runs/demo.json。z[0] 是胜出几何，pair[0] 对应 indices.npy 中的两行，顺序是第一片、第二片。z[:3]/100 给出前三个曲率，z[3:6]*10 分别是前片厚度、空气隙和后片厚度，焦距是 100+z[8]。用 d 线近轴光线推到末面，令高度和折射前约化角分别为 A、p，后玻璃 d 线折射率为 m，则末面曲率为 (p+1/f)/(A*(1-m))，末面到像面的距离为 A*f+z[6]/10。物理量使用 mm。数组 z[7] 预留给其他光阑，此方案不用它。

本包不包含任何既有镜头。方向分布、优化日程和算法是本题研究过程中开发的。复算不能证明全局最优。恢复玻璃名称和原始评分使用主工程。不同 CUDA 和数学库版本可能造成末位和排序差异。
"""


TAIL='''
def recover(label,side=0,law=0,mode=0,seed=23567,option=3):
    assert side in (0,1) and law in (0,1) and 0<=mode<4
    start=time.monotonic()
    p,a,d=nested(str(side)+str(law)+str(mode),seed,budget(7)['n'])
    result=fit(p,a,7,option)
    path=Path('runs/'+label+'.npz')
    np.savez_compressed(path,**a)
    d.update(result)
    d.update(file=sha256(path.read_bytes()).hexdigest(),method=option,elapsed=time.monotonic()-start,
          device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    path.with_suffix('.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\\n')
    print('computed',label,d['best_glass'],d['best'],d['elapsed'])

if __name__=='__main__':recover(sys.argv[1],*map(int,sys.argv[2:]))
'''


def construct():
    # Reuse the same isolated order, generator and dense scoring primitives.
    base=program().split('def discover(')[0]
    table=functions('r3_fastpupil','table')
    table=table[:table.index('    if n in (2,3,4)')]+table[table.index('    elif n==0:'):].replace('    elif n==0:','    if n==0:')
    device=functions('r3_fastpupil','source','obtain','points','flow').replace('source()','grid_source()')
    mat=functions('r3_focusbank','budget','nested','fit').replace('proposal.generate','generate').replace('fp.','')
    mat=mat.replace('def fit(p,a,k):','def fit(p,a,k,option):')
    j='    for q,j,*args in FINAL:flow(y,v,j,q,*args)'
    assert mat.count(j)==1
    mat=mat.replace(j,'    for q,j,*args in FINAL[:-1]:flow(y,v,j,q,*args)\n    ladder=finish(y,v,option)\n    a.update(ladder)')
    assert mat.count('abs(z[:,8]-.999997)')==1
    mat=mat.replace('abs(z[:,8]-.999997)','abs(z[:,8]-np.where(fall,.999997,1.-2.e-10 if option>=2 else .999997))')
    mat=mat.replace('<2.e-9)','<5.e-12)')
    const=Path('r3_focusbank.py').read_text().split('DENSE,FINALISTS=')[1].split('def budget')[0]
    finish=functions('r3_ladder','finish').replace('fp.','')
    out='\n\n'.join([base,table,device,'DENSE,FINALISTS='+const,finish,mat,TAIL])
    compile(out,'solve.py','exec')
    for token in ('models/','r3focus','r2edge','r3match','r3bank','r3pv_','0.0043','N-KZFS11','K-GFK68'):
        assert token not in out,token
    return out.encode()


def assemble(label):
    meta=json.loads(Path('runs/r3cold.json').read_text())
    old=Path('runs/r3cold_source.zip')
    assert meta['kit']==sha256(old.read_bytes()).hexdigest()
    with ZipFile(old)as z:payload={k:z.read(k)for k in z.namelist()if k!='solve.py'}
    for k,v in payload.items():assert sha256(v).hexdigest()==meta['manifest'][k]
    payload['solve.py']=construct()
    for key in ('r3_fastrule.cu','guard.py','r3_fieldrule.py'):
        payload[key]=Path(key).read_bytes()
    info=json.loads(Path('runs/r3interfield.json').read_text())
    rules=dict(tests=[{k:r[k]for k in ('degree','layout','x')} for r in info['tests']])
    payload['runs/r3interfield.json']=(json.dumps(rules,indent=2)+'\n').encode()
    payload['README.md']=GUIDE.encode()
    manifest={k:sha256(v).hexdigest()for k,v in sorted(payload.items())}
    payload['SHA256SUMS']=''.join(v+'  '+k+'\n'for k,v in manifest.items()).encode()
    path=Path('runs/'+label+'_source.zip')
    with ZipFile(path,'w')as z:
        for k,data in sorted(payload.items()):
            item=ZipInfo(k,date_time=(1980,1,1,0,0,0))
            item.compress_type=ZIP_DEFLATED
            z.writestr(item,data)
    with ZipFile(path)as z:assert z.testzip()is None and all(z.read(k)==v for k,v in payload.items())
    doc=dict(kit=sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size,manifest=manifest)
    Path('runs/'+label+'_kit.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('kit',doc['bytes'],doc['kit'])


def run(label='r3ascend',tag='r3ladder',code='000',option='3',seed='23567'):
    from r3_glass import G,unique
    root=Path('runs');path=root/(label+'_source.zip')
    info=json.loads((root/(label+'_kit.json')).read_text())
    assert info['kit']==sha256(path.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory()as td:
        with ZipFile(path)as z:
            assert z.testzip()is None and all(sha256(z.read(k)).hexdigest()==v for k,v in info['manifest'].items())
            z.extractall(td)
        base=Path(td)
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
        site=[Path(importlib.util.find_spec(k).origin).absolute().parents[1]
              for k in ('cupy','cupy_backends','fastrlock')]
        env['PYTHONPATH']=os.pathsep.join(dict.fromkeys(map(str,site)))
        args=[label,*code,seed,option]
        subprocess.run([sys.executable,'-u','solve.py',*args],cwd=td,env=env,check=True)
        # Restore names for independent analysis only after the subprocess.
        mapping=np.random.default_rng(614349).permutation(unique)
        assert np.array_equal(G[mapping],np.load(base/'indices.npy'))
        file=base/'runs'/(label+'.npz')
        meta=json.loads(file.with_suffix('.json').read_text())
        assert meta['file']==sha256(file.read_bytes()).hexdigest()
        with np.load(file)as v:
            data={k:v[k]for k in v.files}
        data['pair']=mapping[data['pair']].astype(np.int32)
        original=root/(tag+'_'+code+'.npz')
        raw=json.loads(original.with_suffix('.json').read_text())
        assert raw['file']==sha256(original.read_bytes()).hexdigest()
        assert raw['device']==meta['device']
        pref='p'+option+'_'
        with np.load(original)as q:
            idx=np.argsort(q['sel'])[np.searchsorted(np.sort(q['sel']),data['sel'])]
            assert np.array_equal(q['sel'][idx],data['sel'])
            for k,s in [('z','z'),('score','r'),('valid','ok'),('viol','v'),('reverted','fall'),('pair','pair')]:
                key=pref+s if s!='pair'else s
                assert np.array_equal(data[k],q[key][idx],equal_nan=True),k
            for k in data:
                if k.startswith(('keys','merit0','merit1','merit2')):assert np.array_equal(data[k],q[pref+k])
        ref=raw['input']
        with np.load(root/(ref+'.npz'))as q:
            for k in ['number','index','param','length','value','cost','stage','dense','dense_index','live','v','merit']:
                assert np.array_equal(data[k],q[k],equal_nan=True),k
        out=root/(label+'.npz')
        np.savez_compressed(out,**data)
        report=dict(kit=info['kit'],physical_hash=sha256(out.read_bytes()).hexdigest(),metadata=meta,
            compared=raw['file'],first_stages=raw['source'],args=args,all_112_identical=True)
        out.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
        print('same',label,code,option,meta['best'])


if __name__=='__main__':
    if sys.argv[1:2]==['build']:assemble(sys.argv[2])
    else:run(*sys.argv[1:])

