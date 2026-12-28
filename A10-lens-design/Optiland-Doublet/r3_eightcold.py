"""Rebuild with eight ray directions per glass pair and no winning lens.

The control is compared to the recorded pilot at every stage. The second
run independently restarts from the same anonymous inputs, but changes
how its unaltered final quota is split among 24, 6 and 1 candidates.
"""
from r3_quartercold import construct_quarter,functions
from hashlib import sha256
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from pathlib import Path
import ast,sys,os,json,subprocess,tempfile,importlib.util
import numpy as np


GUIDE=r"""# 八个初值的消色差双片逆向设计

输入为匿名的折射率三元组和三张光瞳积分表。12,321 对玻璃每对分配 8 个初值，共 98,568 个。前 4 个用随机平移的 Sobol 点构造。其余 4 个从相近光谱的可行投影出发再投影。之后按材料对分层抽取。这个程序不读入候选镜头、材料名、成绩或排名。

需要 Linux、CUDA、CuPy、NumPy、SciPy、NVML 和 CPU 温度传感器。将 RMS_CORE 改为本机运行时允许使用的 CPU 核。解压后运行

    sha256sum -c SHA256SUMS
    mkdir -p runs
    RMS_CORE=0 RMS_DUTY=.17 DEVICE_RMS=gpu RMS_TIMEOUT=36000 python guard.py eight solve.py eight

可选参数依次为片序、两类目标、投影方法、种子、末段策略。缺省值分别是 0、0、0、23567、3。末段策略 0 用于重放平均分配的起始版本。策略 3 以焦距 100.9999999998 mm 作末段目标，逐级给前 24、6、1 个候选分配 3、7、78 次高分辨率求值。两者的总计均为 6,479,784 个前向位置。每个材料对各至多分配 8 次边缘反解，每次最多 12 步。近邻树、积分表、逆向微分及编译等工作另计。不同硬件或数学库可能改变末位和顺序。

输出 runs/eight.npz 中的 pair 是 indices.npy 的两个零基行号，z 依次表示前三面曲率乘 100、前片厚度除以 10、气隙除以 10、后片厚度除以 10、相对 d 光高斯焦面的位移乘 10、前置光阑参数、焦距减 100，长度均按 mm。镜头文件导出和锁定评分在主工程另做。搜索过程使用题目知识及已选择的超参数，未保证对别的题目有效。
"""


ENTRY=r'''
def search(label,side=0,law=0,mode=0,seed=23567,option=3):
    assert side in (0,1) and law in (0,1) and mode in range(4) and option in (0,3)
    path=Path('runs/'+label+'.npz')
    assert not path.exists()and not path.with_suffix('.json').exists()
    t=time.monotonic()
    p,a,d=propose(str(side)+str(law)+str(mode),seed,True)
    ids=select(a,3,seed)
    b={k:a[k][ids]for k in KEYS}
    assert len(ids)==7164 and len(np.unique(b['index']))==d['breadth']
    d.update(funnel(p,b,3,option))
    parts=[3*len(colour_points(q))*(s[0]+1)*n for s,n,q in zip(SCHEDULE,SIZES[3],STEPS)]
    parts+=[112*9270,24*(sum(3*len(table(q))*(j+1)for q,j,*_ in FINAL)+9270)]
    assert sum(parts)==6479784 and d['trials']==98568
    elapsed=time.monotonic()-t
    np.savez_compressed(path,**b)
    d.update(file=sha256(path.read_bytes()).hexdigest(),args=[side,law,mode,seed,option],parts=parts,
             total=sum(parts),seconds=elapsed,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    path.with_suffix('.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(label,d['best'],d['best_glass'],parts,elapsed)


if __name__=='__main__':search(sys.argv[1],*map(int,sys.argv[2:]))
'''


def construct():
    code=construct_quarter().decode().split('def search(')[0]
    code=code[:code.index('def nested(')]+code[code.index('def finish('):]
    changes=[
     ('SIZES={4:(9767,1930,597,80,16)}','SIZES={3:(7164,1728,738,112,24)}'),
     ('x.shape==(16,9)and g.shape==(16,2,3)','x.shape==(24,9)and g.shape==(24,2,3)'),
     ('((16,2),(4,6),(1,51))if option%2 else((16,7),)','((24,2),(6,6),(1,77))if option%2 else((24,7),)'),
     ('for m,j in stages)==128','for m,j in stages)==192'),
     ('keep=np.arange(16)','keep=np.arange(24)')]
    for a,b in changes:
        assert code.count(a)==1,a
        code=code.replace(a,b)
    start=functions('r3_neighbor','checkbytes','coordinates','neighbours','select')
    impl=functions('r3_neighbor_gpu','kernel','project','onward','propose')
    impl=impl.replace('engine.','').replace('pv.','')
    code+='\nfrom scipy.spatial import cKDTree\nKEYS=["index","number","param","length","value"]\n'
    code+=start+'\n'+impl+'\n'+ENTRY
    compile(code,'solve.py','exec')
    assert all(k not in code for k in ('r3focus','r3limit','r3match','r3neighbor','r3bank','r3quota','models/',
                                      'N-KZFS11','K-GFK68','0.0043'))
    return code.encode()


def read(p):return json.loads(Path(p).read_bytes())
def digest(p):return sha256(Path(p).read_bytes()).hexdigest()


def assemble(label='r3eight'):
    base=Path('runs/r3compact_source.zip');old=read('runs/r3compact_kit.json')
    assert digest(base)==old['kit']
    with ZipFile(base)as z:
        assert all(sha256(z.read(k)).hexdigest()==v for k,v in old['manifest'].items())
        data={k:z.read(k)for k in z.namelist()if k not in ('solve.py','README.md','SHA256SUMS')}
    data.update({'solve.py':construct(),'README.md':GUIDE.encode()})
    hashes={k:sha256(v).hexdigest() for k,v in sorted(data.items())}
    data['SHA256SUMS']=''.join(h+'  '+k+'\n'for k,h in hashes.items()).encode()
    path=Path('runs/'+label+'_source.zip')
    with ZipFile(path,'w')as z:
        for k,v in sorted(data.items()):
            a=ZipInfo(k,(1980,1,1,0,0,0));a.compress_type=ZIP_DEFLATED
            z.writestr(a,v)
    with ZipFile(path)as z:
        assert z.testzip()is None and all(z.read(k)==v for k,v in data.items())
    doc=dict(manifest=hashes,kit=digest(path),bytes=path.stat().st_size)
    Path('runs/'+label+'_kit.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(label,doc['bytes'],doc['kit'])


def run(label='r3eight',option='3'):
    from r3_glass import G,unique
    root=Path('runs')
    kit=root/(label+'_source.zip')
    data=read(root/(label+'_kit.json'))
    assert data['kit']==digest(kit)
    name=label+'A'+option
    target=root/(name+'.npz')
    assert not target.exists() and not target.with_suffix('.json').exists()
    with tempfile.TemporaryDirectory()as td:
        with ZipFile(kit)as z:
            assert z.testzip()is None and all(sha256(z.read(k)).hexdigest()==h for k,h in data['manifest'].items())
            z.extractall(td)
        sites=[Path(importlib.util.find_spec(k).origin).absolute().parents[1]for k in ('cupy','cupy_backends','fastrlock')]
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join(dict.fromkeys(map(str,sites))))
        args=[name,'0','0','0','23567',option]
        subprocess.run([sys.executable,'-u','solve.py',*args],cwd=td,env=env,check=True)
        perm=np.random.default_rng(614349).permutation(unique)
        assert np.array_equal(G[perm],np.load(Path(td)/'indices.npy'))
        f=Path(td)/'runs'/(name+'.npz')
        result=read(f.with_suffix('.json'))
        assert digest(f)==result['file'] and result['trials']==98568 and result['total']==6479784
        with np.load(f)as v:arrays={k:v[k]for k in v.files}
        arrays['pair']=perm[arrays['pair']].astype(np.int32)
    p=root/'r3neighbor3_000.npz';u=read(p.with_suffix('.json'))
    assert u['file']==digest(p) and result['device']==u['device']
    assert all(result[k]==u[k]for k in ('donors','histogram','pool','parts','limits','seed','steps','flags'))
    fields=[]
    with np.load(p)as v:
        for k in v.files:
            if option!='0'and k in ('pair','sel','z','score','valid','viol','reverted'):continue
            assert np.array_equal(v[k],arrays[k],equal_nan=True),k
            fields.append(k)
        a,b=np.argsort(v['sel']),np.argsort(arrays['sel'])
        for k in ('sel','pair'):assert np.array_equal(v[k][a],arrays[k][b])
    s=np.arange(24)
    for j,(m,n)in enumerate(((24,3),(6,7),(1,78))if option=='3'else((24,8),)):
        assert np.array_equal(arrays['keys'+str(j)],s[:m])
        s=s[:m][np.argsort(arrays['merit'+str(j)],kind='stable')]
    assert len(arrays['pair'])==24
    np.savez_compressed(target,**arrays)
    doc=dict(metadata=result,physical_hash=digest(target),kit=data['kit'],selection=u['file'],
             verified_arrays=fields,args=args,method=option)
    target.with_suffix('.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    print(name,len(fields),result['best'])


if __name__=='__main__':
    if sys.argv[1:2]==['build']:assemble(*sys.argv[2:])
    else:run(*sys.argv[1:])

