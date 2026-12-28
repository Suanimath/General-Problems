"""Small, checked anonymous solver with a quarter of the forward ray positions."""
from r3_finishcold import *
import io

GUIDE=r"""# 从玻璃色散表搜索消色差双片

搜索输入只有 1,501 行不带名字的三色折射率和 3 套固定正权光瞳。没有存储镜头、已选材料、排行榜或评分结果。光瞳表示圆瞳面积，三个文件分别包含 12、54、90 条代表光线，在每个波长、每个视场内部的权重和为 1。算法和起点分布来自针对本题的研究。

需要 Linux、CUDA、CuPy、NumPy、SciPy、NVML 和 CPU 温度读数。RMS_CORE 改为进程可用的一个核。在解压目录运行

    mkdir -p runs
    RMS_CORE=0 RMS_DUTY=.17 DEVICE_RMS=gpu RMS_TIMEOUT=36000 python guard.py verify solve.py demo

默认按原规则使用三色和三个视场，焦距在规定范围内。先从匿名材料重建有序材料组合，生成 394,272 个方向。再分三阶段分别给 9,767、1,930 和 597 个候选更新形状。80 个候选进行密网重排，16 个细化，最后按 16、4、1 分配公共传感器上的修正。每组收取 6,479,784 个前向追迹位置，不含最初的方向反解，也不包含独立评分。CUDA 版本和硬件差异可能导致末位和排序变化。

runs/demo.npz 中 z 的前 3 项是前三面曲率乘 100，后 3 项是两片厚度和中间气隙按轴向排列后除以 10，接下去为共焦面相对 d 线近轴焦点的位移乘 10、光阑位置参数和焦距减 100。pair 是 indices.npy 的两个零基行号。完整挑战的文件导出和独立评分使用主工程。加载前可用 sha256sum -c SHA256SUMS 核对文件。
"""


SETUP=r'''
STEPS=(3,7,9)
SIZES={4:(9767,1930,597,80,16)}
@lru_cache(None)
def colour_points(k):
    u=np.load('pupil%d.npy'%k,allow_pickle=False)
    assert u.shape==(3,{3:4,7:18,9:30}[k],4)and u.dtype==np.float64
    return cp.asarray(u.reshape(u.shape[1],12))


@lru_cache(None)
def mixed():
    src=grid_source()
    assert src.count('nodes+4*(j%n);')==1
    obj=cp.RawModule(code=src.replace('nodes+4*(j%n);','nodes+4*j;'),
        options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return obj.get_function('normal_rays'),obj.get_function('take_step'),cp.asarray(angles())
'''


ENTRY=r'''
def search(name,side=0,law=0,method=0,seed=23567,option=3):
    assert side in (0,1)and law in (0,1)and method in range(4)
    t=time.monotonic()
    p,a,d=nested(str(side)+str(law)+str(method),seed,10570)
    a={k:v[:SIZES[4][0]] for k,v in a.items()}
    d.update(funnel(p,a,4,option))
    parts=[3*len(colour_points(q))*(s[0]+1)*l for s,l,q in zip(SCHEDULE,SIZES[4],STEPS)]
    parts+=[80*9270,16*(sum(3*len(table(q))*(j+1)for q,j,*_ in FINAL)+9270)]
    assert sum(parts)==6479784 and d['trials']==394272
    f=Path('runs/'+name+'.npz')
    np.savez_compressed(f,**a)
    d.update(file=sha256(f.read_bytes()).hexdigest(),args=[side,law,method,seed,option],
        parts=parts,total=sum(parts),seconds=time.monotonic()-t,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    f.with_suffix('.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(name,d['best_glass'],d['best'],d['parts'],d['seconds'])


if __name__=='__main__':search(sys.argv[1],*map(int,sys.argv[2:]))
'''


def construct_quarter():
    base=program().split('def discover(')[0]
    t=functions('r3_fastpupil','table')
    table='def table(n):\n'+t[t.index('    elif n==0:'):].replace('    elif n==0:','    if n==0:')
    device=functions('r3_fastpupil','source','obtain','points','flow').replace('source()','grid_source()')
    spectral=functions('r3_fastpupil','flow').replace('def flow(','def evaluate(')
    spectral=spectral.replace('obtain()','mixed()').replace('points(n)','colour_points(n)')
    const=Path('r3_focusbank.py').read_text().split('DENSE,FINALISTS=')[1].split('def budget')[0]
    nested=functions('r3_focusbank','nested').replace('proposal.generate','generate')
    finish=functions('r3_quarter','finish').replace('fp.','')
    funnel=functions('r3_quota_gpu','funnel')
    fkeys=[
        ('def funnel(p,a,k):','def funnel(p,a,k,option):'),
        ('    for grid0,j,*args in bank.FINAL:fp.flow(y,t,j,grid0,*args)',
         '    for q,j,*args in FINAL[:-1]:flow(y,t,j,q,*args)\n    a.update(finish(y,t,option))'),
        ('assert use[order[0]]and np.max(abs(z[:,8]-.999997))<2.e-9',
         'assert use[order[0]]and np.max(abs(z[:,8]-np.where(fall,.999997,1.-2.e-10 if option>=2 else .999997)))<5.e-12')]
    for a,b in fkeys:
        assert funnel.count(a)==1,a
        funnel=funnel.replace(a,b)
    src='\n\n'.join([base,table,device,'DENSE,FINALISTS='+const,SETUP,spectral,nested,finish,funnel,ENTRY])
    compile(src,'solve.py','exec')
    assert all(k not in src for k in ('r3bank','r3quota','models/','r3focus','r2edge','r3match','r3pv_','0.0043','N-KZFS11','K-GFK68'))
    return src.encode()


def assemble_quarter(label='r3compact'):
    from r3_spectraloptics import table
    old=Path('runs/r3cold_source.zip');meta=json.loads(Path('runs/r3cold.json').read_bytes())
    assert meta['kit']==sha256(old.read_bytes()).hexdigest()
    with ZipFile(old)as z:files={k:z.read(k)for k in z.namelist()if k!='solve.py'}
    assert all(sha256(b).hexdigest()==meta['manifest'][k] for k,b in files.items())
    raw=[]
    for n in [3,7,9]:
        a=table('C'+str(n),'r3twelve'if n==3 else'r3cauchy')
        raw.append(a.tobytes());s=io.BytesIO()
        np.save(s,a,allow_pickle=False)
        files['pupil%d.npy'%n]=s.getvalue()
    check=json.loads(Path('runs/r3quotaCheck.json').read_bytes())
    assert sha256(b''.join(raw)).hexdigest()==check['identity']['rules']
    for name in ('r3_fastrule.cu','guard.py'):files[name]=Path(name).read_bytes()
    files['README.md']=GUIDE.encode()
    files['solve.py']=construct_quarter()
    manifest={k:sha256(b).hexdigest()for k,b in sorted(files.items())}
    files['SHA256SUMS']=''.join(h+'  '+n+'\n'for n,h in manifest.items()).encode()
    out=Path('runs/'+label+'_source.zip')
    with ZipFile(out,'w')as z:
        for k,b in sorted(files.items()):
            u=ZipInfo(k,(1980,1,1,0,0,0));u.compress_type=ZIP_DEFLATED
            z.writestr(u,b)
    with ZipFile(out)as z:assert z.testzip()is None and all(z.read(k)==b for k,b in files.items())
    doc=dict(kit=sha256(out.read_bytes()).hexdigest(),bytes=out.stat().st_size,manifest=manifest)
    Path('runs/'+label+'_kit.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(label,doc['kit'],doc['bytes'])


def verify_quarter(label='r3compact',code='000',seed='23567',option='3'):
    from r3_glass import G,unique
    root=Path('runs');kit=root/(label+'_source.zip')
    info=json.loads((root/(label+'_kit.json')).read_bytes())
    assert sha256(kit.read_bytes()).hexdigest()==info['kit']
    with tempfile.TemporaryDirectory()as td:
        with ZipFile(kit)as z:
            assert z.testzip()is None and all(sha256(z.read(k)).hexdigest()==v for k,v in info['manifest'].items())
            z.extractall(td)
        site=[Path(importlib.util.find_spec(k).origin).absolute().parents[1]for k in ('cupy','cupy_backends','fastrlock')]
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join(dict.fromkeys(map(str,site))))
        args=[label,*code,seed,option]
        subprocess.run([sys.executable,'-u','solve.py',*args],cwd=td,env=env,check=True)
        # No named glasses enter the child process.
        perm=np.random.default_rng(614349).permutation(unique)
        assert np.array_equal(G[perm],np.load(Path(td)/'indices.npy'))
        p=Path(td)/'runs'/(label+'.npz')
        d=json.loads(p.with_suffix('.json').read_bytes())
        assert d['file']==sha256(p.read_bytes()).hexdigest() and d['total']==6479784
        with np.load(p)as v:a={k:v[k]for k in v.files}
        a['pair']=perm[a['pair']].astype(np.int32)
    first=root/('r3quota4n_'+code+'.npz');last=root/('r3quarter_'+code+'.npz')
    m,n=[json.loads(f.with_suffix('.json').read_bytes())for f in (first,last)]
    assert m['file']==n['source']==sha256(first.read_bytes()).hexdigest()
    assert n['file']==sha256(last.read_bytes()).hexdigest()
    assert d['device']==n['device']==m['device'] and d['parts']==m['parts']
    fields=[]
    with np.load(first)as v:
        for k in ('index','number','param','length','value','loss0','loss1','loss2','kept0','kept1','kept2','dense','merit','v','live'):
            assert np.array_equal(v[k],a[k],equal_nan=True),k
            fields.append(k)
    with np.load(last)as v:
        h='p'+option+'_'
        ids=np.argsort(v['sel'])[np.searchsorted(np.sort(v['sel']),a['sel'])]
        assert np.array_equal(v['sel'][ids],a['sel'])and len(np.unique(ids))==16
        assert np.array_equal(v['pair'][ids],a['pair'])
        for k,b in [('z','z'),('score','r'),('viol','v'),('valid','ok'),('reverted','fall')]:
            assert np.array_equal(v[h+b][ids],a[k],equal_nan=True),k
            fields.append(k)
        for k in a:
            if k.startswith(('keys','merit0','merit1','merit2')):
                assert np.array_equal(v[h+k],a[k]),k
                fields.append(k)
    assert sorted(set(fields+['pair','sel']))==sorted(a)
    # The earlier compactness study already owns runs/r3compact.json.
    target=root/(label+'Blind.npz')
    assert not target.exists() and not target.with_suffix('.json').exists(),target
    np.savez_compressed(target,**a)
    doc=dict(kit=info['kit'],physical_hash=sha256(target.read_bytes()).hexdigest(),metadata=d,args=args,
             selection=n['file'],first=m['file'],verified_arrays=sorted(a),all_16_identical=True)
    target.with_suffix('.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    print(label,d['best'],len(a),'arrays checked')


if __name__=='__main__':
    if sys.argv[1:2]==['build']:assemble_quarter(*sys.argv[2:])
    else:verify_quarter(*sys.argv[1:])

