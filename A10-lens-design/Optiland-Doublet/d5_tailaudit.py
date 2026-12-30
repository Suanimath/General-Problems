"""Read-only except for the new report. The GPU kernels are never
launched here. Reassemble the exact source as a string and check the
coverage of every terminal box, including all orthant lower bounds."""
from d5_tail import *
import ast
def assembled():
    # Read the string generators without importing any GPU modules.
    f={'Path':Path}
    for name,fn in [('d5_gap.py','source'),('d5_field.py','assemble'),('d5_rears.py','shifter')]:
        m=ast.parse(Path(name).read_text())
        k,=[a for a in m.body if isinstance(a,ast.FunctionDef)and a.name==fn]
        exec(compile(ast.Module(body=[k],type_ignores=[]),name,'exec'),f)
    src=f['shifter'](f['source'](Path('d5_ax.cu').read_text()+f['assemble']()))
    return hashlib.sha256(src.encode()).hexdigest()
def run(tag='d5_tailaudit',src='d5_rearS',tails='d5_tail5,d5_tail5B',rerun='1'):
    cfg,X,J,I=raw(src);s=assembled()
    assert cfg['source']==s
    ceiling=cfg['params']['ceiling'];key=cfg['inputs']['key']
    assert ceiling>.00430057285 and ceiling<=.004300650000000001
    assert cfg['inputs']['prescription']==hashlib.sha256(Path('models/'+key+'.optiland.json').read_bytes()).hexdigest()
    init=read('d5_glassdomain')
    assert init['sha256']==cfg['glass_source']and init['input_hash']==cfg['inputs']['sha256']
    ds=np.load('runs/d5_glassdomain.npz')
    assert len(set(cfg['indices']))==len(cfg['indices'])and 0 not in cfg['indices']
    assert cfg['spectra']==[names[k]for k in ds['spectrum'][cfg['indices']]]
    assert set(np.unique(J))<=set(cfg['indices'])
    trials=sum(x['before']for x in cfg['history'])
    checks=read('d5_gap0')['history'][-1]['after']+2
    for src0,end,num,chk in cfg['checks'][:2]:
        assert read(end)['history'][0]['digest']==chk and read(end)['history'][0]['after']==num
    assert trials+checks==cfg['counters']['trials']
    assert 48+sum(v['before']*v['args'][3]*len(v['args'][4])*3 for v in cfg['history'])==cfg['counters']['field_input']
    for k,v in cfg['pending'].items():assert int(sum(J==int(k)))==v
    before=len(X);total=0;runs={};done=set();blocks=0;summary=[];theory={}
    for t in tails.split(',')if tails else ():
        rec=read(t)
        assert rec['base']==hashf(src)and rec['source']==src and rec['remaining']==np.unique(J).tolist()
        runs[t]=hashf(t)
        for row in rec['rows']:
            if not row['certified']:continue
            label=row['label'];assert label not in done;done.add(label)
            X1=X[J==label];idx=ds['spectrum'][label]
            assert len(X1)==row['size'] and row['index']==idx and row['boxes']==digest(X1)
            assert np.array_equal(row['pair'],G[[load(key)[1][0],idx]]) and row['glass']==names[idx]
            assert row['nodes']==digest(pupil()[0]) and row['key']==key
            degree=row['degree']
            if degree not in theory:
                code,labels=source4(degree)
                theory[degree]=(hashlib.sha256(code.encode()).hexdigest(),json.loads(json.dumps(labels)))
            assert (row['source'],row['labels'])==theory[degree]
            mid,ext=cubebox(X1)
            assert np.array_equal(mid,row['coordinates'])and np.array_equal(ext,row['ext'])
            assert row['loc']==np.r_[np.repeat(mid,2),-.00155,pupil()[2][:,0].ravel(),row['threshold']].tolist()
            assert row['stats'][-2]>0 and len(row['coeffs'])==len(row['labels'])
            assert len(row['cells'])==16 and set(tuple(u['sign'])for u in row['cells'])==set(product([-1,1],repeat=4))
            assert row['floor']>row['threshold']>=ceiling and all(x['ok']and x['bound']>0 for x in row['cells'])
            if int(rerun):
                v=certify(row.copy())
                assert v['certified']and row['floor']==v['floor'] and json.loads(json.dumps(v['cells']))==row['cells']
            n=sum(x['boxes']for x in row['cells'])
            summary.append(dict(label=label,glass=names[idx],covered=len(X1),degree=degree,orthants=16,
                     bernstein=n,cube_floor=row['floor'],source=t))
            blocks+=n;total+=len(X1)
    assert done==set(np.unique(J))and total==before
    rep=dict(title='Real-valued ray model for one fixed front element and 15 alternative rear materials',
      src=src,source_digest=hashf(src),kernel=s,ref=key,threshold=ceiling,models=runs,input=len(cfg['indices']),
      removed_by_screen=len(cfg['indices'])-len(done),cells=len(X),screen_cases=trials,regression_cases=checks,
      polynomial_cells=blocks,summary=summary,rechecked=bool(int(rerun)),remaining=0)
    Path('runs/'+tag+'.json').write_text(json.dumps(rep,indent=1)+'\n')
    print('all terminal regions covered',total,'Bernstein nodes',blocks,'target',ceiling,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
