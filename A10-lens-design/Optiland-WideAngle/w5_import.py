"""Check and import a physical E3/E4 JS proposal at scale one.

    python w5_import.py KS3 s4w5KS full,tight export

Every eligible submission still passes the release CLI separately.
"""
from w5_finish import *
from model import physical,excluded,G
from s4_active import alpha

def ingest(inputname,label,*opts):
    assert re.fullmatch("[A-Za-z0-9]+",inputname)
    p=Path('runs')/('w5_'+inputname+'.json')
    r=json.loads(p.read_bytes())
    g=r['glass']; a=np.array(r['phys'],float)
    assert not any(v in excluded for v in g)
    I=np.array([names.index(k)for k in g])
    assert np.max(np.abs(G[I]-r['ns']))<1e-11 and np.max(np.abs(alpha[I]-r['al']))<1.e-11
    assert a.shape==(37,) and a[5]==a[6] and a[21]==0
    A=1.; C=0.
    for i in range(16):
        n=G[I[i//2],1]
        C-=(1-2*(i%2))*a[i]*(n-1.)*A
        if i!=15:A+=C*a[16+i]/(1. if i%2 else n)
    b=np.r_[a[:16]*100.,a[16:31],0.,(a[31]+A/C)/.05,r['EF'],r['F']]
    assert abs(-1./C-r['EF'])<1.e-10 and np.max(np.abs(a-physical(b[:33],I,13,*b[33:])))<1.e-9
    val=mtf(joint(b,I),256)
    s=val['score'][0];T=np.min(val['absorption_only_transmission'])
    print('catalogue',g,s,T,flush=True)
    if r.get('scoreReference'):assert abs(s-r['scoreReference'])<2e-10
    batch='w5Imp'+inputname; stem=Path('runs')/(batch+'_parts')/(batch+'p0')
    stem.parent.mkdir(exist_ok=True)
    npz=stem.with_suffix('.npz'); manifest=stem.with_suffix('.json')
    cfg=dict(real=True,fraction=1.,glass=g,score256=s,transmission=float(T),source=sha(p),fit={'slack':r['slack']})
    if not npz.exists():np.savez(npz,b=b,I=I,ref='s4ash')
    else:assert np.array_equal(np.load(npz)['b'],b)
    if not manifest.exists():manifest.write_text(json.dumps(cfg,indent=1)+'\n')
    else:assert json.loads(manifest.read_bytes())==cfg
    finish(batch,'0',label,*opts)
if __name__=='__main__':ingest(*sys.argv[1:])
