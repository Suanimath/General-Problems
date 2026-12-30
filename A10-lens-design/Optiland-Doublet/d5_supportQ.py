"""Degree-two Taylor version. Reuses d5_support optical map unchanged."""
from d5_support import *
def source():
    body=Path('d5_support.cpp').read_text().split('struct Tr {')[1]
    extra=Path('d5_supportQ.inc').read_text()
    assert body.count('return p;')==1
    return Path('d5_supportQ.h').read_text()+'\nstruct Tr {'+body.replace('return p;',extra+'\n        return p;')
def sha():
    return hashlib.sha256(source().encode()+Path('r2_enclose.cpp').read_bytes()).hexdigest()
@lru_cache(None)
def qbuild():
    dst=Path('runs/d5_supportQ_'+sha()[:18]+'.so')
    if not dst.exists():
        tmp=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-ffp-contract=off','-fno-fast-math','-fPIC','-shared','-O3','-x','c++','-','-o',str(tmp)],check=True,input=source().encode())
        tmp.replace(dst)
    f=ct.CDLL(str(dst)).d5support
    f.argtypes=[ct.c_void_p]*5+[ct.c_int,ct.c_void_p]
    return f
class Quadratic(Support):
    def evaluate(self,width):
        width=np.ascontiguousarray(np.broadcast_to(width,(7,)),float)
        assert min(width)>=0.
        out=np.empty((62,2))
        P=[self.spec,self.glass,width,self.angles,self.nodes]
        assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in P)
        n=qbuild()(*[a.ctypes.data for a in P],len(self.nodes),out.ctypes.data)
        if n==0:return dict(width=width.tolist(),bound=0.,status='unresolved')
        assert n==out.size and np.isfinite(out).all()
        if self.n==16:assert out[1,0]<=self.meta['score']<=out[1,1]
        lb=max(0.,float(out[0,0]),float(out[26,0]))
        return dict(width=width.tolist(),bound=lb,status='enclosed',lower_any_EFL=out[0,0],
              mu=out[19,0],lagrange=out[22:27].tolist(),coefficients=out.tolist())
def run(tag='d5_supportQ1',key='d5_bphUpper',grid='16',pattern='.02,.04,.08,.16'):
    t0=time.monotonic()
    f=Quadratic(key,int(grid));doc=dict(**f.meta,source=sha(),rows=[])
    path=Path('runs/'+tag+'.json')
    if path.exists():
        old=json.loads(path.read_bytes())
        for k in doc:
            if k!='rows':assert doc[k]==old[k]
        doc=old
    for p in pattern.split(','):
        z=np.array([float(v)for v in p.split('/')])
        if len(z)==2:z=np.repeat(z,[4,3])
        width=np.broadcast_to(z,(7,))
        if any(r['width']==width.tolist()for r in doc['rows']):continue
        rec=f.evaluate(width)
        rec['elapsed']=time.monotonic()-t0
        print(key,p,'>=',rec['bound'],rec.get('mu'),rec.get('lagrange',[])[1:4],round(rec['elapsed'],2),flush=True)
        doc['rows'].append(rec)
        t=path.with_suffix('.tmp.json');t.write_text(json.dumps(doc,indent=1)+'\n');t.replace(path)
if __name__=='__main__':run(*sys.argv[1:])
