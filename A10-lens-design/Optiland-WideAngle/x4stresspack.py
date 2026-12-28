"""Prepare exact physical input rows for the 15-face CUDA diagnostic.

Every lens is reconstructed from a frozen eligible report. j=-1 denotes
its nominal state. Perturbation rows reuse the fixed, unrefocused Sobol
replicate. Radii remain physical, with changes at the stop only.
"""
from x4sensitivity import *

def prepare(dst,power,*keys):
    assert dst.startswith('x4')and not Path('models/'+dst+'.npz').exists()
    p=int(power);assert 0<=p<=10
    order=[-1];delta=None
    if p>0:
        u=qmc.Sobol(d=31,scramble=True,seed=73531).random_base2(10)
        delta=np.vstack([2*u-1.,1.-2*u])
        order+=np.column_stack((np.arange(2**p),1024+np.arange(2**p))).ravel().tolist()
    rows=[];chief=[];indices=[];valid=[];hashes=[];reference=[];otf=[]
    for it,key in enumerate(keys):
        assert key.startswith('x4')
        name='models/'+key
        data=json.load(open(name+'.report.json'))
        assert data['official']and data['eligible']and data['evaluator_version']=='2.1.0'
        s,j,R=fixed(data);assert j==5 and len(s)==15
        r=np.array([q['clear_radius_mm']for q in data['prescription']['surfaces']])
        assert abs(r[j]-R)<1.e-10
        tag=hashlib.sha256(Path(name+'.optiland.json').read_bytes()).hexdigest()
        assert tag==json.load(open('runs/'+key+'_audit.json'))['sha256']
        hashes.append(tag);pairs=None
        if p>0:
            doc=json.load(open('runs/'+key+'_replicate.json'))
            assert doc['seed']==73531 and doc['sha256']==tag and doc['number']==len(delta)
            with open('runs/'+key+'_replicate.csv')as f:pairs=list(csv.DictReader(f))
            assert len(pairs)==len(delta)
        v=[json.load(open('runs/'+key+'_'+str(n)+'.json'))for n in (256,512)]
        reference.append([q['score'][0]for q in v]);otf.append([np.array(q['mtf'])[:,:,0]for q in v])
        assert abs(reference[-1][0]-data['score'])<1.e-10
        for idx in order:
            a=s.copy();b=r.copy()
            if idx>=0:
                d=delta[idx]
                a[:,0]*=(1.+.0001*d[:15]);a[:,1]+=.002*d[15:30]
                b[j]=R+.0005*d[30]
                assert int(pairs[idx]['row'])==idx
                valid.append(pairs[idx]['passes']=='True')
            else:valid.append(True)
            A=1.;B=C=0.;D=1.;n0=1.
            for k in range(j):
                c,t,n=a[k,[0,1,3]];power_i=c*(n-n0)
                C-=power_i*A;D-=power_i*B
                A+=t*C/n;B+=t*D/n;n0=n
            E,aa,X=para(a,j);assert abs(A-aa)<1.e-11
            rows.append(np.column_stack([a,b]))
            chief.append((A,B,b[j],X));indices.append((it,idx))
    np.savez_compressed('models/'+dst+'.npz',names=np.array(keys),sha256=np.array(hashes),face=np.stack(rows),
        para=np.stack(chief),index=np.array(indices),geometry_pass=np.array(valid),nominal_scores=np.array(reference),
        nominal_mtf=np.array(otf),seed=73531,sobol_power=10,retained_pairs=2**p if p else 0)
    print('packed',dst,keys,len(rows),sum(valid),flush=True)
if __name__=='__main__':prepare(*sys.argv[1:])

