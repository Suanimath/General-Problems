"""Optical error of three-channel cubature in the loss, slope and Gauss-Newton matrix."""
from r3_shell import *
import r3_fieldrule as fr
import r3_spectralrule as sp
import r3_cubature as cb
from r3_sept import rule as sept


def table(code,src='r3spectrum'):
    if code.startswith('C'):
        d=int(code[1:])
        rows=read('runs/'+src+'.json')['tests']
        data=sp.read(next(x for x in rows if x['degree']==d))
    elif code.startswith('J'):
        data=[fr.get(int(code[1:]))]*3
    else:
        n=int(code[1:])
        if code[0]=='O':a=b=small(n,n if n==3 else 4)
        elif n in (2,3):a,b=cb.rule(n)
        else:a,b=sept(n)
        data=[[a,b,b]]*3
    # In each wavelength block concatenate fields, same number per colour.
    result=[]
    for seq in data:
        p=np.vstack([np.column_stack((a,np.full(len(a),f)))for f,a in enumerate(seq)])
        assert all(abs(p[p[:,3]==j,2].sum()-1.)<1.e-12 for j in range(3))
        result.append(p)
    return np.ascontiguousarray(np.stack(result))


def normal(x,g,p):
    n=p.shape[1]
    t=p.reshape(3*n,4)
    X=values(x,g,np.ascontiguousarray(t[:,:3]))
    co=np.arange(3*n)//n;fi=t[:,3].astype(int)
    data=X[fi,co,np.arange(3*n)]
    for field in range(3):
        hit=fi==field
        data[hit,1,:]-=np.sum(t[hit,2,None]*data[hit,1,:],axis=0)/3.
    d=(1.e3*np.sqrt(t[:,2,None,None]/9.)*data).reshape(-1,8)
    return d.T@d


def lists():
    original=[v['key']for v in read('runs/r3lastangle.json')]
    def sig(k):
        x,p,s=load(k)
        return s,*p,*np.round(x[:7],5)
    known=set(map(sig,original))
    others=[]
    for prefix in ('r2','far','r3xfer','r3tour'):
        for file in sorted(Path('models').glob(prefix+'*.report.json')):
            tag=file.name.split('.')[0]
            if not Path('models/'+tag+'.json').exists():continue
            v=read(file)
            if not v['eligible']:continue
            q=sig(tag)
            if q[0]!=10 or q in known:continue
            known.add(q);others.append(tag)
    return original,others


def run(tag='r3spectralOpt',src='r3spectrum',keys='C5,C7,C9,J3,J5,J7,S2,S3,S5,S6,O3,O5'):
    items=[];result=[]
    data=[(k,table(k,src))for k in keys.split(',')]
    for group,labels in enumerate(lists()):
        print('sample',group,len(labels))
        for label in labels:
            x,i,s=load(label);assert s==10
            h=cb.normal(x,G[i],None)
            assert abs(h[0,0]/400.-report(label)['score'])<1.e-9
            d=np.sqrt(np.diag(h))
            out=dict(sample=group,key=label,score=float(h[0,0]/400.),measurements={})
            for k,u in data:
                w=normal(x,G[i],u)
                q=abs(w-h)/d[None,:]/d[:,None]
                out['measurements'][k]=dict(loss=float(w[0,0]/400.),
                    relative=[float(q[0,0]),float(np.max(q[1:,0])),float(np.max(q))])
            items.append(out)
        for k,u in data:
            z=np.array([r['measurements'][k]['relative'] for r in items if r['sample']==group])
            row=dict(sample=group,count=len(z),scheme=k,cost=3*u.shape[1],median=np.median(z,axis=0).tolist(),
                  maximum=z.max(axis=0).tolist(),digest=sha256(u.tobytes()).hexdigest())
            result.append(row)
            print(k,row['cost'],row['median'][0],row['maximum'][0],row['median'][2])
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(cases=items,summary=result),
          indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

