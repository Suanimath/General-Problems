"""Refine actual catalogue proposals, with compulsory re-evaluation."""
from s4_lagrange import *
from branch_trim import assign

def setup_real(ref,z,I,step=.5,guard=1.,limits=(E0,F0)):
    job,_=setup(ref,fix=[True]*8,gridstep=step,guard=guard,I=I)
    x=np.r_[z,limits]
    job.zero=int(np.argmax(abs(z[:16])))
    return job,x

def trial(tag,index,target,method='first'):
    data=np.load('models/'+tag+'.npz')
    I=data['I'][index];ref=str(data['ref']);base=data['base'];d=data['d'][index]
    print('START',target,ref,tag,index,'estimate',data['info'][index,1],*[names[k] for k in I],flush=True)
    stages=[]
    job=None
    for weight in (1.,.65,.25,0.):
        z=unpack(base+d*weight,I)
        try:
            task,x=setup_real(ref,z,I,step=.5)
            r,g,_=state(task,x,4,5)
            print('start weight',weight,'slack',g.v.min(),'value',val(r),flush=True)
            job=task;break
        except (ArithmeticError,ValueError) as exc:print('init',weight,exc)
    if job is None:return None
    steps=[(4,5,31,0),(5,7,24,0)] if method=='fast' else [(4,5,41,0),(6,7,34,0),(8,9,26,0)]
    for n,m,it,grid in steps:
        x=solve(job,x,n,m,it,grid,marker=stages,lm=3.e-6)
        if stages[-1]['raw']>.0048 and stages[-1]['steps']>27:
            print('early cut');break
    r,g,M=state(job,x,6,7,256)
    result=dict(tag=tag,index=index,source=ref,z=x[:33].tolist(),slot=job.slot,I=I.tolist(),ids=[names[j]for j in I],efl=x[33],fno=x[34],
        proxy=val(r),slack=float(g.v.min()),stages=stages,weight=weight)
    if min(g.v)>-2.e-4 and val(r)<.0042:
        d=mtf(prescription(x[:33],I,job.slot,x[33],x[34]),96)
        result.update(score96=d['score'][0],min_travel=d['min_travel'],light=float(np.min(d['absorption_only_transmission'])))
    print('END',target,round(val(r),12),'margin',g.v.min(),result.get('score96'),result.get('light'),flush=True)
    Path('runs/'+target+'.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result

def run(tag,rows,prefix,method='first'):
    with np.errstate(divide='raise',invalid='raise',over='raise'):
        for j in map(int,rows.split(',')):
            name=prefix+'i'+str(j)
            if Path('runs/'+name+'.json').exists():
                print('reuse',name);continue
            try:trial(tag,j,name,method)
            except (ArithmeticError,ValueError) as exc:print('fail',j,exc,flush=True)
if __name__=='__main__':run(*sys.argv[1:])

