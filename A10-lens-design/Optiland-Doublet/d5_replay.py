"""Exact roots other than the original, real stop aiming, sparse to dense validation."""
from d5_map import *
import d4_opt as cpu
import time

def build(pool):
    out=[]
    seen=set()
    records=json.load(open('runs/'+pool+'.json'))['fixtures']
    for lab in records:
        l,i,s=load(lab['key'])
        n,m,q,x,y,z,E,g,U=encode(l,i)
        for j,u in enumerate(lab['roots']):
            zz,h,b,_L,_=u
            if j==lab['idx']:continue
            if min(h)<-1.e-9 or min(b)<=.034 or b[-1]<.34:continue
            args=(n,m,q,x,y,zz,*h)
            new=decode(args,100+l[-1])
            new[3:6]=np.maximum(new[3:6],[.2,1.e-5,.2])
            key=tuple(new[:6].round(9))+tuple(i)
            if key in seen:continue
            seen.add(key)
            out.append((new,i,s,lab['key'],j,l))
    return out

def run(dst='d5_siblings',pool='d5_map',device='cpu'):
    proposals=build(pool)
    if device=='gpu':import d4_gpu as gpu
    slots=[10,0,1,2,3,4,11]
    items=[];index=[]
    for new,i,s,label,j,l in proposals:
        print(label,j,new[:6].round(5),flush=True)
        for k in slots:
            for position in [new,l]:
                rec=dict(key=label,root=j,slot=k,kind='sibling' if position is new else 'parent')
                try:
                    r,g,state=trace(position,i,k,6,9)
                    rec.update(initial=float(r@r),slack=float(min(g)))
                except ArithmeticError as e:rec['error']=str(e)
                index.append(rec)
                items.append((position,i,k))
    X,I,S=map(np.stack,zip(*items))
    X[:,8]=np.clip(X[:,8],-.999995,.999995)
    plan=[(3,4,56,1.4,.018),(5,6,34,7.,.009),(7,10,26,120.,.002)]
    if device=='gpu':
        for n,m,it,mu,d in plan:
            Q,meta=gpu.solve(X,I,S,n,m,it,5.e-6,.4,mu,d,.8)
    else:Q,meta,_=cpu.route(X,I,S,plan,amin=.4,eps=5.e-6,limit=.8)
    for t,(z,i,s,q) in enumerate(zip(X,I,S,Q)):
        rec=index[t]
        try:
            r,g,info=trace(z,i,s,16,32)
            z[6]=10*info[21]
            rec.update(score=float(r@r),min_slack=float(min(g)),accepted_trial=bool(min(g)>=-1.e-9),z=z.tolist())
        except ArithmeticError as e:rec['final_error']=str(e)
    for branch in ['parent','sibling']:
        ok=[u for u in index if u['kind']==branch and u.get('accepted_trial')]
        print(branch,len(ok),min((v['score'] for v in ok),default=None),flush=True)
    np.savez('models/'+dst+'.npz',I=I,z=X,s=S,cost=Q,meta=meta)
    Path('runs/'+dst+'.json').write_text(json.dumps(dict(device=device,plan=plan,roots=len(proposals),records=index),indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
