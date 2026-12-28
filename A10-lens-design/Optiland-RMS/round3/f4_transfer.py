"""Discrete exchanges on the ABCD-Petzval sheets of f4_trisurf."""
from f4_trisurf import *
def packets(key,b,count):
    base,coords=deltas(b)
    rows={}
    for i,j in combinations(range(6),2):
        p=base.copy();p[i],p[j]=p[j],p[i]
        rows[tuple(p)]='swap'
    for i in range(6):
        for scales in ([.06,2.,1.],[.7,1.,1.]):
            D=np.linalg.norm(coords[i]*scales,axis=1)
            for m in np.argsort(D)[1:count+1]:
                p=base.copy();p[i]=m
                rows.setdefault(tuple(p),'nearest')
    # Also try assignments predicted for distinct physical stop positions.
    for tag in ['f4coA','f4coB','f4coC']:
        table=np.load('runs/'+tag+'.npz')
        for m in table['candidates'][:count*4]:
            rows.setdefault(tuple(m),'other_stop')
    rows.pop(tuple(base),None)
    return [(np.asarray(i),style)for i,style in rows.items()]

def chromatic(x,g,face):
    P,L,W=system(x,g)
    A,B,C,D=matrix(P,L)
    s=-x[24]*C;d=-A/C+x[23]/20
    h=matrix(P,L,0,face)[0]
    a=h*x[24]/(2*x[25])
    def row(k):
        power,dist,_=system(x,g,k)
        p,q,r,t=matrix(power,dist)
        P,Q=p+d*r,q+d*t
        u,v,_,_=matrix(power,dist,0,face)
        return (P*a/u*.707,(Q-P*v/u)*s*.2)
    coords=np.array([row(k)for k in range(3)])
    return float(np.linalg.norm(coords-coords[1])*1.e3)
def select(key,b,x,I,keep=3):
    new=G[I]
    seeds=[];costs=[];changes=[]
    old=b.glass.copy();b.glass=new
    for v,t,err in combinations_for(x,old,new):
        if min(v[12:23:2])<1.:continue
        c=chromatic(v,new,b.face)
        if c>200:continue
        seeds.append(v);costs.append(c);changes.append((t,err))
    if not seeds:
        b.glass=old
        return []
    # A full nonlinear trace is done on the most nearly achromatic seeds.
    picks=sorted(range(len(costs)),key=costs.__getitem__)[:20]
    rows=[]
    for j in picks:
        v=seeds[j];val=coarse(b,v,q=(2,6))
        if not np.isfinite(val)or val>420:continue
        if max(abs(v[7]),abs(v[8]))>13.:continue
        rows.append((v,dict(chromatic=costs[j],optical=val,system=plain(changes[j][0]),errors=plain(changes[j][1]))))
    chosen=[]
    for v,d in sorted(rows,key=lambda r:r[1]['optical']):
        if all(np.linalg.norm(position(v,y))>.08 for y,m in chosen):
            chosen.append((v,d))
        if len(chosen)>=keep:break
    b.glass=old
    return chosen
def run_search(key='f4c',tag='f4transA',count='5'):
    b,x=geometry(key);bank=packets(key,b,int(count))
    chosen=[];seeds=[]
    for j,(I,style) in enumerate(bank):
        row=select(key,b,x,I)
        for v,d in row:
            chosen.append(dict(d,ids=I.tolist(),origin=style,j=j))
            seeds.append(v)
        if j%16==0:print(key,j,'of',len(bank),'starts',len(seeds),'eval',b.count,flush=True)
    xvalues=np.array(seeds)
    np.savez('runs/'+tag+'_start.npz',x=xvalues)
    write(tag+'_start',dict(anchors=len(bank),key=key,rows=chosen,evals=b.count))
    print('ready',key,len(bank),len(chosen),flush=True)
def refine_search(tag='f4transA',rounds='1',suffix='a'):
    record=json.loads(Path('runs/'+tag+'_start.json').read_text());key=record['key']
    values=np.load('runs/'+tag+'_start.npz')['x']
    b,x=geometry(key);rows=record['rows'];limit=int(rounds)
    nmax=max(r['j']for r in rows)+1
    grouped=defaultdict(list)
    for i,row in enumerate(rows):grouped[row['j']].append(i)
    order=[v[limit-1]for v in grouped.values()if len(v)>=limit]
    out=[];best=1.
    for k,j in enumerate(order):
        r=rows[j];b.glass=G[r['ids']]
        y,p=trial(b,values[j]);out.append(y);r['result']=p
        if p.get('stage')==2 and p['rms']<best:
            best=p['rms'];print('best',tag,j,best,'minimum margin',p['margin'],[names[u]for u in r['ids']],flush=True)
        if k%10==0 or k+1==len(order):
            print('progress',k+1,len(order),'current',best,'evals',b.count,flush=True)
            np.savez('runs/'+tag+suffix+'.npz',x=np.array(out))
            write(tag+suffix,dict(origin=key,choice=limit,order=order[:k+1],rows=[rows[i]for i in order[:k+1]],evals=b.count))
if __name__=='__main__':
    dict(prepare=run_search,refine=refine_search)[sys.argv[1]](*sys.argv[2:])
