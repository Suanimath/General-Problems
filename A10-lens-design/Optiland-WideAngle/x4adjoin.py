"""Select distinct projected exchanges and lift each to actual materials."""
from x4sparse import *

def rank(src,dst,slots,n='25',floor='.645',reg='0.0000012',limit='6'):
    assert dst.startswith('x4')and not Path('models/'+dst+'.npz').exists()
    I0=load(src)[1];n=int(n)
    best={};tick=time.monotonic()
    for pair in slots.split('+'):
        tag=dst+'s'+pair
        if not Path('models/'+tag+'.npz').exists():
            try:create(src,tag,pair,n if len(pair)<=2 else 10,floor,reg)
            except(ValueError,ArithmeticError,AssertionError)as ex:
                print('skip',pair,str(ex)[:50]);continue
        d=np.load('models/'+tag+'.npz')
        for i,I in enumerate(d['I'][:10]):
            if np.array_equal(I0,I):continue
            item=(float(d['info'][i,0]),tag,i)
            old=best.get(tuple(I))
            if old is None or item[0]<old[0]:best[tuple(I)]=item
    order=sorted(best.values())
    assert len(order)>0
    chosen=[];groups={}
    for q in order:
        if len(chosen)>=int(limit):break
        v=np.load('models/'+q[1]+'.npz')['I'][q[2]]
        group=tuple(np.flatnonzero(v!=I0).tolist())
        if groups.get(group,0)>=2:continue
        groups[group]=groups.get(group,0)+1
        chosen.append(q)
    d=[np.load('models/'+q[1]+'.npz')for q in chosen]
    merged={k:np.stack([p[k][q[2]]for p,q in zip(d,chosen)])for k in ['I','info','d']}
    np.savez('models/'+dst+'.npz',base=d[0]['base'],ref=src,slot=13,**merged)
    details=[]
    for i,(q,I)in enumerate(zip(chosen,merged['I'])):
        changed={str(j+1):names[I[j]]for j in range(8)if I0[j]!=I[j]}
        details.append(dict(index=i,merit=q[0],menu=q[1],row=q[2],change=changed))
        print('choice',dst,i,q[0],changed,flush=True)
    Path('runs/'+dst+'_choices.json').write_text(json.dumps(dict(source=src,seconds=time.monotonic()-tick,
        floor=floor,regular=reg,selected=details),indent=1)+'\n')

def lift(menu,prefix,floor='.64'):
    k=len(np.load('models/'+menu+'.npz')['I'])
    tow(menu,prefix,'+'.join(map(str,range(k))),floor)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

