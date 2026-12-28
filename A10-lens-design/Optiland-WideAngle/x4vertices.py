"""Re-anchor the mixed optimization on exact catalogue vertices of a relaxed fit.

A relaxed index vector may already lie exactly at a catalogue vertex while
its absorption is still that of the starting glass. Replace both triplets,
refit the other spectra and geometry, and leave five catalogue slots free.
The chart seed is explicitly marked as nonphysical and is never exported.
"""
from x4five import *
from x4relieve import recover
from x4path import W

def refit(src,dst,pair='16',floor='.60',width='126',order='42578',style='full',mode='fast'):
    assert dst.startswith('x4') and len(pair)==len(set(pair))==2 and '3' not in pair
    tag=dst+'Vertex';seed=dst+'Chart'
    for f in (dst+'.npz',tag+'.npz',seed+'.json'):assert not Path('models/'+f).exists()
    original,job,x=source(src,float(floor))
    assert job.lock.tolist()==[False,False,True,False,False,False,False,False]
    y=x.copy();lock=job.lock.copy();ids=job.I.copy();moves=[];tic=time.monotonic()
    for c in pair:
        k=int(c)-1
        target=y[35+3*k:38+3*k]
        error=np.linalg.norm(coords[known]-target,axis=1)
        v=known[np.argmin(error)]
        e=float(min(error));assert e<1.e-6 and names[v]not in excluded and v!=grey
        moves.append(dict(slot=k+1,old=names[ids[k]],new=names[v],distance=e,alpha_delta=(alpha[v]-alpha[ids[k]]).tolist()))
        ids[k]=v;y[35+3*k:38+3*k]=coords[v];lock[k]=True
    assert set(order)==set('12345678')-set('3'+pair)
    cap=job.cap_limit
    task=recover(original,ids,lock,float(floor),cap)
    task.zero=int(np.argmax(abs(y[:16])));track=[]
    plan=dict(fast=[(5,6,20,0),(6,7,23,256)],wide=[(5,6,24,0),(6,7,26,256),(8,10,25,256)],mild=[(6,7,21,256)])
    for n,m,it,N in plan[mode]:
        with contextlib.redirect_stdout(io.StringIO()):
            y=solve(task,y,n,m,it,N,True,lm=2.e-6,marker=track,limit=.38)
        print('stage',tag,n,track[-1]['raw'],track[-1]['slack'],flush=True)
    z=task.physical_coordinates(y)
    r,g,_=state(task,z,8,10,256)
    assert min(g.v)>-2.e-6 and max(abs((z[35:].reshape(8,3)-coords[ids])[lock].ravel()))<1.e-8
    doc=dict(source=original,anchor=src,actual=False,floor=task.floor,cap=cap,lock=lock.tolist(),
       score=val(r),minimum_slack=min(g.v),minimum_fixed_absorption=min(task.T.v),steps=track,changes=moves,
       seconds=time.monotonic()-tic)
    # A chart carries real catalogue labels solely to initialize absorption
    # and fixed coordinates. Only the relaxed .npz stores working geometry.
    temp=merge(np.r_[transfer(z[:33],W,G[ids]),z[33:35]])
    save(seed,temp[:33],ids,13,*temp[33:35],actual=False,initialization_only=True,joint=True,
         contact_after_element=3,gap=task.gap,cap_limit=cap,dlimit=task.dlimit)
    np.savez('models/'+tag+'.npz',ref=seed,I=ids,x=z,lock=lock,slot=13)
    Path('runs/'+tag+'_relax.json').write_text(json.dumps(doc,indent=1)+'\n')
    ref,check,v=source(tag,float(floor))
    assert np.array_equal(check.I,ids)
    a,b,_=state(check,v,8,10,256)
    assert abs(val(a)-val(r))<1.e-10 and max(abs(g.v-b.v))<1.e-9
    print('anchor',tag,val(r),doc['minimum_fixed_absorption'],moves,flush=True)
    prepare(tag,dst,order,floor,width,style)
if __name__=='__main__':
    for args in sys.argv[1:]:refit(*args.split(','))

