"""Follow a relaxed proposal to fixed real catalogues while letting E shift."""
from x4spectral import *
from x4carry import track
from x4path import W
from types import FunctionType

def move(menu,dst,rows,floor='.65',start='.245',iterations='76'):
    p=np.load('models/'+menu+'.npz')
    src=str(p['ref']);floor=float(floor)
    assert dst.startswith('x4')
    def free(x,slot):return np.delete(np.arange(33),[6,int(np.argmax(abs(x[:16])))])
    travel=FunctionType(track.__code__,dict(track.__globals__,feasible_vars=free),track.__name__,track.__defaults__)
    for k in map(int,rows.split('+')):
        target=dst+str(k)
        if Path('runs/'+target+'_bridge.json').exists():continue
        job,_=chart(src,floor,[True]*8);job.split_cap=True
        x=np.r_[p['base'],alpha[job.I].ravel()];ids=p['I'][k]
        assert ids[2]==grey and np.sum(ids==grey)==1
        goal=np.r_[x[:35],coords[ids].ravel(),alpha[ids].ravel()]
        tic=time.monotonic()
        try:
            y,info=travel(job,x,goal,n=4,m=5,start=float(start),maxiter=int(iterations))
            if info['fraction']>.999999999:
                z=job.physical_coordinates(y)
                z=merge(np.r_[transfer(z[:33],W,G[ids]),z[33:35]])
                assert 23.52<z[33]<24.48 and 3.8<z[34]<4.2
                trial=mtf(joint(z,ids),128)
                info.update(estimate128=trial['score'][0],T_min=float(np.min(trial['absorption_only_transmission'])),E=z[33],F=z[34])
                save(target,z[:33],ids,13,*z[33:35],joint=True,contact_after_element=3,gap=job.gap,margin=info['slack'],
                    predicted=info['loss'],dlimit=job.dlimit,cap_limit=job.cap_limit)
        except(AssertionError,ValueError,ArithmeticError)as ex:
            info=dict(error=str(ex)[:150])
        info.update(source=src,menu=menu,row=k,seconds=time.monotonic()-tic,glasses=[names[i]for i in ids])
        Path('runs/'+target+'_bridge.json').write_text(json.dumps(info,indent=1)+'\n')
        print(target,info.get('fraction'),info.get('estimate128'),info.get('T_min'),info.get('E'),info.get('error'),round(info['seconds'],3),flush=True)

if __name__=='__main__':
    for a in sys.argv[1:]:move(*a.split(','))

