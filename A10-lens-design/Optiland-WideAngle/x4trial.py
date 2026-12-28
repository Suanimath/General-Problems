"""Trial nonlinear continuation after a reduced-Hessian KKT prediction."""
from x4wave import *
from x4trail import geometric

def test(menu,index,tag,mode='quick'):
    assert tag.startswith('x4')
    record=json.loads(Path('runs/'+menu+'_dual.json').read_text())
    key=record['label'];row=record['records'][index]
    x,I,task=initialize(key)
    idx=np.array(row['ids'])
    projected=x.copy();projected[:33]+=row['tangent_step'];projected[35:]=np.r_[coords[idx].ravel(),alpha[idx].ravel()]
    d=projected-x
    cols=feasible_vars(x,task.slot)
    with geometric(task,2):
        r,g,_=observe(x,task,1,1)
        ref=r.v+r.j@d
        summary=[]
        for iteration in range(6):
            q,h,_=observe(projected,task,1,1)
            # only correct second-order nuisance motion to the contact constraints
            err=q.v-ref;delta,dual=qp(err,q.j[:,cols],h.v,h.j[:,cols],2.e-5,S[cols])
            size=np.max(abs(delta)/S[cols])
            summary.append((float(size),float(loss(q)),float(h.v.min())))
            if size<.0007 and h.v.min()>-.0001:break
            projected[cols]+=delta*min(1.,.25/size)
    z=transfer(projected[:33],W,G[idx])
    save(tag+'i',z,idx,task.slot,*x[33:35])
    Path('runs/'+tag+'_predict.json').write_text(json.dumps(dict(key=key,record=index,menu=menu,summary=summary,prediction=row['score_guess']),indent=1)+'\n')
    polish(tag+'i',tag,mode)
if __name__=='__main__':
    os.environ['WIDE_DISCRETE']='0'
    menu,root,mode=sys.argv[1:4]
    for j in map(int,sys.argv[4:]):
        tag=root+str(j)
        if Path('runs/'+tag+'_wave.json').exists():continue
        try:test(menu,j,tag,mode)
        except (ArithmeticError,ValueError,AssertionError)as exc:print('invalid',tag,str(exc)[:64],flush=True)

