"""Lift the projected material choices along the exact ray-equation manifold."""
from x4trail import *
from x4wave import polish,optical

def lift(menu,j,tag,kind):
    assert tag.startswith('x4')
    p=np.load('models/'+menu+'.npz')
    x,I,task=initialize(str(p['ref']))
    x[:59]=p['base']
    idx=p['I'][j]
    if np.count_nonzero(idx==grey)!=1:raise ValueError('not a single grey proposal')
    target=x.copy()
    target[35:]=np.r_[coords[idx].ravel(),alpha[idx].ravel()]
    with geometric(task,1 if kind!='fine'else 2):
        z,info=arc(x,target,task,N=57,nominal=.18,reg=2.e-6)
    info.update(ref=str(p['ref']),menu=menu,j=j,tag=tag,ids=[names[i]for i in idx],prediction=float(p['info'][j,1]))
    if info['fraction']>.99999999:
        y=transfer(z[:33],W,G[idx]);nom=optical(y,idx,task.slot,*z[33:35])
        scores=mtf(nom,96)
        info.update(score96=scores['score'][0],T_min=np.min(scores['absorption_only_transmission']))
        save(tag,y,idx,task.slot,*z[33:35])
    Path('runs/'+tag+'_lift.json').write_text(json.dumps(info,indent=1)+'\n')
    print(tag,menu,j,'pred',info['prediction'],round(info['fraction'],6),info.get('score96'),info.get('T_min'),round(info['seconds'],3),flush=True)

if __name__=='__main__':
    os.environ['WIDE_DISCRETE']='0'
    kind=sys.argv[1]
    for arg in sys.argv[2:]:
        menu,prefix,rows=arg.split(':')
        for j in map(int,rows.split(',')):
            tag=prefix+str(j)
            if Path('runs/'+tag+'_lift.json').exists():continue
            try:lift(menu,j,tag,kind)
            except (ValueError,ArithmeticError,AssertionError)as ex:print('failure',tag,str(ex)[:95],flush=True)

