"""Resolve the same lens at several focal length / stop reserves.
Keep the whole-annulus, mechanical and distortion settings unchanged.
"""
from polish import *
from precheck import precheck


def solve(key, dst, E, F):
    task,x = prepare(key,.05,.003)
    x[33:]=[E,F]
    task.hold_nominal=True
    for n,m,it in [(6,7,22),(8,9,25)]:
        x=run(task,x,n,m,it,E-1e-8,F-1e-8,0)
    r,g,mtf=task.evaluate(x,8,9)
    save(dst,x[:33],task.I,task.slot,x[33],x[34],predicted=loss(r),margin=float(g.v.min()),gap=.05)
    data=report(dst,256)
    test=precheck(get(dst,False),angles=np.arange(241)*.125)
    result = dict(source=key,tag=dst,efl=E,fno=F,score_estimate=data['score'][0],
        min_mean_bulk=float(np.min(data['absorption_only_transmission'])),
        average_bulk=float(np.mean(data['absorption_only_transmission'])),
        active_reserve=float(g.v.min()),checks={k:float(v) for k,v in test.items()})
    assert test['max_d'] < .02 and test['minL']>0 and g.v.min()>-2e-6
    print('result',dst,result['score_estimate'],result['min_mean_bulk'])
    return result


if __name__=='__main__':
    book=Path('runs/edge_'+sys.argv[1]+'.json')
    records=[]
    for key in sys.argv[2:]:
        records.append(solve(key,'edge'+key,23.52015,3.80005))
        book.write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
