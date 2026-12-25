"""J15. Recover real six-glass systems from the fast local relaxations."""
from trust import *
from joint_search import *

def run():
    root=DATA/'J15';guard=Guard(root)
    cases=[(j,tag) for tag in ['correct','plain'] for j in (4,6,5,7)]
    for i,(j,init) in enumerate(cases):
        z=np.array(read(DATA/f'J14/{j}_{init}.json')['z'])
        for method in ['near','abbe','anchored','linear','cubic']:
            f=root/f'{j}_{init}_{method}.json'
            if f.exists():continue
            if method in ('near','abbe'):
                g=model().nearest(z,'glass' if method=='abbe' else 'normal')
                s=new_state(z,model().index[model().id(g)])
                p={};meta={}
            else:
                rows,meta=search(z,width=11,best=14,mode=method)
                p=rows[0]
                g=p['glasses'];s=p['anchor']
            result=trust(s,guard=guard,maxcall=100-int(bool(meta)))
            if 'z' in result:
                require(np.max(abs(triples(result['z'])-model().index[model().id(g)]))<1.e-13,'real glass')
            save(f,dict(glasses=g,method=method,base=[j,init],proposal=p,search=meta,start=s,fit=result))
            brief(f'{j} {init} {method}',result)
            guard.tick(i,len(cases))
        guard.tick(i+1,len(cases))
if __name__=='__main__':run()

