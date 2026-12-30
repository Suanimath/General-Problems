"""Continue from a finished GPU selection stage of d6scout or d6quartic. Immutable input.
No catalogue assignment or ray screening is repeated. Stage restarts always
begin at a damped-solve boundary. The optimizer resets damping there anyway.
"""
from pathlib import Path
import json,argparse
from d6gpu import cp,pulse,launch,host,ints,transfer,ident
import d6gpu as d
import d6gpu_atlas as atlas
from d6jet import Switch,approx

def main(path,tag):
    if not tag.startswith('d6gpu_') or '/' in tag:raise ValueError('tag')
    dst=Path('runs')/(tag+'.json')
    tmp=dst.with_suffix('.partial')
    put=dst.with_suffix('.pending')
    if any(k.exists() for k in [dst,tmp,put]):raise FileExistsError(dst)
    doc=json.loads(path.read_bytes())
    a=argparse.Namespace(**doc['params'])
    if doc['official'] or doc['groups'] not in (['real_before','real_after'],['tangent2','curved4'],['physical','hybrid']) or doc.get('final'):
        raise ValueError('unscored GPU selection required')
    d.module=Switch
    approx(False)
    names,cat,ban,x,g,ab,S,physical,ref=d.inputs()
    if names!=doc['catalog_names']:raise ValueError('catalogue order changed')
    L=a.pairs
    I=ints(doc['index']);sl=ints(doc['slots'])
    stored=doc.get('resume_end')
    stages=[(3,4,a.warm,1.,.023),(5,6,a.fine,7.,.009),(7,9,a.final,75.,.003)]
    completed=len(doc['stages'])
    if completed and not stored:raise ValueError('missing stage checkpoint')
    if not all(list(k)==v['conf'] for k,v in zip(stages,doc['stages'])):raise ValueError('config')
    X=transfer(stored['state'] if stored else doc['seed_states'])
    if I.shape!=(8*L,2) or X.shape!=(8*L,9) or sl.shape!=(8*L,):raise ValueError('checkpoint size')
    if not cp.all((I>=0)&(I<len(names))).item():raise ValueError('indices')
    if not cp.all(sl==cp.repeat(ints(a.charts),2*L)).item():raise ValueError('charts')
    if not cp.all(cp.isfinite(X)).item():raise ValueError('state')
    U=cat[I].reshape(-1,6)
    doc.setdefault('restored',[]).append(dict(source=str(path),at=completed,device=ident(),
           tag=tag,started=atlas.CLOCK()))
    print('D6 continue',tag,'stage',completed,'source',path,flush=True)
    def save():
        with put.open('x') as stream:stream.write(json.dumps(doc,allow_nan=False)+'\n')
        put.replace(tmp)
    for k in range(completed,len(stages)):
        t=atlas.CLOCK()
        p=stages[k]
        launch('reset6',(1,),64,L)
        A,val,status=d.optimize(X,U,sl,*p,reps=9)
        z1,g1,who,slots,state,rec=atlas.finish(L,X,U,I,sl,A,val,status)
        rec.update(start=t,end=atlas.CLOCK(),conf=p)
        doc['stages'].append(rec)
        doc['resume_end']=dict(state=host(X),z=host(z1),g=host(g1),which=host(who),
                                  slots=host(slots),metrics=host(state))
        save()
        print('after',p,[j['best_screen_feasible_or_sentinel'] for j in rec['stats']],flush=True)
    if completed==len(stages):
        z1,g1,who,slots,state=(fn(stored[key]) for key,fn in zip(
            ('z','g','which','slots','metrics'),(transfer,transfer,ints,ints,transfer)))
    doc['final']=d.replay(names,z1,g1,who,slots,state,(doc,g,ref))
    doc.pop('resume_end',None)
    doc.update(end=atlas.CLOCK());save();tmp.replace(dst)
    print('wrote',dst,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('tag')
    args=parser.parse_args()
    main(args.source,args.tag)
