"""Compare direct re-aiming to a parameter continuation towards a physical stop.
Endpoint replay re-solves every pupil shot in a separate coordinate system.
Only CUDA does optical arithmetic and selection. A fixed set of literal
historical designs is used in both arms.
"""
from pathlib import Path
from functools import lru_cache
import argparse
import json
import d6gpu as d
from d6gpu import cp,ident,read,pulse,host,ints,transfer,alloc,run

SEEDS=('d5_bestApex','d5_bphUpper','d5_bestAngle','r3fit90105',
       'd5_bestCone','d5_bestA','d5_bestBackEqual','d5_bestOpen',
       'd5_bestSix','r3fit90172','r3fit90103')
CHARTS=(10,0,1,2,3,4,11)
COLUMNS=('traceable','coarse_feasible','score','slack','last_accepts','A_exit')
def replace(text,key,value):
    if text.count(key)!=1:
        raise ValueError('Check CUDA substitution '+key)
    return text.replace(key,value)

def source():
    code=d.cuda_source()
    added=Path('d6move.cu').read_text()
    cut=added.index('extern "C" __global__ void initmove6')
    code=added[:cut]+code
    # At gamma=0 every new chart has the wavefront at the entrance tangent
    # plane. The target is still measured in that chart's d-line stop units.
    code=replace(code,'if(cut==0){','if(cut==0&&(slot==10||d6gamma==1.)){')
    code=replace(code,'ox=px/a[w];oy=(py-b[w]*tan)/a[w];','''
        double t6=d6gamma,l6=(1.-t6)*a[1],coef=l6+t6*a[w];
        if(!(fabs(coef)>.01))return false;
        ox=px/coef;oy=(py-t6*b[w]*tan)/coef;''')
    code=replace(code,'double x=px-q.x,y=py-q.y;','''
        double x=px-l6*ox-t6*q.x,y=py-l6*oy-t6*q.y;
        dx.x=l6+t6*dx.x;dy.y=l6+t6*dy.y;dx.y*=t6;dy.x*=t6;''')
    code=replace(code,'extern "C" __global__ void bundles6',added[cut:]+'\nextern "C" __global__ void bundles6')
    code=replace(code,'bool ok=fixed6(s,g,S[b],','bool ok=checkmove6(s,g,S[b],')
    code=replace(code,'fabs(s[8]-6.25)<1.e-8&&(S[b]==0||(S[b]==10&&s[0]>=0.))',
                 'epd6(s,g,S[b],r1,r2)')
    # Empty chart rows never enter a trigonometric or division operation.
    code=replace(code,'double ang=.0043633231299858239423*f',
                'if(S[b]<0)return; double ang=.0043633231299858239423*f')
    code=replace(code,'out+=39*15*b;metrics+=18*b;',
                 'out+=39*15*b;metrics+=18*b;if(S[b]<0){for(int k=0;k<18;k++)metrics[k]=0.;return;}')
    return code

@lru_cache(None)
def module():
    return cp.RawModule(code=source(),options=d.FLAGS)

def save(name,rec):
    out=Path('runs')/(name+'.json')
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec,allow_nan=False,indent=1)+'\n')
    tmp.replace(out)

def gather(tag,keys,charts,names,x,g,sl,info,cost,valid):
    n=len(keys);length=2*len(charts)
    sx=cp.zeros((length,9));sg=cp.zeros((length,6));ss=alloc(length)
    st=cp.zeros((length,16));idx=alloc(length);q=cp.zeros((length,6))
    run('screenmove6',length,32,n,length,x,g,sl,info,cost,valid,sx,sg,ss,st,idx,q)
    pulse()
    replay=d.audit(st,sg,ss)
    rows=[]
    for c,chart in enumerate(charts):
        for pos,kind in enumerate(('all','BPH5')):
            i=c*2+pos
            k=host(idx)[i]
            item=dict(chart=chart,selection=kind,coarse=dict(zip(COLUMNS,host(q[i]))))
            if k>=0:
                key=keys[k%n]
                item.update(seed=key,ids=names[key],z=host(sx[i]),state=host(st[i]),
                   grid16=replay['16x64'][i],grid32=replay['32x128'][i])
            rows.append(item)
            if k>=0 and not pos:
                print(tag,chart,key,item['grid16']['score'],item['grid32']['score'],
                      item['grid32']['passes_gpu_checks'],flush=True)
    return rows

def execute(args):
    if not args.name.startswith('d6gpu') or '/' in args.name:
        raise ValueError('d6gpu name required')
    if (Path('runs')/(args.name+'.json')).exists():raise FileExistsError(args.name)
    d.module=module
    keys=SEEDS[:4] if args.tiny else SEEDS
    charts=tuple(args.charts)
    print('physical stop comparison',ident(),args,flush=True)
    labels,cat,excluded,_,old,_,sl0,_,ref=d.inputs()
    calibration=d.archive_replay(old,sl0,ref)
    print('calibrated',calibration['16x64'][0]['score'],flush=True)
    models={key:read('models/'+key+'.json') for key in keys}
    names={k:v['ids'] for k,v in models.items()}
    template=transfer([models[k]['z'] for k in keys])
    index=ints([[labels.index(name) for name in names[k]] for k in keys])
    glass=cat[index]
    B=len(keys)*len(charts)
    runs=[];rec=dict(device=ident(),anchors=keys,charts=charts,grid=calibration,runs=runs,
                     official=False,settings=d.FLAGS)
    for tag in ('direct','continuation'):
        x=cp.empty((B,9));g=cp.empty((B,6));sl=alloc(B)
        run('initmove6',B,32,len(keys),ints(charts),len(charts),template,glass,B,x,sl,g)
        plan=[]
        for step in range(1,args.stages+1):
            i=step if tag=='continuation' else args.stages
            plan.append((i,args.stages,3,4,args.steps,2.,.014))
        plan.extend([(1,1,5,7,args.polish,12.,.006),(1,1,7,10,args.polish,110.,.0006)])
        for i,j,*stage in plan:
            run('phase6',1,1,i,j)
            a,cost,valid=d.optimize(x,g,sl,*stage,reps=9)
        rows=gather(tag,keys,charts,names,x,g,sl,a,cost,valid)
        runs.append(dict(arm=tag,plan=plan,rows=rows))
        save(args.name,rec)
    print('saved',args.name,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--tiny',action='store_true')
    p.add_argument('--steps',type=int,default=9)
    p.add_argument('--stages',type=int,default=5)
    p.add_argument('--polish',type=int,default=20)
    p.add_argument('--charts',nargs='+',type=int,choices=CHARTS,default=CHARTS)
    execute(p.parse_args())
