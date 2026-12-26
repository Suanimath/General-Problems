"""Build an offline comparison and flat tables only from sealed GPU results.

All fields and apertures are the original fixed-plane measurements. No rays,
optimizers or re-ranking. Emits no third-party dependencies or network calls.
"""
from pathlib import Path
from argparse import ArgumentParser
from base_dg import read,save,require,ROOT,DATA,GLASS
import json,csv,hashlib,math
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def read_case(folder,key,claimed=None):
    a=folder/'author.json';b=folder/'verification.json'
    x=read(a);y=read(b)
    if claimed is not None:
        require(sha(a)==claimed['replay_sha'] and sha(b)==claimed['audit_sha'],'measurement changed')
        require(x['F']==claimed['F'] and x['q']==claimed['q'] and x['ids']==claimed['ids'],'changed prescription')
    require(x['F']==y['F'] and x['f']==99.5 and len(x['vertices_z'])==12,'axis')
    cat=read(DATA/'LD01m/catalog.json')
    z=np.asarray(x['vertices_z'])
    require(math.isclose(x['sensor'],z[-1],abs_tol=1.e-10),'sensor')
    d=np.diff(z);g={}
    for i,t in zip(GLASS,x['ids'],strict=True):
        require(np.allclose(x['iors'][i+1],cat['indices'][t],rtol=1.e-14,atol=1.e-14),'glass identity')
        g[i]=[t,cat['names'][t]]
    q=x['q'];R=q[:5]+[None]+q[5:10]
    require(np.allclose(np.r_[d[:4],d[6:10]],q[10:18]) and np.allclose(d[4:6],[14.2530593,12.4281291]),'gap locations')
    if x['free']:require(math.isclose(q[18],d[10],abs_tol=1.e-10),'image-side distance')
    fields={}
    for group in ('grid41','grid81','real21'):
        t=y[group]
        if 'issue'in t:continue
        require(len(t['poly_um'])==len(t['angles']) and max(t['poly_um'])==t['max_poly_um'],'RMS peak')
        fields[group]={k:t[k]for k in ['angles','poly_um','distortion','lateral_um','projected_flux']}
    t=y['transfer21']
    if 'issue'not in t:
        H=np.array(t['mtf'])
        require(H.shape==(21,4,2) and np.allclose(t['frequency'],[[50.,0.],[0.,50.],[100.,0.],[0.,100.]]),'MTF axes')
        reduced=H[:,:,0].reshape(21,2,2)
        fields['otf']={'angles':t['fields']}
        for i,f in enumerate((50,100)):
            levels=reduced[:,i,:]
            require(levels.min()==y['mtf'+str(f)],'MTF min')
            fields['otf']['min'+str(f)]=levels.min(axis=1).tolist()
            fields['otf']['x'+str(f)]=levels[:,0].tolist()
            fields['otf']['y'+str(f)]=levels[:,1].tolist()
    profile='real21' if 'real21'in fields else 'grid41'
    v=y[profile] if profile in fields else {}
    h=v.get('h_max')
    radius=None
    if h is not None and v.get('common') is not None:
        radius=np.array(h)*1.006
        for l,u in [(0,2),(2,5),(6,9),(9,11)]:radius[l:u]=max(radius[l:u])
        radius[5]=max(radius[4:7])
        for i,r in enumerate(R):
            if r is not None:require(abs(r)>radius[i],'drawing outside sphere')
    lenses=[]
    for i in range(11):
        gi,name=g.get(i,(None,'air'))
        nd,nc,nf=x['iors'][i+1]
        lenses.append(dict(surface=i+1,stop=i==5,z_mm=z[i],radius_mm=R[i],thickness_mm=d[i],glass_id=gi,
            glass=name,n_d=nd,n_C=nc,n_F=nf,envelope_semidiameter_mm=float(radius[i])if radius is not None else None,
            stop_clear_radius_mm=v.get('actual_radius')if i==5 else None))
    metrics={k:y.get(k)for k in ['F','max_poly_um','real_max_poly_um','mtf50','mtf100','max_distortion','real_common_gap','dropped']}
    metrics['fine_um']=y['grid81'].get('max_poly_um')
    return dict(name=key,metrics=metrics,terms=x['terms'],valid=bool(y.get('valid')),actual=bool(y.get('real_valid')),
           lens=lenses,sensor=x['sensor'],efl=x['efl'],fields=fields,profile=profile,ids=x['ids'],
           source=dict(verification=sha(b),score=sha(a)),issues={k:t['issue']for k,t in y.items()if isinstance(t,dict)and 'issue'in t})

def pair(folder):
    z=read(folder/'paired.json')
    designs=[]
    for who,role in [('author','original'),('branch','joint')]:
        root=DATA/z['groups'][who]
        require(sha(root/'champion.json')==z[role]['winner_sha'],'nomination')
        designs.append(read_case(root/'gpu_audit'/role,role,z[role]))
    flag=all(x<=y for x,y in z['tests'].values())
    require(not z['training_caps_pass']or flag,'budget')
    return dict(label=folder.name,seed=z['seed'],budget=z['budget'],dev=z['development'],full=z['full'],
        scores=designs,tests=z['tests'],passed=z['training_caps_pass'],win=z['paired_win'],
        strict=z['both_physical_win'],count=z['actual']['alternative_n'],source=sha(folder/'paired.json'),
        version=z['settings']['version'],method=z['settings']['method'],shared=z['actual']['shared_charged'],
        observation_gap=read(DATA/z['groups']['author']/'hardware_cost.json')['used'].get('reconstructed',False))

def write_csv(dest,rows):
    keys=list(dict.fromkeys(k for x in rows for k in x))
    with dest.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
        w.writeheader();w.writerows(rows)

def publish(dest,rows):
    require(not dest.exists() and len(rows)>0,'select new folder and existing pairs')
    dest.mkdir(parents=True)
    prescriptions=[];fields=[];scores=[];costs=[]
    for d in rows:
        base=dict(case=d['label'],seed=d['seed'],budget=d['budget'],development=d['dev'],
            method=d['method'],version=d['version'],paired_sha256=d['source'])
        for a in d['scores']:
            row=dict(**base,who=a['name'])
            prescriptions.extend(dict(**row,**lens,image_z_mm=a['sensor'])for lens in a['lens'])
            scores.append(dict(**row,**a['metrics'],nominal_ok=a['valid'],real_ok=a['actual'],
                efl_mm=a['efl'],**{'F_'+k:v for k,v in a['terms'].items()},audit_sha256=a['source']['verification']))
            for key,v in a['fields'].items():
                for t in range(len(v['angles'])):fields.append(dict(**row,aperture=key,**{k:x[t]for k,x in v.items()}))
        for k,(x,y)in d['tests'].items():
            costs.append(dict(**base,suffix_item=k,used=x,limit=y,passes=x<=y,shared_calls=d['shared'],
                        total_alternative=d['count'],total_cap=d['budget']))
    for name,table in [('prescriptions',prescriptions),('field_samples',fields),('scores',scores),('budgets',costs)]:
        write_csv(dest/(name+'.csv'),table)
    tpl=ROOT/'gpu_view_template.html'
    doc=tpl.read_text()
    require(doc.count('__PAIRED__')==1,'template')
    compact=json.dumps(rows,separators=(',',':'),allow_nan=False,ensure_ascii=False).replace('<',r'\u003c')
    (dest/'comparison.html').write_text(doc.replace('__PAIRED__',compact))
    src={k['label']:k['source']for k in rows}
    require(len(src)==len(rows),'repeated pair')
    save(dest/'manifest.json',dict(sources=src,template=sha(tpl),script=sha(Path(__file__)),
            artifacts={p.name:sha(p)for p in sorted(dest.iterdir())}))
    print(len(rows),'pairs',len(prescriptions),'surfaces',len(fields),'field samples',len(costs),'limits')

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path);p.add_argument('paired',nargs='+',type=Path)
    args=p.parse_args()
    publish(args.dest,[pair(p)for p in args.paired])

