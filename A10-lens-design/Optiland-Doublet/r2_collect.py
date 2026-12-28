"""Collect raw scan counts, proxy rankings and separately locked scores."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
from r2_extended import extend
extend()
from base import load,measure,names,V
from r2_wave import terms

def fetch(tag):
    with np.load('models/'+tag+'.npz') as src:
        return {k:src[k] for k in src.files}


def collect():
    parts=[]
    for rev in [0,1]:
        for tag,group,style in ([('r2cg'+str(rev),'free',0)]
           +[('r2pg%dp%d'%(rev,j),'Petzval',j)for j in range(1,6)]
           +[('r2real'+str(rev),'direct',0)]):
            q=fetch(tag)
            if group=='direct':
                trials=len(q['counts'])*1124250; valid=int(q['counts'][:,1].sum())
            else:
                trials=int(q["total"]);valid=int(q["count"])
            x=q['z'];p=q['h'][:,4]-q['h'][:,3]
            # Counts include repeated spectral pairs and distinct geometric proposals.
            parts.append(dict(group=group,large_Abbe_first=rev,style=style,
                  proposals=trials,passed_geometry=valid,kept=len(x),
                  min_P_per_mm=p.min(),max_P_per_mm=p.max(),
                  max_first_glass_mm=float(x[:,3].max()*10),
                  max_second_glass_mm=float(x[:,5].max()*10),
                  max_air_mm=float(x[:,4].max()*10)))
    def write(tag,rows):
        with Path('runs/'+tag+'.csv').open('w')as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader();writer.writerows(rows)
    write('r2_scan_counts',parts)
    tab=[]
    for name in ['free','Petzval','direct']:
        records=[r for r in parts if r['group']==name]
        print(name,'proposals and admissible',sum(r['proposals']for r in records),
                                      sum(r['passed_geometry']for r in records))
    for src in ['r2orb0','r2orb1','r2po0','r2po1','r2ron0','r2ron1','r2ch','r2bac',
                'r2fcfit','r2silicafit','r2latentfit','r2atlasfinal','r2bondfit','r2midfit','r2condfit']:
        if not Path('models/'+src+'.npz').is_file():continue
        q=fetch(src);z,i,s,c=(q[key]for key in ('z','i','s','c'))
        for mode in np.unique(s):
            for rev in [0,1]:
                ix=np.flatnonzero((s==mode)&((V[i[:,0]]>V[i[:,1]])==rev))
                if len(ix)==0:continue
                j=ix[c[ix].argmin()]
                u,v,state=measure(z[j],i[j],mode,5,.00005)
                tab.append(dict(series=src,slot=mode,large_Abbe_first=rev,
                  first=names[i[j,0]],second=names[i[j,1]],gpu_proxy=c[j],full_native_um=u,
                  penalty_residual=v,track_mm=sum(state[4:8])))
        print(src,'GPU best',c.min())
    write('r2_raw_ranks',tab)
    official=[]
    order=['plane','r2edge','alt11','r2back','r2exit','r2ref180','r2fit180',
           'r2ref200','r2fit200','r2silica','r2quartz','r2front','r2reverse']
    for path in sorted(Path("models").glob("r2*.report.json")):
        name=path.name.split('.')[0]
        if name not in order:order.append(name)
    for name in order:
        path=Path('models/'+name+'.report.json')
        if not path.is_file(): continue
        judge=json.loads(path.read_text())
        raw=Path('models/'+name+'.optiland.json').read_bytes()
        assert judge["official"]and judge["eligible"]and not judge["violations"]
        native=measure(*load(name),5,0.)[0]
        audit=json.loads(Path('runs/independent_'+name+'.json').read_text())
        assert abs(judge["score"]-audit["independent_score"]) < 1.e-9
        assert abs(judge["score"]-(native/20.)**2)<1.e-9
        r=judge['paraxial']
        official.append(dict(name=name,score=judge["score"],efl_mm=r['efl_mm'],
          epd_mm=r['entrance_pupil_diameter_mm'],BFD_mm=judge['geometry']['bfd_mm'],
          TTL_mm=judge['geometry']['total_track_mm'],FC_mm=r['axial_FC_mm'],
          rms_um=20.*np.sqrt(judge["score"]),
          rms0_um=1.e3*judge['field_metrics'][0]['rms_mm'],
          rms15_um=1.e3*judge['field_metrics'][1]['rms_mm'],
          rms3_um=1.e3*judge['field_metrics'][2]['rms_mm'],
          native_score=(native/20.)**2,independent_score=audit["independent_score"],
          sha256=hashlib.sha256(raw).hexdigest()))
    write('r2_scores',official)
    for row in official:print(row['name'],row['score'],row['rms_um'])


if __name__=='__main__':collect()
