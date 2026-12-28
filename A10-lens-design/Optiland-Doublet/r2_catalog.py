"""Audit literal physical records without the old refractive index filters."""
from base import G,ok,unique,V,names,load
import optiland
from prescription import catalog_material,WAVELENGTHS_UM
import json,csv,collections,time,hashlib
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore',category=UserWarning,message='.*match groups.*')


def scan():
    now=time.monotonic()
    src=Path(optiland.__file__).parent/'database/catalog_nk.csv'
    rows=[r for r in csv.DictReader(src.open())if r['group']=='glass']
    files=collections.defaultdict(list)
    for r in rows:files[r['filename']].append(r)
    matches=[];errors=[];spectra={};added={}
    resolved=set()
    no_extinction=[]
    cache={}
    for j,(filename,rr) in enumerate(files.items()):
        code=filename.split('/')[1].upper()
        labels=list(dict.fromkeys([r[key] for key in ['filename_no_ext','name','category_name'] for r in rr]))
        causes=[]
        for label in labels:
            if not label:continue
            key=code+':'+label
            if key not in cache:
                try:
                    glass=catalog_material(dict(catalog=code,name=label))
                    triple=np.asarray(glass.n(np.asarray(WAVELENGTHS_UM,dtype=float))).reshape(3)
                    if triple[0]==triple[2]:raise ValueError("zero dispersion")
                    cache[key]=(glass.material_data['filename'],triple,None)
                except (ValueError,KeyError,IndexError)as exc:
                    cache[key]=(None,None,str(exc).split('.')[0][:158])
            data,x,e=cache[key]
            if e is not None:causes.append([label,e]);continue
            if data!=filename:causes.append([label,"different file"]);continue
            spectra[filename]=x
            try:
                medium=catalog_material(dict(catalog=code,name=label))
                for w in WAVELENGTHS_UM:
                    assert np.isfinite(medium.n(w)).all() and np.isfinite(medium.k(w)).all()
            except (ValueError,AssertionError,IndexError):
                no_extinction.append(key)
            if key in names and names.index(key) in ok:
                idx=names.index(key)
                assert np.array_equal(G[idx],x),(key,G[idx],x)
                resolved.add(key)
            else:
                candidates=np.where((G[ok]==x).all(axis=1))[0]
                idx=ok[candidates[0]] if len(candidates) else None
                if idx is None:added[key]=x.tolist()
            matches.append(dict(file=filename,identifier=key,representative=names[idx] if idx is not None else None))
            break
        else:
            errors.append(dict(file=filename,reasons=causes))
        if j%300==0:print("rows",j,"eligible",len(spectra),"elapsed",round(time.monotonic()-now,2))
    full=np.stack(list(spectra.values()))
    exact=np.unique(G[ok],axis=0)
    rounded=np.unique(G[ok].round(11),axis=0,return_inverse=True)
    diff=np.max(abs(G[ok]-G[unique][rounded[1].ravel()]))
    i=load('plane')[1]
    active=[]
    for k in i:
        d=np.max(abs(G[unique]-G[k]),axis=1)
        identifier=names[unique[np.argsort(d)[1]]]
        x=np.sort(d)[1]
        active.append(dict(anchor=names[k],nearest=identifier,
           separation_max_abs=float(x),equal_records=[names[t] for t in ok if np.array_equal(G[t],G[k])]))
    doc=dict(source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
         glass_rows=len(rows),physical_files=len(files),declared_old=len(ok),
         accepted_files=len(matches),rejected_files=len(errors),distinct_exact_all=len(np.unique(full,axis=0)),
         distinct_old_exact=len(exact),distinct_old_round11=len(rounded[0]),
         max_old_group_range=diff,covered_old=len(resolved),unmatched_old=sorted(set(names[t]for t in ok)-resolved),
         new_spectra=added,anchor_separation=active,extinction_unreadable=no_extinction,
         ranges=dict(nd=[full[:,1].min(),full[:,1].max()],
          Vd=[V[ok].min(),V[ok].max()],F_minus_C=[(full[:,0]-full[:,2]).min(),(full[:,0]-full[:,2]).max()]),
         accepted=matches,rejected=errors)
    Path('runs/r2_catalog.json').write_text(json.dumps(doc,indent=2)+"\n")
    print(json.dumps({k:v for k,v in doc.items() if k not in ('accepted','rejected')},indent=2))


if __name__=='__main__':scan()
