"""Check full glass-group aliases and the scalar extinction data on the locked judge."""
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np, hashlib,csv,json
import optiland,warnings
from prescription import catalog_material,WAVELENGTHS_UM
warnings.filterwarnings('ignore',category=UserWarning,message='.*match groups.*')
def main():
    src=Path(optiland.__file__).parent/'database/catalog_nk.csv'
    old=json.load(open('glass.json'))
    excluded=json.load(open('excluded.json'))
    prior=json.load(open('../../Optiland-Doublet/runs/r2_catalog.json'))
    assert prior['source_sha256']==hashlib.sha256(src.read_bytes()).hexdigest()
    reused={v['file']:v['identifier'] for v in prior['accepted'] if v['identifier'] in old and v['identifier'] not in excluded}
    rows=defaultdict(list)
    for r in csv.DictReader(src.open()):
        if r['group']=='glass':rows[r['filename']].append(r)
    valid={};extra={};failed={}
    for f,labels in rows.items():
        if f in reused:
            valid[f]=reused[f];continue
        code=f.split('/')[1].upper()
        reasons=[]
        for l in dict.fromkeys(a[j]for j in ['filename_no_ext','name','category_name']for a in labels):
            if not l:continue
            ident=code+':'+l
            try:
                g=catalog_material(dict(catalog=code,name=l))
                if g.material_data['filename']!=f:raise ValueError("unmatched source")
                n=np.asarray(g.n(np.array(WAVELENGTHS_UM))).reshape(3)
                if n[0]==n[2]:raise ValueError("zero F-C")
                for w in WAVELENGTHS_UM:
                    assert np.isfinite(g.k(w)).all() and np.isfinite(g.n(w)).all()
                valid[f]=ident
                if ident not in old or ident in excluded:extra[ident]=n.tolist()
                else: assert old[ident]==n.tolist()
                break
            except Exception as e:
                reasons.append([ident,str(e)[:180]])
        else:failed[f]=reasons
    good={k:v for k,v in old.items()if k not in excluded}
    oldset=set(map(tuple,good.values()))
    new={k:v for k,v in extra.items()if tuple(v) not in oldset}
    assert len(valid)+len(failed)==len(rows)
    assert set(good).issubset(valid.values())
    allset=oldset|set(map(tuple,new.values()))
    d=dict(sha256=prior['source_sha256'],physical_files=len(rows),prior_rows=len(old),prior_usable=len(good),
           previous_unique=len(oldset),updated_unique=len(allset),excluded_labels=len(excluded),accepted_files=len(valid),
           failed_files=len(failed),new=new,extensions=extra,failed=failed)
    print({k:v for k,v in d.items() if k not in ['failed','extensions']})
    Path('runs/q4_catalog.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
