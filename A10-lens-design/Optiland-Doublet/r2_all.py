"""Compare all retained round-one and round-two official files on one scale."""
from pathlib import Path
import csv,hashlib,json,math
from r2_scope import named_reports


def read(p):return json.loads(Path(p).read_text())


def compile_all():
    changes={}
    for name in ('r2_swap','r2_flints'):
        for row in csv.DictReader(Path("runs/"+name+".csv").open()):
            changes[row['name']]=row
    docs=[];index={}
    for path in named_reports():
        name=path.name.split('.')[0]
        q=read(path);a=q['paraxial'];g=q['geometry']
        assert q['official']and q['eligible']and not q['violations']
        s=q['score'];fields=q['field_metrics']
        check=read('runs/independent_'+name+'.json')
        assert abs(check['independent_score']-s)<1.e-9
        assert abs(sum((v['rms_mm']/.020)**2 for v in fields)/3.-s)<5.e-15
        assert abs(a['entrance_pupil_diameter_mm']-12.5)<1.e-9
        elements=g['elements']
        crown=elements[int(elements[1]['abbe_number']>elements[0]['abbe_number'])]
        assert crown['isolated_power_per_mm']>0.
        tag=lambda m:m['material']['catalog']+':'+m['material']['name']
        mode=read('models/'+name+'.json')['slot']
        if name in changes:
            v=changes[name]
            assert mode==10 and abs(a['efl_mm']-100.999999)<1.e-8
            assert abs(float(v['optimized_rms_um'])-20.*math.sqrt(s))<2.e-8
            assert v['first']==tag(elements[0]) and v['second']==tag(elements[1])
        row=dict(name=name,round=2 if name.startswith('r2') else 1,score=s,slot=mode,
            configuration='cemented' if mode in (5,6,7,8,15,16)else 'air',
            first=tag(elements[0]),second=tag(elements[1]),efl_mm=a['efl_mm'],
            epd_mm=a['entrance_pupil_diameter_mm'],ttl_mm=g['total_track_mm'],
            bfd_mm=g['bfd_mm'],fc_mm=a['axial_FC_mm'],rms_um=20.*math.sqrt(s),
            field0_um=fields[0]['rms_mm']*1.e3,field15_um=fields[1]['rms_mm']*1.e3,
            field3_um=fields[2]['rms_mm']*1.e3,
            independent_score=check['independent_score'],delta=check['independent_score']-s,
            sha256=hashlib.sha256(Path('models/'+name+'.optiland.json').read_bytes()).hexdigest())
        docs.append(row);index[name]=row
    docs.sort(key=lambda r:r['score'])
    def write(name,rows):
        with Path("runs/"+name+".csv").open("w")as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write("r2_all",docs)
    print('all',len(docs),'max audit difference',max(abs(q['delta'])for q in docs))
    rows=[]
    for old,new in [('alt11','r2exit'),('alt6','r2bond6'),('alt15','r2bond15'),
            ('alt16','r2bond16'),('plane','r2edge'),('r2silica','r2quartz')]:
        a,b=index[old],index[new]
        assert a['slot']==b['slot']
        rows.append(dict(old=old,new=new,slot=b['slot'],old_score=a['score'],new_score=b['score'],
           reduction_pct=100.*(1.-b['score']/a['score']),same_focal_length=abs(a['efl_mm']-b['efl_mm'])<1.e-8))
        print('same stop',old,new,rows[-1]['reduction_pct'])
    write("r2_controls",rows)
    matched=[]
    for key,v in changes.items():
        q=index[key]
        matched.append(dict(name=key,first=q['first'],second=q['second'],efl_mm=q['efl_mm'],
               epd_mm=q['epd_mm'],transport_rms_um=v['transport_rms_um'],
               transport_constraint_residual=v['transport_max_violation'],official_score=q['score'],
               optimized_rms_um=q['rms_um'],relative_to_plane_pct=100.*(q['score']/index['plane']['score']-1.)))
    write('r2_matched_glasses',matched)


if __name__=="__main__":compile_all()
