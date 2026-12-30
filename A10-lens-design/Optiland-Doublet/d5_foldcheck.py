"""Export, score and independently retrace two examples of an image
projection with two preimages. No design polishing at this step."""
from d5_modes import *
from d4_check import check,write_lens
from d4_native import save,measure
def run(src='d5_caustic',tag='d5_twins'):
    a=json.load(open('runs/'+src+'.json'))[-1]
    r,i,s=load(a['key'])
    summary=[]
    for name in ['reference','fold','same_six','near','far']:
        key=a['key'] if name=='reference' else tag+'_'+name
        x=r if name=='reference' else np.array(a[name]['z'])
        u,f,o=measure(x,i,s,5,0.)
        y,g,v=trace(x,i,s,16,32,fixed=True)
        print(name,(u/20.)**2,f,min(g),v[9],flush=True)
        assert f<2.e-11 and min(g)>=-1.e-11 and v[9]<=101.
        if name!='reference':
            dst=Path('models/'+key+'.optiland.json')
            if not dst.exists():
                save(key,x,i,s,5,0.)
                write_lens(key,dst)
            else:assert np.max(abs(load(key)[0]-x))<1.e-13
        if not Path('runs/'+key+'_checked.json').exists():check(key)
        data=json.load(open('models/'+key+'.report.json'))
        assert data['eligible'] and data['official']
        p=base(16,32)[0]@y
        assert abs(y@y-data['score'])<1.e-11
        summary.append(dict(name=name,key=key,official_score=data['score'],independent=json.load(open('runs/'+key+'_checked.json'))['independent']['32']['score'],
              projection=p.tolist(),rest=float(y@y-p[:6]@p[:6])))
    diffs=[]
    for j,k in [(0,2),(3,4)]:
        d=np.array(summary[j]['projection'])-np.array(summary[k]['projection'])
        gap=summary[k]['official_score']-summary[j]['official_score']
        diffs.append(dict(pair=[summary[a]['name']for a in (j,k)],six_difference=float(np.linalg.norm(d[:6])),gap=gap))
        assert np.linalg.norm(d[:6])<1.e-10 and gap>.006
    out=dict(cases=summary,differences=diffs)
    Path('runs/'+('d5_foldcheck' if tag=='d5_twins' else tag)+'.json').write_text(json.dumps(out,indent=1)+'\n')
    print(diffs)
if __name__=='__main__':run(*sys.argv[1:])
