"""Apply one common focal length to every shortlisted design, no merit tuning."""
from r3_compare import *


def equal(tag):
    results=[]
    for arm in (0,1,2):
        src=tag+'_few'+str(arm)
        doc=np.load('models/'+src+'.npz')
        name=src+'_fixed'
        x=doc['z'][0].copy();j=doc['i'][0]
        assert doc['s'][0]==10
        old=x[-1]+100.
        x[-1]=.999997
        save(name,x,j,10,5,0.)
        export(name)
        q=json.loads(Path('models/'+name+'.report.json').read_text())
        assert q['eligible'] and q['official']
        audit(name)
        a=json.loads(Path('runs/independent_'+name+'.json').read_text())
        results.append(dict(name=name,old_efl=old,efl=a['EFL_mm'],epd=a['EPD_mm'],
            materials=[names[u]for u in j],score=q['score'],independent=a['independent_score']))
    Path('runs/'+tag+'_fixed.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    for t in sys.argv[1:]:equal(t)
