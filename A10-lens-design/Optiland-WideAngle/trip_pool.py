"""Freeze the nonlinear trial pool for the 3-way material exchange experiment."""
import csv
from curvature import *


def make(target,preset,permode,tags):
    cfg=json.loads(Path('models/'+preset+'.json').read_bytes())
    slot=cfg['slot'];spectrum=features
    rows=[];seen=set();starts=[];controls=dict()
    for tag in tags:
        records=list(csv.DictReader(open('runs/triple_'+tag+'.csv')))
        assert len(records)==56*6
        parent=records[0]['src']
        profile=np.load('models/'+parent+'_curvature.npz')
        assert int(profile.get('slot',4))==slot
        center=profile['I'];base=profile['x'][:33]
        controls[parent]=load(parent)
        stepmap=profile['T'+records[0]['mode']]
        before=len(rows)
        # Include one conditional minimum per position triple where possible.
        for row in sorted(records,key=lambda r:(int(r['rank'])!=0,float(r['delta']))):
            if len(rows)-before>=permode:break
            idx=np.array([names.index(q) for q in row['materials'].split(' + ')])
            assert (idx!=center).sum()==3
            if tuple(idx) in seen:continue
            change=spectrum[idx]-spectrum[center]
            step=stepmap@np.r_[change[:,:3].ravel(),change[:,3:].ravel()]
            mag=np.max(abs(step))
            assert abs(mag-float(row['largest_step']))<1.e-9
            if mag>5:continue
            z=transfer(base+min(1.,1.55/max(.0001,mag))*step,np.full((8,3),1.65),G[idx])
            starts.append((z,idx));seen.add(tuple(idx))
            rows.append([len(rows),tag,row['triple'],row['rank'],row['delta'],mag,row['materials']])
        print(tag,'accepted',len(rows)-before,'best delta',min(float(r['delta']) for r in records))
    for src,(z,i) in controls.items():
        print('control',len(rows),src)
        rows.append([len(rows),src,'control',0,0.,0.,' + '.join(names[j] for j in i)])
        starts.append((z,i))
    print('total including controls',len(rows))
    with open('runs/'+target+'_seed.csv','w',newline='')as f:
        w=csv.writer(f);w.writerow(['index','source','triple','rank','delta','jump','materials'])
        w.writerows(rows)
    Z,I=map(np.stack,zip(*starts))
    np.savez('models/'+target+'_seed.npz',z=Z,I=I,slot=slot,preset=preset)


if __name__=='__main__':make(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4:])
