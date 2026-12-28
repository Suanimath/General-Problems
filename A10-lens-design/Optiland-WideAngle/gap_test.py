"""Fine-pupil verification of the gap ranked first by one-at-a-time screening."""
from audit import *

def verify(tag,index):
    report_json=json.load(open('models/'+tag+'.report.json'))
    nominal,stop,R=fixed(report_json)
    assert index!=stop and nominal[index,2]==1. and nominal[index+1,2]>1.
    data=[]
    for sign in [0.,-1.,1.]:
        s=nominal.copy();s[index,1]+=sign*.001
        p=mtf((s,stop,R),256)
        score=p['score'][0]
        if not data:
            base=score
            assert abs(score-report_json['score'])<1.e-10
        data.append(dict(shift_um=sign,score=score,relative_change_pct=100*(score/base-1),
                         mtf_at_20_lp_mm=np.array(p['mtf'])[:,:,0].tolist()))
    q=dict(name=tag,N=256,surface_index_zero_based=index,nominal_air_gap_mm=nominal[index,1],
          sign_convention='positive moves all following surfaces and detector away from the aperture stop',
          status='independent optical diagnostic, no reoptimization or eligibility test',tests=data)
    Path('runs/'+tag+'_gap.json').write_text(json.dumps(q,indent=2)+'\n')
    for d in data:print(d['shift_um'],d['score'],d['relative_change_pct'])
if __name__=='__main__':verify(sys.argv[1],int(sys.argv[2]))
