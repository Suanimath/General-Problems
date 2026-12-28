"""Additional full-pupil intermediate fields on the same 256-sample grid.

No interpolation of field angles or field re-weighting in the judge. This
measure is supplementary, with the endpoints receiving the same weight.
"""
from audit import fixed
from optical import *
import csv

def field(key,count=61):
    assert key.startswith(('x4','s4'))
    r=json.load(open('models/'+key+'.report.json'))
    assert r['eligible']and r['official']
    args=fixed(r)
    freq=(10.,20.,40.,80.,100.)
    ang=np.linspace(0.,30.,count)
    assert (count-1)%3==0
    tick=time.monotonic()
    data=mtf(args,256,ang,freq)
    a=np.asarray(data['mtf'])
    delta=float(np.max(abs(a[::((count-1)//3),:,1]-np.array([r['mtf'][k] for k in ('tangential','sagittal')]).T)))
    assert delta<1.e-8
    w,s,f=np.unravel_index(a[:,:,1:2].argmin(),a[:,:,1:2].shape)
    mark='runs/'+key+'_angles_'+str(count)
    with open(mark+'.csv','w',newline='')as fp:
        writer=csv.writer(fp)
        writer.writerow(['input_deg','frequency_lpmm','tangential_mtf','sagittal_mtf','power_F','power_d','power_C'])
        for i,v in enumerate(ang):
            for j,k in enumerate(freq):
                writer.writerow([v,k,*a[i,:,j],*data['absorption_only_transmission'][i]])
    document=dict(src=key,seconds=time.monotonic()-tick,count=count,N=256,frequency_lpmm=freq,
         official_score_20=r['score'],max_prescribed_error=delta,mean_squared_deficit=data['score'],
         worst_mtf_20=float(a[w,s,1]),angle_deg=float(ang[w]),direction=['T','S'][s],
         minimum_average_bulk=float(np.min(data['absorption_only_transmission'])),
         lowest_per_frequency=np.min(a,axis=(0,1)).tolist())
    Path(mark+'.json').write_text(json.dumps(document,indent=2)+'\n')
    print(key,count,document['mean_squared_deficit'][1],document['worst_mtf_20'],document['angle_deg'],round(document['seconds'],2),flush=True)
if __name__=='__main__':
    for spec in sys.argv[1:]:
        k,n=spec.split(',');field(k,int(n))

