"""Score bounds conditional on fixed discrete amplitudes and fixed ray angles.
Uses the independent eikonal in the sibling wide-angle folder, not an FFT.
"""
import os,sys,json,csv
from pathlib import Path
import numpy as np
from verify import compare
HERE=Path(__file__).resolve().parent
WIDE=HERE.parent/'Optiland-WideAngle'
os.chdir(WIDE);sys.path.insert(0,str(WIDE))
from optical import para,beam,correlate,path,pixels,wl
from audit import fixed
def split(key,N=256):
 raw=(WIDE/'models'/(key+'.optiland.json')).read_bytes()
 src=(WIDE/'models'/(key+'.report.json')).read_bytes()
 _,_,digest=compare('wide_angle',raw,src)
 r=json.loads(src);s,stop,ap=fixed(r)
 e,a,xp=para(s,stop);fields=r['settings']['fields_deg'];freq=20.
 grid,inside=pixels(N)
 pupil=np.vstack(([0,0],[0,1],[0,-1],[1,0],[-1,0],grid))
 records=[]
 for j,t in enumerate(fields):
  traces=[beam(s,stop,ap,t,l,pupil)for l in range(3)]
  direction=[];powers=[]
  for l,bundle in enumerate(traces):
   assert np.min(bundle[:,6])>=-1.e-8 and np.max(bundle[:,7])<=1.e-7
   amp=np.zeros((N,N));amp[inside]=bundle[5:,5]
   assert (amp>=0).all() and np.sum(amp**2)>0
   powers.append(np.mean(amp[inside]**2))
   z=amp.astype(complex);z[inside]*=np.exp((2j*np.pi/wl[l])*path(bundle[5:],bundle[0],xp))
   delta=bundle[0,:2]-traces[1][0,:2]
   spans=(bundle[1,3]-bundle[2,3],bundle[3,2]-bundle[4,2])
   tmp=[]
   for axis,du in enumerate(spans):
    lag=(N-1)*freq*wl[l]/abs(du)
    assert 0<lag<N-1
    upper=correlate(amp,axis,lag).real
    otf=correlate(z,axis,lag)
    if du>0:otf=otf.conjugate()
    otf*=np.exp(-2j*np.pi*freq*delta[1-axis])
    assert abs(otf)<=upper+2.e-12 and upper<=1+2.e-12
    tmp.append((upper,otf))
   direction.append(tmp)
  for axis,name in enumerate(('tangential','sagittal')):
   waves=[item[axis] for item in direction]
   A=float(np.mean([u for u,_ in waves]))
   B=float(np.mean([abs(v)for _,v in waves]))
   M=float(abs(np.mean([v for _,v in waves])))
   ref=r['mtf'][name][j] if N==256 else r['mtf_convergence']['dense_'+name][j]
   err=abs(M-ref)
   assert 0.-1.e-12<=M<=B+2.e-12 and B<=A+2.e-12 and err<5.e-7
   row=dict(degrees=t,axis=name,mtf=M,abs_error=err,aligned_colour_ceiling=B,zero_phase_ceiling=A,
    fixed_amplitude_score=(1-A)**2,intracolour_score=(A-B)*(2-A-B),colour_registration_score=(B-M)*(2-B-M),
    F_bulk_intensity=float(powers[0]),d_bulk_intensity=float(powers[1]),C_bulk_intensity=float(powers[2]))
   assert abs((1-M)**2-sum(v for k,v in row.items()if k.endswith('_score')))<1.e-13
   records.append(row)
 table=HERE/'runs'/(key+'_phase_'+str(N)+'.csv')
 with table.open('w',newline='')as file:
  out=csv.DictWriter(file,list(records[0]));out.writeheader();out.writerows(records)
 terms={k:float(np.mean([row[k]for row in records]))for k in records[0]if k.endswith('_score')}
 result=dict(key=key,N=N,sha256=digest,reference_score_256=r['score'],calculated=sum(terms.values()),terms=terms,max_mtf_difference=max(row['abs_error']for row in records),mean_mtf=np.mean([row['mtf']for row in records]),minimum_mean_bulk_transmission=min(row[k]for k in records[0]if k.endswith('intensity')for row in records))
 if N==256:assert abs(r['score']-result['calculated'])<1.e-8
 print(key,N,terms,'sum',result['calculated'],'max error',result['max_mtf_difference'])
 return result
def report(N,keys):
 assert N in (256,512)
 q=[split(k,N)for k in keys]
 d={term:q[0]['terms'][term]-q[-1]['terms'][term]for term in q[0]['terms']}
 out=dict(measure='Discrete amplitude triangle inequality, 20 lp/mm',cases=q,first_minus_last=d)
 print('differences',d)
 name='phase_'+'_'.join(keys)+'_'+str(N)+'.json'
 (HERE/'runs'/name).write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':report(int(sys.argv[1]),sys.argv[2:])

