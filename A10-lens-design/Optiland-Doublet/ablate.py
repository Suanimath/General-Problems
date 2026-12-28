"""Hold the prescription fixed and change only the stop. No polishing or score substitution."""
from base import *
import csv
from pathlib import Path
def main():
 rows=[]
 for label in ('nominal','plane'):
  z,i,s=load(label)
  for mode in [0,10]:
   y,a=evalcpu(z,i,mode,k=5,eps=0.)
   r=y[:-NC].reshape(3,-1)
   u=np.linalg.norm(r,axis=1)*1.e3*np.sqrt(3.)
   rows.append(dict(geometry=label,stop='plane' if mode==10 else 'curved',EPD_mm=2*a[8],EFL_mm=a[9],rms0=u[0],rms15=u[1],rms3=u[2],estimated_score=float(np.mean((u/20.)**2))))
   print(rows[-1])
 assert rows[0]['rms0']==rows[1]['rms0'] and rows[2]['rms0']==rows[3]['rms0']
 with Path('runs/ablation.csv').open('w')as f:
  writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
