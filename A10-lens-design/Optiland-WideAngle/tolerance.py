"""One-variable-at-a-time sensitivity without refocusing. An interval perturbation translates every later surface including the sensor."""
from precheck import *
import csv
def study(label,N):
 a,stop,R=get(label)
 def merit(s):
  d=mtf((s,stop,R),N)
  return d['score'][0],d['min_travel']
 score,travel=merit(a)
 print('nominal',score,'min travel',travel)
 rows=[]
 # Physical dimensions are moved one at a time. Changing an interval moves
 # all subsequent faces and the sensor by the same amount.
 for t in range(len(a)):
  for field,step,unit,name in [(1,.001,'um','distance'),(0,1.e-5,'rel_1e-5','curvature')]:
   if field==0 and a[t,0]==0:continue
   for sign in [-1.,1.]:
    s=a.copy()
    if field:s[t,field]+=step*sign
    else:s[t,field]*=1.+step*sign
    try:v,L=merit(s)
    except (ValueError,ArithmeticError):v=L=np.nan
    rows.append((t+1,name,sign,unit,v,v-score,L))
 with open('runs/'+label+'_sensitivity.csv','w') as fp:
  w=csv.writer(fp);w.writerow(['surface','parameter','delta','unit','score_proxy','change','min_travel_mm']);w.writerows(rows)
 print('largest changes',sorted(rows,key=lambda a:abs(a[-2]),reverse=True)[:4])
if __name__=='__main__':study(sys.argv[1],int(sys.argv[2]))
