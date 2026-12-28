"""Check the d-line chief-ray mapping at 0.001 degree spacing and refine all stationary points."""
from optical import *
from scipy.optimize import minimize_scalar
def check(tag,step=.001):
 s,stop,r=get(tag,False)
 e,_,_=para(s,stop);zero=np.zeros((1,2))
 def dist(t):
  if t==0.:return 0.
  q=beam(s,stop,r,t,1,zero)[0]
  return q[1]/(e*np.tan(np.deg2rad(t)))-1.
 angles=np.linspace(0.,30.,round(30./step)+1)
 D=np.array([dist(t) for t in angles])
 j0=np.argmax(abs(D))
 centers=[(float(angles[j0]),float(D[j0]))]
 for j in np.nonzero((np.diff(D)[1:]*np.diff(D)[:-1])<=0.)[0]+1:
  sign=np.sign(D[j])
  sol=minimize_scalar(lambda t:-sign*dist(t),bounds=(angles[j-1],angles[j+1]),method='bounded',options={'xatol':1.e-11})
  centers.append((float(sol.x),float(dist(sol.x))))
 peak,d=max(centers,key=lambda row:abs(row[1]))
 summary=dict(step_deg=step,count=len(angles),grid_angle_deg=float(angles[j0]),max_grid_pct=float(abs(D[j0])*100),extremum_deg=peak,max_absolute_distortion_pct=abs(d)*100,margin_percentage_points=2.-abs(d)*100)
 print(tag,summary)
 np.savez_compressed('runs/'+tag+'_distortion.npz',angle_deg=angles,distortion_fraction=D)
 json.dump(summary,open('runs/'+tag+'_distortion.json','w'),indent=2)
 return summary
if __name__=='__main__':
 for key in sys.argv[1:]:check(key)
