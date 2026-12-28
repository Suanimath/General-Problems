"""Fast regression tests for the optical equations and pinned prescriptions."""
from base import *
from pathlib import Path
import hashlib

def test_fixture():
 u,_,a=measure(*fixture(),k=4)
 assert abs((u/20.)**2-.18106844456019955)<3.e-12 and abs(a[10])<1.e-9
def matrix(index,t,c):
 h=np.eye(2);n=[1.,index[0],1.,index[1],1.]
 for j,r in enumerate(c):
  h[1]-=(n[j+1]-n[j])*r*h[0]
  h[0]+=t[j]/n[j+1]*h[1]
 return h
def test_achrom():
 q=np.load('models/aseed.npz');errors=[]
 for j in range(0,len(q['i']),97):
  z,i,s=[q[key][j] for key in ('z','i','s')]
  _,_,a=measure(z,i,s,0)
  if a[9]==0:continue
  d=a[4:8];c=a[:4];dn=G[i,0]-G[i,2];h=2.e-4
  r=(matrix(N[i]+h*dn,d,c)-matrix(N[i]-h*dn,d,c))/(2*h)
  errors.append(np.max(np.abs(r[0])))
 print('achrom Jacobian checks',len(errors),'max',max(errors))
 assert len(errors)>100 and np.max(errors)<5.e-7
def test_published():
 for key in ('nominal','primary_0','firstref_0','plane'):
  report=json.loads(Path('models/'+key+'.report.json').read_text())
  x,i,s=load(key);u,v,a=measure(x,i,s,5,0.)
  assert report['eligible']and report['official'] and not report['violations']
  assert abs(report['paraxial']['entrance_pupil_diameter_mm']-12.5)<1.e-10
  assert abs(report['score']-(u/20.)**2)<2.e-11 and v<1.e-9
  print(key,report['score'],(u/20.)**2)
 path=Path('models/plane.optiland.json')
 assert hashlib.sha256(path.read_bytes()).hexdigest()=='f49349690692cc47e73f3220aaa6d77e3abe5db9128e9a442003083f0fca45d9'
 result=json.loads(Path('runs/plane_cli.json').read_text())
 assert abs(result['score']-report['score'])<1.e-13
 assert abs(result['score']-json.loads(Path('runs/independent_plane.json').read_text())['independent_score'])<1.e-11
 assert result['score']<json.loads(Path('runs/leaderboard.json').read_text())['rows'][0]['score']
def test_stop():
 z,i,s=load('nominal')
 y,a=evalcpu(z,i,0,4,0.);v,b=evalcpu(z,i,10,4,0.)
 assert np.max(abs(y[:6*len(grid(4)[0])]-v[:6*len(grid(4)[0])]))<1.e-11
 assert np.linalg.norm(y[:-NC])>np.linalg.norm(v[:-NC])
 assert a[8]==b[8]==6.25
 if Path('models/cc.npz').exists():
  j=np.load('models/cc.npz');assert np.max(abs(j['z'][:,1]-j['z'][:,2]))<1.e-6
if __name__=='__main__':
 test_fixture();test_achrom();test_published();test_stop();print('OK')
