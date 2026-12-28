"""CPU tests before or after a search. No GPU jobs and no downloads."""
from pathlib import Path
import unittest
from hinge3 import matrix as full,move
from shellseed import *
from reserves import trace
class Geometry(unittest.TestCase):
 def test_shell(self):
  z,i=load('models/bassarab');x=matrix(z[None],G[i][None])[0]
  J=np.tile(i,(2,1));J[1,[3,4]]=i[[4,3]]
  for g in (0.,.015,.125,.21):
   w,ok=jump(z,i,J,g)
   self.assertTrue(np.all(ok))
   self.assertTrue(w[0,7]<0<w[1,7])
   np.testing.assert_allclose(matrix(w,G[J])[:,1],np.tile(x[1],(2,1)),atol=1.e-11,rtol=0.)
   np.testing.assert_allclose(100/w[:,7]-100/w[:,8],g,atol=1.e-12)
 def test_interior(self):
  z,i=load('models/bassarab')
  Z=np.tile(z,(128,1));I=np.tile(i,(len(Z),1))
  rng=np.random.default_rng(8712)
  count=0;high=0.
  for k in range(1,10):
   for flip in (True,False):
    W,J,ok=move(Z,I,k,rng,flip)
    if not len(W):continue
    count+=len(W)
    high=max(high,np.max(np.abs(full(W,J)-full(Z[ok],J))))
    if flip and k%2==0:np.testing.assert_allclose(W[:,12:23].sum(1),Z[ok,12:23].sum(1),rtol=0.,atol=1.e-12)
  self.assertGreater(count,10)
  self.assertLess(high,1.e-10)
  print('blocks verified',count,'maximum matrix deviation',high)
 def test_against_export(self):
  keys=['fixed20','reserve20','haf54','bond10','same']
  keys.extend(k for k in ['center','tol','expect']if Path('models/'+k+'.report.json').is_file())
  for key in keys:
   label='models/'+key
   z,i=load(label);m=json.loads(Path(label+'.json').read_bytes());q=json.loads(Path(label+'.report.json').read_bytes())
   r,a=trace(np.r_[z,m['efl']],G[i],14,m)
   self.assertTrue(q['eligible'] and q['official'] and not q['violations'])
   self.assertLess(abs(np.linalg.norm(r[:-41])*1.e3-25*np.sqrt(q['score'])),3.e-7)
   self.assertGreater(r[-41:-1].min(),-2.e-7)
   p=q['prescription']
   self.assertLess(abs(a[24]-p['stop_radius_mm']),1.e-12)
   inds=[n for n in range(12)if not (m['cement'] and n==7)]
   self.assertEqual(len(p['surfaces']),len(inds))
   for n,s in zip(inds,p['surfaces']):
    self.assertLess(abs(a[n]-1/s['radius_mm']),1.e-12)
    self.assertLess(abs(a[n+12]-s['thickness_after_mm']),1.e-10)
if __name__=='__main__':unittest.main()
