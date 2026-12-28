"""Regression checks of the three hand-off files and the report consistency checker."""
from verify import *
import unittest
class KitChecks(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.kit=Path(__file__).resolve().parent/os.getenv('KIT','Optiland-verified-06')
 def read(self,c):
  x=json.loads((self.kit/'submit'/(c+'.optiland.json')).read_bytes())
  r=json.loads((self.kit/'reports'/(c+'.report.json')).read_bytes())
  return x,r
 def reject(self,c,x,r):
  with self.assertRaises(ValueError):compare(c,json.dumps(x).encode(),json.dumps(r).encode())
 def test_scores(self):
  for c in CHALLENGES:
   x,r=self.read(c)
   self.assertEqual(compare(c,json.dumps(x).encode(),json.dumps(r).encode())[0],r['score'])
 def test_unlocked(self):
  x,r=self.read('rms');r['official']=False
  self.reject('rms',x,r)
 def test_wrong_file(self):
  x,r=self.read('doublet')
  x['surface_group']['surfaces'][2]['thickness']+=.001
  self.reject('doublet',x,r)
 def test_lost_ray(self):
  x,r=self.read('wide_angle')
  r['fft_ray_checks'][0]['failed_rays']=1
  self.reject('wide_angle',x,r)
 def test_false_gain(self):
  x,r=self.read('rms')
  r['score']-=1.e-10
  self.reject('rms',x,r)
 def test_false_mtf(self):
  x,r=self.read('wide_angle')
  r['mtf']['sagittal'][-1]+=.001
  self.reject('wide_angle',x,r)
 def test_bad_grid(self):
  x,r=self.read('doublet');r['settings']['fields_deg'][-1]=2.9
  self.reject('doublet',x,r)
 def test_repeated_angle(self):
  x,r=self.read('rms');r['ray_checks'][1]=r['ray_checks'][0].copy()
  self.reject('rms',x,r)
 def test_field_centroids(self):
  x,r=self.read('rms');r['field_metrics'][3]['monochromatic_centroid_xy_mm'][1][0]+=.0002
  self.reject('rms',x,r)
 def test_missing_constraint(self):
  x,r=self.read('wide_angle');r['constraints'].pop()
  self.reject('wide_angle',x,r)
 def test_different_spec(self):
  x,r=self.read('doublet');r['constraints'][0]['maximum']=102.
  self.reject('doublet',x,r)
 def test_false_dense_mtf(self):
  x,r=self.read('wide_angle');r['mtf_convergence']['dense_sagittal'][1]+=.02
  self.reject('wide_angle',x,r)
if __name__=='__main__':unittest.main()
