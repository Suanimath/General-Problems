import unittest
import numpy as np
from verify import field,pupil,grid

class Test(unittest.TestCase):
    def test_plane(self):
        # Uniform 20 mm disk translates without spreading.
        for h in [0,7,21]:
            f=field(np.array([[0,50,1,25]]),h,0,50,25,0)
            self.assertEqual(f['count'],1250)
            self.assertAlmostEqual(f['area'],400*np.pi)
            np.testing.assert_allclose(f['center'],[-h,0],atol=1e-12)
            self.assertAlmostEqual(f['rms_um'],20000/np.sqrt(2))
    def test_slab(self):
        a=np.array([[0,5,1.5,30],[0,45,1,30]])
        f=field(a,21,0,50,25,0)
        expected=-5*np.tan(np.arcsin(np.sin(np.arctan(.42))/1.5))-45*.42
        self.assertAlmostEqual(f['center'][0],expected)
    def test_stop(self):
        a=np.array([[0,5,1,25],[0,45,1,10]])
        np.testing.assert_allclose(pupil(a),(10,5))
        f=field(a,0,0,50,25,0)
        p,w=grid(50,25,0)
        self.assertAlmostEqual(f['area'],400*np.pi*w[abs(p)<=10].sum())
        self.assertEqual(field(a,350,0,50,25,0)['count'],0)
    def test_curved(self):
        # Index-matched spherical interface must not bend any rays.
        a=np.array([[.02,50,1,25]])
        f=field(a,7,0,50,25,0)
        self.assertAlmostEqual(f['center'][0],-7)
        self.assertAlmostEqual(f['rms_um'],20000/np.sqrt(2))

if __name__=='__main__':
    unittest.main()
