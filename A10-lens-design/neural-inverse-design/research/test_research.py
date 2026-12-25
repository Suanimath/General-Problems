import unittest
from design import *
from pupil import field,pupil
class Tests(unittest.TestCase):
    def test_chart(self):
        for x in np.random.default_rng(10).uniform(-1,1,(20,8)):
            a=chart(x,True,True,gap=.03)
            self.assertAlmostEqual(geometry(a)['efl_mm'],efl)
            self.assertAlmostEqual(geometry(a)['min_edge_mm'],.03)
            np.testing.assert_array_equal(a[:,1:],ref[:,1:])
    def test_symmetry(self):
        for h in [0,7,21]:
            for n,p in [(25,0),(25,.5),(50,0),(50,.5),(66,.5)]:
                args=(ref,h,pupil(ref)[1],50,n,p)
                a=field(*args)
                b=field(*args,fold=True)
                for k in ['count','area','center','rms_um']:
                    np.testing.assert_allclose(a[k],b[k],atol=1e-10,rtol=0)
        with self.assertRaises(ValueError):
            field(ref,7,0,50,25,.37,fold=True)
if __name__=='__main__': unittest.main()
