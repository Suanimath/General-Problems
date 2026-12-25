import unittest
from certificate import weights,certify
from adaptive import common,np
class Checks(unittest.TestCase):
    def test_opposed(self):
        self.assertLess(np.linalg.norm(common(np.array([[1.,0.],[-1.,0.],[0.,1.]]))),1e-12)
    def test_nested(self):
        rng=np.random.default_rng(711)
        for _ in range(100):
            G=rng.normal(size=(3,11))
            G/=np.linalg.norm(G,axis=1,keepdims=True)
            p=common(G)
            norm=np.linalg.norm(p)
            w=p[8:]/np.linalg.norm(p[8:])
            self.assertAlmostEqual(certify(G,w)['primal'],norm,places=10)
            v=rng.normal(size=3)
            r=certify(G,v/np.linalg.norm(v))
            self.assertLessEqual(r['primal'],norm+1e-10)
            self.assertGreaterEqual(r['upper'],norm-1e-10)
if __name__=='__main__': unittest.main()
