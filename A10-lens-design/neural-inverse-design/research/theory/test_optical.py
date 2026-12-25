import unittest,sys
sys.path.insert(0,'..')
from design import ref,chart
from optical import *

class Test(unittest.TestCase):
    def test_inverse(self):
        rng=np.random.default_rng(417)
        for _ in range(20):
            a=chart(rng.normal(size=8)*.3,1,1,gap=.03)
            y,j=paraxial(a)
            np.testing.assert_allclose(np.linalg.det(system(a)),1,atol=1e-12)
            for p in itertools.combinations([0,1,2,3,10,11],2):
                b=inverse(a,p,y)
                np.testing.assert_allclose(b,a,atol=2e-12,rtol=0)
            h=1e-6
            dj=np.array([(system(a+np.outer(x,[h,0,0,0]))[:,0]-y)/h for x in np.eye(12)]).T
            np.testing.assert_allclose(j,dj,atol=2e-9,rtol=0)
    def test_chart(self):
        a=chart(np.zeros(8),1,1,gap=.03)
        for m in 'ABC':
            f=Chart(a,m)
            np.testing.assert_allclose(f(np.zeros(8)),a,atol=1e-14,rtol=0)
            jac=np.array([(f(h)[:,0]-f(-h)[:,0])/2e-7 for h in np.eye(8)*.001]).T
            np.testing.assert_allclose(f.jac,jac,atol=1e-8,rtol=0)
            if m=='C':
                np.testing.assert_allclose(jac.T@jac,np.eye(8),atol=2e-8)
    def test_singular(self):
        a=ref.copy()
        a[0,1]=0
        with self.assertRaises(ValueError): inverse(a,(0,1),paraxial(a)[0])
if __name__=='__main__': unittest.main()
