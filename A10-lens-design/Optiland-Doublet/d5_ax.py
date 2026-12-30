"""Intersection of axial and off-axis directed enclosures."""
from d5_gap import *
class AX(Engine):
    def __init__(self,d='d5_domain',extra='',rings=16):
        super().__init__(d,Path('d5_ax.cu').read_text()+extra)
        self.ax=self.module.get_function('axis5')
        self.rings=rings
    def extra(self,x,c,b):
        pace(cp)
        self.saved=cp.empty((b,2),cp.float64)
        self.ax(((b+63)//64,),(64,),(self.tab,self.rad,x,c,np.int32(b),np.int32(self.rings),self.saved))
if __name__=='__main__':run(*sys.argv[1:],engine=AX)
