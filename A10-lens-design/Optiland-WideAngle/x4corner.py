"""Separate the active edges of the common-aperture cap inequality.

For c>0, c*max(r_u,r_v)<=b iff c*r_u<=b and c*r_v<=b.
Retain the actual cap on the envelope. Supply the additional limiting
rows so that both normals can enter the nonnegative KKT cone at a tie.
"""
from x4contact import *

class SharedRows(Contact):
    def evaluate(self,x,n,m):
        r,g,M=super().evaluate(x,n,m)
        if not getattr(self,'split_cap',False):return r,g,M
        assert len(x)in (35,59,83)
        a=geom(merge(x),self.I,self.slot)
        if len(x)>35:
            u,v=20./x[41]-1.,20./x[44]-1.
            a.j[:,5]+=v/u*a.j[:,6]
            a.j[:,41]+=x[5]*20.*v/(x[41]*u)**2*a.j[:,6]
            a.j[:,44]-=x[5]*20./(u*x[44]**2)*a.j[:,6]
        else:a.j[:,5]+=a.j[:,6]
        a.j[:,[6,21,31]]=0.
        assert a.v[5]>0.
        p=a.v
        idx=self.idx.copy();absorb=self.absorb.copy()
        if len(x)>35:idx[:,::2]=a.v[40:64].reshape(8,3).T
        if len(x)==83:absorb[:,::2]=a.v[64:].reshape(8,3).T
        idx[:,5]=idx[:,4];absorb[:,5]=absorb[:,4]
        q=np.array([[raw(p,self.slot,idx[w],absorb[w],t,self.nodes[:5],22)for w in range(3)]for t in self.fields])
        hist=convert(q,a)[:,:,:,6:].ravel()
        hist.v=hist.v.reshape(-1,16);hist.j=hist.j.reshape(-1,16,len(x))
        z=np.array([4,5,6,7])
        b,e=self.blank_buffer
        radius=hist[np.argmax(hist.v[:,z],axis=0),z].sqrt()*b+e
        caps=self.cap_limit-a[5]*radius
        assert abs(min(caps.v)-g.v[8+6+8+6+5])<1.e-11
        return r,cat([g[:-12],caps,g[-12:]]),M

