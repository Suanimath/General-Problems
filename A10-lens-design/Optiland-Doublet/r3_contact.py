"""Canonical join through the Jacobian, midpoint and symmetric two-point rule.
A reverse map is a symplectomorphism in (height, transverse momentum).
Its derivative gives the forward sensitivity without fitting a glass model.
"""
from r3_junction import *


def couple2(x,p):return np.concatenate(np.broadcast_arrays(x,p),axis=-1)
def from4(z):return z[...,:2],z[...,2:]
def adj(A):
    E,F=A[...,:2,:2],A[...,:2,2:]
    G,H=A[...,2:,:2],A[...,2:,2:]
    return np.concatenate((couple2(tr(H),-tr(F)),couple2(-tr(G),tr(E))),axis=-2)


class Contact(Split):
    def inverse(self,w):
        x,p=from4(w)
        q=x-scale(self.d[3]/pz(p,1.),p)
        y,r=propagate(q,-p,-self.c[3:1:-1],[self.u,0.],[1.,self.glass[1][None,:,None],1.])
        return couple2(y,-r)
    def inverse_derivative(self,w):
        return np.stack([self.inverse(w+delta).imag/1.e-22 for delta in 1.j*1.e-22*np.eye(4)],axis=-1)
    def validate(self,nodes):
        self.panels(nodes)
        x,p=self.forward(self.q)
        exact,output=self.actual(x,p)
        base=couple2(self.s,self.imag)
        w=couple2(x,p)
        R=self.inverse(base)
        D=self.inverse_derivative(base)
        I=adj(D)
        assert np.max(abs(I@D-np.eye(4)))<1.e-10
        assert np.max(abs(self.inverse(couple2(exact,output))-w))<1.e-12
        val=self.center(exact-self.s);s=self.norm(val)
        first=mat(I,w-R)
        # Integral of the inverse derivative along a straight line in gap coordinates.
        # Predictor at the midpoint uses one additional derivative evaluation.
        half=base+.5*first
        g=self.inverse_derivative(half)
        mid=mat(adj(g),w-R)
        # A centred Newton predictor for the true midpoint in the gap.
        K=half+mat(adj(g),.5*(R+w)-self.inverse(half))
        M=adj(self.inverse_derivative(K))
        e=base+mid
        U=adj(self.inverse_derivative(e))
        simp=mat((I+4.*M+U)/6.,w-R)
        newton=first+mat(adj(self.inverse_derivative(base+first)),w-self.inverse(base+first))
        two=mid+mat(U,w-self.inverse(e))
        one=mat(M,w-R)
        # Second differential for a fixed reference image. A central
        # difference estimates the derivative; no interval claim here.
        h=.01
        correction=mat(adj((self.inverse_derivative(base+h*first)-self.inverse_derivative(base-h*first))/(4.*h)),w-R)
        t2=first+correction
        shape_shift=np.stack([np.max(np.linalg.norm(from4(i)[a],axis=-1))for i in (w-R,first)for a in (0,1)])
        record={}
        for name,z in [('linear',first),('quadratic',t2),('midpoint',mid),('true_mid_predictor',one),('simpson',simp),
                      ('newton',newton),('midpoint_newton',two)]:
            a=self.center(z[...,:2]);b=self.norm(a)
            record[name]=dict(rms_um=b*self.f*1.e3,score=(b*self.f*50.)**2,
                relative_error=self.norm(a-val)/s,delta_score=(b*b-s*s)*(self.f*50.)**2,
                max_position_mm=np.max(abs(z[...,:2]+self.s-exact))*self.f,
                max_direction=np.max(abs(z[...,2:]+self.imag-output)))
        return dict(rms_um=s*self.f*1.e3,score=(s*self.f*50.)**2,shifts=shape_shift.tolist(),records=record)


def run():
    rows=[];nodes=pupil()[0]
    for row in read('runs/r3lastangle.json'):
        key=row['key'];c,t,g=data(key)
        p=Contact(c,t,g)
        try:
            with np.errstate(all='raise'):result=p.validate(nodes)
        except FloatingPointError as e:
            print(key,'skipped',str(e));rows.append(dict(key=key,skip=str(e)));continue
        assert abs(result['score']-report(key)['score'])<2.e-11
        print(key,*['%.2g'%v['relative_error']for v in result['records'].values()])
        rows.append(dict(key=key,**result))
    names0=rows[0]['records']
    vals={}
    for q in ('relative_error','delta_score'):
        vals[q]={key:np.quantile([abs(v['records'][key][q])for v in rows if 'records'in v],[0.,.5,1.]).tolist()
                   for key in names0}
    print('summary',len(rows),vals['relative_error'])
    Path('runs/r3contact.json').write_text(json.dumps(dict(summary=vals,cases=rows),indent=2)+'\n')


if __name__=='__main__':run()

