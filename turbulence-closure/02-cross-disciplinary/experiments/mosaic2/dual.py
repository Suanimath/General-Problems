"""Two-stage full history. Store the increment and both endpoint contributions."""
import numpy as np


def advance(plan,rule,memory,w,h,D,linear,G):
    c=plan["c"]
    a,b,d=plan["a"],plan["b"],plan["d"]
    E=np.exp(-h*D)
    C=np.exp(-c*h*D)
    P=np.exp(-(1.-c)*h*D)
    T=linear(w,h)
    if len(memory)<4:
        def both(u):
            g=h*G(u,1)
            other=h*G(u,-1) if rule!="grid" else g
            mean=.5*(g+other)
            return mean,g if rule=="interlace" else mean,other if rule=="interlace" else mean
        R=np.exp(-.5*h*D)
        mid=linear(w,h/2)
        k1,g,l1=both(w)
        k2,_,l2=both(mid+.5*R*k1)
        k3,_,l3=both(mid+.5*k2)
        k4,_,l4=both(T+R*k3)
        delta=(E*k1+2*R*(k2+k3)+k4)/6
        second=(1-3*c+2*c*c)*E*l1+(2*c-2*c*c)*R*(l2+l3)+(2*c*c-c)*l4
    else:
        # Expand all four registers afresh from the previous four steps.
        v=[sum(E**k*(a[j+k]*q+b[j+k+1]*eg+d[j+k+1]*ph)
                for k,(q,eg,ph) in enumerate(memory[:4-j])) for j in range(4)]
        g=h*G(w,0 if rule=="exact" else 1)
        e=plan["u"]*g+sum(t*y for t,y in zip(plan["r"],v,strict=True))
        tmp=linear(w,c*h)+C*e
        second=P*h*G(tmp,0 if rule=="exact" else -1 if rule=="interlace" else 1)
        delta=E*(b[0]*g+v[0])+d[0]*second
    memory.insert(0,(delta,E*g,second))
    del memory[4:]
    return T+delta
