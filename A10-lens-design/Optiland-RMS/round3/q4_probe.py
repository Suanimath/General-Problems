from q4_lagrange import *
def main():
    a,b=[np.load('models/'+key+'.npz')for key in ('q4dense','q4verify')]
    M,R,E,G0=reduced(a)
    M2,R2,E2,G2=reduced(b)
    print("stability",np.linalg.norm(E-E2),np.linalg.norm(R-R2),'negative count',sum(np.linalg.eigvalsh(R)<0))
    u=R@np.eye(18)
    print("spectrum",np.linalg.eigvalsh(R))
    q=a['i'];x=a['x']
    print('x',x)
    print('slack',a['slack'])
    print('negative direction',np.linalg.eigh(R)[1][:,0].reshape(6,3))
    for j in range(6):
        idx=catalogue
        dh=h[idx]-h[q[j]]
        P=M[:,3*j:3*j+3]
        disp=dh@P.T
        s=np.abs(disp[:,:23]).max(1)
        g=a['slack']+disp@a['C'].T
        att=g.min(1)
        pred=disp@a['L']+.5*np.einsum('ij,ij->i',disp@a['H'],disp)
        vals=[]
        for t in (.5,2.,6.):
            ok=np.flatnonzero((s<t)&(att>=-1.e-6)&(np.abs(dh).max(1)>1e-9))
            vals.append([len(ok),[(names[idx[v]],round(pred[v],7),round(s[v],3))for v in ok[np.argsort(pred[ok])[:3]]]])
        print('single',j,vals)
if __name__=='__main__':main()
