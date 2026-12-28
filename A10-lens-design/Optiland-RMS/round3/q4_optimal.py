from q4_envelope import *
def main():
    x0,i,d=baseline()
    m=dict(np.load('models/q4high.npz'))
    for r in [0.,1e-4,.001,.01]:
        for extra in [(),(21,),(22,),(21,22)]:
            s=setup(m,r,extra)
            if s is None:continue
            Q=s['Q'];H=Q[6:18,6:18];g=Q[6:18,-1]
            e=np.linalg.eigvalsh(H)
            t=-np.linalg.solve(H+np.eye(12)*max(0.,-e[0]*1.1),g)
            v=np.r_[np.zeros(6),t,1.]
            ds=s['slack']@v
            print(r,extra,'minshape',s['minshape'],'tail min',e[:2],'norm',np.linalg.norm(t),'pred',v@Q@v,'slack',ds.min())
            if r in (1e-4,.001) and not extra:
                print(t.reshape(4,3)+h[i[2:]])
                print('individual lens')
                for a in range(2,6):
                    ii=slice(3*a,3*a+3)
                    print(a,np.linalg.eigvalsh(Q[ii,ii]))
if __name__=='__main__':main()
