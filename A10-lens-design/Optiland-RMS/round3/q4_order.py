from q4_ball import *
def run(anchors,rm='0.67',rz='1.9',rms='.169',keep='6'):
    for tag in anchors.split(','):
        a=dict(np.load('models/'+tag+'.npz'))
        s=setup(a)
        if s is None:continue
        rc=[]
        for perm in '012534 012453 012345 013425 014325 015432 012435 021543 021345 023145 025134 125034 123405 213045 210534 215043 231045 234015 240315 245031 250431 251043 310425 321045 340215 345102 432015 453210 521043'.split():
            order=list(map(int,perm))
            I,p,doc=search6(a,s,order,float(rm),float(rz),float(rms),maxwork=50000000)
            if doc['complete']:
                fac=1.
            else:
                fac=1+1e4/max(1,doc['counts'][0][2])
            rows=np.asarray(doc['counts'])
            rc.append((doc['elapsed']*fac,int(rows[:,1].sum()),int(rows[:,0].sum()),perm,doc['elapsed'],doc['leaves'],doc['complete']))
        print(tag,rm,rz,rms,flush=True)
        for row in sorted(rc)[:int(keep)]:print(row)
if __name__=='__main__':run(*sys.argv[1:])
