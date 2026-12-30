"""The user's BPH5 + D-ZPK1A-25 pair. Preserve the original JSON files.
Never select an artificial glass or a different partner for this comparison.
"""
from d4_native import *
from d5_lock import lock
from d4_check import check
import d4_opt as search
a0='r3fit90172'
labels=['OHARA:BPH5','CDGM:D-ZPK1A-25']
def pair():
    z,i,s=load(a0)
    assert [names[j]for j in i]==labels and s==10
    return z,i,s
def replay():
    z,i,s=pair()
    for fname in [a0,'r3fit9082']:
        if not Path('runs/'+fname+'_checked.json').exists():check(fname)
    out='d5_bphWarm'
    if not Path('models/'+out+'.npz').exists():
        Z=np.array([z],float);I=i[None];S=np.array([s],np.int32)
        Z[:,8]=1.-2.e-9
        R,V,rec=search.route(Z,I,S,[(6,12,26,220.,.0001),(10,20,21,750.,.000001)],
                      amin=.4,eps=2.e-9,mode=0)
        Z[:,8]=1.-2.e-9
        r,g,info=trace(Z[0],i,s,16,64)
        Z[0,6]=info[21]*10.
        assert min(g)>-1.e-10 and r@r<.004843
        np.savez('models/'+out+'.npz',z=Z,I=I,s=S,meta=V,trace=rec)
    if not Path('models/d5_bphUpper.json').exists():lock(out,'d5_bphUpper','0','0.000000002')
    elif not Path('runs/d5_bphUpper_checked.json').exists():check('d5_bphUpper')
    print('BPH record',Path('runs/d5_bphUpper_checked.json').read_text()[:171],flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
