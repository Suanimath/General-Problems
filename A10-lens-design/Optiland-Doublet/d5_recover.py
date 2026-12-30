"""Reissue only seeds with a hit on the saved shortlist of a stopped search.
Preserve the earlier ledger. Source indices address the original proposal file.
"""
from d5_fit import *
def recover(tag,dst,src,level='1',quota='5'):
    a=np.load('models/'+src+'.npz')
    b=np.load('runs/'+tag+'_ledger.npz')['level'+level]
    k=selector(b[:,2],np.ones(len(b),bool),b[:,1],int(quota))
    j=b[k,0].astype(int)
    assert not Path('models/'+dst+'.npz').exists()
    np.savez('models/'+dst+'.npz',z=a['z'][j],I=a['I'][j],s=a['s'][j],H=a['H'][j],R=a['R'][j],group=b[k,1].astype(int),src_idx=j,pre=b[k,2])
    print('shortlist',len(j),min(b[k,2]),flush=True)
def match(src,tag,level='1'):
    a=np.load('models/'+src+'.npz')
    b=np.load('runs/'+tag+'_ledger.npz')['level'+level]
    k=b[:,0].astype(int)
    y=a['pre'][k]
    q=dict(tag=tag,source=src,level=int(level),scores=len(y),max_error=float(np.max(abs(y-b[:,2]))),median_error=float(np.median(abs(y-b[:,2]))),fraction_equal=float(np.mean(y==b[:,2])))
    print(q)
    Path('runs/'+tag+'_repeat.json').write_text(json.dumps(q,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
