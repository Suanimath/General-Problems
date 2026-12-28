from q4_core import *
from scipy.spatial import cKDTree
def audit():
    x0,I,d=baseline()
    print('baseline')
    for i in I:print(names[i],h[i])
    o=np.load('models/hullroot.npz');x=o['x'];c=o['c'];p=o['I']
    tree=cKDTree(h[catalogue])
    print('hull')
    for j in np.r_[c.argsort()[:9],np.where((p[:,:2]==I[:2]).all(1))[0]]:
        print('front',j,[names[v]for v in p[j,:2]],round(float(c[j]),6))
        tail=x[j,31:].reshape(4,3); dist,idx=tree.query(tail,k=3)
        print('tail',tail.round(5))
        print('diff',((tail-h[catalogue[idx[:,0]]])).round(5))
        print('near',[[names[v]for v in row] for row in catalogue[idx]])
    print('history')
    seen={}
    for path in Path('models').glob('*.npz'):
        if path.stem.startswith('q4'):continue
        try:
            a=np.load(path)
            if 'I'not in a or 'z' not in a or 'c'not in a or a['c'].ndim!=1:continue
            for i,score in zip(a['I'],a['c']):
                if not .14<score<.215 or len(i)!=6 or i[0]<0:continue
                fr=tuple(i[:2]);rc=seen.get(fr,(1.,))
                if score<rc[0]:seen[fr]=(score,path.stem,desc(i))
        except Exception:continue
    for v in sorted(seen.values())[:18]:print(v)
if __name__=='__main__':audit()
