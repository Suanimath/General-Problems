"""Recheck previously untested, low quartic candidates by real ray tracing."""
from q4_beam import *
def collect(limit,*sources):
    limit=int(limit)
    taken={11:known(),10:set(),12:set()}
    for f in ['q4replay1','q4replay2','q4replay3','q4stage1p']:
        p=np.load('models/'+f+'.npz')
        for mode in np.unique(p['mode']):
            taken[int(mode)].update(map(tuple,p['I'][p['mode']==mode]))
    for src in sources:
        doc=read('runs/'+src+'.json');anchor=doc['anchor']
        mode=read('models/'+anchor+'.json')['slot']
        raw=np.load('models/'+src+'.npz')
        u=np.load('models/'+doc['source']+'.npz')
        a=np.load('models/'+anchor+'.npz')
        s=raw['score'];I=raw['I'];tab=taken[mode]
        rank=s.argsort()
        ids=[]
        for j in rank:
            code=tuple(I[j])
            if code in tab:continue
            tab.add(code);ids.append(j)
            if len(ids)>=limit:break
        if not ids:continue
        chosen=I[ids]
        U=(h[chosen]-a['x'][25:].reshape(6,3)).reshape(-1,18)
        M=U@u['M'][:23].T
        W=u['W'][:23].reshape(23,-1)
        Z=.5*(U[:,:,None]*U[:,None,:]).reshape(len(U),-1)@W.T
        x=np.tile(a['x'],(len(chosen),1));x[:,25:]=h[chosen].reshape(-1,18)
        ref=x.copy();x[:,geoid]+=(M+Z)/metric[geoid]
        label=src+'new'
        np.savez_compressed('models/'+label+'.npz',I=chosen,x=x,ref=ref,M=M,Z=Z,U=U,c=s[ids],val=s[ids],terms=terms(u,U))
        save('runs/'+label+'.json',dict(source=src,mode=mode,anchor=anchor,limit=limit,n=len(ids),minimum=s[ids[0]]))
        print(label,len(ids),float(np.sqrt(s[ids[0]])),desc(chosen[0]))
if __name__=='__main__':collect(*sys.argv[1:])
