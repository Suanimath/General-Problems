"""Matched-index factorial controls for the single-gray plus green design.

No optimization is done in this file. All other glasses, apertures and
geometry remain exactly fixed; the official JSON is read but never modified.
"""
from x4wave import *
from itertools import product
from optical import beam

def panel(src,N=256):
    z,I=load(src)
    p=json.load(open('models/'+src+'.json'))
    reference=json.load(open('models/'+src+'.report.json'))
    assert reference['official'] and reference['eligible']
    assert names[I[2]]=='MISC:Rubin-grey' and names[I[7]]=='MISC:Rubin-green'
    lookup={name:names.index('MISC:Rubin-'+name) for name in ('clear','grey','green','lowiron','bronze')}
    assert all(np.array_equal(G[j],G[grey])for j in lookup.values())
    nominal=optical(z,I,p['slot'],p['efl'],p['fno'])
    rays=np.array([[0.,0.],[0.,1.],[0.,-1.],[1.,0.],[0.,-.67],[.5,.5]])
    rows=[]
    for a,b in product(('clear','grey'),('lowiron','clear','green','bronze','grey')):
        alt=I.copy();alt[2]=lookup[a];alt[7]=lookup[b]
        sample=optical(z,alt,p['slot'],p['efl'],p['fno'])
        assert np.array_equal(nominal[0][:,:5],sample[0][:,:5])
        for field in (0.,10.,20.,30.):
            for w in range(3):
                before=beam(*nominal,field,w,rays);after=beam(*sample,field,w,rays)
                assert np.array_equal(before[:,:5],after[:,:5])
        case=mtf(sample,N)
        scores=case['score'][0]
        T=np.asarray(case['absorption_only_transmission'])
        entry=dict(front=a,back=b,score=scores,average=float(T.mean()),minimum=float(T.min()),T=T.tolist(),by_color_min=np.min(T,axis=0).tolist())
        if (a,b)==('grey','green')and N==256:assert abs(reference['score']-scores)<1.e-10
        rows.append(entry)
        print(a,b,scores,entry['minimum'],flush=True)
    vals={(r['front'],r['back']):r['score'] for r in rows}
    y00,y01,y10,y11=[vals[a,b]for a,b in product(('clear','grey'),('clear','green'))]
    interaction=y11-y10-y01+y00
    result=dict(N=N,official=reference['score'],src=src,six_ray_match=True,slots=[3,8],states=rows,
                grey_effect=y10-y00,green_effect=y01-y00,cross_effect=interaction,
                caution='Only grey + green is scored by the official CLI. All alternatives are fixed-geometry optical controls.')
    Path('runs/'+src+'_factorial.json').write_text(json.dumps(result,indent=1)+'\n')
    print(src,'interaction',interaction)
if __name__=='__main__':panel(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 256)

