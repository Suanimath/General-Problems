"""Transfer actual F/C ray ratios and angular momentum to new glasses."""
from far_exact import *
from far_gpu import cp,probe,groups,pace

def anchor(key):
    if ':' in key:
        key,band=key.split(':')
        with np.load('models/'+key+'_bounds.npz') as src:
            ids=src['selected'];j=ids[src['band'][ids]==int(band)]
            best=j[np.argmin(src['c'][j])]
            z,i,s=(src[item][best]for item in ('z','i','s'))
    else:z,i,s=load(key)
    assert s in (0,10)
    p=forward(np,z[None],G[i][None])[0]
    z2=inverse(np,G[i][None],p[None],f=100.+z[8])[0][0]
    assert np.max(abs(z2[:6]-z[:6]))<1.e-7
    return p,G[i],i

def transform(xp,p,ref,glass,mode):
    n=glass[:,0,2];m=glass[:,1,2]
    n0=ref[0,2];m0=ref[1,2]
    d1=(n-1.)/(glass[:,0,0]-n);d2=(m-1.)/(glass[:,1,0]-m)
    d10=(n0-1.)/(ref[0,0]-n0);d20=(m0-1.)/(ref[1,0]-m0)
    q=d1/d2;q0=d10/d20
    a0,b0,P0,D0,R0,k0=p
    a=xp.full_like(n,a0);b=xp.full_like(n,b0)
    P=xp.full_like(n,P0);D=xp.full_like(n,D0)
    R=xp.full_like(n,R0);k=xp.full_like(n,k0)
    if mode in (1,2,3):
        # d2*(1-k) and m_F*d2*(1-R) stay invariant.
        k=1.+(k0-1.)*d20/d2
        R=1.+(R0-1.)*d20*ref[1,0]/(d2*glass[:,1,0])
    if mode in (1,3):
        # The tan(incidence) generally changes. Preserve sin(incidence)
        # times glass index at the second surface of the axial stop.
        h=(n0-a0+P0)/((n0-1.)*a0)
        P=h*a*(n-1.)+a-n
        D=D0*m/m0
    if mode in (2,3):
        ratio=(1./q-1.)/(1./q0-1.)
        b=a+(b0-a0)*ratio
    if mode==2:P=P0*n/n0
    return xp.stack((a,b,P,D,R,k),1)

def run(dst,quota,specs):
    assert dst.startswith('far_')
    pairs=cp.asarray(allpairs(),dtype=cp.int32)
    G0=cp.asarray(G)
    print('GPU',cp.cuda.runtime.getDeviceProperties(0)['name'],'catalogue',len(pairs))
    selected=[];summaries=[];clock=time.monotonic()
    for num,spec in enumerate(specs):
        label,mode=spec.split(',');mode=int(mode);p,ref,I=anchor(label)
        rows=[];accepted=0;valid=0
        for j in range(0,len(pairs),32768):
            pace(cp)
            i=pairs[j:j+32768]
            glass=G0[i];coord=transform(cp,p,ref,glass,mode)
            z,s,h,ok=inverse(cp,glass,coord)
            ix=cp.flatnonzero(ok);accepted+=len(ix)
            if not len(ix):continue
            z,i,s,h=z[ix],i[ix],s[ix],h[ix]
            pace(cp)
            z,y=probe(z,i,s)
            ix=cp.flatnonzero(cp.isfinite(y)&(y<250.))
            valid+=len(ix)
            if not len(ix):continue
            ix=ix[cp.argsort(y[ix])[:quota]]
            rows.append(cp.column_stack((z[ix],i[ix],s[ix],h[ix],y[ix],groups(h[ix],z[ix]))))
        if not rows:
            print(label,mode,'no hits',flush=True)
            continue
        X=cp.vstack(rows)
        y=X[cp.argsort(X[:,24])[:quota]].get()
        summary=dict(anchor=label,mode=mode,coordinates=p.tolist(),count=len(pairs),accepted=accepted,
                 valid=valid,saved=len(y),raw_best_um=float(y[0,24]),best=[names[k]for k in y[0,9:11].astype(int)],
                 elapsed=time.monotonic()-clock)
        print('anchor',label,mode,'admitted',accepted,'trace',valid,'best',summary['raw_best_um'],
              summary['best'],'elapsed',round(summary['elapsed'],2),flush=True)
        summaries.append(summary)
        selected.append(np.column_stack((y,np.full(len(y),num))))
    a=np.vstack(selected)
    order=np.argsort(a[:,24]);a=a[order]
    # Preserve the best initial point in each material / geometry band.
    key=np.column_stack((a[:,9:12],a[:,25],np.rint(a[:,3]*.33),np.rint(a[:,5]*.5)))
    retain=np.sort(np.unique(key,axis=0,return_index=True)[1])
    a=a[retain]
    np.savez('models/'+dst+'.npz',z=a[:,:9],i=a[:,9:11].astype(np.int32),s=a[:,11].astype(np.int32),
             shape=a[:,12:24],c=a[:,24],band=a[:,25].astype(int),style=a[:,26].astype(int))
    Path('runs/'+dst+'_scan.json').write_text(json.dumps(dict(n=len(a),anchors=summaries),indent=2)+'\n')
    print('retained',len(a),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),sys.argv[3:])
