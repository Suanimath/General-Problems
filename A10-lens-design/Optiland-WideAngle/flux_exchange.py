"""Constrained four-position material exchange with a bulk-transmission proxy.

The predicted loss only ranks new seeds. Actual scores require physical
re-optimization and a new evaluation with the unmodified challenge program.
"""
from profile_catalog import *
from itertools import product
import screen

abs_table = json.loads(Path('runs/bulk_power.json').read_text())['known']
screen.absorb.update(abs_table)
indices = np.array([j for j in ok if names[j] in abs_table], dtype=int)
alpha = np.array([abs_table.get(n,[np.inf]*3) for n in names])
parent = json.load(open('models/ring3.json'))
thickness = np.array(parent['physical'])[16:32:2]
biases = np.array([0., .00012, .0012])
catalogues = [(0,1,5,7), (1,3,5,7), (1,2,5,6), (2,3,5,7), (0,1,2,7)]


def profile(lam, jacobian='flux_jac'):
    # Eliminate geometry exactly under the linearized active set. The final
    # augmented coordinate multiplies one, so the profile is affine in glass.
    with np.load('models/'+jacobian+'.npz') as p:
        x, idx, r, J, g, GJ = [p[k] for k in ('x','I','r','rj','g','gj')]
    active = np.flatnonzero(g < 2.e-7)
    assert len(active) == (11 if jacobian=='flux_jac' else 10)
    A = J[:,:33]/np.sqrt(8.)
    B = np.column_stack([J[:,35:],r])/np.sqrt(8.)
    C = GJ[active,:33]
    D = np.column_stack([GJ[active,35:],g[active]])
    scale = np.linalg.norm(C,axis=1)
    C /= scale[:,None]
    D /= scale[:,None]
    # Fix the scale freedom without constraining physical surface powers.
    C = np.vstack((C,np.eye(33)[np.argmax(abs(x[:16]))]))
    D = np.vstack((D,np.zeros((1,25))))
    rank = np.linalg.matrix_rank(C)
    assert rank == len(C)
    T = np.linalg.lstsq(C,-D,rcond=None)[0]
    N = np.linalg.qr(C.T,mode='complete')[0][:,rank:]
    R = np.diag(np.r_[np.ones(16),np.full(16,.27),1.])*lam
    A = np.vstack([A,R])
    B = np.vstack([B,np.zeros((33,25))])
    T += N @ np.linalg.lstsq(A@N,-(A@T+B),rcond=None)[0]
    assert np.max(abs(C@T+D)) < 3e-9
    Q = np.linalg.qr(np.vstack((A@T+B,np.diag([lam*.42]*24+[0.]))),mode='r')
    print('lambda',lam,'base estimate',Q[:,-1]@Q[:,-1],'tangent defect',np.max(abs(C@T+D)))
    return x,idx,T,Q


def shortlist(i,Q,k):
    # Account for both the local cost and spectral proximity, retaining
    # glasses whose optical depth differs despite very similar dispersion.
    menus, response, opacity = [], [], []
    for j in range(8):
        v = (coords - coords[i[j]]) @ Q[:,3*j:3*j+3].T
        o = thickness[j] * (alpha[:,0] - alpha[i[j],0])
        c = np.sum((v+Q[:,-1])**2,axis=1)
        pool = [i[j]]
        dist = np.linalg.norm(coords[indices]-coords[i[j]],axis=1)
        options = [indices[np.argsort(dist)]]
        for b in biases:
            options.append(indices[np.argsort(c[indices]+b*o[indices])])
        for ranks in zip(*options):
            for g in ranks:
                if g not in pool:
                    pool.append(g)
                    if len(pool)==k: break
            if len(pool)==k: break
        assert len(pool) == k
        menus.append(np.array(pool))
        response.append(v[pool])
        opacity.append(o[pool])
    return np.stack(menus),np.stack(response),np.stack(opacity)


def exchange(i,Q,k):
    menus,V,op = shortlist(i,Q,k)
    X,Y = np.indices((k,k)).reshape(2,-1)
    Xg,Yg = cp.asarray(X),cp.asarray(Y)
    vg,og = cp.asarray(V),cp.asarray(op)
    for a,b,c,d in catalogues:
        A = vg[a,Xg]+vg[b,Yg]+cp.asarray(Q[:,-1])
        B = vg[c,Xg]+vg[d,Yg]
        L = og[a,Xg]+og[b,Yg]
        H = og[c,Xg]+og[d,Yg]
        norm = cp.sum(B**2,axis=1)
        winners, costs = [], []
        for start in range(0,k*k,384):
            pace(cp)
            end = min(start+384,k*k)
            l = A[start:end]
            raw = cp.sum(l*l,axis=1)[:,None]+norm+2*l@B.T
            opacity = L[start:end,None]+H
            w,cost = [], []
            for beta in biases:
                vals = raw + beta*opacity
                col = cp.argmin(vals,axis=1)
                w.append(col)
                cost.append(vals[cp.arange(len(col)),col])
            winners.append(cp.stack(w))
            costs.append(cp.stack(cost))
        cols = cp.concatenate(winners,axis=1).get()
        values = cp.concatenate(costs,axis=1).get()
        for choice,weight in enumerate(biases):
            ix = np.argsort(values[choice])
            jj = cols[choice,ix]
            alternatives = np.tile(i,(len(ix),1))
            for pos,entries in [(a,X[ix]),(b,Y[ix]),(c,X[jj]),(d,Y[jj])]:
                alternatives[:,pos] = menus[pos,entries]
            if choice == 0:
                diff = (coords[alternatives]-coords[i]).reshape(-1,24)
                direct = np.sum((diff@Q[:,:24].T+Q[:,-1])**2,axis=1)
                assert np.max(abs(direct-values[choice,ix])) < 3.e-10
            yield alternatives,weight,values[choice,ix]


def generate(tag,k,keep):
    unique = set()
    all_z, all_i = [], []
    dtype = cp.cuda.runtime.getDeviceProperties(0)['name']
    print('device',dtype,'FP64',len(indices),'eligible for absorption trial')
    for lam in (4.e-5,2.4e-4):
        x,i,T,Q = profile(lam)
        for options,weight,value in exchange(i,Q,k):
            added = 0
            for cand,estimate in zip(options,value):
                key = tuple(cand)
                if key in unique: continue
                step = T @ np.r_[(coords[cand]-coords[i]).ravel(),1.]
                if np.max(abs(step)) > 6.: continue
                scale = min(.98,1.75/max(.01,np.max(abs(step))))
                z = transfer(x[:33]+step*scale,np.full((8,3),1.65),G[cand])
                all_i.append(cand)
                all_z.append(z)
                unique.add(key)
                added += 1
                if added >= keep: break
            print('weight',weight,'best local',value[0],'new starts',added)
    Z, I = np.stack(all_z),np.stack(all_i)
    print('quadratic comparisons',2*len(catalogues)*k**4,'unique starts',len(I))
    np.savez('models/'+tag+'_starts.npz',z=Z,I=I)
    search.stage(Z,I,tag,[(1,.02,33,3),(1,.09,29,3)],430)


def rerank(tag,n=128):
    # Re-rank the final shortlist at the physical wavelength-dependent attenuation.
    with np.load('models/'+tag+'.npz') as p:
        Z,I = p['z'],p['I']
        slot,E,F = int(p['slot']),float(p['efl']),float(p['fno'])
    step = min(12,max(1,180000//(n*n)))
    loss = []
    for j in range(0,len(Z),step):
        s,m = screen.measure(Z[j:j+step],I[j:j+step],slot,E,F,n)
        loss.extend(s.tolist())
    depth = (alpha[I,0] * np.stack([physical(z,i,slot,E,F)[16:32:2] for z,i in zip(Z,I)])).sum(1)
    table = sorted((v,k,float(np.exp(-t))) for k,(v,t) in enumerate(zip(loss,depth)) if np.isfinite(v))
    results = []
    for k in sorted(range(len(table)),key=lambda k:table[k][0]):
        if not results or table[k][2]>results[-1][2]:
            results.append(table[k])
    fname = 'runs/'+tag+'_loss_power_'+str(n)+'.json'
    Path(fname).write_text(json.dumps(dict(fields=[0,10,20,30],grid=n,
        columns=['score_estimate','candidate_index','axial_F_ray_bulk_intensity'],
        rows=table,front=results),indent=2,allow_nan=False)+'\n')
    print('non-dominated shortlist',results)
    for r,(v,k,t) in enumerate(results):
        save(tag+'_p'+str(r),Z[k],I[k],slot,E,F,screen_score=v,axial_F=t)
        print(r,k,v,t,' '.join(names[j] for j in I[k]))


if __name__ == '__main__':
    if sys.argv[1]=='run': generate(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    rerank(sys.argv[2])

