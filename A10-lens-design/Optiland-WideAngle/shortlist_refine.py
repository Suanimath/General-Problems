"""Rerun selected raw candidate numbers with identical caps and sampling."""
from refine_flux import refine, Path, sys, np, json, save
from edge_fit import solve


def refine_indices(pool, stamp, indices, edge):
    destination = Path('runs/flux_refined_'+stamp+'.json')
    with np.load('models/'+pool+'.npz') as p:
        z,i = p['z'],p['I']
        results=[]
        for k in indices:
            if stamp=='front':
                src,tag='pairflux'+str(k),'mix'+str(k)
            else:
                src,tag=stamp+'_seed'+str(k),stamp+str(k)
            save(src,z[k],i[k],int(p['slot']),float(p['efl']),float(p['fno']))
            q=refine(src,tag)
            if edge:
                q['edge']=solve(tag,'edge'+tag,23.52015,3.80005)
            results.append(q)
            destination.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
            print('summary',tag,q['score_estimate'],q['min_mean_bulk'],q.get('edge',{}).get('score_estimate'),flush=True)


if __name__=='__main__':
    refine_indices(sys.argv[1],sys.argv[2],list(map(int,sys.argv[4:])),bool(int(sys.argv[3])))
