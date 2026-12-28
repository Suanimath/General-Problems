"""Re-optimize explicitly indexed batches on the independent CPU eikonal."""
from envelope import *
import csv


def polish_selected(pool,target,preset,indices):
    file=Path('runs/'+target+'_fine.json')
    p=np.load('models/'+pool+'.npz')
    E,F=p['spec'][4:6]
    trials=[]
    for k in indices:
        j=int(np.flatnonzero(p['rows']==k)[0])
        assert p['good'][j]
        name=target+str(k)
        start='seed_'+name
        save(start,p['z'][j],p['I'][j],int(p['slot']),E,F)
        result=dict(model=name,source=pool,source_row=k,index=j,coarse=float(p['score'][j]),preset=preset)
        os.environ['SLOPED_SUPPORT']='1'
        os.environ['CAP_LIMIT']='.9991' if preset=='fine' else '.995'
        try:
            # Keep the same step caps for each candidate, including controls.
            d=fit(start,name,preset,False,[(5,6,28),(7,8,31),(8,10,26)])
            result.update(score=d['estimate'],Tmin=d['T_min'],Tmean=d['T_mean'],
                max_d=d['checks']['max_d'],clearance=d['checks']['air'],passes=True)
        except (AssertionError,ValueError,ArithmeticError,np.linalg.LinAlgError) as err:
            result.update(passes=False,reason=type(err).__name__+' '+str(err)[:96])
        trials.append(result)
        file.write_text(json.dumps(trials,indent=2,allow_nan=False)+'\n')
        print('confirmation',name,result.get('score'),result.get('Tmin'),result.get('reason',''),flush=True)


if __name__=='__main__':polish_selected(*sys.argv[1:4],list(map(int,sys.argv[4:])))
