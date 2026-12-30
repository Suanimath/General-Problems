"""Check for clipping between the verification fields and rim samples."""
from w6audit import Engine,prescription,pulse,cp,retrieve,ident
from pathlib import Path
import argparse,hashlib,json,time
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    tick=time.monotonic()
    mod=cp.RawModule(code=Path('w6audit.cu').read_text()+'\n'+Path('w6clear.cu').read_text(),
            options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true','--Ofast-compile=mid'))
    def K(f,n,th,*data):
        mod.get_function(f)((n,),(th,),tuple(cp.int32(i) if type(i)==int else i for i in data))
    engine=Engine()
    doc=dict(inputs=a.lenses,device=ident(),steps=a.steps,official=False,rows=[],
      fields='surface colour field_deg pupil_deg normalized_radius height_mm clear_mm margin_mm improvement_vs_seed_mm improvement_vs_dense_mm',
      summary='min_nonstop_margin_mm surface max_increment_mm max_missed_by_search_mm',
      count='ray_calls failure_count')
    for name in a.lenses:
        payload=Path(name).read_bytes()
        provenance={}
        p,glasses,m,frame=prescription(json.loads(payload),provenance)
        engine.geometry(p,True)
        d=engine.store
        n=3*m*32;grid=cp.empty((n,4))
        count=cp.zeros(2,cp.int32);report=cp.empty((m,10));status=cp.zeros(4)
        for i in range(0,96,8):
            K('clearGrid',8,128,d,i,grid,count);pulse()
        local=grid.copy()
        for i in range(0,n,128):
            K('clearOpt',2,64,d,i,n,a.steps,local,count);pulse()
        K('clearFace',1,1,d,grid,local,report,status)
        pulse(force=True)
        row=dict(source=name,lens_sha256=hashlib.sha256(payload).hexdigest(),
              catalog_sha256=provenance,stats=retrieve(status),counts=count.get().tolist(),
              faces=report.get().tolist(),accepted=bool(((count[1]==0)&(status[0]>0.)&(status[3]<1.e-6)).item()))
        print('clear',name,row['stats'],row['counts'],row['accepted'],flush=True)
        doc['rows'].append(row)
    doc['seconds']=time.monotonic()-tick
    with open(a.out,'x') as f:json.dump(doc,f,indent=1,allow_nan=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('lenses',nargs='+')
    p.add_argument('--steps',type=int,default=46)
    p.add_argument('--out',required=True)
    main(p.parse_args())

