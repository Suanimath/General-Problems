"""Independent 256-grid diagnostic of the intermediate tangential MTF dip."""
from precheck import *

def probe(key):
    fields=np.arange(25.,29.51,.25)
    a=get(key);d=mtf(a,256,fields=fields)
    rows=np.array(d['mtf'])[:,:,0]
    j=np.argmin(rows[:,0])
    name='runs/'+key+'_shoulder'
    np.savetxt(name+'.csv',np.column_stack([fields,rows]),delimiter=',',fmt='%.12g',header='angle_deg,tangential,sagittal',comments='')
    out=precheck(a,np.arange(0.,30.001,.125),128)
    info=dict(minimum_tangential=float(rows[j,0]),angle_deg=float(fields[j]),
              numerical_checks={k:float(v) for k,v in out.items()})
    print(key,info)
    Path(name+'.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':
    for label in sys.argv[1:]:probe(label)
