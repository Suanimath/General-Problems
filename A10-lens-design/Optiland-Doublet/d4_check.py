"""Strict trace -> reconstruction -> release CLI -> Cartesian independent trace."""
from d4_opt import *
from audit import audit
from verify import write_lens
from scipy.optimize import minimize_scalar
from hashlib import sha256
import runpy,tempfile

def prepare(src,dst,row='0'):
    a=np.load('models/'+src+'.npz')
    j=int(row)
    x=a['z'][j].copy();i=a['I'][j];s=int(a['s'][j])
    r,g,info=trace(x,i,s,16,64,full=True)
    x[6]=info[21]*10.
    nominal=measure(x,i,s,5,0.)
    print('prepare',dst,r@r,min(g),info[16],(nominal[0]/20.)**2,nominal[1],flush=True)
    assert min(g)>=-1.e-11 and info[19]>=-1.e-13 and info[18]>0.
    path=Path('models/'+dst+'.json')
    assert not path.exists() and dst.startswith('d4')
    save(dst,x,i,s,5,0.)
    write_lens(dst,Path('models/'+dst+'.optiland.json'))
    check(dst)
def check(key):
    src=Path('models/'+key+'.optiland.json')
    target=Path('models/'+key+'.report.json')
    cli=Path(os.environ['RELEASE']).resolve()/'challenge_evaluator.py'
    with tempfile.TemporaryDirectory()as folder:
        f=Path(folder)/'report.json'
        r=subprocess.run([sys.executable,str(cli),str(src.resolve()),'--challenge','doublet','--output',str(f)],
                       cwd=folder,stdout=subprocess.PIPE)
        if not f.exists():print(r.stdout[-360:]);r.check_returncode()
        data=f.read_bytes()
        report=json.loads(data)
    print('real',key,report['eligible'],report['status'],report.get('score'),report.get('violations'),flush=True)
    if target.exists():assert report==json.loads(target.read_bytes())
    else:target.write_bytes(data)
    if not report['eligible']:return
    assert r.returncode==0 and report['official'] and not report['violations']
    compare=runpy.run_path('../Optiland-Results/verify.py')['compare']
    locked,rays,checksum=compare('doublet',src.read_bytes(),data)
    if not Path('runs/independent_'+key+'.json').exists():audit(key)
    s=System(report)
    out=dict(key=key,official_cli=locked,rays=rays,sha256=checksum,release_sha256=sha256(cli.read_bytes()).hexdigest(),
        equal_record=True,epd=s.epd,efl=s.efl,axial_FC=abs(s.focus[0]-s.focus[2]),independent={})

    for n,m in [(16,64),(32,128)]:
        rows=[s.field(a,n,m,True)for a in angles]
        v=score(rows)
        out['independent'][str(n)]=dict(score=v,delta=v-locked,rows=rows)
        print(key,n,v,'delta',v-locked,flush=True)
        assert abs(v-locked)<2.e-10 and min(q['min_travel_mm']for q in rows)>-1.e-10
    def err(t):
        chief=s.trace(t,1,np.zeros((2,1)))[0]
        return abs(chief[1,0]/(s.efl*np.tan(np.deg2rad(t)))-1.) if t else 0.
    ts=np.linspace(0.,3.,1501);v=np.array([err(t) for t in ts])
    peak=v.argmax()
    lo,hi=ts[max(0,peak-1)],ts[min(len(v)-1,peak+1)]
    z=minimize_scalar(lambda a:-err(a),bounds=(lo,hi),method='bounded')
    out['distortion']=dict(grid=1501,peak_angle_deg=ts[peak] if v.max()>=-z.fun else z.x,peak_absolute_pct=100.*max(v.max(),-z.fun))
    print(key,out['distortion'],flush=True)
    assert out['distortion']['peak_absolute_pct']<=.5 and abs(s.epd-12.5)<1.e-8
    Path('runs/'+key+'_checked.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='check':
        for k in sys.argv[2:]:check(k)
    else:prepare(*sys.argv[1:])

