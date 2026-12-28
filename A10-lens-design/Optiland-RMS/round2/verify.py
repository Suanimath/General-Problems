"""Check the judge report and compare to our own independent pupil integration."""
from solve import *
label=sys.argv[1]
report=json.load(open(label+'.report.json'))
assert report['eligible'] and report['official'] and not report['violations']
official=np.array([r['rms_mm']*1000 for r in report['field_metrics']])
assert np.isclose(np.mean((official/25)**2),report['score'],rtol=1e-10,atol=0.)
z,I=load(label)
y,a=ev(z,G[I],3)
proxy=np.linalg.norm(y[:-41].reshape(5,-1)[:,:-1],axis=1)*np.sqrt(5)*1000
print(label,report['score'],25*np.sqrt(report['score']))
print('field_deg judge_um proxy_um')
for i,v,w in zip([0,7,10,12,14],official,proxy):print(i,round(v,8),round(w,8))
for row in report['constraints']: print(row['name'],row['value'])
