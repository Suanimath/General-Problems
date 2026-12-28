from optimize import *
from precheck import precheck
for label in sys.argv[1:]:
 p=json.load(open('models/'+label+'.json'));z,i=load(label)
 f=Task(i,p['slot'],atten=False);x=np.r_[z,p['efl'],p['fno']]
 r,c,M=f.evaluate(x,5,6)
 print(label,'pred',np.mean((1-M.v)**2),'min',c.v.min(),c.v.argmin(),c.v[c.v<0])
 print({k:float(v)for k,v in precheck(get(label,False)).items()})
