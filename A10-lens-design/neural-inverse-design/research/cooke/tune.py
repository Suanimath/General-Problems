from develop import *
E=[Engine(devspec(i),bank()) for i in range(112)]
tar=np.array([r['ref']['phi'] for r in read('data/C09/tasks.json')])
X=np.array([start(e.spec) for e in E]);nd=np.array([e.spec.glass()[0] for e in E]);fa=((Spec().glass()[0]-1)/(nd-1))[:,[0,0,1,1,2]]
def tune(s,b):
 plans=[Plan(s,mu,rate) for mu in [.0001,.001,.003,.01,.03,.1] for rate in [.04,.14,1/3,.6]]
 vals,_=scoring(E,X,plans,b)
 stats=metrics(vals,tar)
 ix=max(range(len(plans)),key=lambda i:(stats['hit'][i],-stats['mean_log'][i]))
 j=min(range(len(plans)),key=lambda i:stats['mean_log'][i])
 print(s,b,plans[ix].mu,round(plans[ix].rate,2),stats['hit'][ix],round(stats['mean_log'][ix],2),'logbest',plans[j].mu,round(plans[j].rate,2),stats['hit'][j],round(stats['mean_log'][j],2),flush=True)
 return [dict(**asdict(p),hits=stats['hit'][i],loss=stats['mean_log'][i]) for i,p in enumerate(plans)]
if __name__=='__main__':
 folder=BASE/'data/C09/tuning'
 guard=Guard(folder)
 sch=['FFF','WWWW','Q'*9,'QQQQQWW','TTQQQQQF','T'*7+'Q'*5,'T'*2+'Q'*8,'D'*10,'D'*5+'WW','D'*3+'Q'*6,'H'*6,'H'*4+'F','H'*3+'WW','P'*5+'WW','Q'*4+'H'*2+'W','Q'*7+'W','Q'*6+'F','Q'*4+'WW','T'*9+'WW','D'*7+'W','T'*4+'Q'*6,'T'*5+'Q'*4+'W']
 for i,s in enumerate(sch):
  f=folder/(s+'.json')
  if not f.exists():save(f,tune(s,366))
  guard.tick(i+1,len(sch))
