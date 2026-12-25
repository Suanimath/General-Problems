from tune import *
from paths import extended
E=[Engine(e.spec,extended()) for e in E]
seq=['TTTTTQQQQQ','TTTTTTQQQQ','TTTTTTQQQQQ','TTTTTTTQQQQ','TTTTTTTQQQ','TTTTTTTQQQQQ','TTTTQQQQQ','TTTTTHHHH','TTTTTZZZZ','TTTTTTZZZZ','TTTTTTQQQZ']
plans=[Plan(s,mu,rate) for s in seq for mu,rate in ((.03,1/3),(.01,.6))]
v,u=scoring(E,X,plans,366)
stats=metrics(v,tar)
for i,p in enumerate(plans):print(p.path,p.mu,stats['hit'][i],round(stats['mean_log'][i],3),round(u[:,i,0].mean(),2),round(u[:,i,1].mean(),2))
