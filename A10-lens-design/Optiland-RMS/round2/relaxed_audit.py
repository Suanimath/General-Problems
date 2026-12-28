from solve import *
p=np.load('models/'+sys.argv[1]+'c.npz')
Z=p['x']
d=Z[:,25::3]
nd=20/d
omega=Z[:,26::3]/50;par=Z[:,27::3]/1350
Gx=np.stack((nd+(nd-1)*(par+.7*omega),nd,nd+(nd-1)*(par-.3*omega)),axis=-1)
Z[:,:12]*=np.repeat(.65/(nd-1),2,axis=1);Z[:,12:23:2]*=nd/1.65
cnt=0
for j in p['c'].argsort()[:60]:
 z=Z[j,:25];g=Gx[j]
 y,a=ev(z,g,3)
 if cnt<3:
  print(j,p['c'][j],np.linalg.norm(y[:-41])*1e3,np.linalg.norm(y[-41:])*1e3, np.round(a[:12]*100,2),np.round(a[12:24],2))
  print('nd V P',np.round(nd[j],3),np.round(1/omega[j],1),np.round(.3-par[j]/omega[j],4))
  cnt+=1
