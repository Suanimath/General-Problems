"""Track the spacing frontier while re-ranking multiple glass combinations."""
from tight import *
def set_gap(gap,guard,cement=False,fnum=4.078):
 s=Path('adjoint.cu').read_text().replace('1.006+.015','1.00122+.0003')
 s=s.replace('10.006:i%2?.001:2.002',f'{10+guard}:i%2?{gap}:{2+guard}').replace('i%2?.01:1.015',f'i%2?{gap}:{1+guard}')
 s=s.replace('-.975','-.992').replace('gap]+.01','gap]+.00005').replace('ttl-79.99',f'ttl-{80-2*guard}').replace('-.498','-.4999')
 p=s.index('  y[3*i]=')
 s=s[:p]+s[p:].replace('fmax(0.,','(')
 if cement:
  # A high-index intermediate layer of zero thickness avoids the fictitious air TIR.
  s=s.replace('return (i&1)?n:1./n;', 'if(i==7)return n/1.6; if(i==8)return 1.6/n; return (i&1)?n:1./n;')
  s=s.replace('((i&1)?1.:-tau*tau);','((i&1)?1.:-tau*tau)/((i==7||i==8)?1.6:1.);')
  assert 'n/1.6' in s and 'i==8)?1.6' in s
  s=s.replace('double c=.01*(z[i]+(k==i+1?2e-7:0.));','int u=(i==8?7:i); double c=.01*(z[u]+(k==u+1?2e-7:0.));')
  s=s.replace('double d=i==11?0:z[i+12]', 'double d=(i==11||i==7)?0:z[i+12]')
  s=s.replace(' for(int i=0;i<12;i++){\n  double d=s[12+i];ttl+=d;', ' r[6]=r[7]=r[8]=r[9]=fmax(r[7],r[8]);\n for(int i=0;i<12;i++){\n  double d=s[12+i];ttl+=d;')
  s=s.replace(' double frac=s[43];\n y[36]', ' y[21]=y[22]=0.;\n double frac=s[43];\n y[36]')
  s=s.replace('double p=c*(n-1)*(i%2?-1:1);','if(i==8)c=s[7]; double p=c*(n-1)*(i%2?-1:1);')
  assert 'if(i==8)c=s[7];' in s
  assert 'y[21]=y[22]=0.' in s and 'r[9]=fmax' in s and 'i==8?7:i' in s and 'i==11||i==7' in s
 adj.mod=cp.RawModule(code=s,options=('--std=c++17',))
 adj.efl=49.5+guard;adj.fnum=fnum
def run():
 files=['psk','apr.npz','lat11.npz','front.npz','recall11.npz','tq11.npz','full.npz','a3f.npz','tpriced.npz','tfixed.npz']
 z,i=shortlist(files,1100)
 print('count',len(z))
 for n in [5,15,50,100]:
  guard=.01;gap=.001*n
  set_gap(gap,guard)
  z=tune(z,i,[(4,.012,40,2),(6,.115,60,2),(7,1.,60,3)])
  y=optical(cp.asarray(z),cp.asarray(G[i]),13,False,1.,1.,4)[:,0]
  score=cp.sqrt(merit(y,.9)).get()*1000
  print('spacing',n,score[0],np.nanmin(score))
  np.savez('models/space%d.npz'%n,z=z,I=i,c=score)
  for rank,j in enumerate(np.argsort(score)[:3]):
   cfg=dict(gap=gap,reserve=guard,cement=False,fno=4.078,slot=MODE,efl=49.51,ids=[names[a]for a in i[j]],z=z[j].tolist(),proxy_um=score[j],grid=13)
   print(n,j,score[j],cfg['ids'])
   json.dump(cfg,open('models/space%d_%d.json'%(n,rank),'w'))
if __name__=='__main__':run()
