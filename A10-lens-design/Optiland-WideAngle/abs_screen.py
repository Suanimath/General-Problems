"""Nonlinear equal-cap control for the absorption-aware exchange."""
from abs_pairs import *
import gpu,search,screen
screen.absorb.update(known)


def run(src):
    tag='abs_'+src
    data=np.load('models/'+tag+'_starts.npz')
    z,I=data['z'],data['I']
    E,F,slot=float(data['efl']),float(data['fno']),int(data['slot'])
    assert slot==MODE==4
    gpu.efl,gpu.fnum=E,F
    print('start',src,len(I),E,F,'GPU',cp.cuda.runtime.getDeviceProperties(0)['name'],z.dtype,flush=True)
    rows=[]
    for a in range(0,len(I),220):
        j=I[a:a+220]
        init=search.tune(z[a:a+220],j,[(1,.017,29,3),(1,.08,28,3)],False)
        pre=search.rank(init,j,2,.075,4)
        zz=search.tune(init,j,[(2,.1,68,3),(3,.86,63,4)],False)
        post=search.rank(zz,j)
        pupil=[]
        for b in range(0,len(zz),9):
            pupil.extend(screen.measure(zz[b:b+9],j[b:b+9],slot,E,F,128)[0].tolist())
        rows.append((zz,pre,post,np.array(pupil)))
        print(a,'batch',len(j),'finite',np.isfinite(pupil).sum(),flush=True)
    Z,pre,post,pupil=[np.concatenate(g)for g in zip(*rows)]
    valid=np.isfinite(pupil)&np.isfinite(post)&np.isfinite(pre)
    depth=np.array([alpha[g,0]@physical(v,g,slot,E,F)[16:32:2]for v,g in zip(Z,I)])
    chosen=np.flatnonzero(valid&(post<1.05*post[-1]))
    order=chosen[np.argsort(pupil[chosen])]
    assert len(I)-1 in order
    with open('runs/'+tag+'_screen.csv','w',newline='')as h:
        w=csv.writer(h)
        w.writerow(['index','estimated','pre','post','pupil128','blue_axial_depth','ranked','glasses'])
        for l in range(len(I)):
            w.writerow([l,data['estimate'][l],pre[l],post[l],pupil[l],depth[l],int(l in order),' + '.join(names[k]for k in I[l])])
    np.savez('models/'+tag+'_screen.npz',I=I,z=Z,slot=slot,efl=E,fno=F,screen=pupil,pre=pre,post=post,depth=depth,order=order)
    for cutoff in [-1.,.84,.90,.94]:
        top=[int(k)for k in order if np.exp(-depth[k])>=cutoff]
        print('optical comparison',src,cutoff,'of',len(top),[(k,round(pupil[k],10))for k in top[:4]])
    print('control',len(I)-1,pupil[-1],post[-1],int(np.flatnonzero(order==len(I)-1)[0])+1,flush=True)


if __name__=='__main__':
    for label in sys.argv[1:]:run(label)
