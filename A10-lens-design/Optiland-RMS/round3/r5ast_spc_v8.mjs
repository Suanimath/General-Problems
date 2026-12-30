// Independent, CPU-only small-sample check of null-pair power and thickness variations.
// Invoke in a clean JS engine with runSPC(input, { action:'check' }). No I/O, clocks or GPU APIs.
// input = {glass:glass.json, catalog:runs/q4_catalog.json, excluded:excluded.json,
//          source:runs/r5ast_spc7A.json, phase:runs/r5ast_spc7phase.json}.
function runSPC(input, op) {
"use strict"
op=op||{}
const mixed=op.action==="inverse"||op.action==="fit"||op.action==="linear"
const {sqrt,abs,min,max,sin,cos,tan,PI}=Math
const glass={...input.glass,...input.catalog.new}, names=Object.keys(glass), G=Object.values(glass)
const excluded=new Set(Array.isArray(input.excluded)?input.excluded:Object.keys(input.excluded)), seen=new Map()
G.forEach((g,i)=>{const key=g.join("/"); if(!excluded.has(names[i])&&!seen.has(key)) seen.set(key,i)})
const cat=Array.from(seen.values()).sort((i,j)=>G[i][0]-G[j][0]||G[i][1]-G[j][1]||G[i][2]-G[j][2])
const assert=(x,m)=>{if(!x) throw Error(m)}
assert(cat.length===1501,"catalogue")
const a={...input.source.trials[0].anchor}, {z,face}=a.q, ids=a.q.ids.slice()
if(op.origin){
  const {geometry,active,mu}=op.origin
  assert(geometry.c.length===12&&geometry.stop===face&&active.length===mu.length,"interior anchor")
  a.ac=active;a.mu=mu
  for(let k=0;k<6;k++){
    const t=geometry.N[2*k+1]
    if(t.some((v,j)=>v!==G[ids[k]][j])){
      const known=G.findIndex(g=>g.every((r,h)=>r===t[h]))
      if(known>=0)ids[k]=known
      else {ids[k]=G.length;G.push(t);names.push("CONTINUOUS:"+k)}
    }
  }
}
const efl=49.500000001, fno=4.0799999999, rim=1e-8
assert(face===5&&a.level===7&&a.strict&&ids.length===6,"anchor")
const work={systems:0,launches:0,aimPasses:0,faces:0,generatorCells:0}, air=[1,1,1]
const range=n=>Array.from({length:n},(_,i)=>i)
let ct=range(12).map(i=>.0065*z[i]/(G[ids[i>>1]][1]-1))
let dt=range(12).map(i=>i===11?0:z[12+i]*(i%2?1:G[ids[i>>1]][1]/1.65))
const Nt=[air,...range(12).map(i=>i%2?air:G[ids[i>>1]])]
function first(c,d,N,stop){
  let A=1,C=0,R=0
  for(let i=0;i<c.length;i++){
    if(i===stop)R=A
    C-=(N[i+1][1]-N[i][1])*c[i]*A
    if(i+1<c.length)A+=C*d[i]/N[i+1][1]
  }
  return {A,C,R}
}
if(op.origin){ct=op.origin.geometry.c.slice();dt=op.origin.geometry.d.slice()}
const scale=-efl*first(ct,dt,Nt,face).C
ct=ct.map(x=>x/scale)
dt=dt.map(x=>x*scale)
const ref=first(ct,dt,Nt,face)
const shift=op.origin?dt[11]+ref.A/ref.C:.05*z[23]*scale
dt[11]=-ref.A/ref.C+shift
// Insert before old surface k. Hold every old vertex fixed, then apply the
// exact EFL rescaling and shift the sensor with the updated back focal plane.
function layout(k=-1,w=.5,mat=0,b=0,p=0,t=0,delta=null){
  work.systems++
  if(k===-1)return {c:ct,d:dt,N:Nt,stop:face,old:range(12),R:ref.R*efl/(2*fno)}
  assert(k>0&&k<12,"internal cut")
  let c=ct.slice(),d=dt.slice(),N=Nt.slice(),stop=face+(k<=face?2:0)
  const old=range(12).map(i=>i+(i>=k?2:0))
  let offset=shift
  if(delta){
    let q=0
    for(let i=0;i<12;i++)if(i!==8)c[i]+=.01*delta[q++]
    for(let i=0;i<11;i++)d[i]+=delta[q++]
    offset+=.05*delta[q++]
    if(op.freePower&&op.action==="open")p+=.01*delta[q++]
    t+=delta[q++]
    if(mixed){
      for(let j=0;j<6;j++)N[2*j+1]=Nt[2*j+1].map((n,i)=>n+delta[q++])
    }
    assert(q===delta.length,"velocity")
  }
  const gap=d[k-1]
  c.splice(k,0,b+p*.5,b-p*.5)
  N.splice(k+1,0,k%2?air:G[mat],N[k])
  d.splice(k-1,1,w*gap,t,(1-w)*gap-t)
  const {A,C,R}=first(c,d,N,stop), ds=-efl*C
  d[d.length-1]=-A/C+offset
  c=c.map(x=>x/ds); d=d.map(x=>x*ds)
  return {c,d,N,stop,old,R:R*efl/(2*fno)}
}
function nodes(){
  const out=[[0,0,0]],s=sqrt(10/7)
  const X=[-sqrt(5+2*s)/3,-sqrt(5-2*s)/3,0,sqrt(5-2*s)/3,sqrt(5+2*s)/3]
  const W=[(322-13*sqrt(70))/900,(322+13*sqrt(70))/900,128/225,(322+13*sqrt(70))/900,(322-13*sqrt(70))/900]
  for(let i=0;i<5;i++)for(let j=0;j<6;j++){
    const r=sqrt((1+X[i])*.5), theta=PI*(j+.5)/6
    out.push([r*sin(theta),r*cos(theta),W[i]/12])
  }
  return [...out,[0,1,0],[0,-1,0]]
}
const pupil=nodes(), fields=[0,7,10,12,14].map(x=>x*PI/180)
function through(X,Y,u,v,w,c,d,t){
  work.faces++
  const h=X*X+Y*Y,B=w-c*(X*u+Y*v),E=B*B-c*c*h,F=1-t*t*(1-E)
  if(!(B>0&&E>1e-5&&F>1e-5))throw Error("inadmissible incoming ray")
  const alpha=sqrt(E),beta=sqrt(F),L=c*h/(B+alpha)
  const x=X+u*L,y=Y+v*L,z=w*L,nx=-x*c,ny=-y*c,nz=1-z*c,r=beta-t*alpha
  const U=t*u+nx*r,V=t*v+ny*r,W=t*w+nz*r,e=(d-z)/W
  if(!(W>.07))throw Error("backward")
  // Columns are derivatives w.r.t. x, y, u, v, where w=sqrt(1-u²-v²).
  const J=new Float64Array(mixed?34:30)
  for(let j=0;j<4;j++){
    const du=+(j===2),dv=+(j===3),dw=-(u*du+v*dv)/w
    const dx=+(j===0)+du*L,dy=+(j===1)+dv*L,dz=dw*L
    const dl=-(nx*dx+ny*dy+nz*dz)/alpha
    const px=dx+dl*u,py=dy+dl*v,pz=dz+dl*w
    const a=t*du-c*r*px,b=t*dv-c*r*py,g=t*dw-c*r*pz,dr=-(U*a+V*b+W*g)/beta
    const dU=a+dr*nx,dV=b+dr*ny,dW=g+dr*nz,de=-(pz+e*dW)/W
    J[j]=px+e*dU+de*U;J[4+j]=py+e*dV+de*V;J[8+j]=dU;J[12+j]=dV
    J[16+j]=px;J[20+j]=py
  }
  if(op.action==="open"||mixed){
    const dl=.5*(x*x+y*y+z*z)/alpha,px=u*dl,py=v*dl,pz=w*dl
    const a=-r*(x+c*px),b=-r*(y+c*py),g=-r*(z+c*pz),dr=-(U*a+V*b+W*g)/beta
    const dU=a+dr*nx,dV=b+dr*ny,dW=g+dr*nz,de=-(pz+e*dW)/W
    J[24]=px+e*dU+de*U;J[25]=py+e*dV+de*V;J[26]=dU;J[27]=dV
    J[28]=px;J[29]=py
    if(mixed){
      const s=-(U*u+V*v+W*w)/beta,a=u+nx*s,b=v+ny*s,f=w+nz*s
      J[30]=e*(a-U*f/W);J[31]=e*(b-V*f/W);J[32]=a;J[33]=b
    }
  }
  return {before:[X,Y,u,v,w],J,x,y,X:x+e*U,Y:y+e*V,U,V,W}
}
function forward(J,D,n=4,offset=0){
  const E=new Float64Array(2*n)
  for(let i=0;i<n;i++)for(let j=0;j<4;j++){
    E[2*i]+=J[offset+4*i+j]*D[2*j];E[2*i+1]+=J[offset+4*i+j]*D[2*j+1]
  }
  return E
}
function ray(L,theta,wave,node){
  const {c,d,N,stop,R}=L,[a,b,weight]=node
  const sx=a*R,sy=b*R
  let A=1,C=0,B=0,D=1
  for(let j=0;j<stop;j++){
    const pow=(N[j+1][wave]-N[j][wave])*c[j]
    C-=pow*A;D-=pow*B;A+=d[j]*C/N[j+1][wave];B+=d[j]*D/N[j+1][wave]
  }
  let x=sx/A,y=(sy-B*tan(theta))/A
  work.launches++
  for(let k=0;k<10;k++){
    work.aimPasses++
    let X=x,Y=y,u=0,v=sin(theta),w=cos(theta),T=[1,0,0,1,0,0,0,0],J,det,err
    const steps=[]
    for(let i=0;i<c.length;i++){
      const s=through(X,Y,u,v,w,c[i],d[i],N[i][wave]/N[i+1][wave])
      if(i<stop)T=forward(s.J,T)
      if(i===stop){
        J=forward(s.J,T,2,16)
        det=J[0]*J[3]-J[1]*J[2]
        const dx=sx-s.x,dy=sy-s.y
        err=max(abs(dx),abs(dy))
        if(err>7e-14){
          x+=(J[3]*dx-J[1]*dy)/det; y+=(J[0]*dy-J[2]*dx)/det;break
        }
      }
      steps.push(s);X=s.X;Y=s.Y;u=s.U;v=s.V;w=s.W
    }
    if(steps.length===c.length)return {steps,wave,theta,a,b,X,Y,u,v,w,J,det,err,weight}
  }
  throw Error("aim")
}
function gradient(r,stop,saved){
  let FA=0,FB=0
  for(let pass=0;pass<2;pass++){
    let x=r.qx,y=r.qy,u=0,v=0
    for(let i=r.steps.length-1;i>=0;i--){
      const s=r.steps[i],J=s.J
      const a=(s.qx||0)+(i===stop?FA:0),b=(s.qy||0)+(i===stop?FB:0)
      let d1=x*J[0]+y*J[4]+u*J[8]+v*J[12]+a*J[16]+b*J[20]
      let d2=x*J[1]+y*J[5]+u*J[9]+v*J[13]+a*J[17]+b*J[21]
      let d3=x*J[2]+y*J[6]+u*J[10]+v*J[14]+a*J[18]+b*J[22]
      let d4=x*J[3]+y*J[7]+u*J[11]+v*J[15]+a*J[19]+b*J[23]
      x=d1;y=d2;u=d3;v=d4
      if(pass)saved[i].push([r.wave,Nt[i][r.wave],...s.before,x,y,u,v])
    }
    const [a,b,c,d]=r.J
    if(!pass){FA=(c*y-d*x)/r.det; FB=(b*x-a*y)/r.det}
    else return [-FA*r.a-FB*r.b,max(abs(x),abs(y))]
  }
}
function measure(L,grad=false,retain=false){
  const {old,c,d,stop,R}=L, rays=[],slack=[],gap=[],curves=[],maxima=[]
  let meanSq=0,hinge=0,focal=0,similarity=0,aim=0
  for(const theta of fields){
    let mean=0
    const block=[]
    for(let w=0;w<3;w++)for(let p=0;p<pupil.length;p++){
      const r=ray(L,theta,w,pupil[p])
      aim=max(aim,r.err)
      mean+=r.weight*r.Y/3;block.push(r);rays.push(r)
    }
    for(const r of block){
      const y=r.Y-mean, weight=r.weight*1e6/15
      meanSq+=weight*(r.X*r.X+y*y)
      r.qx=r.X*weight;r.qy=y*weight
    }
    if(theta){
      const t=efl*tan(theta),r=block[pupil.length],v=r.Y/t-1
      if(abs(v)>.0197){
        hinge+=1e6*(abs(v)-.0197)**2
        r.qy+=1e6*Math.sign(v)*(abs(v)-.0197)/t
      }
    }
  }
  for(const r of rays){
    similarity+=r.qx*r.X+r.qy*r.Y
    focal+=(r.qx*r.u+r.qy*r.v)/r.w
  }
  for(let i=0;i<12;i++){
    const j=old[i]
    gap.push(d.slice(j,i===11?d.length:old[i+1]).reduce((p,q)=>p+q,0));curves.push(c[j])
    if(i%2===0){
      let peak=0,point
      for(const k of [j,old[i+1]])for(const r of rays){
        const s=r.steps[k],h=s.x*s.x+s.y*s.y
        if(h>peak){peak=h;point=s}
      }
      const group={rad:sqrt(peak)+rim,point}
      maxima.push(group,group)
    }
  }
  const sag=(c,r)=>c*r*r/(1+sqrt(1-c*c*r*r))
  const slope=(c,r)=>c*r/sqrt(1-c*c*r*r)
  const mu=new Float64Array(37)
  a.ac.forEach((j,i)=>mu[j]=a.mu[i])
  let obj=.5*(meanSq+hinge)
  for(let i=0;i<12;i++){
    const j=3*i,o=maxima[i],b=i===11||o.rad<=maxima[i+1].rad?o:maxima[i+1]
    const x=gap[i],y=i===11?1:x-sag(curves[i],b.rad)+sag(curves[i+1],b.rad)
    const h=i===11?0:slope(curves[i+1],b.rad)-slope(curves[i],b.rad)
    slack.push(x-(i===11?10:i%2?0:2)-1e-9,i===11?1:y-(i%2?0:1)-1e-9,.992-abs(curves[i])*o.rad)
    similarity-=mu[j]*x+mu[j+1]*(y-h*rim)+mu[j+2]*abs(curves[i])*rim
    obj-=mu[j]*slack[j]+mu[j+1]*slack[j+1]+mu[j+2]*slack[j+2]
    function weight(o,q){
      const p=o.point
      p.qx=(p.qx||0)+q*p.x/(o.rad-rim)
      p.qy=(p.qy||0)+q*p.y/(o.rad-rim)
    }
    weight(b,-mu[j+1]*h);weight(o,mu[j+2]*abs(curves[i]))
  }
  assert(!mu[36],"track")
  focal-=mu[33]
  const out={obj,rms:sqrt(meanSq),hinge,aim,active:a.ac.map(j=>slack[j]),radii:maxima.map(o=>o.rad)}
  if(retain){
    out.rays=rays; out.maxima=maxima; out.slack=slack
    out.minimum=min(...slack)
    const last=rays.filter(r=>r.theta===fields[4])
    out.disp=[]
    for(let j=0;j<3;j++){
      const block=last.filter(r=>r.wave===j)
      let m=0,t=0,A=0,B=0,F=0,H=0
      for(const r of block){m+=r.weight*r.Y;t+=r.weight*r.v/r.w}
      for(const r of block){
        const x=r.u/r.w,y=r.v/r.w-t
        A+=r.weight*x*x;B+=r.weight*x*r.X;F+=r.weight*y*y;H+=r.weight*y*(r.Y-m)
      }
      out.disp.push(1000*(H/F-B/A))
    }
  }
  if(grad){
    assert(old.every((x,i)=>x===i),"base gradient")
    const rows=range(12).map(()=>[])
    let G=0,err=0
    for(const r of rays){
      const [delta,z]=gradient(r,stop,rows)
      G+=delta;err=max(err,z)
    }
    Object.assign(out,{G,err,focal,similarity,scaleCost:similarity-G*R,rows})
  }
  return out
}
const base=measure(layout(),true)
const baseAudit={...base,scale}
delete baseAudit.rows
function prepare(k,where){
  const dz=(where-1)*dt[k-1],n0=Nt[k][1],r=base.rows[k]
  function refPrice(a,b,g){
    // Conjugate the infinitesimal local system by the remaining propagation.
    let A=1,C=0,dA=0,dC=0,dR=0
    for(let i=0;i<12;i++){
      if(i===k){
        const h=dz/n0
        const u=A+h*C
        dC=g*u-a*C;dA=a*u+b*C-h*dC
      }
      if(i===face)dR=dA*efl/(2*fno)
      const P=(Nt[i+1][1]-Nt[i][1])*ct[i]
      C-=P*A;dC-=P*dA
      if(i<11){
        A+=dt[i]*C/Nt[i+1][1]
        dA+=dt[i]*dC/Nt[i+1][1]
      }
    }
    return -efl*dC*base.scaleCost+base.G*dR+base.focal*(A*dC/C-dA)/C
  }
  const alpha=refPrice(1,0,0),beta=refPrice(0,1,0),gamma=-refPrice(0,0,1)
  const buf=new Float64Array(11*r.length)
  for(let i=0;i<r.length;i++){
    let [wave,n,x,y,u,v,w,a,b,g,h]=r[i]
    const sx=u/w,sy=v/w,t=a*sx+b*sy
    x+=dz*sx;y+=dz*sy;g-=dz*(a+t*sx)/w;h-=dz*(b+t*sy)/w
    const du=-a/n,dv=-b/n,dw=-(u*du+v*dv)/w,dx=g/n,dy=h/n
    buf.set([wave,n,x*x+y*y,x*u+y*v,w,2*(x*dx+y*dy),x*du+y*dv+u*dx+v*dy,dw,u*u+v*v,x,y],11*i)
  }
  return {k,where,alpha,beta,gamma,n0,buf}
}
function value(loc,c,mat){
  const {k,where,alpha,beta,gamma,n0,buf}=loc
  const S=k%2?air:G[mat]
  let directP=0,directT=0,valid=1,minw=1,mindz=1
  work.generatorCells++
  for(let i=0;i<buf.length;i+=11){
    const m=S[buf[i]],n=buf[i+1],h=buf[i+2],x=buf[i+3],w=buf[i+4]
    const dh=buf[i+5],dx=buf[i+6],dw=buf[i+7],b=w-c*x,db=dw-c*dx
    const D=b*b-c*c*h,E=m*m-n*n*(1-D),dD=2*b*db-c*c*dh
    if(!(D>1e-5&&E>m*m*1e-5&&b>0))return null
    const A=sqrt(D),B=sqrt(E),W=w*h/(A+b),dW=(dw*h+w*dh-W*(db+.5*dD/A))/(A+b)
    const r=B-n*A,dr=.5*n*dD*(n/B-1/A),p=-dW*r-W*dr
    const nz=1-c*c*W,uz=(n*w+r*nz)/m
    valid=min(valid,D,E/(m*m));minw=min(minw,uz);mindz=min(mindz,nz)
    directP+=p;directT+=dr+c*c*p
  }
  const m=S[1],K=(m-n0)*c
  const dP=directP+gamma*(m-n0)
  const dT=directT+(beta*(1./m-1./n0)-alpha*K/m+gamma*K*K/m)
  return {k,where,c,mat,dP,dT,valid,minw,mindz}
}
function fd(k,w,m,c,hp,ht){
  const cost=(p,t)=>measure(layout(k,w,m,c,p,t)).obj
  return [(cost(hp,0)-cost(-hp,0))/(2*hp),(cost(0,ht)-cost(0,-ht))/(2*ht)]
}
if(op.action==="check"||!op.action){
  const check=[]
  for(const x of input.phase.tests[0]){
    if(x.k===0)continue
    const l=prepare(x.k,.42)
    check.push([x.k,l.gamma,x.gamma,l.gamma-x.gamma])
  }
  const samples=[]
  for(const [k,w,c0,m] of op.probes||[[2,.16,.026,ids[0]],[4,.72,-.033,ids[4]],[6,.50,.011,ids[1]],[7,.66,-.039,ids[3]],[8,.72,-.048,ids[4]],[9,.55,-.032,ids[4]],[10,.25,-.046,ids[2]]]){
    const loc=prepare(k,w)
    const val=value(loc,c0,m)
    if(!val||val.minw<=.07||val.mindz<0)continue
    const ab=fd(k,w,m,c0,3.e-8,1.e-5)
    const cd=fd(k,w,m,c0,1.5e-8,5.e-6)
    const est=ab.map((v,j)=>(4*cd[j]-v)/3)
    samples.push({val,ab,cd,est,abs:[abs(est[0]-val.dP),abs(est[1]-val.dT)]})
  }
  return {baseAudit,check,samples,work}
}
function corridor(L,r){
  const {k,where,buf}=L,c=r.c
  let radius=0
  for(let i=0;i<buf.length;i+=11){
    const h=buf[i+2],b=buf[i+4]-c*buf[i+3]
    const w=buf[i+4]*h/(b+sqrt(b*b-c*c*h))
    radius=max(radius,sqrt(max(0,2*w-c*c*w*w)))
  }
  radius+=rim
  const left=where*dt[k-1],right=dt[k-1]-left
  const ra=k%2?max(radius,base.radii[k-1]):min(radius,base.radii[k-1])
  const rb=k%2?max(radius,base.radii[k]):min(radius,base.radii[k])
  const sag=(c,x)=>c*x*x/(1+sqrt(1-(x*c)**2))
  const maximum=max(abs(ct[k-1])*ra,abs(ct[k])*rb,abs(c)*max(ra,rb))
  const side=[left-k%2*2,right-k%2*2]
  if(maximum>=1)return {radius,maximum,side,margin:-100}
  const edge=[left+sag(c,ra)-sag(ct[k-1],ra)-k%2,right+sag(ct[k],rb)-sag(c,rb)-k%2]
  const margin=min(...side,...edge,.992-maximum)
  return {radius,maximum,side,edge,margin}
}
function validRange(loc){
  let lo=-Infinity,hi=Infinity
  const {buf,k}=loc
  for(let i=0;i<buf.length;i+=11){
    const n=buf[i+1],h=buf[i+2],t=buf[i+3],w=buf[i+4]
    const a=h-t*t,cut=k%2?1-(1-1e-5)/(n*n):1e-5
    if(h<1e-25){if(w*w<=cut)return null;continue}
    const h2=h*w*w-a*cut
    if(h2<=0)return null
    const O=sqrt(h2)
    lo=max(lo,(-w*t-O)/a);hi=min(hi,(-w*t+O)/a)
  }
  return lo<hi?[lo,hi]:null
}
function roots(loc,m,n=27){
  const bounds=validRange(loc)
  if(!bounds)return []
  const [lo,hi]=bounds,out=[]
  let prev=null
  for(let j=0;j<n;j++){
    const c=.5*(hi+lo)-.5*(hi-lo)*(1-1e-5)*cos(PI*j/(n-1))
    const p=value(loc,c,m)
    if(!p||p.minw<=.07||p.mindz<=0){prev=null;continue}
    if(prev&&prev.dP*p.dP<=0){
      let a=prev,b=p,candidate=null
      for(let t=0;t<25;t++){
        const sec=(b.dP*a.c-a.dP*b.c)/(b.dP-a.dP)
        const q=value(loc,t%5===4?.5*(a.c+b.c):sec,m)
        if(!q||q.minw<=.07||q.mindz<=0)break
        if(abs(q.dP)<2.e-8){candidate=q;break}
        if(q.dP*a.dP<=0)b=q;else a=q
      }
      if(candidate){
        const x=candidate.c,h=2.e-7
        const l=value(loc,x-h,m),u=value(loc,x+h,m)
        if(l&&u)out.push({...candidate,slope:(u.dP-l.dP)/(2*h),geom:corridor(loc,candidate)})
      }
    }
    prev=p
  }
  return out
}
if(op.action==="survey"){
  const data=[]
  for(const k of op.k||[2,4,6,7,8,9,10]){
    const mats=k%2?[ids[k>>1]]:op.mats||[ids[0],ids[4]]
    for(const where of op.where||[.1,.5,.9]){
      const loc=prepare(k,where)
      for(const m of mats)for(const row of roots(loc,m,op.n||27))data.push(row)
    }
  }
  return {baseAudit,data,work}
}
function dzdc(k,w,c,m,hc=1.e-6,hz=1.e-4){
  const L=prepare(k,w),du=hz/dt[k-1]
  const n=value(L,c+hc,m),p=value(L,c-hc,m)
  const a=value(prepare(k,w+du),c,m),b=value(prepare(k,w-du),c,m)
  if(!a||!b||!n||!p)return null
  const C=(n.dP-p.dP)/(2*hc),Z=(a.dP-b.dP)/(2*hz)
  const TC=(n.dT-p.dT)/(2*hc),TZ=(a.dT-b.dT)/(2*hz)
  return {C,Z,TC,TZ,det:C*TZ-TC*Z}
}
function pivot(k,w,c,m){
  let last
  for(let step=0;step<16;step++){
    const L=prepare(k,w),v=value(L,c,m),J=dzdc(k,w,c,m)
    if(!J||!v)break
    const {C,Z,TC,TZ,det}=J
    last={...v,J,geom:corridor(L,v),step}
    if(abs(v.dP)<2.e-9&&abs(v.dT)<1.e-11){
      last.confirm=dzdc(k,w,c,m,1.e-7,1.e-5)
      last.converged=true;break
    }
    const dc=(-TZ*v.dP+Z*v.dT)/det,dw=(TC*v.dP-C*v.dT)/(det*dt[k-1])
    let factor=min(1.,.02/abs(dc),.25/abs(dw))
    let found=false
    for(let j=0;j<10;j++,factor*=.5){
      const cc=c+dc*factor,ww=w+dw*factor
      if(ww<=0||ww>=1)continue
      const test=value(prepare(k,ww),cc,m)
      if(!test||test.minw<=.07||test.mindz<=0)continue
      if(abs(test.dP)+200*abs(test.dT)<abs(v.dP)+200*abs(v.dT)){
        c=cc;w=ww;found=true;break
      }
    }
    if(!found)break
  }
  if(last)last.converged=!!last.converged
  return last||null
}
if(op.action==="pivot"){
  const proposals=op.pivots||[[4,.77,-.001,ids[0]],[9,.24,-.068,ids[4]],[7,.26,.055,ids[3]]]
  const data=proposals.map(v=>pivot(...v))
  return {baseAudit,data,work}
}

function total(r,stop,end,face=-1,cap=[0,0]){
  const N=r.steps.length,m=new Float64Array(mixed?3*N+2:2*N+1)
  let FA=0,FB=0
  for(let pass=0;pass<2;pass++){
    let x=end[0],y=end[1],u=0,v=0
    for(let i=N-1;i>=0;i--){
      const s=r.steps[i],J=s.J
      const a=(i===face?cap[0]:0)+(i===stop?FA:0),b=(i===face?cap[1]:0)+(i===stop?FB:0)
      if(pass){
        m[i]=x*J[24]+y*J[25]+u*J[26]+v*J[27]+a*J[28]+b*J[29]
        m[N+i]=(x*s.U+y*s.V)/s.W
        if(mixed){
          const f=x*J[30]+y*J[31]+u*J[32]+v*J[33]
          const q=r.number[i][r.wave],t=r.number[i+1][r.wave]
          m[2*N+1+i]+=f/t
          m[2*N+2+i]-=f*q/(t*t)
        }
      }
      const d1=x*J[0]+y*J[4]+u*J[8]+v*J[12]+a*J[16]+b*J[20]
      const d2=x*J[1]+y*J[5]+u*J[9]+v*J[13]+a*J[17]+b*J[21]
      const d3=x*J[2]+y*J[6]+u*J[10]+v*J[14]+a*J[18]+b*J[22]
      const d4=x*J[3]+y*J[7]+u*J[11]+v*J[15]+a*J[19]+b*J[23]
      x=d1;y=d2;u=d3;v=d4
    }
    const [a,b,c,d]=r.J
    if(!pass){FA=(c*y-d*x)/r.det; FB=(b*x-a*y)/r.det}
    else {
      m[2*N]=-FA*r.a-FB*r.b
      return m
    }
  }
}
function dot(a,b){
  let q=0
  for(let i=0;i<a.length;i++)q+=a[i]*b[i]
  return q
}
function physicalContacts(L,v){
  const R=range(14).map(i=>{
    let peak=0
    for(const r of v.rays){
      const p=r.steps[i]
      peak=max(peak,p.x*p.x+p.y*p.y)
    }
    return sqrt(peak)+rim
  })
  const A=[],P=[]
  const sag=(c,x)=>c*x*x/(1+sqrt(1-(x*c)**2))
  for(let i=0;i<14;i+=2)R[i]=R[i+1]=max(R[i],R[i+1])
  for(let i=0;i<14;i++){
    const H=i===13?R[i]:min(R[i],R[i+1])
    A.push(L.d[i]-(i===13?10:i%2?0:2),i===13?1:L.d[i]-sag(L.c[i],H)+sag(L.c[i+1],H)-(i%2?0:1),.992-abs(L.c[i])*R[i])
    for(let j=i+1;j<14;j++){
      const r=min(R[i],R[j]),d=L.d.slice(i,j).reduce((s,t)=>s+t)
      P.push(d+sag(L.c[j],r)-sag(L.c[i],r))
    }
  }
  A.push(80-L.d.reduce((s,t)=>s+t))
  return {A,radii:R,min:min(...A),contact:A.indexOf(min(...A)),anyEdge:min(...P)}
}
function solve(A,rhs){
  const n=rhs.length,b=A.map((a,i)=>[...a,rhs[i]])
  for(let j=0;j<n;j++){
    let m=j
    for(let i=j+1;i<n;i++)if(abs(b[i][j])>abs(b[m][j]))m=i
    if(abs(b[m][j])<2e-18)throw Error("pivot")
    let u=b[j];b[j]=b[m];b[m]=u
    const p=b[j][j]
    for(let k=j;k<=n;k++)b[j][k]/=p
    for(let i=0;i<n;i++)if(i!==j){
      const d=b[i][j]
      for(let k=j;k<=n;k++)b[i][k]-=d*b[j][k]
    }
  }
  return b.map(t=>t[n])
}
function open(info){
  const {k,where,c,mat}=info
  const N=mixed?42:op.freePower?25:24,JX=range(N),shape=t=>layout(k,where,mat,c,0,0,t)
  const flat=(L,wave=1)=>mixed?[...L.c,...L.d,L.R,...L.N.map(n=>n[wave])]:[...L.c,...L.d,L.R]
  const zero=JX.map(()=>0)
  const L=shape(zero),v=measure(L,false,true)
  const lift=wave=>JX.map(i=>{
    const d=1.e-5,x=zero.slice()
    x[i]=d
    const y1=flat(shape(x),wave)
    x[i]=-d
    const y0=flat(shape(x),wave)
    return y1.map((v,j)=>(v-y0[j])/(2*d))
  })
  const dL=[lift(0),lift(1),lift(2)]
  const pull=(raw,r)=>dL[r.wave].map(d=>dot(d,raw))
  for(const r of v.rays)r.number=L.N
  const H=JX.map(()=>new Float64Array(N)),g=new Float64Array(N)
  const mean=fields.map(()=>new Float64Array(N)),capture=[]
  for(const r of v.rays){
    if(!r.weight)continue
    const fx=fields.indexOf(r.theta)
    const u=pull(total(r,L.stop,[1,0]),r),w=pull(total(r,L.stop,[0,1]),r)
    const factor=r.weight*1.e6/15
    if(op.action==="linear"&&(op.exact||op.project)) capture.push({r,fx,u,w,factor})
    for(let i=0;i<N;i++){
      mean[fx][i]+=w[i]*r.weight/3
      g[i]+=r.qx*u[i]+r.qy*w[i]
      for(let j=0;j<N;j++)H[i][j]+=factor*(u[i]*u[j]+w[i]*w[j])
    }
  }
  for(const m of mean)for(let i=0;i<N;i++)for(let j=0;j<N;j++)H[i][j]-=2.e5*m[i]*m[j]
  const solveIds=op.action==="linear"?range(37):a.ac
  const A=solveIds.map(j=>{
    const i=Math.floor(j/3),u=L.old[i],w=i===11?14:L.old[i+1]
    const raw=new Float64Array(mixed?44:29)
    let which=v.rays[0]
    if(j===36){
      for(let h=14;h<28;h++)raw[h]=-1
      return pull(raw,which)
    }
    if(j===34)return pull(raw,which)
    if(j%3===2){
      const g=v.maxima[i],s=g.point,r=g.rad
      const ray=v.rays.find(r=>r.steps.includes(s))
      raw[u]=-Math.sign(L.c[u])*r
      const rate=-abs(L.c[u])/(r-rim)
      const df=total(ray,L.stop,[0,0],ray.steps.indexOf(s),[rate*s.x,rate*s.y])
      for(let m=0;m<raw.length;m++)raw[m]+=df[m]
      return pull(raw,ray)
    }
    for(let h=u;h<w;h++)raw[14+h]++
    if(j%3===1){
      const peak=v.maxima[i].rad<=v.maxima[i+1].rad?v.maxima[i]:v.maxima[i+1]
      const r=peak.rad,s=peak.point
      let dr=0
      for(const m of [u,w]){
        const c=L.c[m],f=sqrt(1-(c*r)**2),o=m===u?-1:1
        raw[m]+=o*r*r/((1+f)*f)
        dr+=o*r*c/f
      }
      const ray=v.rays.find(r=>r.steps.includes(s))
      which=ray
      const df=total(ray,L.stop,[0,0],ray.steps.indexOf(s),[dr*s.x/(r-rim),dr*s.y/(r-rim)])
      for(let m=0;m<raw.length;m++)raw[m]+=df[m]
    }else if(j%3!==0)throw Error("cap active")
    return pull(raw,which)
  })
  if(op.action==="linear"){
    const vars=range(N).filter(j=>j!==23)
    let integerGram
    if(op.exact){
      const D=1e12,B=range(42).map(()=>range(42).map(()=>0n))
      const add=vec=>{
        const cols=vec.map(v=>BigInt(Math.round(D*v)))
        assert(cols.length===42,"Gram row")
        for(let i=0;i<42;i++)for(let j=0;j<=i;j++)B[i][j]+=cols[i]*cols[j]
      }
      for(const {r,fx,u,w,factor}of capture){
        const g=sqrt(factor)
        add([r.qx/g,...vars.map(i=>g*u[i])])
        add([r.qy/g,...vars.map(i=>g*(w[i]-mean[fx][i]))])
      }
      assert(!v.hinge,"unmodelled hinge")
      integerGram={D,rows:2*capture.length,B:B.map((row,i)=>row.slice(0,i+1).map(x=>x.toString()))}
    }
    const model={integerGram,active:a.ac,mu:a.mu,margin:[...v.slack,80-2e-9-L.d.reduce((s,t)=>s+t,0)],
      value:.5*v.rms**2,g:vars.map(i=>g[i]),H:vars.map(i=>vars.map(j=>.5*(H[i][j]+H[j][i]))),
      A:A.map(a=>vars.map(i=>a[i])),mat:ids.map(i=>G[i]),names:ids.map(i=>names[i])}
    if(!op.project)return model
    const rows=[]
    for(const {r,fx,u,w,factor}of capture){
      const t=sqrt(factor)
      rows.push([r.qx/t,...vars.map(i=>t*u[i])])
      rows.push([r.qy/t,...vars.map(i=>t*(w[i]-mean[fx][i]))])
    }
    // Direct six-element chart without the null insertion. Negative
    // clearances in differential probes diagnose the local germ only.
    function sample(x,retain=false){
      work.systems++
      const c=ct.slice(),d=dt.slice(),N=Nt.slice()
      let h=0
      for(let i=0;i<12;i++)if(i!==8)c[i]+=.01*x[h++]
      for(let i=0;i<11;i++)d[i]+=x[h++]
      const off=shift+.05*x[h++]
      for(let j=0;j<6;j++)N[2*j+1]=Nt[2*j+1].map((v,i)=>v+x[h++])
      const {A,C,R}=first(c,d,N,face),s=-efl*C
      d[11]=-A/C+off
      for(let i=0;i<12;i++){c[i]/=s;d[i]*=s}
      const z=measure({c,d,N,stop:face,old:range(12),R:R*efl/(2*fno)},false,true)
      const residual=[]
      for(const r of z.rays)if(r.weight){
        const g=sqrt(1e6*r.weight/15)
        residual.push(r.qx/g,r.qy/g)
      }
      const margin=[...z.slack,80-2e-9-d.reduce((s,t)=>s+t)]
      const out={residual,margin,rms:z.rms,hinge:z.hinge,split:z.disp[0]-z.disp[2],radii:z.radii}
      if(retain)out.direct={rays:z.rays,maxima:z.maxima,ct,dt,Nt,shift,face,efl,fno,rim}
      return out
    }
    return op.project(model,{sample,solve,rows,dot,input,arm:op.arm})
  }
  const Lg=JX.map(i=>g[i]-dot(a.mu,A.map(row=>row[i])))
  const damping=op.damping||1.e-5
  if(mixed)return inverse({info,L,N,shape,v,JX,H,g,A,Lg,damping,desc:{rms:v.rms,aim:v.aim,disp:v.disp}})
  const K=JX.slice(0,-1).map(i=>[...range(N-1).map(j=>H[i][j]+(i===j?damping:0)),...A.map(u=>u[i])])
  for(const p of A) K.push([...p.slice(0,-1),...A.map(()=>0)])
  const step=solve(K,[...H.slice(0,-1).map(p=>-p[N-1]),...A.map(p=>-p[N-1])])
  let col=[...step.slice(0,N-1),1],powerBound
  if(op.freePower){
    const R=physicalContacts(L,v).radii
    const r=min(R[k],R[k+1]),w=sqrt(1-(r*c)**2),bound=100*w*(1+w)/(r*r)
    powerBound={nominal:col[N-2],bound,contact:false}
    if(col[N-2]>bound*.997){
      const extra=range(K.length).map(i=>+(i===N-2))
      const T=K.map((row,i)=>[...row,extra[i]])
      T.push([...extra,0])
      const trial=solve(T,[...H.slice(0,-1).map(p=>-p[N-1]),...A.map(p=>-p[N-1]),bound*.997])
      col=[...trial.slice(0,N-1),1]
      powerBound.contact=true
    }
  }
  const curvature=dot(col,H.map(t=>dot(col,t)))
  const limit=-dot(g,col)/curvature
  const tested=[]
  const desc=t=>({obj:t.obj,rms:t.rms,disp:t.disp,active:t.active,aim:t.aim,hinge:t.hinge})
  for(const width of op.widths||[.0002,.001,.005]){
    let d=col.map(u=>width*u)
    let w=shape(d),p=measure(w,false,true),pm=physicalContacts(w,p)
    const first={...desc(p),min:pm.min}
    const sl=op.reserve||1.e-9
    let corrections=0
    for(let count=0;count<(op.it??2)&&min(...p.active)<sl*.5;count++){
      const shift=solve(K,[...zero.slice(0,-1),...p.active.map(v=>sl-v)])
      for(let j=0;j<N-1;j++)d[j]+=shift[j]
      w=shape(d);p=measure(w,false,true);pm=physicalContacts(w,p);corrections++
    }
    const expected=dot(g,col)*width
    tested.push({width,first,corrections,final:desc(p),physical:pm,delta:.5*(p.rms**2-v.rms**2),expected,
      ratio:.5*(p.rms**2-v.rms**2)/expected,step:d})
  }
  return {info,atZero:desc(v),gradient:Lg,g,step:col,powerBound,damping,curvature,limit,pred:dot(g,col),normal:A.map(a=>dot(col,a)),tested}
}
if(op.action==="open"||op.action==="inverse"||op.action==="linear"){
  const data=[]
  for(const [k,where,c,m] of op.knots||[[7,.72,.09318650259239396,ids[3]]]){
    const row=value(prepare(k,where),c,m)
    data.push(open(row))
  }
  return {baseAudit,data,work}
}


function inverse(D){
  const {info,L,N,v,JX,H,g,A,Lg,damping,desc,shape}=D
  const ni=23
  const K=range(ni).map(i=>[...range(ni).map(j=>H[i][j]+(i===j?damping:0)),...A.map(u=>u[i])])
  for(const p of A)K.push([...p.slice(0,ni),...A.map(()=>0)])
  const E=range(19).map(l=>{
    const j=ni+l
    const s=solve(K,[...H.slice(0,ni).map(p=>-p[j]),...A.map(p=>-p[j])])
    return [...s.slice(0,ni),...range(19).map(u=>+(u===l))]
  })
  const Q=E.map(e=>{const z=H.map(h=>dot(e,h));return E.map(b=>dot(b,z))})
  const l=E.map(e=>dot(e,g))
  const ell=E.map((e,j)=>l[j]-Lg[23+j])
  let totals=0,negFirst=0,negSecond=0,aligned=0
  const table=range(6).map(()=>[]),top={}
  function rank(r,key,score){
    const all=top[key]||(top[key]=[])
    if(all.length>=6&&score>=all[5].score)return
    all.push({score,row:r})
    all.sort((a,b)=>a.score-b.score);if(all.length>6)all.pop()
  }
  function geometry(r){
    const result=range(23).map(i=>0)
    for(const s of r.swaps)for(let i=0;i<23;i++){
      for(let j=0;j<3;j++)result[i]+=E[1+3*s.k+j][i]*s.delta[j]
    }
    return result
  }
  function candidate(q,grad,cross,swaps){
    if(q<1.e-18)return null
    const cosine=cross/sqrt(max(1e-20,Q[0][0]*q)),t=cross/Q[0][0]
    const merit=grad+.5*q
    const r={swaps,q,grad,merit,t,cosine}
    totals++
    if(grad<0)negFirst++
    if(merit<0)negSecond++
    if(cross>0)aligned++
    if(op.required&&!op.required.every(i=>swaps.some(s=>s.k===i)))return r
    const prefix=swaps.length===1?"single":"joint"
    rank(r,prefix+"_model",merit)
    rank(r,prefix+"_aim",q-.006*cross)
    rank(r,prefix+"_cosine",-cosine)
    if(merit<0&&cross>0)rank(r,prefix+"_both",merit)
    return r
  }
  for(let k=0;k<6;k++){
    const n=G[ids[k]],i0=1+3*k
    for(const mat of cat){
      const delta=G[mat].map((e,j)=>e-n[j])
      let q=0,grad=0,cross=0
      for(let i=0;i<3;i++){
        const y=delta[i],u=i+i0
        grad+=y*l[u];cross+=y*Q[0][u]
        for(let j=0;j<3;j++)q+=y*delta[j]*Q[u][i0+j]
      }
      const r=candidate(q,grad,cross,[{k,mat,name:names[mat],delta}])
      if(r)table[k].push(r)
    }
  }
  const singles={totals,negFirst,negSecond,aligned}
  const per=table.map(arr=>({
    directional:arr.filter(r=>r.grad<0).length,
    best:arr.reduce((a,b)=>a.merit<b.merit?a:b),
    maximum:arr.reduce((a,b)=>a.cosine>b.cosine?a:b),
  }))
  if(op.pairs){
    const shortlist=table.map(arr=>arr.slice().sort((a,b)=>a.q-b.q).slice(0,op.pairs))
    for(let h=0;h<6;h++)for(let k=h+1;k<6;k++){
      for(const A of shortlist[h])for(const B of shortlist[k]){
        let q=A.q+B.q
        for(let i=0;i<3;i++)for(let j=0;j<3;j++)
          q+=2*A.swaps[0].delta[i]*B.swaps[0].delta[j]*Q[1+3*h+i][1+3*k+j]
        candidate(q,A.grad+B.grad,(A.t+B.t)*Q[0][0],[A.swaps[0],B.swaps[0]])
      }
    }
  }
  for(const r of Object.values(top))for(const x of r){
    const geo=geometry(x.row)
    x.max_power=max(...geo.slice(0,11).map(abs))
    x.max_mm=max(...geo.slice(11,22).map(abs))
  }
  const checks=[]
  if(op.check){
    for(const j of op.check){
      const h=2.e-7
      const trial=u=>{
        const row=JX.map(i=>+(i===j+24)*u)
        return measure(shape(row)).obj
      }
      const diff=(trial(h)-trial(-h))/(2*h)
      checks.push({j,diff,pred:Lg[24+j],err:diff-Lg[24+j]})
    }
  }
  return {info,desc,Q,l,Lg,ell,E,top,checks,per,singles,counts:{totals,negFirst,negSecond,aligned}}
}


function continue6(goal,plan,initial){
  const path=[], columns=range(24),geo=range(23),lams=range(3)
  const mat=ids.slice(),weights=ids.map(()=>1)
  // Additional equality controls can hold a common curvature or a sum of
  // physical axial distances. The controls refer to post-scaling lengths.
  const lines=op.lines||[]
  function collect(flat){
    return lines.map(h=>h.terms.reduce((s,[j,a])=>s+a*flat[j],0))
  }
  for(const [i,n,q=1] of goal){mat[i]=n;weights[i]=q}
  if(op.blend){
    for(let k=0;k<6;k++){
      const mixture=op.blend[k]
      if(!mixture)continue
      assert(mixture.length&&mixture.every(([j,p])=>cat.includes(j)&&p>=0),"ineligible atom")
      const total=mixture.reduce((a,[j,p])=>a+p,0)
      assert(abs(total-1)<1e-10,"mixture weight")
      if(mixture.length===1)mat[k]=mixture[0][0]
      else{
        const n=[0,1,2].map(l=>mixture.reduce((s,[j,p])=>s+p*G[j][l],0)/total)
        mat[k]=G.length;G.push(n);names.push("CONTINUOUS:mix"+k)
      }
      weights[k]=1
    }
  }
  assert(mat.every(i=>cat.includes(i)||op.blend&&names[i].startsWith("CONTINUOUS:")),"noncatalogue material")
  function make(x,a){
    work.systems++
    const S=Nt.map((g,k)=>k%2===0?air:g.map((n,j)=>n+a*weights[k>>1]*(G[mat[k>>1]][j]-n)))
    const c=ct.slice(),d=dt.slice()
    let h=0
    for(let i=0;i<12;i++)if(i!==8)c[i]+=.01*x[h++]
    for(let i=0;i<11;i++)d[i]+=x[h++]
    const {A,C,R}=first(c,d,S,face)
    const scale=-efl*C
    if(!(scale>.3&&scale<4&&R>.12))throw Error("scale")
    d[11]=-A/C+shift+.05*x[22]
    for(let i=0;i<12;i++){d[i]*=scale;c[i]/=scale}
    return {c,d,N:S,R:R*efl/(2*fno),stop:face,old:range(12)}
  }
  function build(x,alpha,L,v){
    const flat=(L,w)=>[...L.c,...L.d,L.R,...L.N.map(g=>g[w])]
    const dirs=columns.map(i=>{
      const e=3.e-6,h=i===23?e:0
      const y=x.slice()
      if(i!==23)y[i]+=e
      const add=make(y,alpha+h)
      if(i!==23)y[i]-=2*e
      const sub=make(y,alpha-h)
      return lams.map(w=>{
        const m=flat(add,w),p=flat(sub,w)
        return m.map((u,k)=>(u-p[k])/(2*e))
      })
    })
    const pull=(r,t)=>dirs.map(d=>dot(d[r.wave],t))
    const H=columns.map(()=>new Float64Array(24)),g=new Float64Array(24)
    const mean=fields.map(()=>new Float64Array(24))
    for(const r of v.rays){
      r.number=L.N
      const j=fields.indexOf(r.theta)
      if(!r.weight&&!r.qy)continue
      const u=pull(r,total(r,face,[1,0])),w=pull(r,total(r,face,[0,1]))
      let wt=r.weight*1e6/15,wy=wt
      if(!r.weight&&r.qy)wy=1e6/(efl*tan(r.theta))**2
      for(let i=0;i<24;i++){
        g[i]+=u[i]*r.qx+w[i]*r.qy
        mean[j][i]+=w[i]*r.weight/3
        for(let p=0;p<=i;p++)H[i][p]+=u[i]*u[p]*wt+w[i]*w[p]*wy
      }
    }
    for(let i=0;i<24;i++)for(let p=0;p<=i;p++){
      for(const m of mean)H[i][p]-=2e5*m[i]*m[p]
      H[p][i]=H[i][p]
    }
    const gradR=v.maxima.map((obj,k)=>{
      if(k%2)return null
      const s=obj.point,r=v.rays.find(r=>r.steps.includes(s)),h=obj.rad-rim
      return pull(r,total(r,face,[0,0],r.steps.indexOf(s),[s.x/h,s.y/h]))
    })
    for(let j=1;j<12;j+=2)gradR[j]=gradR[j-1]
    const A=[]
    for(let j=0;j<12;j++){
      const d=dirs.map(t=>t[1][12+j])
      A.push(d)
      if(j===11)A.push(d.map(()=>0))
      else{
        const k=v.maxima[j].rad<=v.maxima[j+1].rad?j:j+1,R=v.maxima[k].rad
        const m=d.slice()
        for(const i of [j,j+1]){
          const sign=i===j?-1:1,c=L.c[i],z=sqrt(1-(c*R)**2)
          for(let a=0;a<24;a++)m[a]+=sign*(dirs[a][1][i]*R*R/(1+z)+c*R*gradR[k][a])/z
        }
        A.push(m)
      }
      A.push(columns.map(i=>-Math.sign(L.c[j])*dirs[i][1][j]*v.maxima[j].rad-abs(L.c[j])*gradR[j][i]))
    }
    A.push(dirs.map(d=>-d[1].slice(12,24).reduce((a,b)=>a+b)))
    if(lines.length){
      const v=dirs.map(d=>collect(d[1]))
      lines.forEach((h,k)=>A.push(v.map(t=>t[k])))
    }
    return {H,g,A}
  }
  function qp(model,v,da,lm,penalty,reserve){
    const {H,g,A}=model
    const b=[...v.slack,80-2.e-9-v.track].map((s,j)=>s-reserve+A[j][23]*da)
    lines.forEach((line,k)=>b.push(v.eq[k]+A[37+k][23]*da))
    const f=geo.map(i=>-g[i]-H[i][23]*da)
    const K=geo.map(i=>geo.map(j=>H[i][j]+(i===j?lm:0)))
    const active=lines.map((h,i)=>37+i)
    for(let k=0;k<48;k++){
      const T=geo.map(i=>[...K[i],...active.map(j=>-A[j][i])])
      active.forEach(j=>T.push([...geo.map(i=>-A[j][i]),...active.map(i=>i===j&&j<37?-1/penalty**2:0)]))
      const z=solve(T,[...f,...active.map(j=>b[j])]),u=z.slice(0,23)
      let out=-1,loss=-1.e-11
      for(let i=lines.length;i<active.length;i++)if(z[23+i]<loss){loss=z[23+i];out=i}
      if(out>=0){active.splice(out,1);continue}
      let fresh=-1,lie=-1.e-10
      for(let i=0;i<b.length;i++)if(!active.includes(i)){
        const q=b[i]+dot(u,A[i])
        if(q<lie){fresh=i;lie=q}
      }
      if(fresh<0)return {u,active,multipliers:z.slice(23)}
      active.push(fresh)
    }
    return null
  }
  function assess(x,a){
    const L=make(x,a),v=measure(L,false,true)
    v.track=L.d.reduce((q,z)=>q+z)
    v.eq=collect([...L.c,...L.d,L.R]).map((q,i)=>q-lines[i].target)
    const mag=[v.rms,v.minimum,v.track,v.hinge,...v.eq]
    if(!mag.every(Number.isFinite))throw Error("nonfinite")
    return {L,v}
  }
  const cost=(v,p,e)=>v.rms**2+v.hinge+(v.slack.reduce((q,s)=>q+min(0,s-e)**2,0)+min(0,80-v.track-e)**2+dot(v.eq,v.eq))*p*p
  let {x,alpha}=initial||{x:geo.map(()=>0),alpha:0}
  let current=assess(x,alpha),lm=op.lm||.0001,goalFail=null
  const describe=v=>({rms:v.rms,min:v.minimum,split:v.disp[0]-v.disp[2],dist:v.hinge,
    active:v.slack.map((s,k)=>s<1.e-4?k:-1).filter(i=>i>=0),track:v.track,...(lines.length?{eq:v.eq}:{})})
  work.gradients=0
  for(const [target,steps,p=20,reserve=1.e-6]of plan){
    let stalled=0
    for(let i=0;i<steps;i++){
      const {L,v}=current,m=build(x,alpha,L,v)
      work.gradients++
      const da=target-alpha
      let accepted=false
      let trace={a:alpha,target,i,before:describe(v),failed:[]}
      if(op.derivatives&&da===0){
        const u=qp(m,v,0,1.e-6,p,reserve)
        if(u){
          const ag=columns.map(j=>m.g[j]-dot(u.active.map(h=>m.A[h][j]),u.multipliers))
          trace.kkt={active:u.active,mu:u.multipliers,material:ag[23],residual:max(...ag.slice(0,-1).map(abs)),step:max(...u.u.map(abs))}
        }
      }
      for(let probe=0;probe<8;probe++){
        const u=qp(m,v,da,lm,p,reserve)
        if(!u){lm*=5;trace.failed.push("qp");continue}
        const trial=x.map((t,k)=>t+u.u[k])
        let test
        try{test=assess(trial,target)}
        catch(e){trace.failed.push(e.message);lm*=8;continue}
        if(da===0&&cost(test.v,p,reserve)>=cost(v,p,reserve)){
          if(max(...u.u.map(abs))<1.e-8){trace.failed.push("fixed");break}
          trace.failed.push(cost(test.v,p,reserve));lm*=6;continue
        }
        trace.after=describe(test.v);trace.penalty=p;trace.lm=lm;trace.contact=u.active
        trace.step=max(...u.u.map(abs))
        alpha=target;current=test;x=trial
        if(da===0&&abs(cost(v,p,reserve)-cost(test.v,p,reserve))<1.e-11)stalled++
        else stalled=0
        lm=max(2.e-9,lm*.36)
        accepted=true;break
      }
      path.push(trace)
      if(!accepted||stalled>0)break
    }
    if(alpha!==target){goalFail=target;break}
  }
  const final=describe(current.v),geometry={...current.L}
  if(op.derivatives){
    const m=build(x,alpha,current.L,current.v)
    work.gradients++
    const last=plan.at(-1),u=qp(m,current.v,0,1.e-6,last[2]||20,last[3]||1.e-6)
    if(u){
      const ag=columns.map(j=>m.g[j]-dot(u.active.map(h=>m.A[h][j]),u.multipliers))
      final.kkt={active:u.active,mu:u.multipliers,material:ag[23],residual:max(...ag.slice(0,-1).map(abs)),step:max(...u.u.map(abs))}
    }
  }
  const mixture=mat.map((m,i)=>m===ids[i]?0:weights[i]*alpha)
  const catalogueOnly=mixture.every((t,i)=>t===0&&cat.includes(ids[i])||t===1&&cat.includes(mat[i]))
  return {goal,mat,names:mat.map(i=>names[i]),path,goalFail,x,alpha,mixture,catalogueOnly,final,geometry}
}
if(op.action==="fit"){
  const goal=op.goal||[[3,122],[4,1441]]
  const plan=op.plan||[[.15,3],[.45,3],[.75,3],[1,6],[1,4,1200,2.e-6]]
  return {baseAudit,trial:continue6(goal,plan,op.initial),work}
}


function quadrature(n,m,extra){
  assert(m%2===0,"even pupil")
  const list=[[0,0,0]]
  for(let i=0;i<n;i++){
    let x=cos(PI*(i+.75)/(n+.5)),dp
    for(let j=0;j<20;j++){
      let a=1,b=x
      for(let k=1;k<n;k++){const h=((2*k+1)*x*b-k*a)/(k+1);a=b;b=h}
      dp=n*(x*b-a)/(x*x-1)
      if(abs(b/dp)<2.e-16)break
      x-=b/dp
    }
    const r=sqrt((1+x)/2),w=1/((1-x*x)*dp*dp*m)
    for(let j=0;j<=m/2;j++){
      const t=2*PI*j/m
      list.push([r*sin(t),r*cos(t),w*(j===0||j===m/2?1:2)])
    }
  }
  for(let j=0;j<=extra/2;j++){
    const t=2*PI*j/extra
    list.push([sin(t),cos(t),0])
  }
  return list
}
function independent(L,n,m,extra=32){
  let min_cos=1,aim=0,energies=[],dist=[],gap=[],valid=0
  const nodes=quadrature(n,m,extra), split=[],maxi=L.c.map(()=>0)
  for(const theta of fields){
    const blocks=[]
    let mu=0
    for(let j=0;j<3;j++){
      let cx=0,cy=0,vy=0,pts=[]
      for(const node of nodes){
        const r=ray(L,theta,j,node)
        valid++;aim=max(aim,r.err)
        for(let h=0;h<r.steps.length;h++){
          const s=r.steps[h]
          maxi[h]=max(maxi[h],sqrt(s.x*s.x+s.y*s.y))
          min_cos=min(min_cos,s.W)
        }
        if(j===1&&theta&&node===nodes[0])dist.push(r.Y/(efl*tan(theta))-1)
        if(!node[2])continue
        cy+=node[2]*r.Y; vy+=node[2]*r.v/r.w
        pts.push([r.X,r.Y,r.u/r.w,r.v/r.w,node[2]])
      }
      mu+=cy/3
      blocks.push({cy,vy,pts})
    }
    let rad=0
    const local=[]
    for(const t of blocks){
      let sx=0,tx=0,sy=0,ty=0
      for(const [x,y,u,v,w] of t.pts){
        rad+=w*(x*x+(y-mu)**2)/3
        const py=y-t.cy,dv=v-t.vy
        sx+=w*u*u;tx+=w*x*u;sy+=w*dv*dv;ty+=w*py*dv
      }
      local.push(1000*(ty/sy-tx/sx))
    }
    energies.push(rad*1.e6)
    split.push({byColor:local,blueMinusRed:local[0]-local[2]})
  }
  const R=maxi.map((x,i)=>max(x,maxi[i^1])+rim)
  const sag=(c,r)=>c*r*r/(1+sqrt(1-(c*r)**2))
  for(let i=0;i<L.c.length;i++){
    const last=i===L.c.length-1,h=last?R[i]:min(R[i],R[i+1])
    assert(R[i]*abs(L.c[i])<1,"cap")
    gap.push(L.d[i]-(last?10:i%2?0:2),last?1:L.d[i]-sag(L.c[i],h)+sag(L.c[i+1],h)-(i%2?0:1),.992-abs(L.c[i])*R[i])
  }
  const total=L.d.reduce((a,b)=>a+b)
  gap.push(80-total)
  const q=energies.reduce((a,b)=>a+b)/5
  const P=first(L.c,L.d,L.N,L.stop)
  return {n,m,extra,valid,aim,energies,dist,gap,split,efl:-1/P.C,fno:-P.R/(2*L.R*P.C),total,
    rms:sqrt(q),score:q/625,margin:min(...gap),min_cos,R}
}
if(op.action==="coarse"){
  const L=op.geometry?{old:range(12),...op.geometry}:layout()
  const v=measure(L,false,true)
  return {rms:v.rms,energy:v.rms**2/2,split:v.disp,work}
}
if(op.action==="audit"){
  const L=op.geometry||layout()
  const grid=op.grid||[16,64,32]
  return {baseAudit,results:independent(L,...grid),work}
}

throw Error("invalid action")
}
























