// Apply to the local quadratic only. A geometric score is evaluated separately.
import fs from 'node:fs';
import {dot,triangular,chol,form,inputs,materialBasis,coords,sample,bendZ,design,transferX,spectral,moment,retreat} from './w5_triple.mjs';
export {blendWeights,reconstruct,hullPrice,spheric,rank5,audit5,extHull,screenOne};
function workingSets(ext=false){
 let T=inputs(),read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
 if(ext){
    let a=read('runs/w5_scope.json'),wg={...read('glass.json'),...a.additional_index_only};
    for(let id of Object.keys({...a.zero,...a.absent,...a.additional_index_only})){
       T.wg[id]=wg[id];T.ab[id]=[0,0,0];
    }
 }
 return {T,cat:materialBasis(T)};
}
function test(key='KWp3',mode='branch',ext=false){
 const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
 const ckpt=key==='Ch8'?read('runs/w5_hull.json'):null;
 if(mode==='blend')return reconstruct(inputs(),ckpt||read('runs/w5_hull.json'));
 const parent=ckpt?{...ckpt.Ch8.state,phys:ckpt.Ch8.out.detail.phys}:read('runs/w5_'+key+'.json');
 let {T,cat}=workingSets(ext),sys=sample(T,parent,[1,3,4,5,6],1);
 if(mode==='branch')return rank5(sys,T,[6,4,3,5,1],3e-7,3e-7,.002847,15,1.45e8,null,0,1);
 if(mode==='audit')return [29717,94,7751,83137].map(x=>audit5(sys,T,x));
 if(mode==='ext')return extHull(sys,T,cat,{ridge:3.e-7,penalty:2.e-7});
 if(mode==='screen')return [1,3,4,5,6].map(k=>screenOne(sys,T,cat,k,{ridge:3.e-7,penalty:2.e-7},k===3?4:2,24));
 throw Error('mode');
}

function blendWeights(old,proposed,t){
 if(t===1||!old)return proposed;
 return proposed.map((q,i)=>{
   let m=new Map(old[i].map(([k,w])=>[k,w*(1-t)]));
   for(let [k,w]of q)m.set(k,(m.get(k)||0)+t*w);
   return Array.from(m).filter(([k,w])=>w>1e-14);
 });
}
function reconstruct(T,b){
 let e=null,err=0,seq=[];
 for(let k of ["Ch1","Ch2","Ch5","Ch6","Ch7","Ch8"]){
   let g=b[k],t=g.t,Q=b[g.key];
   e=blendWeights(e,Q.weights,t);
   let delta=0,d=e.map((l,j)=>{
       let i=[1,3,4,5,6][j],ref=coords(g.state.ns[i],g.state.al[i]);
       return ref.map((v,m)=>{
          let w=l.reduce((a,[k,t])=>a+t*coords(T.wg[k],T.ab[k])[m],0);
          return Math.abs(w-v);
       });
   });
   delta=Math.max(...d.flat());err=Math.max(delta,err);
   seq.push({k,t,delta,n:e.map(x=>x.length)});
 }
 return {weights:e,seq,err};
}
// Minimize the current positive quadratic over a product of list hulls.
// Each active atom is a real joint (index, absorption) spectrum.
// The gradient provides a valid affine price for bounding the remaining
// lists even when the hull solve hits its iteration cap.
function hullPrice(K,lists,tol=1.e-12,limit=180){
 let p=lists.length,N=1+p*6,t0=Date.now();
 const W=lists.map(g=>{
   let v=Infinity,k=null;
   for(let r of g.arr){
       let w=dot(r.v,r.v);
       if(w<v){k=r;v=w}
   }
   if(!k)throw Error('empty');
   return [{r:k,w:1.}];
 });
 let gap=Infinity,drop=0,iter=0;
 let line=(v,k,b=1)=>{for(let j=0;j<6;j++)v[k*6+j+1]*=b};
 let terms=null,g,val,tr=0;
 for(;iter<limit;iter++){
    let x0=new Array(N).fill(0);x0[0]=1;
    let dirs=[],id=[];
    W.forEach((ar,t)=>{
       let idx=1+t*6;
       for(let j=0;j<6;j++)x0[idx+j]=ar[0].r.v[j];
       for(let k=1;k<ar.length;k++){
          let v=new Array(N).fill(0);
          for(let j=0;j<6;j++)v[idx+j]=ar[k].r.v[j]-ar[0].r.v[j];
          dirs.push(v);id.push([t,k]);
       }
    });
    let y=W.map(z=>z.map((_,j)=>+!j));
    if(dirs.length){
       let Z=dirs.map(v=>K.map(a=>dot(a,v)));
       let s=Z.map((v,k)=>Math.sqrt(Math.max(1.e-28,dot(v,dirs[k]))));
       let H=Z.map((v,i)=>dirs.map((d,j)=>dot(v,d)/(s[i]*s[j])+(i===j?1e-12:0)));
       let L=chol(H);if(!L)throw Error('singular face');
       let ans=triangular(L,triangular(L,Z.map((w,i)=>-dot(w,x0)/s[i])),true);
       id.forEach(([t,k],i)=>{y[t][k]=ans[i]/s[i];y[t][0]-=y[t][k]});
    }
    let step=1.,gone=null;
    W.forEach((ar,t)=>ar.forEach(({w},k)=>{
       if(y[t][k]<-1e-10&&w/(w-y[t][k])<step){step=w/(w-y[t][k]);gone=[t,k]}
    }));
    W.forEach((ar,t)=>ar.forEach((q,k)=>q.w=Math.max(0,q.w+step*(y[t][k]-q.w))));
    if(gone){W[gone[0]].splice(gone[1],1);drop++;continue}

    let x=new Float64Array(N);x[0]=1;
    W.forEach((ar,t)=>{
       let a=ar.reduce((z,i)=>z+i.w,0);
       for(let q of ar){q.w/=a;for(let j=0;j<6;j++)x[t*6+j+1]+=q.w*q.r.v[j]}
    });
    g=K.map(v=>2*dot(x,v));val=.5*dot(g,x);
    let add=null,best=tol;gap=0;
    let mins=lists.map((a,t)=>{
        let m=Infinity,it=null,w=g.slice(t*6+1,t*6+7);
        for(let r of a.arr){let e=dot(r.v,w);if(e<m){m=e;it=r}}
        let z=dot(x.slice(t*6+1,t*6+7),w)-m;gap+=z;
        if(z>best&&!W[t].some(r=>it===r.r)){best=z;add=[t,it]}
        return m;
    });
    terms={x:Array.from(x),g,val,gap,mins,weights:W.map(z=>z.map(q=>[q.r.key,q.w]))};
    if(!add)break;
    W[add[0]].push({r:add[1],w:0});
 }
 if(!terms)throw Error('no prices');
 return {...terms,drop,iter,ms:Date.now()-t0};
}
function priced(prices,lists,K){
 let {x,g,val,mins}=prices,N=K.length;
 let count=0;
 for(let k=0;k<lists.length;k++){
    let {arr,R,h}=lists[k],n=R.length;
    if(n===N)continue;
    let b=val-dot(g.slice(1),x.slice(1))+mins.slice(k+1).reduce((a,v)=>a+v,0);
    let dx=x.slice(0,n);dx[0]=0;
    for(let i=1;i<n;i++){
       let u=dot(R[i],dx);b+=x[i]*u;
       R[i][0]=R[0][i]=.5*g[i]-u;
    }
    R[0][0]=b;
    for(let a of arr)a.c=dot(a.v,R.slice(h).map(q=>dot(q.slice(h),a.v)))+2*dot(R[0].slice(h),a.v);
 }
}
// Partial minimization of a positive quadratic gives a lower bound for
// every completion. Constants are the homogeneous coordinate at index 0.
function prefixMatrices(P){
 const p=(P.length-1)/6,pre=[];
 for(let b=p;b>0;b--){
    let j=P.length-6,S=P.slice(j).map(x=>x.slice(j)),L=chol(S);
    if(!L)throw Error('slot '+b+' indefinite');
    let U=P.slice(0,j).map(x=>triangular(L,x.slice(j)));
    let Q=P.slice(0,j).map((v,i)=>v.slice(0,j).map((y,k)=>y-dot(U[i],U[k])));
    pre.unshift(P);P=Q;
 }
 return [P[0][0],pre];
}
function spheric(K,sys,cat,order,ceiling,keep=16,budget=3.e7,filter=null,minimum=0){
 let t0=Date.now(),p=order.length,n=sys.slots.length;
 let I=order.map(i=>sys.slots.indexOf(i));
 if(I.includes(-1))throw Error('site');
 let pp=[0,...I.flatMap(i=>[1,2,3,4,5,6].map(x=>6*i+x))];
 let blocks=pp.map(i=>pp.map(j=>K[i][j]));
 let [root,pre]=prefixMatrices(blocks);
 const lists=order.map((k,i)=>{
   let b=sys.ss[I[i]],R=pre[i],h=6*i+1;
   let arr=[],F=filter?.[k]||null;
   let common=R.slice(0,h).map(a=>a.slice(h));
   for(let a of cat){
      const z=a.q,v=z.map((y,j)=>y-b[j]),nd=1+5/z[0],V=50/z[1];
      if(F&&(nd<F[0]||nd>F[1]||V<F[2]||V>F[3]))continue;
      let a0=dot(v,R.slice(h).map(q=>dot(q.slice(h),v)));
      let c=2*dot(common[0],v)+a0;
      arr.push({v,c,key:a.key,changed:v.some(y=>Math.abs(y)>1.e-9)});
   }
   const size=arr.length;
   let M=Array.from({length:6},(_,j)=>Float64Array.from(arr,t=>t.v[j]));
   return {arr,R,M,size,h,m:0};
 });
 const prices=hullPrice(blocks,lists);priced(prices,lists,blocks);
 let tmp=new Float64Array(1+6*p);tmp[0]=1;
 let top=[],cap=ceiling,work=0,cut=false,ix=[],nodes=new Array(p).fill(0);

 function visit(k,changed){
    let {arr,R,M,h,size}=lists[k];
    let c=0;for(let i=0;i<h;i++){let a=0;for(let j=0;j<h;j++)a+=R[i][j]*tmp[j];c+=tmp[i]*a}
    let a=0,b=0,g=0,d=0,e=0,f=0;
    for(let i=1;i<h;i++){
       let z=tmp[i]*2,q=R[i];
       a+=z*q[h];b+=z*q[h+1];g+=z*q[h+2];d+=z*q[h+3];e+=z*q[h+4];f+=z*q[h+5];
    }
    const A=M[0],B=M[1],G=M[2],D=M[3],E=M[4],F=M[5];nodes[k]++;
    const y=[];
    work+=size;
    if(work>budget){cut=true;return}
    let rest=p-1-k;
    for(let i=0;i<size;i++){
       let cost=c+arr[i].c+a*A[i]+b*B[i]+g*G[i]+d*D[i]+e*E[i]+f*F[i];
       if(cost<=cap+1e-12&&changed+rest+(arr[i].changed?1:0)>=minimum)y.push([cost,i]);
    }
    y.sort((u,v)=>u[0]-v[0]);
    for(let j=0;j<y.length;j++){
       let [value,i]=y[j];
       if(value>cap+1.e-12||cut)return;
       let el=arr[i];
       ix[k]=el.key;
       if(k===p-1){
          top.push({value,ids:ix.slice()});
          top.sort((u,v)=>u.value-v.value);if(top.length>=keep){top=top.slice(0,keep);cap=top[keep-1].value}
       }else{
         tmp.set(el.v,h);visit(k+1,changed+(el.changed?1:0));
       }
    }
 }
 visit(0,0);
 return {order,cap,prices,ceiling,cut,work,root,top,nodes,size:lists.map(q=>q.size),elapsed:Date.now()-t0};
}
function rank5(sys,T,order=[6,4,3,5,1],ridge=3.e-7,penalty=6.e-7,cap=.002865,keep=12,budget=3e7,filter=null,minimum=1,kind=1){
 const m=form(sys,ridge),cat=materialBasis(T),d=sys.ss.flat().map(v=>0);
 const A=m.inner(d),P=m.patch(A.active),K=m.K;
 let U=K.map((v,i)=>v.map((f,j)=>f+kind*(P[i][j]-f)+(1-kind)*(i==0&&j==0?A.coeff[0]:i==0?.5*A.coeff[j]:j==0?.5*A.coeff[i]:0)));
 let scale=[1,.24,.27,.018,.012,.014];
 for(let i=1;i<U.length;i++)U[i][i]+=penalty/(scale[(i-1)%6]**2);
 let q=spheric(U,sys,cat,order,cap,keep,budget,filter,minimum);
 let top=q.top.map(p=>{
    let md={};order.forEach((k,i)=>md[k]=p.ids[i]);
    let y=sys.slots.flatMap((k,i)=>k in md?coords(T.wg[md[k]],T.ab[md[k]]).map((v,j)=>v-sys.ss[i][j]):sys.ss[i].map(v=>0));
    return {...p,...m.inner(y)}
 });
 top.sort((a,b)=>a.primal-b.primal);
 return {...q,top,active:A.active,free:order,lock:{},penalty,ridge,scale,kind,filter,minimum};
}function audit5(sys,T,seed=29717,keep=8){
 const cat=materialBasis(T),m=form(sys,3.e-7),sol=m.inner(new Array(sys.ss.length*6).fill(0)),P=m.patch(sol.active);
 let K=P.map((v,i)=>v.map((x,k)=>x+((i===k&&i)?(.0000004/([1,.24,.27,.018,.012,.014][(i-1)%6]**2)):0.)));
 let init=seed;
 let L=[];
 for(let w=0;w<7;w++){seed=(Math.imul(1664525,seed)+1013904223)>>>0;L.push(cat[seed%cat.length]);}
 const order=[6,4,3,5,1];
 let exact=[],p=0;
 function branch(v,keys){
    if(keys.length===order.length){
       let d=dot(v,K.map(x=>dot(x,v)));p++;
       exact.push({value:d,ids:keys});return;
    }
    let u=sys.ss[keys.length];
    for(let a of L)branch(v.concat(a.q.map((y,i)=>y-u[i])),keys.concat(a.key));
 }
 branch([1],[]);
 exact.sort((a,b)=>a.value-b.value);
 let q=spheric(K,sys,L,order,Infinity,keep);
 let diff=0;
 for(let i=0;i<keep;i++){
    let t=q.top[i],k=sys.slots.map(v=>t.ids[order.indexOf(v)]);
    if(k.join()!==exact[i].ids.join())throw Error('wrong keys');
    diff=Math.max(diff,Math.abs(q.top[i].value-exact[i].value));
 }
 return {init,checked:p,work:q.work,cut:q.cut,keys:q.top[0].ids,diff,gap:q.prices.gap,prices:q.prices.iter};
}// Fully corrective conditional gradient on a product of 6-D spectra hulls.
// Every current point is an actual Cartesian convex combination. Evaluate
// the geometry QP again at every line-search step when contacts change.
function extHull(sys,T,cat,opts={}){
 const {ridge=3e-7,penalty=5e-7,scale=[1,.24,.27,.018,.012,.014],limit=100,
        tol=3e-11,filter=null,seed=null}=opts;
 let t0=Date.now(),nz=sys.z.length,
     H=sys.H.map((r,i)=>r.map((v,k)=>i===k&&i>=nz?v+penalty/(scale[(i-nz)%6]**2):v)),
     form0={...sys,H},m=form(form0,ridge),n=sys.slots.length,d0=sys.ss;
 const name=(k)=>Array.isArray(k)?k[0]:k;
 let lists=sys.slots.map((v,j)=>{
   let bound=filter?.[v],fixed=opts.fix?.[v],L=cat.filter(t=>{
      if(fixed)return t.key===fixed;
      let nd=1+5/t.q[0],V=50/t.q[1];
      return !bound||nd>=bound[0]&&nd<=bound[1]&&V>=bound[2]&&V<=bound[3];
   });
   return L.map(t=>({v:t.q.map((x,i)=>x-d0[j][i]),id:t.key}));
 });
 let W=lists.map((L,j)=>{
   if(!opts.fix?.[sys.slots[j]]&&seed?.[j])return seed[j].map(([id,w])=>{let a=L.find(q=>q.id===id);if(!a)throw Error(id);return {...a,w}});
   let v=Infinity,k=null;for(let a of L){let q=dot(a.v,a.v);if(q<v){v=q;k=a}}
   if(!k)throw Error('empty list');return [{...k,w:1}];
 });
 let evals=0,changes=0,invalid=0,err=0,work=0,full=0;
 function normalize(){
   for(let j=0;j<W.length;j++){
      W[j]=W[j].filter(v=>v.w>1.e-12);
      let total=W[j].reduce((q,s)=>q+s.w,0);
      for(let a of W[j])a.w/=total;
      W[j].sort((a,b)=>b.w-a.w);
   }
 }
 function spectral0(){
    return W.flatMap(g=>g[0].v.map((_,i)=>g.reduce((w,t)=>w+t.w*t.v[i],0)));
 }
 function value(d){
   let y=m.inner(d);evals++;
   if(y.gap< -1.e-7||y.stat>1.e-7||Math.abs(y.lower-y.primal)>1.e-8)invalid++;
   let z=[1,...d],g=m.K.slice(1).map((v,j)=>2*dot(z,v)+y.coeff[j+1]);
   return {g,y,d,val:y.primal};
 }
 let track=[],current=value(spectral0()),done=false,dualgap=Infinity,lastLower=-Infinity;

 for(let it=0;it<=limit;it++){
    let {g,y,d,val}=current;
    let pick=null,benefit=0,away=0;dualgap=0;
    for(let j=0;j<n;j++){
       let u=g.slice(6*j,6*j+6),base=dot(u,d.slice(6*j,6*j+6)),lo=base;
       work+=lists[j].length;
       for(let z of lists[j]){
          let w=dot(u,z.v);lo=Math.min(lo,w);
          if(base-w>benefit){pick=[j,z];benefit=base-w}
       }
       dualgap+=base-lo;
       for(let z of W[j])away=Math.max(away,Math.abs(dot(z.v,u)-base));
    }
    // This lower bound uses only the (nonnegative) multiplier supplied by
    // the last geometry solve. Keep the primal gap as an additional check.
    lastLower=Math.max(lastLower,y.lower-dualgap);
    track.push([val,dualgap,away,evals,y.gap,W.map(v=>v.length)]);
    if(dualgap<tol||val-lastLower<tol){done=true;break}
    if(it===limit||!pick)break;
    let [j,z]=pick,idx=W[j].findIndex(w=>w.id===z.id);
    if(idx<0&&away<Math.max(benefit*3.,tol)){W[j].push({...z,w:0});idx=W[j].length-1}
    let cols=[],map=[];
    for(let a=0;a<n;a++){
       for(let l=1;l<W[a].length;l++){
          let col=d.map(()=>0);
          for(let i=0;i<6;i++)col[a*6+i]=W[a][l].v[i]-W[a][0].v[i];
          cols.push(col);map.push([a,l]);
       }
    }
    let dw=W.map(ar=>ar.map(()=>0)),step=1,go=0,dir=d.map(()=>0);
    if(cols.length){
       let P=m.patch(y.active).slice(1).map(v=>v.slice(1)),V=cols.map(v=>P.map(row=>dot(v,row)));
       let s=V.map((a,k)=>Math.sqrt(Math.max(1e-28,dot(cols[k],a))));
       let Q=chol(cols.map((v,i)=>V.map((w,l)=>dot(v,w)/(s[i]*s[l])+(i===l?2e-11:0))));
       if(Q){
          let a=triangular(Q,triangular(Q,cols.map((v,i)=>-.5*dot(v,g)/s[i])),true);
          for(let i=0;i<a.length;i++){
             let [b,k]=map[i],v=a[i]/s[i];
             dw[b][k]+=v;dw[b][0]-=v;
             for(let m=0;m<d.length;m++)dir[m]+=v*cols[i][m];
          }
          for(let b=0;b<W.length;b++)for(let i=0;i<W[b].length;i++)if(dw[b][i]<0)
            step=Math.min(step,-W[b][i].w/dw[b][i]);
          go=-dot(dir,g);
       }
    }

    if(go*step<Math.min(benefit*.01,1.e-14)){
       if(idx<0){idx=W[j].length;W[j].push({...z,w:0})}
       dw=W.map((a,k)=>a.map((t,i)=>k===j?Number(i===idx)-t.w:0));
       dir=d.map((w,k)=>Math.floor(k/6)===j?z.v[k%6]-w:0);
       let G=m.patch(y.active).slice(1).map(r=>r.slice(1));
       step=Math.min(1.,benefit/(2*Math.max(1e-30,dot(dir,G.map(r=>dot(dir,r))))));
       go=benefit;full++;
    }
    let trial=null;
    for(let back=0;back<12;back++){
       trial=value(d.map((x,i)=>x+step*dir[i]));
       if(trial.val<=val-.001*go*step+1e-16)break;
       step*=.5;trial=null;
    }
    if(!trial){normalize();break}
    if(trial.y.active.join()!=current.y.active.join())changes++;
    for(let a=0;a<W.length;a++)for(let b=0;b<W[a].length;b++)W[a][b].w+=step*dw[a][b];
    normalize();current=trial;
 }
 let re=spectral0();err=Math.max(...re.map((v,i)=>Math.abs(v-current.d[i])));
 return {...current,dualgap,done,lastLower,err,track,evals,changes,full,work,invalid,elapsed:Date.now()-t0,
    args:opts,lists:lists.map(x=>x.length),weights:W.map(z=>z.map(t=>[t.id,t.w]))};
}// A lower certificate for a discrete site with all other free sites
// allowed in their paired spectral hulls. Only a local quadratic bound.
function screenOne(sys,T,cat,k,opts={},num=4,cap=28){
 let t0=Date.now(),s=sys.slots.indexOf(k),nz=sys.z.length,n=sys.c.length-nz;
 if(s<0||opts.fix?.[k])throw Error('fixed');
 const {ridge=3e-7,penalty=5e-7,scale=[1,.24,.27,.018,.012,.014]}=opts;
 const H=sys.H.map((r,i)=>r.map((v,j)=>i===j&&i>=nz?v+penalty/(scale[(i-nz)%6]**2):v)),m=form({...sys,H},ridge);
 let order=sys.slots.map((x,i)=>i).filter(i=>!opts.fix?.[sys.slots[i]]&&i!==s);
 order.unshift(s);let idx=[0,...order.flatMap(i=>[1,2,3,4,5,6].map(j=>6*i+j))];
 let C=idx.map(i=>idx.map(j=>m.K[i][j])),R=prefixMatrices(C)[1][0].slice(1).map(r=>r.slice(1));
 let sample=sys.ss[s],L=cat.map(t=>({id:t.key,v:t.q.map((v,i)=>v-sample[i]),price:-Infinity}));
 let current=extHull(sys,T,cat,opts),initial=current,evals=current.evals,Ks=[],seen={},top=[],result=[],finished=false;
 let cutoff=Infinity,j=0,invalid=0;
 for(;j<=cap;j++){
    let u=current.d.slice(6*s,6*s+6),g=current.g.slice(6*s,6*s+6),local=current.y.lower-current.dualgap;
    // current gap excludes the fixed position on all except the root.
    if(j===0){
       let adj=Math.max(...L.map(t=>dot(g,u)-dot(g,t.v)));
       local+=adj;
    }
    for(let t of L){
       if(seen[t.id])continue;
       let v=t.v.map((a,i)=>a-u[i]);
       t.price=Math.max(t.price,local+dot(g,v)+dot(v,R.map(row=>dot(v,row))));
    }
    L.sort((a,b)=>a.price-b.price);
    let a=L.find(t=>!seen[t.id]);
    if(!a||a.price>=cutoff+1.e-11){finished=true;break}
    if(j===cap)break;
    let near=initial.weights,best=Infinity;
    for(let z of Ks){
      let d=0;
      for(let i=0;i<3;i++)d+=(z.d[6*s+i]-a.v[i])**2;
      if(d<best){best=d;near=z.weights}
    }
    current=extHull(sys,T,cat,{...opts,seed:near,fix:{...opts.fix,[k]:a.id}});
    evals+=current.evals;
    let valid=current.err<1.e-8&&current.y.stat<1.e-7&&current.y.gap>=-1.e-7&&Math.abs(current.val-current.y.lower)<1.e-8;
    if(current.val+2.e-9<a.price&&valid)throw Error('nonmonotone '+a.id+' '+current.val+' '+a.price);

    let b={id:a.id,before:a.price,lower:current.y.lower-current.dualgap,val:current.val,valid,steps:current.evals,err:current.err,gap:current.dualgap};
    seen[a.id]=true;result.push(b);
    if(valid){top.push({...b,sol:current});top.sort((a,b)=>a.val-b.val);if(top.length>=num){top=top.slice(0,num);cutoff=top[num-1].val}}
    else invalid++;
    Ks.push(current);
 }
 let unknown=L.filter(t=>!seen[t.id]);
 let lower=Math.min(...result.map(b=>b.lower),...unknown.map(t=>t.price));
 return {k,opts,root:initial.val,rootGap:initial.dualgap,screened:L.length,finished,invalid,elapsed:Date.now()-t0,evals,cutoff,lower,
    unresolved:unknown.filter(v=>v.price<cutoff).length,candidates:unknown.slice(0,3),result,top};
}if(process.argv[1]?.endsWith('w5_hull.mjs')){
 const [key,mode,ext]=process.argv.slice(2);
 console.log(JSON.stringify(test(key,mode,ext==='expanded')));
}
