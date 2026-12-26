"use strict";
const byId = id => document.getElementById(id);
const data = JSON.parse(byId("values").textContent);
const labels = {
  ngm6:"NGM6",ngm4:"NGM4",visible:"LL",bare:"无闭合",aligned:"band · 对齐",
  dynamic:"动态 Leith",sdmm2:"SDMM-2",ngmr:"NGMR",jh:"Jansen–Held",
  smag:"Smagorinsky",leith:"Leith",fast:"fast",balance:"双收支",line:"单层方环",
  ring:"每步重建",stage:"每级更新",quick:"fast · 减步",strong_tail:"fast · 加强尾耗散",
  exponential:"指数滤波",ngmr_econ:"NGMR · 减步",sdmm2_econ:"SDMM-2 · 减步",
  wave:"wave",wave_line:"wave · 单层",wave128:"wave · 128 步",wave_line128:"单层 · 128 步",
  wave_ngm6:"NGM6 · 两层",wave_jh:"Jansen–Held · 两层",ngm6_guard:"NGM6 · 加保护",
  jh_guard:"Jansen–Held · 加保护",plain:"fast · 关闭保护",jh40:"Jansen–Held · 40 步",
  larger:"LL · 内部 96²",larger_fast:"fast · 内部 96²"
};
const windows = {
  steady64:"常规长窗 · 64²",steady32:"常规长窗 · 32²",wide64:"宽滤波 · 64²",wide32:"宽滤波 · 32²",
  stress64:"低预算 · 64²",stress32:"低预算 · 32²",margin64:"放宽步数 · 64²",
  pressure:"第二轮 · 验证集起点",late:"第二轮 · 测试集后段",revisit:"第二轮 · 复用测试起点"
};
const nameOf = key => labels[key] || key;
const fmt = (x,d=4) => Number.isFinite(x) ? x.toFixed(d).replace("-","−") : "—";
const pct = (x,d=1) => Number.isFinite(x) ? fmt(100*x,d)+"%" : "—";
const signed = x => (x>0?"+":"")+fmt(x);
const signClass = x => x>0?"good":x<0?"bad":"";
const same = (a,b) => a && b && ["wall","device","work"].every(k=>a[k]<=b[k]);
const caption = (head,body) => `<table><thead><tr>${head.map(v=>`<th scope="col">${v}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table>`;
const row = (values,klass="") => `<tr class="${klass}">${values.map(v=>`<td>${v}</td>`).join("")}</tr>`;
function choices(id,keys,text,selected){
  const el=byId(id);
  el.replaceChildren(...keys.map(k=>new Option(text(k),k)));
  el.value=selected;
}
function compareChart(){
  const c=data.long[byId("group").value], a=byId("trial").value, b=byId("base").value;
  const holder=byId("graph"), bias=byId("bias").checked;
  const ids=c.shells.public.map((_,i)=>i);
  const common=ids.filter(i=>c.shells[a][i] && c.shells[b][i]);
  const survivors=k=>ids.filter(i=>c.shells[k][i]);
  let used=[a,b].filter((k,i,items)=>items.indexOf(k)===i && c.meta[k].ok>0);
  const tracks=common.length?common:used.length?survivors(used[0]):[];
  if(!tracks.length||(!common.length && used.length>1)){
    byId("legend").textContent="";
    holder.innerHTML="<p class='note'>没有可配对的完整时间窗，不能绘制对照谱。</p>";
    byId("spectral").textContent="";
    return;
  }
  const energy=k=>c.shells.public[0].map((_,r)=>tracks.reduce((v,i)=>v+c.shells[k][i][r],0)/tracks.length);
  const ref=energy("public");
  const label=k=>k==="public"?"公开参考":nameOf(k);
  const color=k=>k==="public"?"var(--ink)":k===a?"var(--accent)":"var(--warm)";
  const domain=["public",...used];
  byId("legend").innerHTML=domain.map(k=>`<span class="${k==="public"?"":k===a?"a":"b"}"><i></i>${label(k)}</span>`).join("");
  byId("spectral").textContent=`取${common.length?"共同完成的":nameOf(used[0])+" 完成的"} ${tracks.length} 条轨道，先按时间求均谱再按轨道平均。${bias?"零线表示与参考一致。":"纵轴为对数刻度。"}图上的均谱与先逐轨计分的误差表口径不同。`;
  const lines=domain.map(k=>energy(k).map((v,i)=>bias?Math.log(v/ref[i]):Math.log10(v)));
  const width=Math.floor(holder.getBoundingClientRect().width), height=width<385?220:251;
  if(width<100) return;
  const left=bias?50:45,right=13,top=24,bottom=height-34;
  const max=Math.max(...lines.flat()),min=Math.min(...lines.flat());
  const limit=Math.max(.08,Math.max(max,-min)*1.1);
  const lo=bias?-limit:Math.floor(min),hi=bias?limit:Math.ceil(max);
  const tx=i=>left+i/(ref.length-1)*(width-left-right);
  const ty=y=>bottom-(y-lo)/(hi-lo)*(bottom-top);
  const ticks=bias?[-.8,-.4,0,.4,.8].map(v=>limit*v):Array.from({length:hi-lo+1},(_,i)=>lo+i).filter((_,i)=>!(i%Math.max(1,Math.ceil((hi-lo)/6))));
  const line=(x1,y1,x2,y2)=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="var(--rule)"/>`;
  const text=(x,y,t,align="end")=>`<text x="${x}" y="${y}" text-anchor="${align}" fill="var(--muted)" font-size="12">${t}</text>`;
  let svg=text(1,14,bias?"ln(均谱 / 参考)":"log₁₀ E(k)","start");
  for(const t of ticks){
    svg+=line(left,ty(t),width-right,ty(t))+text(left-8,ty(t)+4,bias?fmt(t,2):fmt(t,0));
  }
  for(const i of [1,...[1,2,3,4].map(v=>ref.length*v/4)]){
    svg+=line(tx(i-1),bottom,tx(i-1),bottom+4)+text(tx(i-1),bottom+18,i,"middle");
  }
  svg+=text((left+width-right)/2,bottom+33,"波数壳 k","middle");
  lines.forEach((values,j)=>{
    const k=domain[j],d=values.map((v,i)=>`${i?"L":"M"}${tx(i).toFixed(1)} ${ty(v).toFixed(2)}`).join(" ");
    svg+=`<path d="${d}" stroke="${color(k)}" fill="none" stroke-linejoin="round" stroke-width="${k===a?2.7:1.7}" ${k===b && k!==a?'stroke-dasharray="6,4"':""}/>`;
  });
  holder.innerHTML=`<svg role="img" aria-label="${domain.map(label).join("、")} 的${bias?"能谱偏差":"分壳均谱"}" width="${width}" height="${height}">${svg}</svg>`;
}
const peer=[["对数谱误差",0],["能谱相对误差",1],["拟涡能谱相对误差",2],
            ["能量漂移",5],["拟涡能漂移",6],["首档涡量相对误差",7]];
function details(c,a,b){
  const m=c.meta[a], r=c.meta[b], p=c.pairs[a][b];
  const label=nameOf(a), limit=nameOf(b), count=c.count;
  const paired=p? [p.a,p.b]:a===b&&m.ok?[m.scores,m.scores]:[[],[]];
  const raw=peer.map(([t,k])=>row([t,fmt(paired[0][k]),fmt(paired[1][k])])).join("");
  const info=[
    ["完成 / 总数",m.ok+"/"+count,r.ok+"/"+count],
    ["收缩次数",m.projects,r.projects],
    ["最小收缩系数",fmt(m.scale),fmt(r.scale)],
    ["同步墙钟 · 秒",fmt(m.wall,2),fmt(r.wall,2)],
    ["CUDA · 秒",fmt(m.device,2),fmt(r.device,2)],
    ["等效实 FFT · 百万",fmt(m.work/1e6,3),fmt(r.work/1e6,3)],
    ["含初次准备 · 秒",fmt(m.job,2),fmt(r.job,2)]
  ];
  if(m.restart || r.restart) info.push(["另计重建计划 · 秒",fmt(m.restart,3),fmt(r.restart,3)]);
  byId("matched").innerHTML=caption(["指标",`<span class="a">${label}</span>`,`<span class="b">${limit}</span>`],raw+info.map(v=>row(v)).join(""));
  let verdict;
  if(a===b) verdict=`${label} 完成 ${m.ok} / ${count} 条，当前预算与候选相同。`;
  else if(!p) verdict=`${label} 完成 ${m.ok} 条，${limit} 完成 ${r.ok} 条，无法比较同窗精度。`;
  else {
    const delta=1-p.a[0]/p.b[0];
    verdict=`在共同完成的 ${p.n} 条上，${label} 的对数谱误差比 ${limit} ${delta>0?"低":"高"} ${pct(Math.abs(delta))}。`;
  }
  byId("verdict").textContent=verdict;
  const failed=["wall","device","work"].map((key,i)=>m[key]>r[key]?["墙钟","CUDA","变换量"][i]:"").filter(Boolean);
  const stability=m.ok===r.ok?(m.ok===count?"两边均未失稳，无法确认生存率提高。":"双方完成数相同。"):
        `失败 ${count-m.ok} 对 ${count-r.ok} 条。`;
  const key=byId("group").value;
  const selection=key==="revisit"?"探索性复测":a===c.main && c.primary.includes(b) && ["steady64","stress64","pressure","late"].includes(key)?"协议主比较":"补充比较";
  const timing=failed.length?`超出${failed.join("、")}预算`:"三项成本均在预算内";
  byId("comparison").textContent=`${selection}。${timing}，同步用时为对照的 ${pct(m.wall/r.wall)}。${a===b?"":stability}${m.native!==r.native?"内部网格不同，不能作同分辨率声明。":""}`;
  byId("ci").textContent=p ? `对照减候选的对数谱误差为 ${signed(p.b[0]-p.a[0])}，配对重采样的 95% 区间为 [${fmt(p.low)}, ${fmt(p.high)}]。候选误差更低的有 ${p.wins} / ${p.n} 条。计时和失败数始终覆盖全体。` :
       (a===b?"可在上方选择另一种预算方法。":"没有共同完成的轨道。破折号表示不能计算配对误差。");
}

let expanded=false;
function rankList(c,a,b){
  const budget=c.meta[b],keys=Object.keys(c.meta);
  const ok=k=>same(c.meta[k],budget);
  const eligible=keys.filter(k=>ok(k)&&c.meta[k].ok===c.count && c.meta[k].native===c.n);
  const err=k=>c.meta[k].scores[0]??Infinity;
  const order=(x,y)=>c.meta[y].ok-c.meta[x].ok||err(x)-err(y)||c.meta[x].wall-c.meta[y].wall;
  keys.sort(order);
  const win=eligible.sort(order)[0];
  byId("frontier").textContent=(win?`满足三项预算、同网格且全部完成的方法有 ${eligible.length} 种。对数谱误差最低的是 ${nameOf(win)}（${fmt(err(win))}）。`:
    "没有在三项预算内且同网格、全员完成的方法。")+" 下表误差按各方法自身的完成者统计。点击一行核对配对结果。";
  const shortlist=keys.filter((k,i)=>i<5 || [a,b,win,"band","jh","ngm6"].includes(k));
  const show=expanded?keys:shortlist;
  const max=Math.max(1e-8,...show.map(k=>isFinite(err(k))?err(k):0));
  let lines='<div class="rank"><span>方法 · 每档步数</span><span>对数谱误差 ↓</span><span>完成</span><span>秒</span><span>预算</span></div>';
  show.forEach(k=>{
    const s=c.meta[k],steps=s.pulse?`前 ${s.pulse} 档 ${s.k*2}，其后 ${s.k}`:`${s.k} 步`;
    const measure=isFinite(err(k))?`<span class="track"><i style="width:${100*err(k)/max}%"></i></span>${fmt(err(k))}`:"—";
    lines+=`<button type="button" class="rank" aria-pressed="${k===a}" data-key="${k}"><span>${k===a?"✓ ":""}${nameOf(k)} <small>${steps}</small></span>
     <span class="${isFinite(err(k))?"measure":""}">${measure}</span>
     <span class="${s.ok<c.count?"bad":""}">${s.ok}/${c.count}</span>
     <span>${fmt(s.wall,1)}</span><span class="${ok(k)?"good":"bad"}">${k===b?"预算基准":ok(k)?"预算内":"超预算"}</span></button>`;
  });
  byId("ranks").innerHTML=lines;
  byId("expand").hidden=shortlist.length>=keys.length;
  byId("expand").setAttribute("aria-expanded",String(expanded));
  byId("expand").textContent=expanded?"收起对照":`查看全部 ${keys.length} 种方法`;
}
function updateLong(){
  const c=data.long[byId("group").value],a=byId("trial").value,b=byId("base").value;
  details(c,a,b);
  rankList(c,a,b);
  compareChart();
}
function group(){
  const key=byId("group").value,c=data.long[key],keys=Object.keys(c.meta);
  choices("base",keys,nameOf,c.base);
  choices("trial",keys,nameOf,c.main);
  const source=key==="pressure"?"验证集 1–39":"测试集";
  const note=key==="revisit"?"复用首轮起点，属探索性复测。":key==="late"?"与首轮同轨道，另取后段。":"";
  byId("conditions").textContent=`KF256 ${source} · ${c.count} 条轨道 · 滤宽 ${c.cells} 格 · 从第 ${c.origin} 帧推进 ${c.horizon} 个档距，统计第 ${c.origin+c.burn}–${c.origin+c.horizon} 帧。每档约 0.9993 个时间单位。${note}`;
  byId("costlink").href=c.path+"/times.csv";
  byId("long").querySelector(".source").href=c.path.includes("/sweep/")?"experiments/sweep/LOCK.md":"experiments/climate/PLAN.md";
  expanded=false;
  updateLong();
}
function shortWindow(){
  const entries=Object.entries(data.short[byId("grid").value]).sort((a,b)=>a[1].first-b[1].first);
  const rows=entries.map(([k,v])=>row([nameOf(k),fmt(v.first,5),fmt(v.last,5),fmt(v.wall,2)],k==="fast"?"active-row":"")).join("");
  byId("shorttable").innerHTML=caption(["方法","首档 ↓","第五档 ↓","同步秒 ↓"],rows);
  const m=Object.fromEntries(entries);
  const gain=1-m.fast.first/m.ngm6.first;
  byId("shortnote").textContent=`首档误差最低的是 ${nameOf(entries[0][0])}。fast 相比 NGM6 的首档误差${gain>0?"降低":"增加"} ${pct(Math.abs(gain))}。全部方法在这 5 档内均完成了预测。`;
}

const avg=(frames,k,idx=0)=>frames.reduce((v,f)=>v+f.scores[k][idx],0)/frames.length;
function renderMaps(bytes,a,b){
  const style=getComputedStyle(document.documentElement);
  function rgb(prop){
    const hex=style.getPropertyValue("--"+prop).trim();
    return [1,3,5].map(i=>parseInt(hex.slice(i,i+2),16));
  }
  const mid=rgb("zero"),pos=rgb("pos"),neg=rgb("neg");
  const palette=Array.from({length:255},(_,i)=>{
    const t=(i-127)/127,w=Math.asinh(4*Math.abs(t))/Math.asinh(4);
    return mid.map((v,k)=>Math.round(v*(1-w)+(t>0?pos:neg)[k]*w));
  });
  ["refimg","controlimg","modelimg"].forEach((id,i)=>{
    const index=data.atlas.order.indexOf(["FDNS",b,a][i]),start=index*16384;
    const ctx=byId(id).getContext("2d");
    const frame=ctx.createImageData(128,128);
    for(let y=0;y<128;y++){
      for(let x=0;x<128;x++){
        const value=bytes[start+y*128+x];
        const p=4*((127-y)*128+x);
        frame.data.set(palette[value+127],p);
        frame.data[p+3]=255;
      }
    }
    ctx.putImageData(frame,0,0);
  });
}
let version=0;
const cache=new Map();
async function atlas(){
  const index=++version;
  const c=Number(byId("case").value), t=Number(byId("frame").value);
  const a=byId("model").value,b=byId("control").value;
  const d=data.atlas,part=d.frames.slice((c-1)*20,c*20),f=part[t];
  const difference=avg(d.frames,a)-avg(d.frames,b);
  const wins=d.frames.filter(r=>r.scores[a][0]>r.scores[b][0]).length;
  byId("frameLabel").value=String(t).padStart(2,"0");
  byId("aggregate").textContent=`四例等权，${a} 的相关为 ${fmt(avg(d.frames,a),6)}，${b} 为 ${fmt(avg(d.frames,b),6)}。`;
  byId("caseLabel").textContent=`差值 ${signed(difference)}，候选在 ${wins} / 80 帧上更高。工况 ${c} 的 20 帧均值分别为 ${fmt(avg(part,a))} 和 ${fmt(avg(part,b))}。下方标注当前帧的全场相关。`;
  byId("controlTitle").innerHTML=`${b}<span>r = ${fmt(f.scores[b][0])}</span>`;
  byId("modelTitle").innerHTML=`${a}<span>r = ${fmt(f.scores[a][0])}</span>`;
  const lim=Number(f.limit.toPrecision(3));
  byId("neg").textContent=`回传 −${lim}`;
  byId("pos").textContent=`+${lim} 正向`;
  byId("imgcaption").textContent=`显示${f.n===128?"完整 128² 粗场":"512² 粗场的中心 128² 区域"}，向上为正 y。共用参考区域绝对值的第 99 百分位截断，反双曲正弦色阶。图像为 8 位显示量，数值评分来自量化前的全场。`;
  const all=d.order.slice(1).sort((i,j)=>avg(d.frames,j)-avg(d.frames,i));
  byId("summarytable").innerHTML=caption(["方法","相关 ↑","相对误差 ↓","符号一致","128² 毫秒","512² 毫秒"],all.map(k=>row([k,fmt(avg(d.frames,k)),fmt(avg(d.frames,k,1)),pct(avg(d.frames,k,2)),fmt(d.cost["128"][k],3),fmt(d.cost["512"][k],2)],k===a?"active-row":k===b?"b":"")).join(""));
  const fail=byId("imgerror");
  try{
    const key=c*20+t;
    if(!cache.has(key)){
      const packed=Uint8Array.from(atob(f.image),s=>s.charCodeAt(0));
      const stream=new Blob([packed]).stream().pipeThrough(new DecompressionStream("deflate"));
      const img=new Int8Array(await new Response(stream).arrayBuffer());
      if(img.length!==d.order.length*16384) throw Error("incomplete");
      cache.set(key,img);
    }
    if(index===version){
      renderMaps(cache.get(key),a,b);
      fail.hidden=true;
    }
  }catch(e){
    fail.textContent="浏览器无法解压局部传输图。可在新版 Chromium 或 Firefox 中查看，表格计算仍然有效。";
    fail.hidden=false;
  }
}
const groups=Object.keys(data.long);
choices("group",groups,k=>windows[k],groups[0]);
choices("model",["band","tight","patch","patch9"],nameOf,"band");
choices("control",["NGM6","LL","NGM4"],nameOf,"NGM6");
byId("group").addEventListener("change",group);
for(const k of ["base","trial"]) byId(k).addEventListener("change",updateLong);
byId("expand").addEventListener("click",()=>{expanded=!expanded;updateLong()});
byId("bias").addEventListener("change",compareChart);
byId("ranks").addEventListener("click",event=>{
  const button=event.target.closest("button[data-key]");
  if(!button)return;
  const key=button.dataset.key;
  const focus=button.matches(":focus-visible");
  byId("trial").value=key;
  updateLong();
  if(focus) byId("ranks").querySelector('[data-key="'+key+'"]').focus({preventScroll:true});
});
byId("grid").addEventListener("change",shortWindow);
for(const id of ["case","control","model"]) byId(id).addEventListener("change",atlas);
byId("frame").addEventListener("input",atlas);
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change",atlas);
group();
shortWindow();
atlas();
new ResizeObserver(compareChart).observe(byId("graph"));
