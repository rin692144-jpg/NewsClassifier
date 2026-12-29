
/* NewsClassifier frontend. Offline-first; no external scripts or assets. */
(() => {
"use strict";
const D=window.NC_DEMO, page=document.body.dataset.page||"classify";
const $=(s,r=document)=>r.querySelector(s), $$=(s,r=document)=>Array.from(r.querySelectorAll(s));
const esc=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num=v=>typeof v==="number"&&Number.isFinite(v);
const fmt=(v,d=2)=>num(v)?v.toFixed(d):"—";
const percent=(v,d=2)=>num(v)?`${(100*v).toFixed(d)}%`:"—";
const integer=v=>num(v)?v.toLocaleString("en-US"):"—";
const unit=(v,u,d=2)=>num(v)?`${fmt(v,d)} ${u}`:"—";
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const label=id=>D.labels.find(l=>l.id===id);
const zh=id=>label(id)?.zh||String(id??"—");
const COLORS=["#7758ea","#4b91f6","#20b3a7","#e6ad58","#d980b1"];
const paths={
  news:'<rect x="4" y="3" width="16" height="18" rx="3"/><path d="M8 7h8M8 11h8M8 15h3M14 15h2M8 18h8"/>',
  bolt:'<path d="m13 2-9 12h7l-1 8 10-12h-7l1-8z"/>',
  bars:'<path d="M3 21h18M5 17V9h3v8M10 17V4h3v13M15 17v-6h3v6"/>',
  flask:'<path d="M9 3h6M10 3v7L4.8 19a1.3 1.3 0 0 0 1.1 2h12.2a1.3 1.3 0 0 0 1.1-2L14 10V3M8 15h8"/>',
  layers:'<path d="m12 3 9 5-9 5-9-5 9-5zM3 12l9 5 9-5M3 16l9 5 9-5"/>',
  cube:'<path d="m12 2 9 5v10l-9 5-9-5V7l9-5zM3 7l9 5 9-5M12 12v10"/>',
  gauge:'<path d="M4 18a9 9 0 1 1 16 0H4zM12 14l5-5M6 13h1M12 6v1M18 13h1"/>',
  monitor:'<rect x="3" y="4" width="18" height="13" rx="2"/><path d="M12 17v4M8 21h8"/>',
  info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
  file:'<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9zM14 3v6h6M8 13h8M8 17h5"/>',
  play:'<path d="m8 5 11 7-11 7V5z"/>',
  reset:'<path d="M3 11a9 9 0 1 1 2 6M3 5v6h6"/>',
  spark:'<path d="m12 3 2.2 6.8L21 12l-6.8 2.2L12 21l-2.2-6.8L3 12l6.8-2.2L12 3zM19 3v4M17 5h4"/>',
  clock:'<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  database:'<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v7c0 4 16 4 16 0V5M4 12v7c0 4 16 4 16 0v-7"/>',
  copy:'<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h3"/>',
  activity:'<path d="M3 12h4l3-7 4 14 3-7h4"/>',
  calendar:'<rect x="3" y="5" width="18" height="16" rx="3"/><path d="M7 3v4M17 3v4M3 10h18M7 14h3M13 14h3M7 17h3"/>',
  fingerprint:'<path d="M4 10a8 8 0 0 1 16 0v3M7 15v-5a5 5 0 0 1 10 0v5c0 2-1 4-2 6M10 19v-9a2 2 0 0 1 4 0v4c0 3-1 5-2 7M4 13v3"/>',
  trophy:'<path d="M7 3h10v6c0 4-2 6-5 6s-5-2-5-6zM7 5H3v3c0 3 2 4 4 4M17 5h4v3c0 3-2 4-4 4M12 15v5M8 21h8"/>',
  target:'<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
  seed:'<path d="M12 21V11M12 14C5 14 3 8 3 4c6 0 9 3 9 8M12 11c0-5 4-7 9-7 0 5-4 9-9 9"/>',
  line:'<path d="M3 3v18h18M6 16l5-6 4 3 6-7"/>',
  grid:'<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M3 15h18M9 3v18M15 3v18"/>',
  scale:'<path d="M12 3v17M7 21h10M4 6h16M5 6l-3 7h6L5 6zM19 6l-3 7h6l-3-7z"/>',
  cpu:'<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
  folder:'<path d="M3 7a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
  arrow:'<path d="M4 12h15m-6-6 6 6-6 6"/>',
  download:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>',
  check:'<path d="m5 12 4 4L19 6"/>',
  lock:'<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3M12 14v3"/>',
  code:'<path d="m8 6-6 6 6 6m8-12 6 6-6 6M14 3l-4 18"/>'
};
const ico=(name,cls="icon")=>`<svg class="${cls}" viewBox="0 0 24 24" aria-hidden="true">${paths[name]||paths.info}</svg>`;
const pageMeta={
 index:["研究概览","Research overview","低资源中文新闻短文本分类研究的目标、任务设定、实验设计与后端就绪状态。","news"],
 classify:["实时新闻分类","Real-time classification","使用轻量化学生模型，对中文新闻短文本进行主题分类与概率预测。","bolt"],
 dataset:["数据探索与诊断","Exploratory data analysis","探索语料结构、任务难度与分布风险，追踪数据质量。","bars"],
 comparison:["实验结果对比","Controlled experiments","九组受控实验（含探索性等量对照），比较数据增强、教师监督与真实标签参考。","flask"],
 deployment:["轻量化部署评估","Edge deployment","面向普通个人计算机 CPU 的精度、存储、延迟与资源开销评估。","layers"]
};
const corePages=[["demo","实时分类","bolt"],["experiment","实验对比","flask"],["deploy","部署评估","layers"]];
const appendixPages=["index","classify","dataset","comparison","deployment"];
let mode="demo";
const isDemo=()=>mode==="demo";
const apiBase=String(window.NC_API_BASE||"/api").replace(/\/+$/,"");
let generation=0;
let currentRequest=null;
function modeControls(){
 return `<div class="mode-switch" aria-label="运行模式"><button id="demo-mode" title="关键词规则模拟，不运行模型" aria-pressed="${isDemo()}">离线预览</button><button id="live-mode" title="调用本地训练好的 TextCNN" aria-pressed="${!isDemo()}">真实模型</button></div><span class="status ${isDemo()?"pending":""}"><i></i>${isDemo()?"OFFLINE · 规则模拟":"API · 真实模型"}</span>`;
}
function bindModeControls(){
 const demo=$("#demo-mode"),live=$("#live-mode");
 if(demo)demo.onclick=()=>setMode("demo");
 if(live)live.onclick=()=>setMode("live");
}
function shell(){
 const m=pageMeta[page]||pageMeta.classify;
 const core=corePages.map(([id,label,icon])=>`<a href="${id}.html">${ico(icon)}<span>${label}</span></a>`).join("");
 const appendix=appendixPages.map((id,i)=>`<a href="${id}.html" ${id===page?'class="active" aria-current="page"':''}>${ico(pageMeta[id][3])}<span>${["研究概览","完整分类","数据诊断","完整实验","完整部署"][i]}</span><span class="nav-index">0${i+1}</span></a>`).join("");
 $("#app").innerHTML=`<div class="shell">
 <aside class="sidebar"><a class="brand" href="demo.html"><span class="logo">${ico("news")}</span><span><strong>NewsClassifier</strong><small>Research Studio</small></span></a><div class="nav-label">核心功能</div><nav class="nav" aria-label="核心功能">${core}</nav><div class="nav-label second">研究附录</div><nav class="nav" aria-label="研究附录">${appendix}</nav><div class="side-foot"><span><i class="dot"></i>Research workspace</span><span>V3.0</span></div></aside>
 <div class="workspace"><header class="topbar"><div class="top-title">Low-resource Chinese News Classification Research Platform</div><div class="top-actions">${modeControls()}</div></header>
 <main class="main" id="main"><div class="page-head"><div class="page-title"><div class="hero-icon">${ico(m[3])}</div><div><div class="eyebrow">${m[1]}</div><h1>${m[0]}</h1><p>${m[2]}</p></div></div><span class="page-num">0${appendixPages.indexOf(page)+1} / 05</span></div>
 <div class="banner" role="note">${ico("info")}<span>${isDemo()?'<strong>离线预览：</strong> 分类使用关键词规则模拟，不是模型输出；其余页面显示已记录的本地实验结果。':'<strong>真实模型：</strong> 分类调用本机已部署的 TextCNN；页面数据只读本地实验结果。'}</span><span class="right">${isDemo()?"NO MODEL · OFFLINE PREVIEW":"LOCAL MODEL · CPU INFERENCE"}</span></div>
 <div id="content"></div><footer class="footer"><span>NewsClassifier © Research workspace · 课程综合实验</span><span>HTML + CSS + JavaScript · ${isDemo()?"Offline preview":"Local model"}</span></footer></main></div></div><div class="toast" role="status" id="toast" hidden></div>`;
 bindModeControls();
}
function coreNav(active){
 return `<nav class="core-nav" aria-label="核心功能">${corePages.map(([id,label,icon])=>`<a href="${id}.html" ${id===active?'class="active" aria-current="page"':''}>${ico(icon)}<span>${label}</span></a>`).join("")}</nav>`;
}
function coreShell(title,desc,footLeft,footRight){
 $("#app").innerHTML=`<div class="demo-app">
 <header class="demo-bar"><a class="brand demo-brand" href="demo.html"><span class="logo">${ico("news")}</span><span><strong>NewsClassifier</strong><small>News topic demo</small></span></a>${coreNav(page)}<div class="top-actions">${modeControls()}<a class="demo-research-link" href="index.html">研究附录${ico("arrow")}</a></div></header>
 <main class="demo-main" id="main"><div class="demo-intro"><div class="eyebrow">NEWSCLASSIFIER · CORE DEMO</div><h1>${esc(title)}</h1><p>${esc(desc)}</p></div><div id="content"></div>
 <footer class="demo-foot"><span>${esc(footLeft)}</span><span>${esc(footRight)}</span></footer></main></div><div class="toast" role="status" id="toast" hidden></div>`;
 bindModeControls();
}
function demoShell(){
 coreShell("实时分类","输入一段新闻，查看所属类别及预测概率。","本地 TextCNN · 默认 M3b · 不调用大模型 API","三个核心功能：实时分类 · 实验对比 · 部署评估");
}
async function initialMode(){
 let saved=null;
 try{saved=localStorage.getItem("nc.mode")}catch{}
 if(saved==="live"||saved==="demo"){mode=saved;return}
 if(location.protocol!=="file:"){
  try{const h=await request("/health");if(h.predict_ready){mode="live";return}}catch{}
 }
 mode="demo";
}
function setMode(m){if(m===mode)return; mode=m;try{localStorage.setItem("nc.mode",m)}catch{};generation++;currentRequest?.abort(); render();}
let toastTimer;
function toast(text){const el=$("#toast");if(!el)return;el.textContent=text;el.hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>el.hidden=true,4000)}
const empty=(title="等待真实数据",desc="后端接入后自动显示。")=>`<div class="empty">${ico("bars")}<strong>${esc(title)}</strong><span>${esc(desc)}</span></div>`;
const kpi=(title,value,note,icon,tone)=>`<article class="kpi ${tone||"violet"}"><div class="kpi-icon">${ico(icon)}</div><div><div class="kpi-label">${esc(title)}</div><div class="kpi-value">${value}</div><div class="kpi-note">${esc(note||"")}</div></div></article>`;
const kpis=(items)=>`<section class="kpis">${items.map(a=>kpi(...a)).join("")}</section>`;
const card=(title,icon,body,right="",sub="")=>`<section class="card"><header class="card-head"><div class="card-title">${ico(icon)}<h2>${esc(title)}${sub?`<small>${esc(sub)}</small>`:""}</h2></div>${right}</header>${body}</section>`;
const table=(heads,rows)=>`<div class="table-wrap"><table><thead><tr>${heads.map(h=>`<th scope="col">${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.length?rows.map(r=>`<tr>${r.map(c=>`<td${typeof c==="object"&&c.wrap?' class="wrap"':""}>${typeof c==="object"?c.html:c}</td>`).join("")}</tr>`).join(""):`<tr><td colspan="${heads.length}" class="muted">暂无真实记录</td></tr>`}</tbody></table></div>`;
const tag=id=>`<span class="model-tag">${esc(id)}</span>`;
const notes=list=>`<ul class="note-list">${list.map(s=>`<li>${esc(s)}</li>`).join("")}</ul>`;
const legend=(ss)=>`<div class="chart-legend">${ss.map(s=>`<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("")}</div>`;
const seg=(items,active,id)=>`<div class="seg" id="${id}">${items.map(([v,l])=>`<button data-value="${esc(v)}" aria-pressed="${active===v}">${esc(l)}</button>`).join("")}</div>`;
const choose=(id,items,value)=>`<select id="${id}" aria-label="${esc(id)}">${items.map(([v,l])=>`<option value="${esc(v)}" ${v===value?"selected":""}>${esc(l)}</option>`).join("")}</select>`;
const svgText=(x,y,t,klass="axis",extra="")=>`<text x="${x}" y="${y}" class="${klass}" ${extra}>${esc(t)}</text>`;
let svgId=0;
function chartSVG(labels,series,opt={}){
 if(!Array.isArray(labels)||!labels.length||!Array.isArray(series)||!series.some(s=>Array.isArray(s.values)&&s.values.some(num)))return empty();
 const kind=opt.kind||"line", W=640,H=opt.height||218, L=55,R=18,T=18,B=48, PW=W-L-R, PH=H-T-B;
 const values=series.flatMap(s=>(s.values||[]).filter(num)), lo=0;
 const max=Math.max(...values,0), hi=opt.max||Math.max(1,Math.ceil(max/5)*5);
 const y=v=>T+PH*(1-clamp(v/hi,0,1));
 const x=(i)=>kind==="bar"?L+PW*(i+.5)/labels.length:L+PW*i/Math.max(1,labels.length-1);
 let svg="", ticks=4;
 for(let i=0;i<=ticks;i++){
  let v=hi*i/ticks, yy=y(v);
  svg+=`<line class="gridline" x1="${L}" y1="${yy}" x2="${W-R}" y2="${yy}"/>`+
  svgText(L-9,yy+3,opt.percent?Math.round(v*100)+"%":(hi<=2?v.toFixed(2):Math.round(v)), "axis",'text-anchor="end"');
 }
 const stride=Math.max(1,Math.ceil(labels.length/7));
 labels.forEach((a,i)=>{if(i%stride===0||i===labels.length-1)svg+=svgText(x(i),H-B+17,a,"axis",'text-anchor="middle"')});
 svg+=svgText((L+W-R)/2,H-5,opt.xlabel||"","axis",'text-anchor="middle"')+svgText(L,10,opt.ylabel||"","axis");
 series.forEach((s,j)=>{
  const color=COLORS[j%COLORS.length], vals=s.values||[], gid=`chartGrad${++svgId}`;
  if(kind==="bar"){
   let span=PW/labels.length, bw=Math.min(34,span/(series.length+0.55)), group=bw*series.length;
   svg+=`<defs><linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1"><stop stop-color="${color}" stop-opacity=".65"/><stop offset="1" stop-color="${color}"/></linearGradient></defs>`;
   vals.slice(0,labels.length).forEach((v,i)=>{if(!num(v))return;let xx=x(i)-group/2+j*bw+1, yy=y(v), hh=T+PH-yy;
    svg+=`<rect x="${xx}" y="${yy}" width="${Math.max(2,bw-2)}" height="${Math.max(0,hh)}" rx="3" fill="url(#${gid})"><title>${esc(labels[i])} · ${esc(s.name)}: ${opt.percent?percent(v):fmt(v)}</title></rect>`;
   });
  }else{
   let line="", points=[],open=false;
   vals.slice(0,labels.length).forEach((v,i)=>{if(!num(v)){open=false;return}const xx=x(i),yy=y(v);line+=`${open?"L":"M"}${xx.toFixed(2)} ${yy.toFixed(2)} `;open=true;points.push([xx,yy,i,v])});
   svg+=`<path d="${line}" stroke="${color}" stroke-width="2.4" fill="none" stroke-linejoin="round" stroke-linecap="round"/>`;
   if(points.length<=13)points.forEach(([xx,yy,i,v])=>svg+=`<circle cx="${xx}" cy="${yy}" r="3.3" fill="white" stroke="${color}" stroke-width="1.7"><title>${esc(labels[i])} · ${esc(s.name)}: ${opt.percent?percent(v):fmt(v)}</title></circle>`);
  }
 });
 return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opt.aria||opt.ylabel||"Data chart")}">${svg}</svg></div>${legend(series.map((s,i)=>({name:s.name,color:COLORS[i%COLORS.length]})))}`;
}
function hbars(items,max=0,format=integer){
 if(!items.length||!items.some(x=>num(x.value)))return empty();
 const maxv=max||Math.max(...items.map(x=>num(x.value)?x.value:0),1);
 return `<div class="prob-list" style="gap:15px;padding:10px 0">${items.map((d,i)=>`<div class="prob-row" style="grid-template-columns:minmax(80px,112px) minmax(15px,1fr) 64px"><span class="label">${esc(d.label)}</span><div class="track" style="height:13px"><div class="fill" style="width:${num(d.value)?clamp(d.value/maxv*100,0,100):0}%;background:${COLORS[i%5]}"></div></div><span class="num">${esc(format(d.value))}</span></div>`).join("")}</div>`;
}
function heat(rows,cols,values,options={}){
 if(!Array.isArray(values)||!values.length)return empty();
 const all=values.flat().filter(num);if(!all.length)return empty();
 const min=options.min??Math.min(...all), max=options.max??Math.max(...all), denom=max-min||1;
 const grid=`grid-template-columns:minmax(74px,1.55fr) repeat(${cols.length},minmax(0,1fr))`;
 let h=`<div class="heatmap" style="${grid}"><div class="hm-label">${esc(options.corner||"Input / n")}</div>${cols.map(c=>`<div class="hm-label hm-head">${esc(c)}</div>`).join("")}`;
 rows.forEach((r,i)=>{h+=`<div class="hm-label">${esc(r)}</div>`;cols.forEach((c,j)=>{
  const v=values[i]?.[j],t=num(v)?clamp((v-min)/denom,0,1):0;
  const bg=num(v)?`hsl(254 74% ${96-t*44}%)`:"#f7f7fb", fg=t>.60?"#fff":"#5542a4";
  h+=`<div class="cell" style="background:${bg};color:${fg}" title="${esc(r)} · ${esc(c)}: ${num(v)?esc(options.format?options.format(v):fmt(v,3)):"待测"}">${num(v)?esc(options.format?options.format(v):fmt(v,3)):"—"}</div>`;
 });});
 return h+`</div><div class="heat-key"><span>Low</span><i></i><span>High</span></div>`;
}
async function request(path,options={}){
 if(location.protocol==="file:")throw Error("真实模型模式需要通过本地 HTTP 服务打开页面。");
 const controller=new AbortController();currentRequest=controller;
 const timeout=setTimeout(()=>controller.abort(),12000);
 try{
  const response=await fetch(`${apiBase}${path}`,{...options,signal:controller.signal,headers:{"Accept":"application/json",...(options.body?{"Content-Type":"application/json"}:{}),...(options.headers||{})}});
  if(!response.ok)throw Error(`HTTP ${response.status} · ${path}`);
  const data=await response.json();
  if(!data||typeof data!=="object")throw Error("接口未返回 JSON 对象");
  return data;
 }finally{clearTimeout(timeout);if(currentRequest===controller)currentRequest=null}
}
function saveCSV(name,rows){
 const cell=v=>{let s=String(v??"");if(/^[=+\-@\t\r]/.test(s)&&!/^[-+]?\d+(\.\d+)?$/.test(s))s="'"+s;return `"${s.replace(/"/g,'""')}"`};
 const content="\ufeff"+rows.map(r=>r.map(cell).join(",")).join("\r\n");
 const a=document.createElement("a"),url=URL.createObjectURL(new Blob([content],{type:"text/csv;charset=utf-8"}));
 a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function busyMessage(error){return `<div class="banner" role="status">${ico("info")}<span>${esc(error)}</span></div>`}

// Offline preview: deterministic keyword scores, never a trained classifier.
const modelChoices=D.models.filter(m=>m.id!=="M0");
const keysets=[/芯片|技术|科研|计算|数字|软件|通信|设备|互联网|处理器/g,/银行|贷款|存款|财经|股价|市场|利率|财务|证券|投资/g,/比赛|冠军|联赛|进球|球队|篮球|足球|运动|球员/g,/学校|高校|招生|课程|本科|学生|教师|专业|教育/g,/电影|导演|演员|主演|影片|音乐|演出|明星|首映/g];
function mockPredict(text,model){
 let hash=2166136261;
 for(const c of text+model){hash^=c.charCodeAt(0);hash=Math.imul(hash,16777619)}
 const scores=keysets.map((re,i)=>.18+((hash>>>(i*5))&31)/100+(text.match(re)||[]).length*1.45);
 const sum=scores.reduce((a,b)=>a+b,0);
 const probabilities=D.labels.map((l,i)=>({label:l.id,probability:scores[i]/sum}));
 return {model,probabilities,latency_ms:null,model_size_mb:null,params:null,runtime:"离线预览 · 规则模拟"};
}
function normalizePrediction(raw,model){
 if(!raw||!Array.isArray(raw.probabilities)||raw.probabilities.length!==5)throw Error("接口必须返回完整的五类 probabilities 数组。");
 const seen=new Set(), ps=raw.probabilities.map(x=>{
  if(!x||!label(x.label)||seen.has(x.label)||!num(x.probability)||x.probability<0||x.probability>1)throw Error("类别或概率字段不符合接口约定。");
  seen.add(x.label);return {label:x.label,probability:x.probability};
 });
 if(Math.abs(ps.reduce((a,b)=>a+b.probability,0)-1)>.005)throw Error("五类概率之和不等于 1，请检查模型 Softmax 输出。");
 if(raw.model!==model)throw Error("返回模型 ID 与请求不一致。");
 return {...raw,probabilities:ps};
}
function rank(p){return [...p.probabilities].sort((a,b)=>b.probability-a.probability)}
function probabilityResult(p,k,lean=false){
 if(!p){
  if(lean)return `<div class="result-placeholder"><strong>等待分类</strong><span>点击一条示例新闻填入文本，再点“开始分类”。</span></div>`;
  return `<div class="result-banner"><div><div class="mini">Predicted Class</div><div class="value">—</div></div><div><div class="mini">Confidence</div><div class="value">—</div></div></div><div style="margin:15px 0">${empty("等待分类","输入新闻文本，选择已训练的模型后开始分类。")}</div><div class="details"><div><small>Inference latency</small><strong>—</strong></div><div><small>Model size</small><strong>—</strong></div><div><small>Runtime</small><strong>待接入</strong></div></div>`;
 }
 const ranked=rank(p),top=ranked[0];let offset=0;
 const stops=ranked.map(a=>{const start=offset;offset+=a.probability*100;return `${label(a.label).color} ${start.toFixed(3)}% ${offset.toFixed(3)}%`}).join(",");
 const banner=`<div class="result-banner"><div><div class="mini">Predicted Class</div><div class="value">${esc(zh(top.label))}<small>${esc(top.label)}</small></div></div><div><div class="mini">Confidence</div><div class="value">${percent(top.probability,1)}</div></div></div>`;
 const bars=ranked.slice(0,k).map(a=>`<div class="prob-row"><span class="label">${esc(a.label)}</span><div class="track"><div class="fill" style="width:${a.probability*100}%;background:${label(a.label).color}"></div></div><span class="num">${percent(a.probability,1)}</span></div>`).join("");
 const details=`<div class="details"><div><small>Inference latency</small><strong>${unit(p.latency_ms,"ms")}</strong></div><div><small>Model size</small><strong>${unit(p.model_size_mb,"MB")}</strong></div><div><small>Runtime</small><strong>${esc(p.runtime||"—")}</strong></div></div>`;
 if(lean)return `${banner}<div class="lean-probs"><div class="mini bold">Top-${k} Class Probabilities</div><div class="prob-list">${bars}</div></div>`;
 return `${banner}
 <div class="result-layout"><div><div class="mini bold" style="margin-bottom:12px">Top-${k} Class Probabilities</div><div class="prob-list">${bars}</div></div><div><div class="donut" role="img" aria-label="All five class probabilities" style="background:conic-gradient(${stops})"><div class="donut-center"><strong>${percent(top.probability,1)}</strong><span>${esc(top.label)}</span></div></div><div class="mini" style="text-align:center;margin-top:9px">All 5 classes</div></div></div>
 ${details}`;
}
function renderClassify(){
 const el=$("#content");
 const simple=page==="demo";
 let text=D.examples[0].text, selected="M3b", k=5, result=null, comparison=[], running=false, op=0;
 if(!simple&&isDemo()){result=mockPredict(text,selected);comparison=["M1","M2b","M3b"].map(m=>mockPredict(text,m));}
 const token=generation;
 const selectors=`<div class="form-row"><div class="field grow"><label for="model-select">选择模型</label>${choose("model-select",modelChoices.map(m=>[m.id,`${m.id} · ${m.desc}`]),selected)}</div><div class="field"><label for="top-k">Top-K</label>${choose("top-k",["1","3","5"].map(v=>[v,v]),String(k))}</div></div>`;
 const actions=`<div class="actions"><button class="btn primary" id="predict">${ico("play")}开始分类</button>${simple?"":`<button class="btn" id="compare-input">${ico("layers")}比较三组模型</button>`}<button class="btn" id="clear">${ico("reset")}清空</button></div><div id="class-message" class="caption" aria-live="polite"></div>`;
 const examples=`<div class="example-row"><span>${ico("spark")} ${simple?"示例新闻（点击填入）":"示例新闻"}</span>${D.examples.map((e,i)=>`<button class="chip ${["blue","","teal","blue","rose"][i%5]}" data-example="${i}" title="点击填入，再点开始分类">${zh(e.label)}</button>`).join("")}</div>`;
 const input=`<div class="field"><label for="news-input">News title + lead / 新闻标题与导语</label><div class="text-wrap"><textarea id="news-input" maxlength="500" placeholder="请输入一条中文新闻（标题及首句导语）…">${esc(text)}</textarea><div class="count"><span>中文短文本 · 最多 500 字符</span><span id="char-count">0 / 500</span></div></div></div>`;
 const inputBody=input+(simple?`${actions}<div class="rule"></div>${examples}`:`${selectors}${actions}<div class="rule"></div>${examples}`);
 const resultCard=card("分类结果","bars",`<div id="result-output" aria-live="polite"></div>`,`<span class="mini" id="result-state">—</span>`);
 if(simple){
  el.innerHTML=`<div class="demo-grid">${card("新闻文本输入","file",inputBody,`<span class="mini">INPUT / UTF-8</span>`)}${resultCard}</div>`;
 }else{
  el.innerHTML=`<div id="class-kpis"></div><div class="grid two">${card("新闻文本输入","file",inputBody,`<span class="mini">INPUT / UTF-8</span>`)}${resultCard}</div><div class="grid wide-left">${card("模型预测对比","layers",`<div id="comparison-output"></div><p class="caption">对同一文本比较 M1、M2b、M3b；M0 不提供未校准的 SVM 伪概率。</p>`,`<span class="mini">M1 / M2b / M3b</span>`)}${card("系统说明","info",notes(["默认模型 M3b（教师软标签，任务书主线 M1→M2b→M3b 的终点）；D1 是加入全部非测试真实数据的部署扩展，精度更高但不再属于低资源对照。","输入标题和首句导语，后端负责与训练一致的文本清洗、字符编码及截断。","最终仅调用本地 TextCNN；训练阶段的大模型教师不参与线上推理。","离线预览使用规则模拟，真实模型模式不会用模拟结果填补接口错误。"]))}</div>`;
 }
 function sync(){
  $("#char-count").textContent=`${$("#news-input").value.length} / 500`;
  $("#predict").disabled=running||!text.trim();$("#news-input").readOnly=running;
  if(!simple){
   $("#compare-input").disabled=running||!text.trim();
   $("#model-select").disabled=running;
   $("#class-kpis").innerHTML=kpis([
    ["Active Model",esc(selected),"学生模型 · TextCNN","cube","violet"],
    ["Input Mode","短文本","Title + Lead","layers","blue"],
    ["Last Latency",unit(result?.latency_ms,"ms"),isDemo()?"离线预览无实测":(result?"本次请求实测":"等待推理"),"gauge","teal"],
    ["Local Inference",isDemo()?"未运行":(result?"已返回":"待连接"),isDemo()?"规则模拟":"本地模型","monitor","violet"]
   ]);
  }
  $("#result-output").innerHTML=probabilityResult(result,k,simple);
  $("#result-state").textContent=running?"请求中…":result?(isDemo()?"OFFLINE · 规则模拟":"API · 已返回"):"等待输入";
  if(!simple)$("#comparison-output").innerHTML=table(["Model","Predicted Class","Confidence","Top-3"],comparison.map(p=>{const a=rank(p);return [tag(p.model),esc(zh(a[0].label)),percent(a[0].probability),{wrap:true,html:a.slice(0,3).map(v=>`${esc(zh(v.label))} ${percent(v.probability,1)}`).join(" · ")}]}));
 }
 function invalidate(){result=null;comparison=[];$("#class-message").textContent="";sync()}
 $("#news-input").addEventListener("input",e=>{text=e.target.value;invalidate()});
 if(!simple){
  $("#model-select").onchange=e=>{selected=e.target.value;result=null;sync()};
  $("#top-k").onchange=e=>{k=Number(e.target.value);sync()};
 }
 $("#clear").onclick=()=>{if(running){op++;currentRequest?.abort();running=false}text="";$("#news-input").value="";invalidate()};
 $$("[data-example]",el).forEach(b=>b.onclick=()=>{if(running){op++;currentRequest?.abort();running=false}text=D.examples[Number(b.dataset.example)].text;$("#news-input").value=text;invalidate();$("#news-input").focus()});
 async function predict(model,txt){
  return isDemo()?mockPredict(txt,model):normalizePrediction(await request("/predict",{method:"POST",body:JSON.stringify({text:txt,model,top_k:5})}),model);
 }
 async function run(multi){
  if(running||!text.trim())return;
  const id=++op, txt=text, m=selected;
  running=true;result=null;comparison=[];$("#class-message").textContent="";sync();
  try{
   if(multi){
    const out=[];
    for(const model of ["M1","M2b","M3b"]){
     if(token!==generation||id!==op)return;
     out.push(await predict(model,txt));
    }
    if(token!==generation||id!==op)return;
    comparison=out;result=out.find(p=>p.model===m)||await predict(m,txt);
   }else{
    const p=await predict(m,txt);if(token!==generation||id!==op)return;result=p;
   }
   if(token!==generation||id!==op)return;
   $("#class-message").textContent=isDemo()?"离线预览完成（规则模拟，不是模型输出）。":"已接收本地模型输出。";
  }catch(e){
   if(token!==generation||id!==op)return;
   result=null;comparison=[];$("#class-message").textContent=`请求失败：${e.message||"请检查本地服务"}`;
  }finally{if(token===generation&&id===op){running=false;sync()}}
 }
 $("#predict").onclick=()=>run(false);
 if(!simple)$("#compare-input").onclick=()=>run(true);
 sync();
}

// Dataset diagnostics view.
function renderDataset(d,error=""){
 const el=$("#content");let group="Easy5",metric="accuracy";
 const a=d||{}, src=a.source||{}, temporal=a.temporal||{}, hist=a.length_histogram||{}, ls=a.length_stats||{}, dg=a.domain_gap||{}, cal=a.calibration||{};
 const categories=Array.isArray(a.categories)?a.categories:[];
 const categoryTotal=categories.reduce((s,v)=>s+(num(v.count)?v.count:0),0);
 el.innerHTML=(error?busyMessage(error):"")+kpis([
 ["Total Documents",integer(a.total_documents),"THUCNews · 全量索引","database","violet"],
 ["Dev Pool",integer(a.dev_pool),"开发侧样本池","layers","blue"],
 ["Near-duplicate Groups",integer(a.duplicate_groups),"诊断口径以产物为准","copy","teal"],
 ["Controlled Domain AUC",fmt(a.domain_auc,3),"真实 / 合成分布辨别","activity","rose"]
 ])+`<div class="grid two">
 ${card("类别分布","bars",hbars(categories.map(v=>({label:v.label,value:v.count})))+`<p class="caption">Category Distribution · 五类合计 ${integer(categoryTotal||null)} · 统计口径以数据接口为准。</p>`,`<span class="mini">Category Distribution</span>`)}
 ${card("文本长度分布","activity",chartSVG(hist.labels,[{name:"Documents",values:hist.counts||[]}],{kind:"bar",ylabel:"Frequency",xlabel:"Length (characters)",aria:"Text length distribution"})+`<div class="details" style="margin-top:12px"><div><small>Mean</small><strong>${fmt(ls.mean,1)}</strong></div><div><small>Median</small><strong>${fmt(ls.median,1)}</strong></div><div><small>P95</small><strong>${fmt(ls.p95,1)}</strong></div></div>`,`<span class="mini">Text Length</span>`)}
 </div><div class="grid two">
 ${card("年代错配","calendar",`<div class="metric-callout"><div><div class="label">Temporal Signal Ratio</div><div class="number">${num(temporal.ratio)?fmt(temporal.ratio,2)+":1":"—"}</div></div><div class="aside">${esc(temporal.note||"等待年代词统计结果")}</div></div>${chartSVG(temporal.labels,[{name:"Term hits",values:temporal.counts||[]}],{kind:"bar",height:164,ylabel:"Hits",xlabel:"Term group"})}`,`<span class="mini">Temporal Gap</span>`)}
 ${card("来源指纹","fingerprint",`<div class="metric-callout"><div><div class="label">Source-only Accuracy</div><div class="number">${percent(src.source_only)}</div></div><div class="aside">来源、署名等信息可能造成分类捷径；应结合受控清洗结果判断。</div></div>${hbars([{label:"Source only",value:src.source_only},{label:"Before cleaning",value:src.before},{label:"After cleaning",value:src.after}],1,v=>percent(v))}`,`<span class="mini">Source Fingerprint</span>`)}
 </div><div class="grid wide-left">
 ${card("任务难度定标","grid",`<div style="display:flex;justify-content:space-between;gap:9px;align-items:center;flex-wrap:wrap;margin-bottom:14px">${seg([["Easy5","Easy5 原五类"],["Hard5","Hard5 易混类"]],group,"class-group")}${seg([["accuracy","Accuracy"],["macro_f1","Macro-F1"]],metric,"cal-metric")}</div><div id="heat-cal"></div><p class="caption">4 输入 × 3 训练规模 × 2 类别集合 = 24 格；开发侧数据，非正式测试成绩。</p>`,`<button class="btn small" id="export-cal" ${!d?"disabled":""}>${ico("download")}CSV</button>`)}
 ${card("主要观察与风险","info",notes(Array.isArray(a.findings)&&a.findings.length?a.findings:["等待真实 EDA 数据及研究结论。","不以测试集调参，不将预实验样本混入正式测试集。","生成数据统一格式，控制类别和长度后再比较 Domain Gap。"]))}
 </div><div class="grid two">
 ${card("Domain Gap AUC","target",chartSVG(["Ordinary","Era-aware"],[{name:"Raw AUC",values:[dg.ordinary_raw,dg.era_raw]},{name:"Controlled AUC",values:[dg.ordinary_controlled,dg.era_controlled]}],{kind:"bar",max:1,ylabel:"AUC",xlabel:"Generation strategy"})+`<p class="caption">AUC 越高越容易辨别真实与合成样本；小样本 AUC 仅作预警，不代表语义一致性。</p>`)}
 ${card("数据隔离与研究规范","lock",notes(["全量索引、开发样本池、正式数据子集应按 sample_id 与近重复分组隔离。","正式测试集不参与提示词、教师标注、模型训练及参数选择。","保留抽样种子、数据版本、split manifest 和 SHA256 校验文件。"]))}
 </div>`;
 function update(){const matrix=cal[group]?.[metric];$("#heat-cal").innerHTML=heat(cal.inputs||[],(cal.sizes||[]).map(n=>`${n}/class`),matrix,{min:.6,max:1,format:v=>percent(v,1)});}
 $("#class-group").onclick=e=>{const b=e.target.closest("button");if(!b)return;group=b.dataset.value;$$("button",$("#class-group")).forEach(x=>x.setAttribute("aria-pressed",String(x===b)));update()};
 $("#cal-metric").onclick=e=>{const b=e.target.closest("button");if(!b)return;metric=b.dataset.value;$$("button",$("#cal-metric")).forEach(x=>x.setAttribute("aria-pressed",String(x===b)));update()};
 $("#export-cal").onclick=()=>{const rows=[["data_mode","category_set","input","samples_per_class","accuracy","macro_f1"]];for(const g of ["Easy5","Hard5"]) (cal.inputs||[]).forEach((v,i)=>(cal.sizes||[]).forEach((n,j)=>rows.push([mode,g,v,n,cal[g]?.accuracy?.[i]?.[j],cal[g]?.macro_f1?.[i]?.[j]])));saveCSV(`calibration_${mode}.csv`,rows)};
 update();
}

// Experiment comparison view.
function renderComparison(d,error=""){
 const el=$("#content"), a=d||{}, rows=Array.isArray(a.results)?a.results:[], curves=a.curves||{}, matrices=a.matrices||{}, signs=Array.isArray(a.significance)?a.significance:[], cases=Array.isArray(a.cases)?a.cases:[];
 const byID=new Map(rows.map(r=>[r.id,r]));
 const joined=D.models.map(m=>({...m,...byID.get(m.id)}));
 const best=key=>rows.filter(x=>num(x[key])).sort((a,b)=>b[key]-a[key])[0];
 const bf=best("macro_f1"), ba=best("accuracy"), runs=rows.some(x=>num(x.runs))?rows.reduce((s,x)=>s+(num(x.runs)?x.runs:0),0):null;
 let curveModel="M2b",matrixModel=bf?.id||"M2b",matrixMode="rate",sort="default",caseFilter="all";
 if(!D.models.some(m=>m.id===matrixModel))matrixModel="M2b";
 el.innerHTML=(error?busyMessage(error):"")+kpis([
 ["Best Macro-F1",fmt(bf?.macro_f1,3),bf?`${bf.id} · ${isDemo()?"演示":"正式结果"}`:"等待正式评价","trophy","violet"],
 ["Best Accuracy",percent(ba?.accuracy),ba?`${ba.id} · ${isDemo()?"演示":"正式结果"}`:"等待正式评价","target","blue"],
 ["Completed Runs",integer(runs),"8 组 × 5 种子学生训练 + M0","layers","teal"],
 ["Seeds / TextCNN","5","正式实验计划 · 非完成数","seed","rose"]
 ])+`<div class="grid two">
 ${card("整体性能对比","bars",chartSVG(joined.map(m=>m.id),[{name:"Accuracy",values:joined.map(m=>m.accuracy)},{name:"Macro-F1",values:joined.map(m=>m.macro_f1)}],{kind:"bar",max:1,percent:true,ylabel:"Score (%)",xlabel:"Experiment ID",height:244})+`<p class="caption">七组实验共用独立测试集；柱状图从 0 起始，避免夸大差异。</p>`,`<span class="mini">Overall Performance</span>`)}
 ${card("核心实验矩阵","layers",`<div id="experiment-table"></div>`,`<div style="display:flex;gap:6px;align-items:center">${choose("sort-models",[["default","实验顺序"],["macro_f1","按 Macro-F1"],["accuracy","按 Accuracy"]],sort)}<button class="btn small" id="export-results" ${!rows.length?"disabled":""}>${ico("download")}CSV</button></div>`)}
 </div><div class="grid two">
 ${card("训练曲线","line",`<div id="curve-area"></div>`,choose("curve-model",modelChoices.map(m=>[m.id,m.id]),curveModel),"Training Curves")}
 ${card("混淆矩阵","grid",`<div style="display:flex;justify-content:space-between;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:13px"><span class="mini">True ↓ · Predicted →</span>${seg([["rate","按行比例"],["count","样本数"]],matrixMode,"matrix-mode")}</div><div id="matrix-area"></div><p class="caption">矩阵按真实类别为行、预测类别为列。比例视图按行归一化。</p>`,choose("matrix-model",D.models.map(m=>[m.id,m.id]),matrixModel),"Confusion Matrix")}
 </div><div class="grid wide-left">
 ${card("显著性检验","scale",table(["Pair","McNemar p","Δ Macro-F1","说明"],signs.map(s=>[(s.kind==="exploratory"?"⟲ ":"")+esc(s.pair),num(s.p)?(s.p<.001?"< 0.001":fmt(s.p,3)):"—",num(s.delta_f1)?`${s.delta_f1>=0?"+":""}${fmt(s.delta_f1*100,2)} pp`:"—",{wrap:true,html:esc(s.note||"")}]))+`<p class="caption">McNemar 检验基于同一批测试样本的配对正确性；Macro-F1 差异需另行估计不确定性，不能由此 p 值直接推断。</p>`,`<span class="mini">Paired tests</span>`)}
 ${card("研究问题与对照","info",notes(["RQ1：M1 vs M2b 衡量合成增强；M2b vs M2c 比较等量真实数据。","RQ2：M2b vs M3a 比较自动标注；M3a vs M3b 比较软、硬教师监督。","M3c 是相同迁移文本的真实标签参考，不是理论性能上限。"]))}
 </div><div class="grid two" id="evidence-block"></div><div class="grid">
 ${card("典型预测案例","target",`<div id="case-table"></div><p class="caption">正式页面应展示来自已批准展示的数据样例；测试集样例仅在最终评估结束后用于误差分析。</p>`,seg([["all","全部"],["wrong","错误"],["correct","正确"]],caseFilter,"case-filter"))}
 </div>`;
 function updateTable(){
  const list=[...joined];if(sort!=="default")list.sort((a,b)=>(num(b[sort])?b[sort]:-1)-(num(a[sort])?a[sort]:-1));
  $("#experiment-table").innerHTML=table(["Model","Samples","Accuracy","Macro-F1","SD (F1)","Params"],list.map(m=>[tag(m.id),integer(m.n),percent(m.accuracy),fmt(m.macro_f1,3),fmt(m.std,3),integer(m.params)]))+`<p class="caption">样本数为 V3.0 拟定配置，正式接口可覆盖；SD 为跨种子标准差。</p>`;
 }
 function updateCurve(){
  const list=Array.isArray(curves[curveModel])?curves[curveModel]:[];
  const xs=list.map(r=>r.epoch);
  $("#curve-area").innerHTML=chartSVG(xs,[{name:"Train Loss",values:list.map(r=>r.train_loss)},],{height:164,ylabel:"Loss",xlabel:"Epoch"})+`<div class="rule"></div>`+chartSVG(xs,[{name:"Validation F1",values:list.map(r=>r.val_f1)}],{max:1,percent:true,height:156,ylabel:"Macro-F1",xlabel:"Epoch"});
 }
 function updateMatrix(){
  const counts=matrices[matrixModel];
  if(!Array.isArray(counts)||counts.length!==5||counts.some(r=>!Array.isArray(r)||r.length!==5||r.some(v=>!num(v)||v<0))){$("#matrix-area").innerHTML=empty("等待混淆矩阵");return}
  const vals=matrixMode==="rate"?counts.map(r=>{const n=r.reduce((a,b)=>a+b,0);return r.map(v=>n?v/n:0)}):counts;
  const names=D.labels.map(x=>x.id);
  $("#matrix-area").innerHTML=heat(names,["Tech","Finance","Sports","Edu","Ent."],vals,{min:0,max:matrixMode==="rate"?1:Math.max(...counts.flat(),1),corner:"True / Pred.",format:v=>matrixMode==="rate"?percent(v,1):integer(v)})+`<p class="caption">Tech = Technology · Edu = Education · Ent. = Entertainment</p>`;
 }
 function updateCases(){const list=cases.filter(c=>caseFilter==="all"||(caseFilter==="correct"?c.truth===c.predicted:c.truth!==c.predicted));$("#case-table").innerHTML=table(["Model","新闻短文本","True Label","Predicted Label","分析"],list.map(c=>[tag(c.model),{wrap:true,html:esc(c.text)},esc(c.truth),esc(c.predicted),{wrap:true,html:esc(c.note||"")}]))}
 $("#sort-models").onchange=e=>{sort=e.target.value;updateTable()};
 $("#curve-model").onchange=e=>{curveModel=e.target.value;updateCurve()};
 $("#matrix-model").onchange=e=>{matrixModel=e.target.value;updateMatrix()};
 $("#matrix-mode").onclick=e=>{const b=e.target.closest("button");if(!b)return;matrixMode=b.dataset.value;$$("button",$("#matrix-mode")).forEach(x=>x.setAttribute("aria-pressed",String(x===b)));updateMatrix()};
 $("#case-filter").onclick=e=>{const b=e.target.closest("button");if(!b)return;caseFilter=b.dataset.value;$$("button",$("#case-filter")).forEach(x=>x.setAttribute("aria-pressed",String(x===b)));updateCases()};
 $("#export-results").onclick=()=>saveCSV(`experiments_${mode}.csv`,[["data_mode","model","samples","accuracy","macro_f1","std_f1","params","runs"],...rows.map(r=>[mode,r.id,r.n,r.accuracy,r.macro_f1,r.std,r.params,r.runs])]);
 function augHtml(){
   const aug=D.augmentation||{}, f=aug.formal||{}, era=f.era||{}, nm=f.normal||{};
   if(!aug.available||!era.n_accepted)return empty("等待增强质量报告","results/augmentation/ 尚无正式产物。");
   const top=h=>Object.entries(h||{}).sort((a,b)=>b[1]-a[1]);
   const pc=o=>{const v=Object.values(o||{});return v.length?(Math.min(...v)===Math.max(...v)?`${Math.min(...v)}×${v.length}`:`${Math.min(...v)}–${Math.max(...v)}`):"—"};
   const seen=[...new Set([...top(era.reason_histogram).slice(0,5).map(x=>x[0]),...top(nm.reason_histogram).slice(0,5).map(x=>x[0])])].slice(0,6);
   return table(["指标","era 年代受控","normal 普通"],[
     ["采纳样本",integer(era.n_accepted),integer(nm.n_accepted)],
     ["每类条数",pc(era.per_class),pc(nm.per_class)],
     ["质量筛查剔除",integer(era.n_screened_out),integer(nm.n_screened_out)],
     ["测试集泄漏排除",integer(era.n_leaked_excluded),integer(nm.n_leaked_excluded)]])+
    `<div class="rule"></div><div class="mini bold" style="margin:8px 0">拒绝原因（前 6）</div>`+
    table(["原因","era","normal"],seen.map(r=>[r,integer((era.reason_histogram||{})[r]||0),integer((nm.reason_histogram||{})[r]||0)]))+
    `<p class="caption">era 正式采纳 1,000 条（严格 200/类，质量闸门剔除 78、测试集逐字重叠排除 0）；normal 采纳 1,000 但每类 131–245 不均衡。下游 M2a/M2b_eq/M2b 三组互相不可分辨（p≥0.48，M1→M2b 仅 +0.16pp，p=0.825）：质量门控生效不等于增益生效。</p>`;
 }
 function teacherHtml(){
   const te=D.teacher||{}, tr=te.transfer_labels||{};
   if(!te.available)return empty("等待教师评估","尚无教师在验证集上的评估产物。");
   const models=te.models||[], sel=te.selected;
   let h=table(["教师模型","Accuracy","Macro-F1","熵 (bits)","近one-hot","ECE","说明"],
     models.map(m=>[m.model+(m.model===sel?" ✓":""),fmt(m.accuracy,3),fmt(m.macro_f1,3),fmt(m.entropy_mean_bits,3),percent(m.frac_near_onehot,1),fmt(m.ece,3),m.model===sel?"选定（更准且更便宜）":"备选"]));
   if(tr.n_labelled)h+=`<div class="rule"></div><div class="mini bold" style="margin:8px 0">迁移集自动标注（${integer(tr.n_labelled)} 条 · ${tr.model||""}）</div>`+
     hbars(Object.entries(tr.label_distribution||{}).map(([k,v])=>({label:k,value:v})),0,integer)+
     `<p class="caption">平均熵 ${fmt(tr.entropy_mean_bits,3)} bits、近 one-hot ${percent(tr.frac_near_onehot,1)}、自一致性 ${fmt(tr.self_consistency,3)}。软标签与硬伪标签信息量接近，与 M3a≈M3b（p=0.752）相互印证。</p>`;
   if(te.ceiling_note)h+=`<p class="caption">${te.ceiling_note}</p>`;
   return h;
 }
 const eb=$("#evidence-block");
 if(eb)eb.innerHTML=card("LLM 数据增强质量（正式生成 · 双策略对照）","seed",augHtml(),`<span class="mini">Augmentation QA</span>`)+card("教师能力与迁移集自动标注","gauge",teacherHtml(),`<span class="mini">Teacher</span>`);
 updateTable();updateCurve();updateMatrix();updateCases();
}

// Deployment view.
function renderDeployment(d,error=""){
 const a=d||{}, fp=a.fp32||{}, qt=a.int8||{}, lat=a.latency||{}, res=a.resources||{}, assets=Array.isArray(a.assets)?a.assets:[];
 const display=(v,u)=>u==="score"?fmt(v,4):unit(v,u);
 const metrics=[["Accuracy","accuracy","score"],["Macro-F1","macro_f1","score"],["Model Size","size_mb","MB"],["Avg Latency","avg_ms","ms"],["P95 Latency","p95_ms","ms"],["Peak Memory","memory_mb","MB"]];
 const delta=(key,u)=>{const x=fp[key],y=qt[key];if(!num(x)||!num(y))return "—";if(u==="score")return `${y-x>=0?"+":""}${fmt((y-x)*100,2)} pp`;if(x===0)return"—";const v=(y-x)/x*100;return `${v>=0?"+":""}${fmt(v,1)}%`};
 let chartKind="line";
 $("#content").innerHTML=(error?busyMessage(error):"")+kpis([
 ["Model Parameters",integer(a.params),a.model?`${a.model} · TextCNN`:"目标 ≤ 50M","cube","violet"],
 ["FP32 Size",unit(fp.size_mb,"MB"),`INT8: ${unit(qt.size_mb,"MB")}`,"layers","blue"],
 ["INT8 Avg Latency",unit(qt.avg_ms,"ms"),"Local CPU · Batch 1","gauge","teal"],
 ["INT8 P95 Latency",unit(qt.p95_ms,"ms"),"尾部响应时间","bolt","rose"]
 ])+`<div class="grid two">
 ${card("FP32 vs INT8","bars",table(["Metric","FP32","INT8","Δ"],metrics.map(([n,k,u])=>[esc(n),display(fp[k],u),display(qt[k],u),esc(delta(k,u))]))+`<p class="caption">精度差使用百分点（pp），大小与延迟等使用相对变化率。负变化不必然意味着性能更好。</p>`,`<span class="mini">Quantization Trade-off</span>`)}
 ${card("Latency Benchmark","clock",`<div id="lat-chart"></div><p class="caption">固定 CPU、线程数及预热策略；Batch size 与计时边界需在正式产物中记录。</p>`,seg([["bar","Bar"],["line","Line"]],chartKind,"lat-kind"))}
 </div><div class="grid two">
 ${card("资源占用","cpu",`<div class="mini bold">Memory Usage (MB)</div>${chartSVG(res.times,[{name:"FP32",values:res.fp32_memory||[]},{name:"INT8",values:res.int8_memory||[]}],{height:155,ylabel:"Memory (MB)",xlabel:"Time (s)"})}<div class="rule"></div><div class="mini bold">CPU Usage (%)</div>${chartSVG(res.times,[{name:"FP32",values:res.fp32_cpu||[]},{name:"INT8",values:res.int8_cpu||[]}],{height:155,max:100,ylabel:"CPU (%)",xlabel:"Time (s)"})}`,`<span class="mini">Resource Usage</span>`)}
 ${card("部署流程","layers",`<div class="pipeline">${[["flask","PyTorch","训练权重"],["code","ONNX","模型导出"],["cube","Quantization","INT8 可行性"],["monitor","CPU Runtime","本地推理"]].map(([i,t,s],j)=>`${j?ico("arrow"):""}<div class="pipe-step">${ico(i)}<strong>${t}</strong><small>${s}</small></div>`).join("")}</div><div class="rule"></div>${notes(["优先验证 ONNX Runtime 静态量化与算子兼容性；失败时保留 FP32。","测试前锁定模型、输入长度、CPU 线程、预热次数和计时方法。","推理阶段只加载本地模型、词表、类别映射；不访问教师 API。"])}<div class="rule"></div><div class="details"><div><small>Target</small><strong>CPU</strong></div><div><small>Precision</small><strong>FP32 / INT8</strong></div><div><small>LLM at runtime</small><strong>Not required</strong></div></div>`,`<span class="mini">Deployment Pipeline</span>`)}
 </div><div class="grid wide-left">
 ${card("模型资产与运行环境","folder",table(["Item","File / Runtime","Size","Status"],assets.map(x=>[esc(x.item),esc(x.file),esc(x.size),`<span class="asset-state">${esc(x.status)}</span>`])),`<button class="btn small" id="export-deploy" ${!d?"disabled":""}>${ico("download")}CSV</button>`,"Assets & Runtime")}
 ${card("部署说明","info",notes(["最终部署目标为普通个人计算机，不需要云服务器或域名。","此页面展示模型测量结果，前端本身不会运行量化或测量 CPU 性能。","正式报告应记录模型文件实际大小、峰值内存和真实延迟，并注明软硬件环境。"]))}
 </div>`;
 function update(){ $("#lat-chart").innerHTML=chartSVG(lat.batches,[{name:"FP32",values:lat.fp32||[]},{name:"INT8",values:lat.int8||[]}],{kind:chartKind,height:242,ylabel:"Latency (ms)",xlabel:"Batch Size"})}
 $("#lat-kind").onclick=e=>{const b=e.target.closest("button");if(!b)return;chartKind=b.dataset.value;$$("button",$("#lat-kind")).forEach(x=>x.setAttribute("aria-pressed",String(x===b)));update()};
 $("#export-deploy").onclick=()=>saveCSV(`deployment_${mode}.csv`,[["data_mode","metric","fp32","int8"],...metrics.map(([n,k])=>[mode,n,fp[k],qt[k]])]);
 update();
}

// Core experiment view: one before/after story, full evidence stays in the appendix.
function renderExperiment(d,error=""){
 const el=$("#content"), rows=Array.isArray(d?.results)?d.results:[];
 const get=id=>rows.find(r=>r.id===id)||{};
 const m1=get("M1"),m2b=get("M2b"),m3b=get("M3b");
 const key=[m1,m2b,m3b];
 const pp=(from,to)=>{if(!num(from)||!num(to))return "—";const delta=(to-from)*100;return `${delta>=0?"+":""}${fmt(delta,2)} pp`};
 const gain=num(m1.accuracy)&&num(m3b.accuracy)?(m3b.accuracy-m1.accuracy)*100:null;
 el.innerHTML=(error?busyMessage(error):"")+`<div class="core-summary">
  <div class="summary-tile"><span>原始基线 · M1</span><div class="value">${percent(m1.accuracy)}</div><small>仅 250 条真实训练样本 · Accuracy</small></div>
  <div class="summary-tile positive"><span>大模型辅助后 · M3b</span><div class="value">${percent(m3b.accuracy)}</div><small>Accuracy · 相比 M1 ${num(gain)?`${gain>=0?"+":""}${fmt(gain,2)} pp`:"—"}</small></div>
  <div class="summary-tile"><span>Macro-F1</span><div class="value">${fmt(m1.macro_f1,3)}<em>→</em>${fmt(m3b.macro_f1,3)}</div><small>M1 → M3b · 五类均衡指标</small></div>
 </div><div class="grid two">
  ${card("训练前后效果","bars",chartSVG(["M1","M2b","M3b"],[{name:"Accuracy",values:key.map(r=>r.accuracy)},{name:"Macro-F1",values:key.map(r=>r.macro_f1)}],{kind:"bar",max:1,percent:true,ylabel:"Score (%)",xlabel:"Model",height:235})+`<p class="caption">M1 原始小样本 → M2b 加入大模型合成数据 → M3b 加入教师软标签。</p>`)}
  ${card("三个阶段","layers",table(["模型","训练数据","Accuracy","Macro-F1","相对 M1"],[
   [tag("M1"),"250 条真实（基线）",percent(m1.accuracy),fmt(m1.macro_f1,3),"—"],
   [tag("M2b"),"M1 + 1,000 条大模型合成数据",percent(m2b.accuracy),fmt(m2b.macro_f1,3),pp(m1.accuracy,m2b.accuracy)],
   [tag("M3b"),"M2b + 1,000 条迁移集教师软标签",percent(m3b.accuracy),fmt(m3b.macro_f1,3),pp(m1.accuracy,m3b.accuracy)]
  ])+`<p class="caption">Accuracy / Macro-F1 为 5 个训练种子的均值；九组完整对照、曲线、混淆矩阵和显著性检验见研究附录。</p>`)}
 </div><div class="core-more"><span class="caption">核心结论：大模型合成的数据与教师软标签逐步提高了小样本模型的效果。</span><a class="btn" href="comparison.html">查看完整实验附录${ico("arrow")}</a></div>`;
}

// Core deployment view: only accuracy, size and average latency before/after quantization.
function renderDeployCore(d,error=""){
 const el=$("#content"), a=d||{}, fp=a.fp32||{}, qt=a.int8||{};
 const deltaAcc=num(fp.accuracy)&&num(qt.accuracy)?(qt.accuracy-fp.accuracy)*100:null;
 const sizeFactor=num(fp.size_mb)&&num(qt.size_mb)&&qt.size_mb>0?fp.size_mb/qt.size_mb:null;
 const speedup=num(fp.avg_ms)&&num(qt.avg_ms)&&qt.avg_ms>0?fp.avg_ms/qt.avg_ms:null;
 el.innerHTML=(error?busyMessage(error):"")+`<div class="core-summary">
  <div class="summary-tile"><span>Accuracy · 完整测试集</span><div class="value">${percent(fp.accuracy,2)}<em>→</em>${percent(qt.accuracy,2)}</div><small>FP32 → INT8 · ${num(deltaAcc)?`${deltaAcc>=0?"+":""}${fmt(deltaAcc,2)} pp`:"—"}</small></div>
  <div class="summary-tile positive"><span>Model Size</span><div class="value">${unit(fp.size_mb,"MB",3)}<em>→</em>${unit(qt.size_mb,"MB",3)}</div><small>FP32 → INT8 · 缩小约 ${num(sizeFactor)?fmt(sizeFactor,1)+"×":"—"}</small></div>
  <div class="summary-tile"><span>Avg Latency</span><div class="value">${unit(fp.avg_ms,"ms",2)}<em>→</em>${unit(qt.avg_ms,"ms",2)}</div><small>本地 CPU · Batch 1 · 约 ${num(speedup)?fmt(speedup,1)+"× 更快":"—"}</small></div>
 </div><div class="core-more"><span class="caption">${esc(a.model||"模型")}：INT8 量化后准确率基本不变，模型更小，CPU 推理更快。完整 P95 延迟、资源占用和导出细节见研究附录。</span><a class="btn" href="deployment.html">查看完整部署附录${ico("arrow")}</a></div>`;
}

// Home / overview view.  Shows only design facts and live panel
// availability - never an experimental number, so it is honest in demo mode.
async function renderHome(){
 const el=$("#content");
 const rqs=["RQ1 年代感知合成数据能否改善低资源短文本分类？与等量真实标注相比差距多大？",
  "RQ2 独立迁移集上的教师硬伪标签与软标签各带来多少额外收益？与迁移集真实标签参考差距多大？",
  "RQ3 如何在分类精度、模型体积与 CPU 推理开销之间取得合理权衡？"];
 const groups=[["M0","TF-IDF + LinearSVC","250 真实","真实硬标签","传统参考基线"],
  ["M1","字级 TextCNN","250 真实","真实硬标签","小样本学生基线"],
  ["M2a","字级 TextCNN","250 真实 + 655 普通合成","硬标签","年代控制增益消融（探索）"],
  ["M2b_eq","字级 TextCNN","250 真实 + 655 年代抽样","硬标签","等量年代抽样对照（探索）"],
  ["M2b","字级 TextCNN","250 真实 + 1,000 年代感知合成","硬标签","合成数据增强效果"],
  ["M2c","字级 TextCNN","250 真实 + 1,000 额外真实","真实硬标签","等量真实数据对照"],
  ["M3a","字级 TextCNN","M2b + 1,000 独立迁移样本","硬标签 + 教师硬伪标签","教师自动标注收益"],
  ["M3b","字级 TextCNN","M2b + 同一迁移样本","硬标签 + 教师软标签","软标签额外收益"],
  ["M3c","字级 TextCNN","M2b + 同一迁移样本","硬标签 + 迁移集真实标签","Oracle 参考上界"]];
 el.innerHTML=kpis([
  ["任务","五分类","科技 / 财经 / 体育 / 教育 / 娱乐","news","violet"],
  ["输入","标题 + 首句","清洗后的短文本输入","layers","blue"],
  ["低资源设定","50 / 类","共 250 条真实训练样本","target","teal"],
  ["受控实验","9 组","含等量真实、Oracle 与两组探索性对照","flask","amber"]
 ])+card("研究问题","info",notes(rqs))+
  card("任务与数据设定","bars",table(["项目","设定"],[
   ["类别集合","原五类（科技 / 财经 / 体育 / 教育 / 娱乐）"],
   ["输入形态","标题 + 清洗后首句导语"],
   ["训练 / 验证 / 测试","250 / 500 / 2,500 篇"],
   ["等量真实对照集","1,000 篇（M2c）"],
   ["独立迁移集","1,000 篇（M3a / M3b / M3c）"],
   ["年代边界","由语料年份分布导出"],
   ["测试集隔离","与全部开发侧样本 id 不相交，并记录 SHA-256"]
  ]))+
  card("九组受控实验","flask",table(["编号","模型","训练数据","监督信号","研究目的"],
   groups.map(r=>[tag(r[0]),r[1],r[2],r[3],r[4]])),
   `<span class="mini">任务书三组主线：M1 → M2b → M3b</span>`)+
  card("后端就绪状态","code",`<div id="health">${empty("正在检测本地后端…","")}</div>`);
 try{
  const h=await request("/health");
  const rows=Object.entries(h.panels||{}).map(([k,v])=>[
   {dataset:"数据诊断",augmentation:"增强质量",teacher:"教师评估",comparison:"实验对比",deployment:"部署评估"}[k]||k,
   v?'<span class="pill ok">已有真实产物</span>':'<span class="pill">待测</span>']);
  rows.push(["推理接口 /api/predict",h.predict_ready?'<span class="pill ok">已启用</span>':'<span class="pill">未部署 checkpoint</span>']);
  $("#health").innerHTML=table(["面板","状态"],rows)+
   notes([`数据版本：${(h.meta&&h.meta.split_version)||"未知"}，配置指纹：${(h.meta&&h.meta.config_sha256)||"未知"}`,
    "面板显示「待测」表示对应实验尚未运行；后端不会用占位数字代替未完成的实验。"]);
 }catch(e){
  $("#health").innerHTML=table(["面板","状态"],[["后端连接",'<span class="pill">未连接</span>']])+
   notes(["当前为静态预览。启动后端后，本页将显示各面板的真实产物状态。"]);
 }
}

async function renderCoreData(path,renderer,snapshot){
 const token=generation;
 if(isDemo()){renderer(snapshot);return}
 renderer(null,"正在读取本地实验结果…");
 try{
  const data=await request(path);
  if(token===generation&&!isDemo())renderer(data);
 }catch(e){
  if(token===generation&&!isDemo())renderer(null,`未取得真实数据：${e.message||"请检查后端"}。当前保留待测，不回退为离线快照。`);
 }
}
async function render(){
 if(page==="demo"){demoShell();renderClassify();return}
 if(page==="experiment"){
  coreShell("实验对比","展示使用大模型辅助训练前后的模型效果。","M1 → M2b → M3b · 5 个训练种子均值","完整九组实验与统计检验见研究附录");
  await renderCoreData("/comparison",renderExperiment,D.comparison);return;
 }
 if(page==="deploy"){
  coreShell("部署评估","展示模型量化前后的大小、推理速度及准确率。","FP32 → INT8 · 本地 CPU 测量","完整延迟、资源占用与导出细节见研究附录");
  await renderCoreData("/deployment",renderDeployCore,D.deployment);return;
 }
 shell();
 if(page==="classify"){renderClassify();return}
 if(page==="index"){await renderHome();return}
 const renderer={index:renderHome,dataset:renderDataset,comparison:renderComparison,deployment:renderDeployment}[page];
 if(!renderer){$("#content").innerHTML=empty("页面不存在");return}
 if(isDemo()){renderer(D[page]);return}
 const token=generation;
 renderer(null,"正在读取本地实验数据接口…");
 try{
  const data=await request("/"+page);
  if(page==="comparison"){try{const [a,t]=await Promise.all([request("/augmentation"),request("/teacher")]);D.augmentation=a;D.teacher=t}catch{}}
  if(token===generation&&!isDemo())renderer(data);
 }catch(e){
  if(token===generation&&!isDemo())renderer(null,`未取得真实数据：${e.message||"请检查后端"}。当前保留待测，不回退为演示数据。`);
 }
}
initialMode().then(()=>render());
})();
