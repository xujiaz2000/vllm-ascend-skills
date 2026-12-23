"use strict";
const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s));
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const act=(op,value='',cls='')=>`class="${cls}" data-do="${op}" data-val="${esc(value)}"`;
const tool=(op,label,ic,cls='',val='',size=18)=>`<button ${act(op,val,'tool '+cls)} aria-label="${label}" title="${label}">${icon(ic,size)}</button>`;
const aLink=(url,label,cls='')=>`<a class="${cls}" href="${esc(url)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
const mast=$('#mast'),nav=$('#nav'),main=$('#workspace'),world=$('#world'),viewport=$('#viewport'),panel=$('#inspector'),modal=$('#modal'),bar=$('#toolbar');

let model,layers,views,startNode,catalog,makeGraph,symbols,configFields,navEntries,searchIndex,files;
let view='overview',selected,tab=0,layer=0,expert=0,vision=0;
let mods,graph,scale=1,x=0,y=0,fitScale=1,manual=false,drag=null,notice;
let sample=null,example=null;
let tour=null,timer,openGroups,configGroup='全部',modalKind='',searchItems=[],choice=0;
let allKeys,filteredKeys=[];
const memories=new Map();
const isMobile=()=>matchMedia('(max-width: 820px)').matches;
const isLayer=()=>model.layerViews.includes(view);
const level=i=>model.label(i);
const layerTarget=i=>[model.entry,'',i];
const sleepAnim=()=>matchMedia('(prefers-reduced-motion: reduce)').matches;
function toast(message){
  const t=$('#toast');t.textContent=message;t.hidden=false;
  clearTimeout(notice);notice=setTimeout(()=>t.hidden=true,2200);
}

function routeParams(){
  const p=new URLSearchParams({model:model.id,view,op:selected});
  if(isLayer()||layer!==model.defaultLayer){
    if(model.stepNumbers)p.set('step',layer+1);
    else p.set('layer',layer);
  }
  if(sample!=null)p.set('example',sample);
  if(tab)p.set('tab',tab);
  if(expert)p.set('expert',expert);
  if(vision)p.set('vit',vision);
  return p;
}
function updateURL(){
  try {history.replaceState(null,'','#'+routeParams())}catch{}
}
const bounded=(v,max)=>Number.isInteger(+v)?Math.max(0,Math.min(max,+v)):0;
function activate(next){
  if(model)memories.set(model.id,{route:routeParams(),open:openGroups});
  model=next;
  ({layers,views,startNode,catalog,makeGraph,symbols}=model);
  openGroups=memories.get(model.id)?.open||new Set(model.nav.flatMap((v,i)=>v.expanded?[String(i)]:[]));
  configFields=flattenConfig(model.config);
  searchIndex=null;allKeys=null;filteredKeys=[];files=[];searchItems=[];
  navEntries=new Map();nav.innerHTML='';
  document.title=model.name+' · 模型架构图谱';
  $('link[rel=icon]').href=logoURL(model.logo);
  header();
}
function readURL(){
  const p=new URLSearchParams(location.hash.slice(1));
  const id=p.get('model');
  const next=models.get(id)||(id==='step5'&&models.get('step-5'))||models.values().next().value;
  stopTour();closeModal();dismiss();closeMenu();
  if(next!==model)activate(next);
  view=Object.hasOwn(views,p.get('view'))?p.get('view'):'overview';
  const step=model.stepNumbers&&p.has('step')?Number(p.get('step'))-1:p.get('layer');
  layer=model.resolveLayer(view,step==null?(model.viewDefaults?.[view]??model.defaultLayer):bounded(step,layers.length-1));
  expert=bounded(p.get('expert'),(model.expertCount||1)-1);
  vision=bounded(p.get('vit'),(model.visionCount||1)-1);
  selected=p.get('op');tab=bounded(p.get('tab'),3);
  sample=exampleValue(p.get('example'));
  render();centerCurrent();
  if((isMobile()||main.classList.contains('focused'))&&tab)detailMode();
}
function switchModel(id){
  closeMenu(true);
  if(!models.has(id)||id===model.id)return;
  const params=memories.get(id)?.route||new URLSearchParams({model:id});
  // Model changes are history stops. Node and tab selections update the current stop.
  try {history.pushState(null,'','#'+params);readURL()}
  catch(err){if(err.name!=='SecurityError')throw err;location.hash=String(params)}
  $('#model-toggle').focus({preventScroll:true});
}
const modelMark=m=>`<img class="logo-${m.logo}" src="${logoURL(m.logo)}" alt="">`;
function header(){
  const links=model.links.map(([name,url,ic])=>aLink(url,(ic==='hf'?'<img src="'+logoURL('huggingface')+'" alt="">':icon(ic||'link',17))+'<span>'+esc(name)+'</span>','ref')).join('');
  const dark=document.documentElement.dataset.theme==='dark';
  mast.innerHTML=`<div class="brandbar">
    <div class="model-picker">
      ${models.size===1
        ?`<button class="brand" id="model-toggle" data-do="home" title="返回架构总览">${modelMark(model)}<span>${esc(model.name)}</span></button>`
        :`<button class="brand" id="model-toggle" data-do="models" aria-haspopup="dialog" aria-controls="model-menu" aria-expanded="false" aria-label="切换模型，当前为 ${esc(model.name)}" title="切换模型 (M)">${modelMark(model)}<span>${esc(model.name)}</span><span class="switch-indicator"><span>切换模型</span>${icon('down',15)}</span></button>`}
      <div id="model-menu" role="dialog" aria-label="切换模型" hidden>
        <label class="model-query">${icon('search',17)}<input id="model-filter" type="search" placeholder="搜索模型、系列或架构" aria-label="搜索模型、系列或架构" autocomplete="off" spellcheck="false" aria-controls="model-list model-options"></label>
        <div id="series-panel">
          <div class="menu-summary"><span>模型系列</span><span id="model-count" aria-live="polite"></span></div>
          <div id="model-list" role="menu" aria-label="模型系列"></div>
          <p id="model-empty" hidden>未找到匹配的模型</p>
        </div>
        <section id="model-submenu" aria-labelledby="series-title" hidden>
          <div class="model-heading">
            ${tool('backToSeries','返回模型系列','left','series-back')}
            <strong id="series-title"></strong>
            <button data-do="sortModels" id="release-order">发布时间 <span aria-hidden="true"></span></button>
          </div>
          <div id="model-options" role="menu" aria-labelledby="series-title"></div>
        </section>
      </div>
    </div>
    <button class="brandtag" data-do="home" title="返回当前模型总览">模型架构图谱</button>
    <div class="references">${links}${model.weights?`<button class="ref" data-do="weights">${icon('cache',17)} 权重索引</button>`:`<button class="ref" data-do="resources">${icon('book',17)} 资料说明</button>`}</div>
    <div class="utilities">${tool('resources','资料与链接','book','mobile-ref')}${tool('theme',dark?'切换到浅色主题':'切换到深色主题',dark?'sun':'moon','', '',19)}${tool('help','使用说明与快捷键','help','','',19)}</div></div>
    <div class="metrics">${model.metrics.map(([name,value,note],i)=>`<button ${act('metric',i)} title="${esc(note)}"><span>${esc(name)}</span><strong>${model.fromData?esc(value):value}</strong></button>`).join('')}</div>`;
}
// The first level stays in registration order. Each family has its own release timeline.
let pickerGroups=[],openSeries=-1,latestFirst=true,hoverTimer;
const compactPicker=()=>matchMedia('(max-width: 680px)').matches;
const normalizeTerm=s=>s.normalize('NFKC').toLowerCase().replace(/[^\p{Letter}\p{Number}]+/gu,'');
function groupModels(query){
  const aliases={deepseek:'深度求索',qwen:'通义千问 阿里巴巴',glm:'智谱 清言 Z.ai',mimo:'小米 Xiaomi',kimi:'月之暗面 Moonshot',minimax:'稀宇科技',stepfun:'阶跃星辰 阶跃 Step5'};
  const terms=query.trim().split(/\s+/).map(normalizeTerm).filter(Boolean);
  const groups=new Map();
  for(const m of models.values()){
    const series=m.series||m.name;
    const key=normalizeTerm([series,m.name,m.id,aliases[m.logo],m.summary].join(' '));
    if(!terms.every(t=>key.includes(t)))continue;
    if(!groups.has(series))groups.set(series,{series,items:[]});
    groups.get(series).items.push(m);
  }
  return [...groups.values()];
}
function byRelease(a,b){
  // ISO dates sort lexically. Keep same-day releases stable and undated models last.
  if(!a.released||!b.released)return Number(!!b.released)-Number(!!a.released);
  return (latestFirst?-1:1)*a.released.localeCompare(b.released);
}
function closeMenu(back=false){
  clearTimeout(hoverTimer);
  const menu=$('#model-menu');if(!menu||menu.hidden)return;
  menu.hidden=true;$('#model-toggle').setAttribute('aria-expanded','false');
  if(back)$('#model-toggle').focus({preventScroll:true});
}
function seriesButton(i){return $('#series-'+i)}
function backToSeries(focus=true){
  clearTimeout(hoverTimer);
  const row=openSeries<0?null:seriesButton(openSeries);
  openSeries=-1;
  $('#model-submenu').hidden=true;
  $('#model-menu').classList.remove('show-models');
  row?.setAttribute('aria-expanded','false');
  if(focus)row?.focus();
}
function filterModels(){
  backToSeries(false);
  const query=$('#model-filter').value;
  pickerGroups=groupModels(query);
  const count=pickerGroups.reduce((n,g)=>n+g.items.length,0);
  $('#model-count').textContent=(count===models.size?count:count+' / '+models.size)+' 款';
  $('#model-empty').hidden=count>0;
  const list=$('#model-list');
  list.innerHTML=pickerGroups.map(({series,items},i)=>`
    <button id="series-${i}" ${act('openFamily',i,'series-option')} role="menuitem" aria-haspopup="menu" aria-controls="model-options" aria-expanded="false" tabindex="${i===0?0:-1}"${items.includes(model)?' aria-current="true"':''}>
      ${modelMark(items[0])}<b>${esc(series)}</b><small>${items.length}</small>${icon('right',16)}
    </button>`).join('');
  list.scrollTop=0;
  if(query.trim()&&count&&(!compactPicker()||pickerGroups.length===1))openFamily(0);
}
function positionSubmenu(){
  if(openSeries<0||$('#model-menu').hidden||compactPicker())return;
  const sub=$('#model-submenu'),top=$('#model-menu').getBoundingClientRect().top;
  const rowTop=seriesButton(openSeries).getBoundingClientRect().top;
  const maxTop=window.innerHeight-sub.offsetHeight-12;
  sub.style.top=Math.max(0,Math.min(rowTop-8,maxTop)-top)+'px';
}
function showModels(){
  const {series,items}=pickerGroups[openSeries];
  $('#series-title').textContent=series;
  const order=$('#release-order');
  order.querySelector('span').textContent=latestFirst?'↓':'↑';
  order.title=latestFirst?'最新发布在前，点击改为最早在前':'最早发布在前，点击改为最新在前';
  order.setAttribute('aria-label','发布时间，'+order.title);
  const list=$('#model-options');
  list.innerHTML=items.slice().sort(byRelease).map((m,i)=>`
    <button ${act('switchModel',m.id,'model-option')} role="menuitemradio" aria-checked="${model===m}" tabindex="${i===0?0:-1}">
      <span class="model-title"><b>${esc(m.name)}</b>${model===m?'<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m4 12 5 5L20 6"/></svg>':''}</span>
      ${m.released?`<time datetime="${esc(m.released)}">${esc(m.released.replaceAll('-','.'))}</time>`:''}
      <small>${esc(m.summary)}</small>
    </button>`).join('');
  list.scrollTop=0;
  positionSubmenu();
}
function openFamily(i,enter=false){
  clearTimeout(hoverTimer);
  i=Number(i);
  if(!pickerGroups[i])return;
  if(i!==openSeries){
    const row=seriesButton(i);
    if($('#model-submenu').contains(document.activeElement))row.focus({preventScroll:true});
    for(const b of $$('#model-list button')){
      b.tabIndex=b===row?0:-1;
      b.setAttribute('aria-expanded',String(b===row));
    }
    openSeries=i;
    $('#model-submenu').hidden=false;
    $('#model-menu').classList.add('show-models');
    showModels();
  }
  if(enter)$('#model-options button').focus();
}
function toggleMenu(){
  if(models.size<2)return;
  const menu=$('#model-menu');if(!menu.hidden)return closeMenu(true);
  stopTour();dismiss();menu.hidden=false;
  $('#model-toggle').setAttribute('aria-expanded','true');
  const input=$('#model-filter');
  input.value='';
  filterModels();
  (matchMedia('(pointer:coarse)').matches?seriesButton(0):input).focus({preventScroll:true});
}
function menuKey(e){
  clearTimeout(hoverTimer);
  const input=$('#model-filter'),editing=e.target===input;
  const row=e.target.closest('.series-option');
  const inside=$('#model-submenu').contains(e.target);
  const key=e.key;
  if(key==='Escape'||(inside&&key==='ArrowLeft')){
    e.preventDefault();
    if(inside||(row&&openSeries>=0))backToSeries();
    else closeMenu(true);
    return;
  }
  if(e.ctrlKey||e.metaKey||e.altKey)return;
  if(!editing&&key.length===1&&key!==' '){
    e.preventDefault();input.focus();input.value+=key;filterModels();return;
  }
  if(!pickerGroups.length)return;
  if(editing&&key==='Enter'){
    e.preventDefault();
    if(input.value.trim()){
      const group=pickerGroups[openSeries]||pickerGroups[0];
      switchModel(group.items.slice().sort(byRelease)[0].id);
    }
    else if(openSeries>=0)openFamily(openSeries,true);
    else {seriesButton(0).focus();if(!compactPicker())openFamily(0)}
    return;
  }
  if(row&&['ArrowRight','Enter',' '].includes(key)){
    e.preventDefault();openFamily(row.dataset.val,true);return;
  }
  if(row&&key==='ArrowLeft'){e.preventDefault();backToSeries();return}
  if(!['ArrowDown','ArrowUp','Home','End'].includes(key)||(editing&&['Home','End'].includes(key)))return;
  const inModels=inside||(editing&&openSeries>=0);
  const items=$$(inModels?'#model-options button':'#model-list button');
  const len=items.length,start=items.indexOf(e.target);
  const i={ArrowDown:(start+1)%len,ArrowUp:start<0?len-1:(start+len-1)%len,Home:0,End:len-1}[key];
  e.preventDefault();
  items.forEach((el,n)=>el.tabIndex=n===i?0:-1);
  items[i].focus();
  if(!inModels&&!compactPicker())openFamily(i);
}
mast.addEventListener('pointerover',e=>{
  if(e.pointerType==='touch'||compactPicker())return;
  const row=e.target.closest('.series-option');
  if(!row||row.contains(e.relatedTarget))return;
  clearTimeout(hoverTimer);
  const i=Number(row.dataset.val);
  // Leave time for a diagonal pointer path into the already open submenu.
  if(openSeries<0)openFamily(i);
  else if(openSeries!==i)hoverTimer=setTimeout(()=>openFamily(i),100);
});
mast.addEventListener('pointerout',e=>{
  const row=e.target.closest('.series-option');
  if(row&&!row.contains(e.relatedTarget))clearTimeout(hoverTimer);
});
mast.addEventListener('scroll',e=>{if(e.target.id==='model-list')positionSubmenu()},true);
window.addEventListener('resize',positionSubmenu);
document.addEventListener('input',e=>{if(e.target.id==='model-filter')filterModels()});
document.addEventListener('pointerdown',e=>{if(!e.target.closest('.model-picker'))closeMenu()});
document.addEventListener('focusin',e=>{if(!e.target.closest('.model-picker'))closeMenu()});
function matchesRoute(item){
  if(item.modes&&!item.modes.includes(layers[layer]?.mode))return false;
  if(!item.view||item.range&&(layer<item.range[0]||layer>item.range[1]))return false;
  return (item.view===view||item.also?.includes(view))&&(!item.node||selected===item.node);
}
function unfold(){
  model.nav.forEach((item,i)=>{
    if(item.children&&(matchesRoute(item)||item.children.some(matchesRoute)))openGroups.add(String(i));
  });
}
function navigation(){
  const prev=$('.nav-scroll')?.scrollTop||0;
  const item=(dest,name,ic,color,badge='',active=false)=>`<button ${act('go',dest,'navitem '+color+(active?' current':''))} ${active?'aria-current="page"':''}>${icon(ic,18)}<span>${esc(name)}</span>${badge?`<small>${esc(badge)}</small>`:''}</button>`;
  const menu=model.nav.map((v,i)=>{
    if(v.section)return `<div class="nav-section">${esc(v.section)}</div>`;
    const key=String(i);navEntries.set(key,v);
    if(!v.children?.length)return item(key,v.label,v.ic,v.tone,v.badge,matchesRoute(v));
    const show=openGroups.has(key);
    const sub=v.children.filter(matchesRoute).sort((a,b)=>Number(!!b.node)-Number(!!a.node))[0];
    const children=v.children.map((d,j)=>{
      const k=key+'.'+j;navEntries.set(k,d);
      return `<button ${act('go',k,'child '+(sub===d?'current':''))}><span>${esc(d.label)}</span><small>${esc(d.badge)}</small></button>`;
    }).join('');
    return `<section class="navgroup"><div class="group-row ${sub||matchesRoute(v)?'group-active':''}">
    ${item(key,v.label,v.ic,v.tone,v.badge)}
    <button ${act('fold',key,'tool')} title="${show?'收起':'展开'}${v.label}" aria-label="${show?'收起':'展开'}${v.label}" aria-expanded="${show}">${icon(show?'down':'right',15)}</button></div>
    ${show?`<div class="navkids">${children}</div>`:''}</section>`;
  }).join('');
  nav.innerHTML=`<div class="navhead"><h2>模型结构</h2>${tool('nav','收起目录','panel')}</div>
    <button data-do="search" class="searchbox">${icon('search',16)}<span>搜索模块或参数</span><kbd>/</kbd></button>
    <div class="nav-scroll">${item('overview','架构总览','graph','blue','',view==='overview')}${menu}</div>
    <div class="navfoot">
    ${layers.length||model.steps?`<button data-do="schedule">${icon('table')}${esc(model.scheduleTitle)}${icon('right',15)}</button>`:''}
    <button data-do="config">${icon('settings')}参数与符号${icon('right',15)}</button>
    </div>`;
  $('.nav-scroll').scrollTop=prev;
}
function currentControl(){
  return model.guide?.(view,layer)||model.viewControls?.find(group=>group.options.some(o=>o.view===view));
}
function highlights(){
  if(view!=='overview'||!model.highlights?.length)return '';
  return `<nav class="read-links" aria-label="架构看点">${model.highlights.map(([name],i)=>
    `<button ${act('landmark',i)}>${esc(name)}${icon('right',14)}</button>`).join('')}</nav>`;
}
function exampleValue(value){
  const e=model.examples?.[view];
  if(!e)return null;
  return value!=null&&/^\d+$/.test(String(value))&&Number(value)>=e.min&&Number(value)<=e.max?Number(value):e.initial;
}

function visibleSlots(){
  const mask=example.mask;
  if(!mask)return '';
  const {count,used,label}=mask;
  const cells=Array.from({length:count},(_,i)=>i<used?'<i class="visible"></i>':'<i></i>').join('');
  return `<div class="slot-mask"><span>${esc(label)}</span><span class="slot-cells" style="--cols:${Math.min(32,count)}" aria-hidden="true">${cells}</span><span>可见 ${used} / ${count}</span></div>`;
}
function exampleControls(){
  const e=model.examples[view];
  return `<form class="example-controls" id="example-form">
    <label>${esc(e.label)}<input id="example-number" type="number" step="1" inputmode="numeric" required
      min="${e.min}" max="${e.max}" value="${sample}" aria-label="${esc(e.label)}"></label>
    <button type="submit" class="apply-example">计算</button>
    <div role="group" aria-label="示例值">${e.presets.map(([value,name])=>
      `<button type="button" ${act('example',value)} aria-pressed="${value===sample}" title="${esc(e.label)} = ${fmt(value)}">${esc(name)}</button>`).join('')}</div>
    ${visibleSlots()}
    <output aria-live="polite" for="example-number">${esc(example.note)}</output>
  </form>`;
}
function setExample(value){
  if(!model.examples?.[view])return;
  stopTour();
  sample=exampleValue(value);
  render();
  (bar.querySelector('[data-do="example"][aria-pressed="true"]')||$('#example-number'))?.focus({preventScroll:true});
}
function viewControls(){
  if(example)return exampleControls();
  const group=currentControl();
  if(!group)return '';
  const buttons=group.options.map(({label,caption,view:id,layer:i},index)=>{
    const active=view===id&&(i==null||i===layer);
    return `<button ${act('variant',index)} aria-pressed="${active}">${esc(label)}${caption?` <span>${esc(caption)}</span>`:''}</button>`;
  });
  return `<div class="view-options" role="group" aria-label="${esc(group.label)}">${buttons.join('')}</div>${group.note?`<div class="path-note" role="status">${esc(group.note)}</div>`:''}`;
}
function toolbar(){
  const up=view==='overview'?'':model.route(view,layer)[0];
  const l=layers[layer];
  const layerList=isLayer()?model.levels(view):[];
  const options=layerList.map(p=>`<option value="${p.id}" ${p.id===layer?'selected':''}>${esc(level(p.id))} · ${esc(p.note||p.mode)}</option>`).join('');
  const choose=isLayer()?`<div class="stepper">
    <button ${act('prevLayer','','tool')} title="上一层" aria-label="上一层" ${layer===layerList[0].id?'disabled':''}>${icon('left',15)}</button>
    <label>${esc(level(layer))} ${icon('down',14)}<select aria-label="选择主干层" id="layer-select">${options}</select></label>
    <button ${act('nextLayer','','tool')} title="下一层" aria-label="下一层" ${layer===layerList.at(-1).id?'disabled':''}>${icon('right',15)}</button>
    </div>`:'';
  const name=model.headerTitle?.(view,layer)||views[view];
  bar.innerHTML=`${tool('nav','打开目录','panel','nav-open')}
    <div class="crumb">${up?`<button ${act('up',up,'back')} title="返回${esc(views[up])}">${icon('left',17)}<span>${up===model.entry?'层结构':esc(views[up])}</span></button><i>/</i>`:icon('graph',19)}<h1>${esc(name)}</h1></div>
    ${highlights()}${choose}${isLayer()?`<button class="mode ${l.color}" data-do="schedule">${esc(l.mode)}</button>`:''}
    <div class="bar-actions"><button data-do="play" class="demo" title="逐步演示数据流">${icon('play',14)}<span>数据流演示</span></button>${tool('focus','专注模式','focus','focusbtn')}${tool('restore','退出专注模式','shrink','restorebtn')}</div>${viewControls()}`;
}
function draw(){
  const narrow=viewport.clientWidth<560;
  graph=makeGraph(view,layer,narrow);
  if(example){
    for(const n of graph.nodes){
      if(n.id&&example.sub[n.id]!=null)n.sub=example.sub[n.id];
    }
    if(example.first)Object.assign(graph.nodes[0],example.first);
    if(example.last)Object.assign(graph.nodes.at(-1),example.last);
  }
  if(narrow&&view!=='overview'&&!graph.edges.some(e=>e.t)){
    // Preserve connector endpoints while giving tall phone screens larger tap targets.
    const k=Math.min(1.35,(viewport.clientHeight-62)*graph.W/Math.max(1,viewport.clientWidth*graph.H));
    if(k>1.05){
      for(const n of graph.nodes){n.y*=k;n.h*=k;if(n.instant!=null)n.instant*=k}
      for(const m of graph.labels)m.y*=k;
      for(const g of graph.groups){g[1]*=k;g[3]*=k}
      for(const e of graph.edges)e.t='scale(1 '+k+')';
      graph.H*=k;
    }
  }
  const {W,H,nodes,edges,labels,groups}=graph;
  world.style.width=W+'px'; world.style.height=H+'px';world.className='view-'+view+(graph.timeline?' timeline':'');
  const edgeColors=['','shared','skip','draft'];
  const svg=`<svg width="${W}" height="${H}" class="wires" aria-hidden="true"><defs>${edgeColors.map(k=>`<marker id="end${k}" viewBox="0 0 9 9" markerWidth="7" markerHeight="7" refX="8" refY="4.5" orient="auto"><path class="tip ${k}" d="M0 0 9 4.5 0 9 L2 4.5Z"/></marker>`).join('')}</defs>
    ${edges.map(e=>`<path class="edge ${e.kind}" d="${e.d}" transform="${e.t||''}" marker-end="${e.marker===false?'none':'url(#end'+e.kind+')'}"/>`).join('')}</svg>`;
  const bodies=nodes.map(({x,y,h,w,id,label,sub,kind,extra,segments})=>{
    const data=mods[id],tag=id?'button':'div';
    const content=kind==='main'?art(data.art||id,data.tone,id):data?icon(data.ic,23):'';
    const more=data?.open&&data.open!==view;
    const strip=segments?`<span class="scope-strip" aria-hidden="true">${Array.from({length:segments.count},(_,i)=>i>=segments.count-segments.active?'<i class="active"></i>':'<i></i>').join('')}</span>`:'';
    return `<${tag} style="left:${x-w/2}px;top:${y-h/2}px;width:${w}px;height:${h}px" class="block ${kind} ${data?.tone||''}" ${id?`data-do="node" data-val="${id}" aria-label="${esc(label)} ${esc(sub)}" title="${esc(label)} · 单击查看详情${more?'，双击展开':''}"`:''}>
    ${content}<span class="block-label"><b>${esc(label)}</b><span>${esc(sub)}</span>${strip}</span>${extra?`<em>${esc(extra)}</em>`:''}
    ${more&&kind==='op'?icon('expand',15):''}</${tag}>`
  }).join('');
  world.innerHTML=groups.map(([a,b,w,h,title])=>`<div class="outline" style="left:${a}px;top:${b}px;width:${w}px;height:${h}px"><span>${title}</span></div>`).join('')+svg+bodies+labels.map(m=>`<span class="edge-label ${m.tone}" style="left:${m.x}px;top:${m.y}px">${m.text}</span>`).join('');
  $('#zoom').innerHTML=tool('minus','缩小','minus')+'<button id="percent" data-do="fit" title="自适应画布"></button>'+tool('plus','放大','plus')+'<i></i>'+tool('fit','重置视图','fit');
  const shared=edges.some(e=>e.kind==='shared'),draft=edges.some(e=>e.kind==='draft');
  const keys=[['',view==='overview'?'数据流':'张量']];
  if(shared)keys.push(['reuse',view==='overview'?model.legend||'跨层连接':'外部输入 / 复用']);
  else if(view!=='overview'&&nodes.some(n=>n.kind==='external'))keys.push(['external-key','外部输入']);
  if(draft)keys.push(['draft-key','草稿分支']);
  if(edges.some(e=>e.kind==='skip')&&!shared&&!draft)keys.push(['skip-key','旁路']);
  if(graph.timeline)keys.splice(0,keys.length,['reuse','跨流依赖'],['','执行顺序']);
  $('#key').innerHTML=keys.map(([cls,name])=>'<span class="'+cls+'"><b></b>'+esc(name)+'</span>').join('');
  manual=false;fit();
}
function transform(){
  const w=viewport.clientWidth,h=viewport.clientHeight;
  x=Math.max(-graph.W*scale+80,Math.min(x,w-80));y=Math.max(-graph.H*scale+60,Math.min(y,h-60));
  world.style.transform=`translate3d(${x}px,${y}px,0) scale(${scale})`;
  $('#percent').textContent=Math.round(scale*100)+'%';
  viewport.style.backgroundPosition=`${x}px ${y}px, center`;
}
function fit(force=false){
  if(!graph)return;
  if(manual&&!force)return transform();
  manual=false;
  const w=viewport.clientWidth,h=viewport.clientHeight-54,overview=view==='overview';
  const pad=model.pad||{};
  fitScale=Math.min((w-10)/(graph.W-(pad[view]||0)),(h-10)/graph.H,overview?1.35:1.24);
  scale=(w<560||currentControl()||example)?fitScale:Math.max(fitScale,overview?.72:.64);
  x=(w-graph.W*scale)/2;
  y=Math.max(10,(h-graph.H*scale)/2+5);
  if(force&&fitScale<scale){scale=fitScale;x=(w-graph.W*scale)/2;y=(h-graph.H*scale)/2;}
  transform();
}
function zoom(factor,cx=viewport.clientWidth/2,cy=viewport.clientHeight/2){
  const z=Math.max(.28,Math.min(2.75,scale*factor));
  manual=true;x=cx-(cx-x)*z/scale;y=cy-(cy-y)*z/scale;scale=z;transform();
}
function centerCurrent(always=false){
  const cur=graph.nodes.find(n=>n.id===selected);
  if(!cur)return;
  const w=viewport.clientWidth,h=viewport.clientHeight-57,cx=x+cur.x*scale,cy=y+cur.y*scale;
  if(always||cx-cur.w*scale/2<2||cx+cur.w*scale/2>w-2||cy-cur.h*scale/2<0||cy+cur.h*scale/2>h){
    x=w/2-cur.x*scale;y=h/2-cur.y*scale;
    if(graph.W*scale<=w)x=(w-graph.W*scale)/2;
    if(graph.H*scale<=h)y=(h-graph.H*scale)/2;
    manual=true;transform();
  }
}
function highlight(){
  // Timeline nodes carry a logical instant in canvas coordinates, never a measured duration.
  const phases=graph.timeline?new Map(graph.nodes.map(n=>[n.id,n])):null;
  const now=phases?.get(selected)?.instant;
  if(now!=null)world.style.setProperty('--instant',now+'px');
  for(let btn of $$('#world button')){
    if(phases){
      const n=phases.get(btn.dataset.val);
      btn.classList.toggle('concurrent',Math.abs(now-n.y)<=n.h/2);
    }
    const match=btn.dataset.val===selected;
    btn.classList.toggle('selected',match);btn.setAttribute('aria-pressed',String(match));
  }
  const m=mods[selected];
  $('#peek').innerHTML=`<span class="${m.tone}">${icon(m.ic)}</span><b>${esc(m.title)}</b><span class="peek-text">模块详情</span>${icon('right',16)}`;
}

function render(){
  mods=catalog(layer,expert,vision,view);
  sample=exampleValue(sample);
  example=sample==null?null:model.examples[view].run(sample,layer);
  if(example){
    for(const id of Object.keys(example.sub)){
      const m=mods[id];
      m.rows=[...example.rows,...m.rows];
      m.desc=m.desc+' '+example.note;
    }
  }
  toolbar();draw();
  if(!graph.nodes.some(n=>n.id&&n.id===selected))selected=startNode[view];
  unfold();navigation();highlight();inspector();updateURL();
}
function go(next,id='',newLayer=layer,keepTab=false){
  stopTour();dismiss();
  layer=model.resolveLayer(next,newLayer);
  if(view!==next)sample=null;
  view=next;selected=id||startNode[view];if(!keepTab)tab=0;
  render();
  if(id||!['overview',model.entry].includes(view))centerCurrent();
}
function selectNode(id,show=true){
  if(!mods[id])return;
  selected=id;highlight();inspector();updateURL();
  if(show&&(isMobile()||main.classList.contains('focused')))main.classList.add('details');
}
function changeLayer(i){go(view,selected,i,true)}
function destination(k){
  if(k==='overview')return go('overview');
  const v=navEntries.get(k);
  if(v)go(v.view,v.node,v.layer??layer);
}
function expand(){
  const m=mods[selected];
  if(!m.open||m.open===view)return;
  go(m.open,m.openNode||'',m.openLayer??layer);
}
function dismiss(){
  main.classList.remove('drawer','details');
}
function closeModal(){if(modal.open)modal.close();}
function detailMode(){
  main.classList.add('details');main.classList.remove('drawer');
}
async function copyText(s){
  try{await navigator.clipboard.writeText(s);toast('已复制到剪贴板')}
  catch{
    const el=document.createElement('textarea');el.value=s;
    (modal.open?modal:document.body).append(el);el.select();
    const ok=document.execCommand('copy');el.remove();toast(ok?'已复制到剪贴板':'请选中文字手动复制');
  }
}

// Inspector
const pairRows=rows=>`<dl>${rows.map(([a,b])=>`<div><dt>${esc(a)}</dt><dd>${esc(b)}</dd></div>`).join('')}</dl>`;

function legend(rows){
  const modes=[...new Map(rows.map(l=>[l.mode,l])).values()];
  return `<div class="legend">${modes.map(l=>`<span class="${l.color}"><i></i>${esc(l.mode)}</span>`).join('')}</div>`;
}
function distribution(m){
  const [from,to]=m.range;
  const list=layers.slice(from,to+1);
  const n=list.length;
  if(!n)return '';
  const candidates=m.ticks||[...new Set(Array.from({length:Math.min(5,Math.ceil(n/4)+1)},(_,i)=>from+Math.round((n-1)*i/Math.min(4,Math.ceil(n/4)))))];
  // Keep both end labels. Sparse anchor ticks must not collide on narrow sidebars.
  const spacing=Math.max(1,Math.ceil(n/7)),ticks=[];
  for(const i of candidates){
    if(i<from||i>to||ticks.length&&i-ticks.at(-1)<spacing)continue;
    if(i===to||to-i>=spacing)ticks.push(i);
  }
  if(!ticks.length)ticks.push(from);
  const label=i=>level(i).split(/[ ·]/)[0];
  return `<div class="distribution">
    <div class="section-title">${m.rangeTitle||'层分布'} <button class="minor" data-do="schedule">调度表 ${icon('table',15)}</button></div>
    <div class="stripes" style="grid-template-columns:repeat(${n},1fr);gap:${n<=28?3:n<=55?2:1}px">${list.map(l=>`<button title="${esc(level(l.id)+' · '+(l.note||l.mode))}" aria-label="展开 ${esc(level(l.id))} ${esc(l.mode)}" ${act('layer',l.id,l.color)}></button>`).join('')}</div>
    <div class="scale">${ticks.map(i=>`<span style="left:${(i-from+.5)*100/n}%">${esc(label(i))}</span>`).join('')}</div>
    ${legend(list)}
  </div>`;
}
const linkRows=(links=[],ic='report')=>links.map(([name,url])=>aLink(url,icon(ic,16)+esc(name))).join('');
function infoBody(m){
  const l=layers[layer];
  const linked=(model.relatedModels?.[view+'/'+m.id]||[]).map(id=>models.get(id)).filter(Boolean);
  return `<p class="description">${esc(m.desc)}</p>
    ${linked.length?`<section class="source-flow model-links"><span>打开具体型号</span>
      <div>${linked.map(next=>`<button ${act('switchModel',next.id)}>${modelMark(next)}${esc(next.name)}${icon('right',15)}</button>`).join('')}</div></section>`:''}
    ${m.range?distribution(m):''}
    ${m.sources?.length?`<section class="source-flow">${isLayer()?`<span>当前层 ${esc(level(layer))} · ${esc(l.mode)}</span>`:'<span>关联层</span>'}
    <div>${m.sources.map(([label],i)=>`<button ${act('source',i)}>${esc(label)}</button>`).join('')}</div></section>`:''}
    <section class="facts"><div class="section-title">关键参数${tool('config','查看全部参数和符号','settings','','',16)}</div>${pairRows(m.rows)}</section>
    ${m.note&&(!m.range||!m.w.length)?`<p class="remark">${esc(m.note)}</p>`:''}
    <div class="related">${linkRows(m.links?.length?m.links:model.links.slice(0,1))}
    <button data-do="tab" data-val="3">${icon('code',16)} ${model.codeAction||'查看伪代码'}</button></div>`;
}
const dims=s=>'['+esc(s.split(' ').join(', '))+']';
function bindings(m){
  const show=(arr,section)=>`<div class="section-title">${section}<small>${arr.length} 路</small></div>
  ${arr.map(([name,shape])=>{
    const values=shape.split(' ').map(f=>symbols[f]?.[0]??f).join(' ');
    return `<div class="binding"><b>${esc(name)}</b><code>${dims(shape)}</code>${shape!==values?`<code class="concrete">${dims(values)}</code>`:''}</div>`;
  }).join('')}`;
  const picker=(label,type,num,value)=>`<label class="picker">${label}<select id="${type}">${Array.from({length:num},(_,i)=>`<option value="${i}" ${i===value?'selected':''}>${i}</option>`).join('')}</select>${icon('down',15)}</label>`;
  return `${show(m.ins,'输入张量')}${show(m.outs,'输出张量')}
    <div class="section-title">${model.weights?`权重与分片 <button class="minor" data-do="weights">全部权重 ${icon('cache',15)}</button>`:'参数公开范围'}</div>
    ${m.expert&&model.expertCount?picker('路由专家 ID','expert-select',model.expertCount,expert):''}
    ${m.vision&&model.visionCount?picker('视觉层 ID','vision-select',model.visionCount,vision):''}
    ${m.note?`<p class="remark">${esc(m.note)}</p>`:''}
    ${m.w.map(w=>{
      const s=model.weights?.shard(w.key),count=w.shape.reduce((a,b)=>a*b,1);
      return `<div class="binding weights"><div class="weight-title"><code>${esc(w.key)}</code>${tool('copy','复制权重键','copy','',w.key,15)}</div>
      <code class="concrete">${esc(w.dtype)} · [${w.shape.join(', ')}]</code><small>${fmt(count)} ${w.key.includes('scale')?'个缩放值':'个参数'}</small>
      ${s?`<button class="storage" data-do="weights" data-val="${esc(w.key)}" title="在权重索引中查看">${storageText(w.key)} ${icon('search',13)}</button>
      ${aLink(model.weights.url(w.key),icon('cube',15)+esc(s))}`:''}</div>`;
    }).join('')||`<p class="description">${model.weights?'此步骤直接使用上游结果，无独立训练权重。':esc(model.weightNote||'公开资料未提供该版本的完整权重索引。张量形状用符号表示，仅列出已披露的维度。')}</p>`}
    ${m.w.length&&model.weights?`<p class="remark">首行展示逻辑形状，存储行展示分片文件头中的形状。${esc(model.weights.note)}</p>`:''}
    <button class="minor" data-do="config" data-val="符号">查询维度符号</button>`;
}
function equations(m){
  const used=new Set([...m.ins,...m.outs].flatMap(a=>a[1].split(' ')));
  return m.eqs.map(([eq,note],i)=>`<div class="math"><div class="section-title">${i?'计算步骤 '+(i+1):'计算公式'}${tool('copy','复制 LaTeX','copy','',eq,16)}</div>
    <div class="eq">${katex.renderToString(eq,{displayMode:true,strict:'ignore',throwOnError:false,trust:false})}</div>
    <p class="description">${esc(note)}</p></div>`).join('')+
    `<div class="section-title">维度符号<button class="minor" data-do="config" data-val="符号">全部符号</button></div>${pairRows([...used].filter(k=>symbols[k]).map(k=>[k,symbols[k][1]+(symbols[k][0]===k?'':' · '+symbols[k][0])]))}`;
}
function highlightCode(s){
  const [raw,...comment]=s.split('#');
  return esc(raw).replace(/\b(return|def|if|else|None|class|elif|for|in|not|and|or|True|False|is|import|assert|with)\b/g,'<b>$1</b>').replace(/\b(self|torch|dist|T|F)\b/g,'<i>$1</i>')+(comment.length?'<em>#'+esc(comment.join('#'))+'</em>':'');
}

function snippetText(s){return s.code}
function snippets(m){
  const impl=m.implementation;
  return `<div class="section-title">${esc(model.codeHeading||'计算过程 · 伪代码')}<small>${esc(model.codeVersion)}</small></div>${m.snips.map((s,j)=>`<article class="snippet">
    <div class="snippethead"><div><strong>${esc(s.n)}</strong>${s.url?aLink(s.url,esc(s.label||'查看依据 ↗')):''}</div><span>${tool('snippet','放大阅读','focus','',j,16)}${tool('copySnippet','复制代码','copy','',j,16)}</span></div>
    <pre tabindex="0">${snippetText(s).split('\n').map((line,i)=>`<span><small>${(s.a||1)+i}</small>${highlightCode(line)}</span>`).join('\n')}</pre>
  </article>`).join('')}
  ${impl?`<div class="section-title">vLLM · 相关实现<small>${impl.version}</small></div>
  ${aLink(impl.url,icon('github')+'<span>'+esc(impl.name)+'<small>'+esc(impl.label)+'</small></span>','impl')}`:''}
  <p class="remark">${esc(model.codeNote||'伪代码按公开资料整理，用于说明计算顺序与张量依赖。点击对应链接查阅原文。')}</p>`;
}
function inspector(){
  const m=mods[selected],full=!!m.range;
  const short=i=>level(i).split(/[ ·]/)[0];
  const tag=m.tag||(full?short(m.range[0])+' – '+short(m.range[1]):isLayer()?level(layer):'');
  const longTitle=tag&&(m.title.length>6||m.en.length>19);
  const badge=tag?`<span class="id-tag ${m.tone}">${esc(tag)}</span>`:'';
  const tabs=['概览',model.weights?'I/O 与权重':'I/O 与维度','公式',model.codeLabel||'伪代码'];
  const open=m.open&&m.open!==view;
  const next=open?esc(m.openLabel||(full?'展开层内结构':m.open===model.entry?'展开层结构':'展开模块')):'';
  panel.innerHTML=`<div class="detail-head">
     <div class="panehead"><h2>模块详情</h2>${longTitle?badge:''}<span>${tool('share','复制当前视图链接','link','', '',17)}${tool('dismiss','关闭详情','close','detail-close')}</span></div>
     <div class="identity ${m.tone}"><div class="glyph">${icon(m.ic,23)}</div>
     <div><h2>${esc(m.title)}</h2><div>${esc(m.en)}</div></div>${longTitle?'':badge}</div>
     <div role="tablist" class="tabs">${tabs.map((name,i)=>`<button role="tab" ${act('tab',i)} aria-selected="${tab===i}">${name}</button>`).join('')}</div></div>
     <div role="tabpanel" class="detail-body">${[infoBody,bindings,equations,snippets][tab](m)}</div>
     ${open?`<div class="detail-footer"><button class="primary" data-do="expand">${icon('graph',17)}${next}</button></div>`:''}`;
}
function startTour(){
  if(tour)return stopTour();
  const ids=graph.nodes.filter(n=>n.id).map(n=>n.id);
  tour={ids,pos:0,paused:false};tab=0;dismiss();showStep();scheduleStep();
}
function scheduleStep(){clearInterval(timer);if(tour&&!tour.paused)timer=setInterval(()=>advance(1,true),3500)}
function showStep(){
  const {pos,ids,paused}=tour,id=ids[pos];
  selectNode(id,false);centerCurrent();
  main.classList.add('playing');
  const p=$('#playback');p.hidden=false;
  p.innerHTML=`${tool('previous','上一步','left')}${tool('pause',paused?'继续':'暂停',paused?'play':'pause')}${tool('next','下一步','right')}<span>${pos+1}/${ids.length} · ${esc(mods[id].title)}</span>${tool('stop','结束演示','close')}`;
}
function advance(n,auto=false){
  if(tour.pos===tour.ids.length-1&&n>0&&auto){tour.paused=true;scheduleStep();return showStep()}
  tour.pos=(tour.pos+n+tour.ids.length)%tour.ids.length;
  if(!auto)tour.paused=true;
  showStep();scheduleStep();
}
function stopTour(){
  clearInterval(timer);tour=null;main.classList.remove('playing');$('#playback').hidden=true;
}
function showModal(kind,title,body,cls=''){
  modalKind=kind;
  modal.className=cls;
  modal.innerHTML=`<header class="modalhead"><h2>${title}</h2>${tool('close','关闭','close')}</header>${body}`;
  if(!modal.open)modal.showModal();
}
const tableQ=(placeholder,txt='')=>`<label class="query">${icon('search')}<input id="query" type="search" autocomplete="off" spellcheck="false" placeholder="${placeholder}" value="${esc(txt)}"></label>`;

function schedule(){
  const bands=!layers.length?[]:model.bands.length?model.bands:[{name:model.name,from:0,to:layers.length-1}];
  const cols=model.scheduleColumns||['计算路径'];
  showModal('schedule',model.scheduleTitle,`<div class="modalbody">
    <p class="description">${esc(model.scheduleDescription)}</p>
    ${legend(layers)}
    ${bands.map(({name,from,to})=>`<h3>${esc(name)}</h3>
    <div class="matrix">${layers.slice(from,to+1).map(l=>`<button ${act('layer',l.id,l.color+(isLayer()&&l.id===layer?' active':''))} title="${esc(level(l.id)+' · '+(l.note||l.mode))}" aria-label="${esc(level(l.id)+' · '+l.mode)}"><b>${esc(level(l.id).split(' · ')[0])}${l.flag?'<sup>'+l.flag+'</sup>':''}</b><span>${esc(l.mode)}</span></button>`).join('')}</div>`).join('')}
    ${model.scheduleHead?`<h3>${esc(model.scheduleHead)}</h3>`:''}
    ${model.scheduleNote?`<p class="description">${esc(model.scheduleNote)}</p>`:''}
    ${layers.length?`<div class="table-scroll schedule-table"><table><thead><tr><th>层号</th><th>模式</th>${cols.map(c=>'<th>'+esc(c)+'</th>').join('')}</tr></thead><tbody>${layers.map(l=>`<tr><td><button class="minor" data-do="layer" data-val="${l.id}">${esc(level(l.id))}</button></td><td class="${l.color}">${esc(l.mode)}</td>${(l.detail||[l.note]).map(col=>'<td>'+esc(col)+'</td>').join('')}</tr>`).join('')}</tbody></table></div>`:pairRows(model.steps)}
    </div>`,'large');
}
function flattenConfig(obj,prefix=''){
  return Object.entries(obj).flatMap(([k,v])=>v&&!Array.isArray(v)&&typeof v==='object'?flattenConfig(v,prefix+k+'.'):[[prefix+k,JSON.stringify(v)]]);
}

function configClass(k){
  if(model.configClass)return model.configClass(k);
  if(/^vision_/i.test(k))return '视觉';
  if(/^quantization_/i.test(k))return '量化';
  if(/engram/i.test(k))return 'Engram';
  if(/dspark|nextn/i.test(k))return 'DSpark';
  if(/^text_/i.test(k))return '语言';
  return k.includes('.')&&/[\u4e00-\u9fff]/.test(k.split('.')[0])?k.split('.')[0]:'顶层';
}
const configSymbol=k=>model.configSymbol?.(k)||model.aliases?.[k.split('.').at(-1)]||'—';
function configuration(group='全部',query=''){
  configGroup=group;
  const classes=new Set(['全部','符号',...configFields.map(([k])=>configClass(k))]);
  showModal('config','参数与符号',`<div class="config-tools">${tableQ('搜索配置字段或符号',query)}<div class="filters">${[...classes].map(n=>`<button ${act('filter',n,n===group?'active':'')}>${esc(n)}</button>`).join('')}</div></div><div class="modalbody" id="results"></div><footer class="modalfoot">${model.weights?'<button class="minor" data-do="weights">权重索引</button>':'<button class="minor" data-do="resources">资料说明</button>'}${linkRows(model.configLinks||model.links.slice(0,2),'link')}</footer>`,'large');
  configResults(query);$('#query').focus();
}
function configResults(query){
  const q=query.trim().toLowerCase(),sy=configGroup==='符号';
  const rows=(sy?Object.entries(symbols).map(([k,[v,n]])=>[n,k,v]):configFields.filter(([k])=>configGroup==='全部'||configClass(k)===configGroup).map(([k,v])=>[k,configSymbol(k),v])).filter(a=>a.join(' ').toLowerCase().includes(q));
  $('#results').innerHTML=`<div class="table-scroll"><table class="params"><thead><tr><th>${sy?'含义':'参数'} · ${rows.length}</th><th>符号</th><th>值</th></tr></thead><tbody>${rows.map(([k,s,v])=>`<tr><td>${esc(k)}</td><td>${esc(s)}</td><td>${esc(v)}</td></tr>`).join('')}</tbody></table></div>${!rows.length?'<p class="empty">没有匹配项，请更换关键词或分组。</p>':''}`;
}


function buildSearch(){
  const index=[],seen=new Set();
  const samples=model.searchLayers||[model.defaultLayer,...(model.bands||[]).map(b=>b.from),...layers.filter((l,i)=>i===0||layers[i-1].mode!==l.mode).map(l=>l.id)];
  for(const id of Object.keys(views)){
    const lay=model.layerViews.includes(id);
    const candidates=lay?[...new Set([...samples,model.levels(id)[0]?.id])].filter(i=>i!=null&&model.validLayer(id,i)):[model.viewDefaults?.[id]??model.defaultLayer];
    const modes=new Set();
    for(const l of candidates){
      const label=layers[l]?.mode||'';
      const signature=label+':'+model.bands.findIndex(b=>l>=b.from&&l<=b.to);
      if(modes.has(signature)&&!model.searchLayers)continue;
      modes.add(signature);
      const m=catalog(l,0,0,id);
      for(const item of makeGraph(id,l).nodes){
        if(!item.id)continue;
        const d=m[item.id],key=[d.id,d.title,d.en,d.desc].join('|');
        if(seen.has(key))continue;
        seen.add(key);
        index.push({title:d.title+' · '+d.en,sub:views[id]+(lay?' · '+level(l):''),ic:d.ic,
          terms:[item.label,d.keywords,d.desc,d.w.map(w=>w.key).join(' '),...d.rows.flat()].join(' '),dest:[id,item.id,l]});
      }
    }
  }
  return index;
}
function searchResults(s=''){
  searchIndex??=buildSearch();
  const q=s.trim().toLowerCase();
  const matches=a=>(a.title+' '+a.sub+' '+(a.terms||'')).toLowerCase().includes(q);
  const routes=(model.highlights||[]).filter(([name])=>q&&name.toLowerCase().includes(q))
    .map(([title,id,node,i])=>({title,ic:'graph',sub:'架构看点 · '+views[id],dest:[id,node,i??model.defaultLayer]}));
  const direct=searchIndex.filter(a=>a.title.toLowerCase().includes(q));
  const ll=layers.map(p=>({title:level(p.id),sub:p.mode+(p.note?' · '+p.note:''),dest:layerTarget(p.id),ic:'layers'})).filter(matches);
  const fields=configFields.filter(([k])=>k.toLowerCase().includes(q)).map(([k,v])=>({title:k,sub:v,ic:'settings',key:k}));
  const exact=x=>x.title.toLowerCase().split(' · ')[0]===q;
  searchItems=[...ll.filter(exact),...routes,...direct,...fields,...ll.filter(x=>!exact(x)),...searchIndex.filter(a=>matches(a)&&!direct.includes(a))];
  if(!q)searchItems=direct;
  choice=0;
  $('#results').innerHTML=searchItems.map((a,i)=>`<button ${act('result',i,'hit '+(!i?'chosen':''))}>${icon(a.ic)}<span>${esc(a.title)}<small>${esc(a.sub)}</small></span>${icon('right',15)}</button>`).join('')||'<p class="empty">未找到匹配项。试试层号、模块名或参数名。</p>';
}
function showSearch(){
  showModal('search','搜索 · '+esc(model.name),tableQ('模块、层号、配置字段，例如 L24')+'<div class="modalbody" id="results"></div>','find');
  searchResults();$('#query').focus();
}

function help(){
  showModal('help','阅读图谱',`<div class="modalbody help">
    ${models.size>1?'<h3>选择模型</h3><p>点击左上角名称或按 M。悬停或点选系列再选型号，也可以输入关键词搜索。默认最新发布在前，点击「发布时间」可反转顺序。使用 ↑ ↓ 移动，→ 展开系列，← 返回，Enter 打开型号。切换时保留当前浏览位置。复制详情页的链接可分享指定模型、层和算子。</p>':'<p>点击左上角名称返回架构总览。复制详情页的链接可分享指定层和算子。</p>'}
    <h3>从结构看到算子</h3><p>单击节点查看详情，双击节点或点「展开模块」进入下一层。图中实线表示前向数据流，虚线标记跨层复用、残差和分支。</p>
    <h3>浏览计算图</h3><p>拖动空白区域平移画布，滚轮或双指缩放。点击缩放比例可适应画布。数据流演示按图中依赖依次高亮，展示的是计算过程示意。</p>
    <h3>核查参数和实现</h3><p>从调度表直达主干层，在「公式」复制 LaTeX。查看 I/O 了解张量维度，有公开分片的模型可以浏览权重索引。代码标签会注明实现来源或伪代码依据。</p>
    ${pairRows([...(models.size>1?[['切换模型','M']]:[]),['搜索','/ 或 Ctrl K'],['前后切层','[ 或 ]'],['缩放','+ 或 −'],['适应画布','0'],['退出或返回','Esc']])}
    <button class="minor" data-do="resources">${icon('book',16)} 资料、版本与鸣谢</button>
  </div>`);
}
function resources(){
  const links=[...model.links,...model.resources,['可视化参考 · Model Atlas / MiniMax-M3','https://cxy-katrina.github.io/model-atlas/']];
  showModal('resources','资料与版本',`<div class="modalbody help"><h3>${esc(model.name)}</h3><p>${esc(model.about)}</p>
    <div class="link-list">${model.weights?`<button class="minor" data-do="weights">${icon('cache',16)} 浏览全量权重索引</button>`:''}${linkRows(links,'link')}</div>
    <p>图谱为独立解读。模型商标归原权利人所有。图标来自 ${aLink('https://github.com/lobehub/lobe-icons','Lobe Icons')}，公式由 ${aLink('https://katex.org/','KaTeX')} 排版。</p></div>`);
}
function metrics(i){
  const rows=[...model.metrics.map(([name,v])=>[name,model.fromData?v:v.replace(/<[^>]+>/g,'')]),...model.facts];
  const unique=[...new Map(rows).entries()];
  showModal('metrics',esc(model.name)+' · 参数概览',`<div class="modalbody help"><p>${esc(model.metrics[i][2])}</p>${pairRows(unique)}<div class="related">${linkRows(model.links.slice(0,1))}<button data-do="config">参数与符号</button></div></div>`);
}
function layerStep(dir){
  const choices=model.levels(view);
  const next=choices[choices.findIndex(l=>l.id===layer)+dir];
  if(next)changeLayer(next.id);
}
const actions={
  go:destination,home:()=>go('overview'),up:()=>go(...model.route(view,layer)),models:toggleMenu,switchModel,
  openFamily:i=>openFamily(i,true),backToSeries:()=>backToSeries(),
  sortModels:()=>{latestFirst=!latestFirst;showModels()},
  fold:id=>{openGroups.has(id)?openGroups.delete(id):openGroups.add(id);navigation()},
  nav:()=>{if(matchMedia('(max-width: 1120px)').matches||main.classList.contains('focused')){main.classList.toggle('drawer');main.classList.remove('details')}else{main.classList.toggle('collapsed');manual=false}},
  theme:()=>{const d=document.documentElement;d.dataset.theme=d.dataset.theme==='dark'?'light':'dark';try{localStorage.setItem('atlas-theme',d.dataset.theme)}catch{} header()},
  config:v=>configuration(v||'全部'),filter:v=>configuration(v,$('#query').value),weights:v=>weightBrowser(v),page:v=>weightPage(+v),schedule,help,resources,search:showSearch,metric:metrics,
  result:i=>{const dest=searchItems[i];if(!dest)return;closeModal();if(dest.key)return configuration('全部',dest.key);go(...dest.dest);if(isMobile())detailMode()},

  layer:i=>{closeModal();go(...layerTarget(+i))},
  source:i=>go(...mods[selected].sources[i].slice(1)),
  landmark:i=>{
    const dest=model.highlights?.[+i];
    if(dest)go(...dest.slice(1));
  },
  example:setExample,
  variant:i=>{
    const option=currentControl()?.options[+i];
    if(!option)return;
    go(option.view,option.node||selected,option.layer??layer,true);
    bar.querySelector('[data-do="variant"][aria-pressed="true"]')?.focus({preventScroll:true});
  },
  nextLayer:()=>layerStep(1),prevLayer:()=>layerStep(-1),
  node:id=>{stopTour();selectNode(id);navigation()},
  share:()=>copyText(location.href),copy:v=>copyText(v),copySnippet:i=>copyText(snippetText(mods[selected].snips[i])),
  snippet:i=>{let m=mods[selected];showModal('snippet',esc(m.title)+' · '+(model.codeLabel||'伪代码'),'<div class="modalbody">'+snippets(m)+'</div>','large source');modal.querySelectorAll('article')[i].scrollIntoView({block:'start'})},
  tab:i=>{tab=+i;inspector();updateURL();panel.querySelectorAll('[role="tab"]')[tab].focus({preventScroll:true})},
  expand,minus:()=>zoom(1/1.16),plus:()=>zoom(1.16),fit:()=>fit(true),
  focus:()=>{main.classList.add('focused');manual=false;dismiss()},restore:()=>{main.classList.remove('focused');manual=false;dismiss()},
  play:startTour,previous:()=>advance(-1),next:()=>advance(1),pause:()=>{tour.paused=!tour.paused;showStep();scheduleStep()},stop:stopTour,details:detailMode,dismiss,close:closeModal
};
document.addEventListener('click',e=>{
  if(e.target===modal){
    const r=modal.getBoundingClientRect();
    if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)closeModal();
    return;
  }
  const b=e.target.closest('[data-do]');if(!b)return;
  const op=b.dataset.do;
  if(!['previous','next','pause','play','stop','minus','plus','fit','theme','details','dismiss'].includes(op)&&tour)stopTour();
  if(modal.open&&['go','layer','sourceKV','sourceIdx'].includes(op))closeModal();
  if(['schedule','config','help','search','resources','metric','weights'].includes(op))dismiss();
  actions[op]?.(b.dataset.val||'');
});
world.addEventListener('dblclick',e=>{if(e.target.closest('button'))expand();else fit(true)});
document.addEventListener('submit',e=>{
  if(e.target.id!=='example-form')return;
  e.preventDefault();setExample($('#example-number').value);
});
document.addEventListener('change',e=>{
  const el=e.target;
  if(el.id==='shardPicker'||el.id==='dtypePicker')findWeights();
  if(el.id==='layer-select')changeLayer(+el.value);
  if(['expert-select','vision-select'].includes(el.id)){
    if(el.id==='expert-select')expert=+el.value;else vision=+el.value;
    const sc=$('.detail-body').scrollTop;
    mods=catalog(layer,expert,vision,view);inspector();updateURL();$('.detail-body').scrollTop=sc;
    $('#'+el.id).focus({preventScroll:true});
  }
});
document.addEventListener('input',e=>{if(e.target.id==='query')(modalKind==='config'?configResults:modalKind==='weights'?findWeights:searchResults)(e.target.value)});
window.addEventListener('keydown',e=>{
  if(e.isComposing)return;
  if(!$('#model-menu').hidden)return menuKey(e);
  if(modal.open){
    if(modalKind==='search'&&searchItems.length){
      if(['ArrowDown','ArrowUp'].includes(e.key)){
        e.preventDefault();choice=(choice+(e.key==='ArrowDown'?1:-1)+searchItems.length)%searchItems.length;
        $$('.hit').forEach((b,i)=>b.classList.toggle('chosen',i===choice));
        $('.chosen').scrollIntoView({block:'nearest'});
      }else if(e.key==='Enter'&&e.target.id==='query'){e.preventDefault();actions.result(choice)}
    }return;
  }
  if(e.target.matches('select,input,textarea'))return;
  if(e.key==='/'||((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k')){e.preventDefault();actions.search();return}
  if(e.ctrlKey||e.metaKey||e.altKey)return;
  if(e.key.toLowerCase()==='m'||(e.target.id==='model-toggle'&&e.key==='ArrowDown')){e.preventDefault();return toggleMenu()}
  if(e.key==='Escape'){
    if(tour)return stopTour();
    if(main.matches('.drawer,.details'))return dismiss();
    if(main.matches('.focused'))return actions.restore();
    if(view!=='overview')return actions.up();
  }
  if(e.key==='='||e.key==='+')zoom(1.16);
  if(e.key==='-')zoom(1/1.16);
  if(e.key==='0')fit(true);
  if(e.key==='['&&isLayer())layerStep(-1);
  if(e.key===']'&&isLayer())layerStep(1);
  if(e.target.matches('[data-do="variant"]')&&['ArrowLeft','ArrowRight'].includes(e.key)){
    e.preventDefault();
    const n=currentControl().options.length;
    actions.variant((+e.target.dataset.val+(e.key==='ArrowLeft'?n-1:1))%n);
  }
  if(e.target.matches('[role=tab]')&&['ArrowLeft','ArrowRight'].includes(e.key))actions.tab((tab+(e.key==='ArrowLeft'?3:1))%4);
});
const pointers=new Map();
let lastDistance;
viewport.addEventListener('pointerdown',e=>{
  if(e.button!==0||e.target.closest('button,.floating'))return;
  viewport.setPointerCapture(e.pointerId);pointers.set(e.pointerId,e);
  drag=[e.clientX-x,e.clientY-y];viewport.classList.add('dragging');
  if(pointers.size===2)lastDistance=distance();
});
function distance(){const [a,b]=pointers.values();return Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY)}
viewport.addEventListener('pointermove',e=>{
  if(!pointers.has(e.pointerId))return;
  pointers.set(e.pointerId,e);
  if(pointers.size===2){const next=distance();zoom(next/(lastDistance||next));lastDistance=next;return}
  if(!drag)return;
  manual=true;x=e.clientX-drag[0];y=e.clientY-drag[1];transform();
});
function endPointer(e){
  pointers.delete(e.pointerId);drag=null;
  if(!pointers.size)viewport.classList.remove('dragging');
}
viewport.addEventListener('pointerup',endPointer);
viewport.addEventListener('pointercancel',endPointer);
viewport.addEventListener('wheel',e=>{
  e.preventDefault();const r=viewport.getBoundingClientRect();
  zoom(Math.exp(-.0015*Math.max(-140,Math.min(e.deltaY,140))),e.clientX-r.left,e.clientY-r.top);
},{passive:false});
window.addEventListener('hashchange',()=>{stopTour();readURL()});
let wasNarrow=viewport.clientWidth<560;
new ResizeObserver(()=>{
  if((viewport.clientWidth<560)!==wasNarrow){wasNarrow=!wasNarrow;draw();highlight()}
  else fit();
}).observe(viewport);
window.addEventListener('resize',()=>{manual=false;fit();if(!isMobile()&&!main.matches('.focused'))dismiss()});

// Weight names, sharding and dtypes come entirely from the active model.
const diskMeta=k=>model.weights.meta(k);
const shard=k=>model.weights.shard(k);
function storageText(key){
  const [type,dims]=diskMeta(key);
  return `存储 ${type} · [${dims.join(', ')}]`;
}
let dtypes,weightTask;
function weightBrowser(query=''){
  const weights=model.weights;
  if(!weights)return resources();
  if(!allKeys){
    allKeys=weights.keys();
    files=weights.files||[...new Set(allKeys.map(shard))].sort();
    dtypes=weights.dtypes?[...weights.dtypes].sort():[...new Set(allKeys.map(k=>diskMeta(k)[0]))].sort();
  }
  const picker=(id,title,items)=>`<label class="picker"><select id="${id}" aria-label="${title}"><option value="">${title}</option>${items.map(([v,n])=>`<option value="${esc(v)}">${esc(n)}</option>`).join('')}</select>${icon('down',15)}</label>`;
  showModal('weights','权重索引 · '+esc(model.name),`<div class="config-tools">${tableQ(weights.placeholder||'搜索权重键名',query)}
    <div class="weight-tools">${picker('shardPicker','全部分片',files.map((f,i)=>[i,weights.fileLabel?.(f,i)||('分片 '+(i+1)+' / '+files.length)]))}
    ${picker('dtypePicker','全部类型',dtypes.map(t=>[t,t]))}</div>
    <p class="remark">按 safetensors 文件头展示存储形状。${esc(weights.note)}点击分片号查看官方文件。</p></div>
    <div class="modalbody" id="results"></div><footer class="modalfoot" id="pages"></footer>`,'large weight-dialog');
  findWeights();$('#query').focus();if(query)$('#query').select();
}
function findWeights(){
  clearTimeout(weightTask);
  const q=$('#query').value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const s=$('#shardPicker').value,d=$('#dtypePicker').value;
  if(!q.length&&s===''&&!d){filteredKeys=allKeys;return weightPage(0)}
  const results=$('#results'),pages=$('#pages'),keys=allKeys,matches=[];
  let next=0;
  results.innerHTML='<p class="empty" role="status">正在筛选权重…</p>';
  pages.replaceChildren();
  function batch(){
    if(!modal.open||modalKind!=='weights'||!results.isConnected||keys!==allKeys)return;
    const until=performance.now()+8;
    while(next<keys.length){
      const k=keys[next++],key=q.length?k.toLowerCase():'';
      if(q.every(x=>key.includes(x))&&(s===''||shard(k)===files[s])&&(!d||diskMeta(k)[0]===d))matches.push(k);
      if(next%500===0&&performance.now()>until)break;
    }
    if(next<keys.length){
      pages.textContent=fmt(next)+' / '+fmt(keys.length);
      weightTask=setTimeout(batch,0);
    }else{
      filteredKeys=matches;
      weightPage(0);
    }
  }
  weightTask=setTimeout(batch,q.length?75:0);
}
function weightPage(i){
  const n=filteredKeys.length,max=Math.max(1,Math.ceil(n/60));
  i=Math.min(max-1,Math.max(0,i));
  const keys=filteredKeys.slice(i*60,i*60+60);
  $('#results').innerHTML=keys.length?`<table><thead><tr><th>权重键</th><th>存储类型与形状</th><th>字节数</th><th>分片</th></tr></thead>
    <tbody>${keys.map(k=>{
      const [type,dims,bytes]=diskMeta(k),file=shard(k);
      return `<tr><td><button data-do="copy" data-val="${esc(k)}" title="复制权重键">${esc(k)} ${icon('copy',13)}</button></td><td>${esc(type)}<br>[${dims.join(', ')}]</td><td>${fmt(bytes)}</td><td>${aLink(model.weights.url(k),String(files.indexOf(file)+1).padStart(2,'0'))}</td></tr>`;
    }).join('')}</tbody></table>`:'<p class="empty">没有匹配的权重键，请调整筛选条件。</p>';
  $('#results').scrollTop=0;
  $('#pages').innerHTML=`<span>${fmt(n)} 项</span><div class="index-links">${(model.weights.indexes||[['官方索引',model.weights.indexUrl]]).map(([label,url])=>aLink(url,label+icon('link',13))).join('')}</div><div class="pages">${tool('page','上一页','left','',i-1)} ${i+1} / ${max} ${tool('page','下一页','right','',i+1)}</div>`;
  $('#pages button:first-of-type').disabled=i===0;
  $('#pages button:last-of-type').disabled=i>=max-1;
}

readURL();
