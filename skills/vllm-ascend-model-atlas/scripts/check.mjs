// Optional post-build verification. No network, browser, npm, or model weights required.
import fs from 'node:fs';
import vm from 'node:vm';
import path from 'node:path';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url);
const katex=require('../assets/vendor/katex/katex.min.js');
const ctx=vm.createContext({console,assert,katex});
const read=file=>fs.readFileSync(file,'utf8').replace(/\r\n/g,'\n');
const asset=path=>read(new URL('../assets/'+path,import.meta.url)).replace(/<\/script/gi,'<\\/script');
const stock=['icons','registry','custom','app'].map(k=>[k,asset(k+'.js')]);
stock.push(['katex',asset('vendor/katex/katex.min.js')]);
for(const model of fs.readdirSync(new URL('../assets/models/',import.meta.url))){
  for(const file of ['data','model']){
    const path='models/'+model+'/'+file+'.js';
    if(fs.existsSync(new URL('../assets/'+path,import.meta.url)))stock.push([file,asset(path)]);
  }
}
if(!process.argv[2])throw Error('node scripts/check.mjs <Atlas.html> [expected-model-name]');
const input=read(process.argv[2]);
assert(!/<(?:link|script|img)\s[^>]*(?:src|href)="(?!data:)/i.test(input.split('</head>')[0]));
assert(!/<style>[\s\S]*?url\((?!data:|#)/.test(input.split('</style>')[0]));
const sources=[...input.matchAll(/<script data-atlas="(\w+)">\n([\s\S]*?)\n<\/script>/g)];
assert.equal(sources.at(-1)?.[1],'app');
assert.equal(sources.at(-2)?.[1],'selection');
const plugin=input.match(/<script src="\.\/plugins\/atlas\/atlas\.js" data-enabled="(true|false)" data-api="([^"]*)"><\/script>/);
assert.equal((input.match(/<script\s+src=/g)||[]).length,plugin?1:0);
if(plugin){
  assert.equal(plugin[1]==='true',Boolean(plugin[2]));
  if(plugin[2]){
    const api=new URL(plugin[2]);
    assert(!api.username&&!api.password&&!api.search&&!api.hash&&api.pathname==='/');
    assert(api.protocol==='https:'||(api.protocol==='http:'&&['localhost','127.0.0.1','[::1]'].includes(api.hostname)));
  }
  for(const f of ['atlas.js','atlas.css','panel.js','client.js','study.js','format.js','compare.js','agent.js','library.js']){
    const file='plugins/atlas/'+f;
    assert.equal(read(path.join(path.dirname(process.argv[2]),file)),asset(file),file);
  }
}
let selection;
const jsonArg=(code,head,tail)=>{
  assert(code.startsWith(head)&&code.endsWith(tail));
  return JSON.parse(code.slice(head.length,-tail.length));
};
for(const [,file,code] of sources){
  // Run only exact copies of shipped helpers. Custom additions must decode as pure JSON.
  if(file==='logos'){ctx.embeddedLogos=jsonArg(code,'const embeddedLogos=',';');continue}
  if(file==='selection'){
    assert(!selection);
    selection=jsonArg(code,'selectAtlasModels(',');');
    assert(Array.isArray(selection)&&selection.every(id=>typeof id==='string'));
    ctx.selectAtlasModels(selection);
    continue;
  }
  if(file==='extra'){
    const data=JSON.parse(jsonArg(code,'registerAtlasData(JSON.parse(','));'));
    ctx.registerAtlasData(data);
    continue;
  }
  assert(stock.some(([name,src])=>name===file&&src===code),'Unexpected or modified script '+file);
  const script=new vm.Script(code,{filename:file});
  if(file!=='app'&&file!=='katex')script.runInContext(ctx);
}
const registry=vm.runInContext('models',ctx),tones=['blue','purple','teal','mint','pink','gold'];
const validURL=s=>assert(/^https:\/\//.test(s),s);
assert(registry.size>0);
assert.deepEqual([...registry.keys()],selection);
const first=registry.values().next().value;
const normalized=name=>name.split('/').at(-1).toLowerCase().replace(/[-_\s]/g,'');
if(process.argv[3])assert([first.name,first.id].map(normalized).includes(normalized(process.argv[3])),first.name);
const groups=new Set();
for(const m of registry.values()){
  assert(m.series?.trim(),m.id+' series');
  if(!m.fromData||m.released){
    assert(/^\d{4}-\d{2}-\d{2}$/.test(m.released),m.id+' release date');
    assert.equal(new Date(m.released).toISOString().slice(0,10),m.released);
  }
  groups.add(m.series);
}
console.log('默认展示',first.name,'·',registry.size,'个模型 ·',groups.size,'个系列 ·',
  plugin?(plugin[1]==='true'?'Atlas 已启用':'Atlas 已禁用'):'离线单文件');

// Run the bundled host against a minimal DOM. This checks the actual initial route,
// family sorting and model switches without evaluating arbitrary HTML or remote code.
const elements=new Map();
function get(selector){
  if(!elements.has(selector))elements.set(selector,{
    clientWidth:900,clientHeight:720,style:{},dataset:{},innerHTML:'',scrollTop:0,
    addEventListener(){},querySelector:get,querySelectorAll(){return []},setAttribute(){},
    scrollIntoView(){},focus(){},classList:{add(){},remove(){},toggle(){},contains(){return false}},
    matches(){return false},close(){this.open=false},showModal(){this.open=true}
  });
  return elements.get(selector);
}
const setHash=(_,__,value)=>{ctx.location.hash=value};
Object.assign(ctx,{
  URLSearchParams,location:{hash:''},history:{replaceState:setHash,pushState:setHash},
  window:{addEventListener(){}},document:{querySelector:get,querySelectorAll(){return []},
    addEventListener(){},documentElement:{dataset:{theme:'dark'}}},
  ResizeObserver:class{observe(){}},matchMedia:()=>({matches:false}),
  clearTimeout(){},clearInterval(){},setTimeout(){},setInterval(){}
});
vm.runInContext(asset('app.js'),ctx);
assert.equal(vm.runInContext('model.id',ctx),first.id);
const families=ctx.groupModels('');
assert.equal(families.length,groups.size);
for(const family of families){
  const dated=family.items.filter(m=>m.released);
  const undated=family.items.filter(m=>!m.released);
  for(const newest of [true,false]){
    vm.runInContext('latestFirst='+newest,ctx);
    const ordered=family.items.slice().sort(ctx.byRelease);
    const expected=dated.slice().sort((a,b)=>(newest?-1:1)*(Date.parse(a.released)-Date.parse(b.released)));
    assert.deepEqual(ordered.map(m=>m.id),expected.concat(undated).map(m=>m.id));
  }
}
for(const m of registry.values()){
  ctx.switchModel(m.id);
  assert.equal(vm.runInContext('model.id',ctx),m.id);
  assert.equal(new URLSearchParams(ctx.location.hash.slice(1)).get('model'),m.id);
  assert(ctx.groupModels(m.name).some(g=>g.items.includes(m)));
  assert(get('#world').innerHTML.includes('data-do="node"'));
}
ctx.switchModel(first.id);
for(const m of registry.values()){
  const eqs=new Set(),ids=new Set(),snips=new Set(),bound=new Set(),links=new Set();
  assert(ctx.embeddedLogos[m.logo]?.startsWith('data:image/svg+xml;base64,'));
  assert.equal(m.metrics.length,6);
  for(const [,url] of [...m.links,...m.resources])validURL(url);
  for(const l of m.layers){
    assert.equal(m.layers[l.id],l);
    assert(tones.includes(l.color),l.color);
    assert(m.validLayer(m.entry,l.id));
  }
  assert(m.startNode.overview);
  const validateDest=(view,node,i,from)=>{
    assert(m.views[view],m.id+' '+from+' -> '+view);
    const layer=m.resolveLayer(view,i??m.defaultLayer);
    if(node)assert(m.makeGraph(view,layer).nodes.some(n=>n.id===node),[m.id,from,view,node,layer].join(' '));
  };
  for(const [name,view,node,i] of m.highlights||[]){
    assert(name.trim());
    assert(m.validLayer(view,i),m.id+' landmark '+name);
    validateDest(view,node,i,'landmark '+name);
  }
  for(const [view,e] of Object.entries(m.examples||{})){
    const i=m.levels(view)[0].id;
    const ids=new Set(m.makeGraph(view,i).nodes.map(n=>n.id));
    for(const value of [e.min,e.initial,e.max,...e.presets.map(([n])=>n)]){
      assert(Number.isInteger(value)&&value>=e.min&&value<=e.max,m.id+' example input');
      const data=e.run(value,i),mask=data.mask;
      assert(Object.keys(data.sub).every(id=>ids.has(id)),m.id+' sample nodes');
      assert(data.note&&data.rows.length&&!/undefined|NaN/.test(JSON.stringify(data)),m.id+' sample result');
      if(mask)assert(mask.used>=0&&mask.used<=mask.count&&mask.count<=128,m.id+' visible slots');
    }
    // A visible length counts from one. A position counts from zero.
    const totals={
      'step-5':[[0,1],[7,8],[4096,4097],[8194,4099],[8199,4104]],
      'minimax-m3.1-flash':[[0,1],[127,128],[2047,2048],[2048,1921],[8194,1923]]
    };
    const pools=['qwen4-35b-a3b','qwen3.8-flash-next','glm-5.3-flash'];
    const cases=totals[m.id]||(pools.includes(m.id)?[[1,1],[7,7],[2048,2048],[2052,2048],[4099,2051]]:[]);
    for(const [n,total] of cases){
      const data=e.run(n,i);
      assert(data.note.includes(total.toLocaleString('en-US')+' 个'),m.id+' sample '+n);
      assert.equal(data.mask.used,e.min===0?n%data.mask.count+1:n%data.mask.count);
    }
  }
  for(const v of m.nav){
    if(v.section)continue;
    for(const item of [v,...(v.children||[])])validateDest(item.view,item.node,item.layer,'nav');
  }
  for(const v of Object.keys(m.views)){
    const steps=m.layerViews.includes(v)?m.levels(v).map(l=>l.id):[m.defaultLayer];
    assert(steps.length>0,v);
    for(const i of steps){
      const label=[m.id,v,i].join(' ');
      const cat=m.catalog(i,(m.expertCount||1)-1,(m.visionCount||1)-1,v);
      const controls=m.guide?.(v,i);
      if(controls){
        assert(controls.label&&controls.options.length&&controls.note&&!/undefined|NaN/.test(controls.note),label+' guide');
        for(const o of controls.options){
          assert(o.label&&m.layers[o.layer]&&m.validLayer(o.view,o.layer),label+' variant');
          validateDest(o.view,o.node,o.layer,'variant '+o.label);
        }
      }
      const g=m.makeGraph(v,i);
      assert(g.nodes.some(n=>n.id===m.startNode[v]),label+' start');
      if(v!=='overview'){
        const [par,node]=m.route(v,i);
        validateDest(par,node,i,label+' parent');
      }
      for(const graph of [g,m.makeGraph(v,i,true)]){
        assert(graph.W>0&&graph.H>0,label);
        assert(graph.edges.every(e=>!e.d.includes('NaN')&&!e.d.includes('undefined')),label);
        const buttons=new Set();
        for(const [ix,n] of graph.nodes.entries()){
          assert(n.x>=n.w/2-.01&&n.x+n.w/2<=graph.W+.01&&n.y>=n.h/2-.01&&n.y+n.h/2<=graph.H+.01,label+' bounds '+n.label);
          if(n.id){assert(!buttons.has(n.id),label+' repeated node '+n.id);buttons.add(n.id)}
          for(const t of graph.nodes.slice(ix+1)){
            assert(Math.abs(n.x-t.x)>=(n.w+t.w)/2-.01||Math.abs(n.y-t.y)>=(n.h+t.h)/2-.01,label+' overlap '+n.label+' / '+t.label);
          }
        }
      }
      for(const {id} of g.nodes){
        if(!id)continue;
        const d=cat[id];
        assert(d&&d.id===id,label+' '+id);ids.add(id);
        assert(d.rows.length>0&&d.ins.length&&d.outs.length&&d.eqs.length&&d.snips.length,label+' detail '+id);
        assert(tones.includes(d.tone),id+' '+d.tone);
        if(d.open&&d.open!==v)validateDest(d.open,d.openNode,d.openLayer??i,label+' '+id);
        if(d.range)assert(d.range[0]>=0&&d.range[1]<m.layers.length&&d.range[0]<=d.range[1],label);
        for(const [name,view,node,layer] of d.sources||[])validateDest(view,node,layer,label+' '+name);
        for(const [,url] of d.links||[]){validURL(url);links.add(url)}
        for(const [eq,note] of d.eqs){
          if(eqs.has(eq))continue;
          assert(typeof eq==='string'&&note,label+' '+id);
          katex.renderToString(eq,{throwOnError:true,strict:'ignore',displayMode:true});eqs.add(eq);
        }
        for(const s of d.snips){
          assert(s.n&&s.code.trim(),label+' snippet '+id);
          if(s.url)validURL(s.url);
          snips.add(s.code);
        }
        for(const w of d.w){
          assert(m.weights?.shard(w.key),label+' '+w.key);bound.add(w.key);
          const [type,dims]=m.weights.meta(w.key);
          const logical=['I8','U8'].includes(type)&&['FP4','NVFP4'].includes(w.dtype)?[dims[0],dims[1]*2]:dims;
          assert.equal(w.shape.join(),logical.join(),label+' '+w.key);
        }
      }
    }
  }
  let keys=[],bytes=0;
  if(m.weights){
    keys=m.weights.keys();
    const all=new Set(keys);
    assert.equal(all.size,keys.length);
    for(const w of bound)assert(all.has(w),w);
    for(const k of keys){
      const [dtype,dims,len]=m.weights.meta(k);
      assert(typeof dtype==='string'&&dims.every(Number.isFinite)&&len>0,k);
      assert(m.weights.shard(k).endsWith('.safetensors'),k);
      validURL(m.weights.url(k));bytes+=len;
    }
    if(!m.fromData&&m.id==='deepseek-v4.1-flash')assert.equal(bytes,vm.runInContext('deepseekCheckpoint.bytes',ctx));
    if(!m.fromData&&m.id==='minimax-m3.1-flash')assert.equal(keys.length,89729);
    if(!m.fromData&&m.id==='step-5'){
      // The Preview index names the full MTP shard. Only count indexed tensors.
      assert.equal(keys.length,2704);
      assert.equal(bytes,641367461632);
      assert.equal(new Set(keys.map(k=>m.weights.shard(k))).size,26);
      assert.equal(m.layers.length,92);
      for(const [i,l] of m.layers.entries()){
        assert.equal(l.sparse,i%4===3);
        assert.equal(l.moe,i>=3&&i<=90);
        assert.equal(l.prec,i>=3&&i<=87?'FP8':'BF16');
      }
      for(const i of [87,88]){
        const slice=m.catalog(i,351,0,'expert').slice;
        assert.equal(slice.w.filter(w=>w.key.endsWith('weight_scale_inv')).length,i===87?3:0);
      }
      // The generic graph checks cover the last visual layer. Visit the others too.
      for(let v=0;v<m.visionCount;v++){
        const cat=m.catalog(m.defaultLayer,0,v,'vit');
        for(const {id} of m.makeGraph('vit').nodes)if(id){
          for(const w of cat[id].w){
            assert(w.key.includes('.resblocks.'+v+'.'));
            bound.add(w.key);
          }
        }
      }
      for(const key of keys)assert(bound.has(key),'Missing Step 5 module binding for '+key);
    }
  }
  if(!m.fromData&&m.id==='glm-5.4'){
    assert.equal(m.layers.length,106);assert.equal(m.layers.filter(l=>l.own).length,21);
    for(let i=26;i<54;i++)assert.equal(m.layers[i].l,m.layers[i+28].l);
  }
  if(!m.fromData&&m.id==='minimax-m4'){
    assert.equal(m.series,'MiniMax');
    assert(!m.weights&&m.weightNote?.trim(),'M4 should explain the missing weight index');
    assert.equal(m.layers.length,68);
    for(const [i,l] of m.layers.entries()){
      assert.equal(l.kind,i<4?'Dense':'MoE');
      assert.equal(l.src,i<2?i:i-2);
      const ahead=m.makeGraph('ahead',i).nodes;
      assert.equal(ahead.some(n=>n.id==='prefetch'),i>=2,'M4 lookahead L'+i);
    }
    const a=m.config['MSA2 主路'],ff=m.config['前馈'];
    assert.equal(m.symbols.H[0],7168);
    assert.equal(ff['路由专家'],384);assert.equal(ff['文本每次选择'],4);
    assert.equal(ff['共享专家'],1);assert.equal(ff['专家中间宽度'],5120);
    assert.equal(a['查询头数'],128);assert.equal(a['共享 KV 头数'],1);
    assert.equal(a['Q / K 维度'],256);assert.equal(a['旋转维度'],64);assert.equal(a['V 维度'],192);
    assert.equal(a['每块 token 数'],16);assert.equal(a['选块上限'],128);
    assert.equal(a['每查询预算'],2048);
    const {indexer,kv}=m.examples;
    assert.equal(indexer.min,1);assert.equal(indexer.max,1000000);
    // T includes the current position. A full local block uses all 16 slots.
    for(const [t,visible] of [[1,1],[16,16],[17,17],[2048,2048],[2049,2033],[8195,2035],[1000000,2048]]){
      const d=indexer.run(t);
      assert.equal(d.mask.count,16);assert.equal(d.mask.used,t%16||16);
      assert(d.rows.some(([,v])=>v===visible.toLocaleString('en-US')),'M4 visible positions at T='+t);
    }
    for(const missed of [0,3,16]){
      const size=kv.run(missed).sub.kvSSD.match(/(\d+) KiB$/);
      assert.equal(Number(size?.[1]),4*missed,'M4 SSD read size');
    }
    for(const narrow of [false,true]){
      const index=m.makeGraph('indexer',6,narrow).nodes;
      for(const [id,k] of [['idxQuery',16],['idxKey',16],['idxPool',4]]){
        assert.equal(index.find(n=>n.id===id).segments.count,k,id);
      }
      const compare=m.makeGraph('compare',6,narrow).nodes;
      for(const key of ['Stack','Vision','Index','Block','KV','MoE','Draft']){
        const left=compare.find(n=>n.id==='cmp3'+key),right=compare.find(n=>n.id==='cmp4'+key);
        assert(left.x<right.x&&left.y===right.y,'M4 comparison '+key);
      }
    }
    const variants=m.viewControls.find(g=>g.options.some(o=>o.view==='timeline'));
    for(const v of ['timeline','late','hit']){
      assert(variants.options.some(o=>o.view===v),'M4 timeline option '+v);
      const chart=m.makeGraph(v,6);
      assert(chart.timeline);
      const steps=new Set(chart.nodes.map(n=>n.id));
      let prev=-1;
      for(const n of chart.nodes){
        assert(n.instant>prev&&Math.abs(n.instant-n.y)<=n.h/2,v+' playhead '+n.id);
        prev=n.instant;
      }
      const phase=id=>chart.nodes.find(n=>n.id===id);
      if(v!=='hit'){
        const read=phase('timeSSD');
        assert(Math.abs(phase('timeAttn').instant-read.y)<=read.h/2,v+' overlap');
        assert(phase('timeCheck').instant<phase('timeUse').instant);
        if(v==='late')assert(phase('timeWait').instant<phase('timeCheck').instant);
      }
      for(const id of ['timeSubmit','timeSSD','timeCheck'])assert.equal(steps.has(id),v!=='hit',v+' '+id);
      assert.equal(steps.has('timeWait'),v==='late');
      assert(steps.has('timeUse'));
    }
  }
  console.log(m.name,{views:Object.keys(m.views).length,modules:ids.size,formulas:eqs.size,implementations:snips.size,steps:m.layers.length,keys:keys.length,bytes});
}

// Keep the original checkpoint-specific invariants as regression checks.
if(registry.has('deepseek-v4.1-flash')&&!registry.get('deepseek-v4.1-flash').fromData)vm.runInContext(String.raw`{
  const checkpoint=deepseekCheckpoint,{config,groups,files,refs}=checkpoint,tc=config.text_config;
  const {layers,views,startNode,makeGraph,catalog,weights:{shard}}=models.get('deepseek-v4.1-flash');
  const matches = new Set(), eqs = new Set(), weights = new Set(), snippets = new Set();
  assert.equal(layers.length,40);
  const hostModel=model.id;
  switchModel('deepseek-v4.1-flash');
  const overview=makeGraph('overview',2);
  assert.equal(overview.labels.filter(t=>t.text==='[B, S, 4, H]').length,3);
  const entry=catalog(2,0,0,'overview').ced;
  assert.equal(entry.open,'ced');
  assert.equal(entry.ins.map(p=>p[1]).join(','),'B S C H,B S C');
  assert(entry.w.some(w=>w.key==='layers.20.attn.compressor.wkv.weight'));
  assert(entry.w.some(w=>w.key==='layers.19.hc_ffn_fn'));
  go('ced','cedLocal',20);
  for(const [button,id,count,active] of [[1,'cedDecode',1,1],[2,'cedFull',16,16],[0,'ced',16,1]]){
    actions.variant(button);
    const url=new URLSearchParams(location.hash.slice(1));
    assert.equal(url.get('view'),id);assert.equal(url.get('op'),'cedLocal');
    readURL();
    assert.equal(view,id);assert.equal(selected,'cedLocal');
    const scope=op=>graph.nodes.find(n=>n.id===op).segments;
    assert.equal(scope('cedGlobal').active,count);
    assert.equal(scope('cedLocal').count,count);assert.equal(scope('cedLocal').active,active);
    assert.equal(mods.cedDecoder.outs[0][1],mods.out.ins[0][1]);
  }
  for(const term of ['CED','Causal Encoder-Decoder','SWA Bounded Replay','预填充','重放','跨层复用']){
    searchResults(term);
    assert(searchItems.some(r=>r.dest&&['ced','cedFull','cedDecode','csa2'].includes(r.dest[0])),term);
  }
  go('ced','cedDecoder',20);expand();
  assert.equal(view,'csa2');assert.equal(layer,25);
  selectNode('traceIndex',false);expand();
  assert.equal(view,'attention');assert.equal(layer,24);assert.equal(selected,'index');
  switchModel(hostModel);
  const types=layers.map(l=>l.mode);
  assert.equal(types.filter(t=>t==='Full').length,4);
  assert.equal(types.filter(t=>t==='SWA').length,2);
  assert.equal(types.filter(t=>t==='Reuse').length,30);
  assert.equal(types.filter(t=>t==='Reindex').length,4);
  for (const l of layers){
    assert.equal(l.kv,tc.kv_source_layer_ids.filter(i=>i<=l.id).at(-1));
    assert.equal(l.idx,tc.index_source_layer_ids.filter(i=>i<=l.id).at(-1));
    const trace=catalog(l.id,0,0,'csa2');
    const nodes=makeGraph('csa2',l.id).nodes.map(n=>n.id);
    assert.equal(trace.traceLocal.openLayer,l.id);
    assert.equal(nodes.includes('traceKV'),l.kv!=null);
    assert.equal(nodes.includes('traceIndex'),l.idx!=null);
    assert.equal(nodes.includes('tracePool'),l.kv===20);
    if(l.ratio){
      assert.equal(trace.traceKV.openLayer,l.kv);
      assert.equal(trace.traceIndex.openLayer,l.idx);
      const mask=m=>m.ins.some(([name,shape])=>name==='候选掩码'&&shape==='B S M');
      assert.equal(mask(trace.traceIndex),l.idx>20);
      const attn=catalog(l.id,0,0,'attention');
      assert.equal(mask(attn.index),l.mode==='Reindex');
      assert.equal(mask(attn.attention),l.mode==='Reindex');
    }
    for (const view of Object.keys(views)){
      if(view==='memory'&&!l.mem)continue;
      const cat=catalog(l.id,383,31,view);
      const g=makeGraph(view,l.id);
      assert(g.nodes.some(n=>n.id===startNode[view]),view);
      for (const [pos,n] of g.nodes.entries()){
        if(!n.id)continue;
        const m=cat[n.id];assert(m,n.id);
        matches.add(n.id);assert(m.eqs.length>0);
        assert(m.snips.length>0&&m.ins.length&&m.outs.length,n.id);
        assert(m.implementation.url,m.v);
        if(m.open)assert(views[m.open],m.id);
        for(const [eq] of m.eqs){
          if(eqs.has(eq))continue;
          katex.renderToString(eq,{throwOnError:true,strict:'error',displayMode:true});eqs.add(eq)
        }
        for(const s of m.snips){
          assert(refs[s.f]&&s.b<=refs[s.f].length&&s.a<s.b,m.id+' '+s.f+' '+s.b);
          snippets.add(s.f+s.a+'-'+s.b)
        }
        for(const w of m.w){
          assert(shard(w.key),w.key);weights.add(w.key);
          const [type,dims]=checkpoint.tensorInfo[w.key.replace(/\.experts\.\d+\./,'.experts.#.')];
          const logical=type==='I8'?[dims[0],dims[1]*2]:dims;
          const d={I8:'FP4',BF16:'BF16',F8_E4M3:'FP8',F32:'FP32',F8_E8M0:'E8M0'};
          assert.equal(w.dtype,d[type],w.key);
          assert.equal(w.shape.join(),logical.join(),w.key);
        }
        for(const t of g.nodes.slice(pos+1)){
          const collision = Math.abs(n.x-t.x)<(n.w+t.w)/2&&Math.abs(n.y-t.y)<(n.h+t.h)/2;
          assert(!collision,view+' '+l.id+' '+n.label+' + '+t.label);
        }
      }
    }
    for(let i=0;i<tc.n_routed_experts;i++)
      for(const proj of [1,2,3])assert(shard('layers.'+l.id+'.ffn.experts.'+i+'.w'+proj+'.weight'));
  }
  for(const id of Object.keys(catalog(2,0,0,"overview")))assert(matches.has(id),id);
  const count=Object.keys(groups).reduce((n,k)=>n+(k.includes('.#.')?k.startsWith('mtp.')?128:384:1),0);
  assert.equal(count,checkpoint.keys);
  assert.equal(files.length,48);
  const bytes=Object.entries(checkpoint.tensorInfo).reduce((n,[k,info])=>n+info[2]*(k.includes('.#.')?k.startsWith('mtp.')?128:384:1),0);
  assert.equal(bytes,checkpoint.bytes);
}`,ctx);
