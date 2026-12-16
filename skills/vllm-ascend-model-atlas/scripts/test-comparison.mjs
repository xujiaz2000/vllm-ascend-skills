// Node 24. Load the real catalog offline, without starting the assistant service.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {calculate,verify,runAgent} from '../assets/plugins/atlas/agent.js';
import {createRetriever,hybridIndex} from '../assets/plugins/atlas/compare.js';
import {format} from '../assets/plugins/atlas/format.js';
import {requestFor} from '../assets/plugins/atlas/study.js';
const root=new URL('../assets/',import.meta.url);
const ctx=vm.createContext({console,TextDecoder});
function run(filename){
  const file=new URL(filename,root);
  if(fs.existsSync(file))vm.runInContext(fs.readFileSync(file,'utf8'),ctx,{filename});
}
run('registry.js');
for(const folder of fs.readdirSync(new URL('models/',root))){
  run('models/'+folder+'/data.js');run('models/'+folder+'/model.js');
}
const models=vm.runInContext('models',ctx),list=[...models.values()],retriever=createRetriever(list);
const id='step-5',ds='deepseek-v4.1-flash',kimi='kimi-k3.1-pro',qwen='qwen4-35b-a3b';
const loc={id,view:'sparse',topic:'选块与回读',slot:'L3',page:'稀疏注意力',section:'概览',total:16,picked:'sparse/select/3',
  details:{model:'Step 5',module:'选块与回读',english:'Grouped Top-k',layer:'L3'}};
const book={history:[],known:[],seen:[]};
const plan=(ids,query='注意力',options={})=>({scope:'selected',query,targets:ids.map(id=>({id})),...options});
async function retrieve(spec,q=spec.query,engine=retriever){
  const selection=await engine.search(loc,q,spec);
  const request=requestFor(loc,book,q,false,'',selection,1750);
  assert(JSON.stringify(request.context).length<=7200);
  return {selection,...request.context.retrieval};
}
test('All pairs honor the chosen target IDs, evidence budget and traceable source routes',async()=>{
  for(const [i,a] of list.entries())for(const b of list.slice(i+1)){
    const ids=[a.id,b.id];
    const r=await retrieve(plan(ids,'注意力',{fields:['equation']}));
    assert.deepEqual(r.models.map(d=>d.id),ids);
    assert(r.models.every(d=>d.modules.length>0));
    for(const ref of r.selection.refs){
      const p=new URLSearchParams(ref.route),m=models.get(p.get('model')),view=p.get('view');
      const i=p.has('step')?Number(p.get('step'))-1:p.has('layer')?Number(p.get('layer')):m.defaultLayer;
      assert(m.makeGraph(view,i,false).nodes.some(n=>n.id===p.get('op')));
    }
  }
  const all=await retrieve({scope:'all',fields:['overview'],query:'总览'});
  assert.equal(all.models.length,list.length);
  assert(all.models.every(m=>m.modules.length));
});
test('Corpus vectors retrieve a related document without shared query terms',()=>{
  const data=['helium balloon buoyancy','helium floating buoyancy','zephyr floating balloon buoyancy',
    'zephyr floating helium','orion probe flight','basil cooking dishes','citrus cooking heat',
    'pasta sauces meal','zephyr rising','basketball sports'].map(text=>({text}));
  const find=hybridIndex(data),hits=find('helium');
  assert(hits[0].lexical>0);
  assert(hits.some(h=>h.doc===data[2]&&h.lexical===0&&h.semantic>.3));
  assert(!hits.some(h=>h.doc===data[9]));
  assert.deepEqual(find('unknownword'),[]);
});
test('A newly registered graph is searchable, private graphs are excluded and data is not executed',async()=>{
  const novel={id:'novel-77',series:'Novel',name:'Novel 77',summary:'测试',metrics:[],config:{state:{capacity:37}},views:{overview:'总览'},
    layerViews:[],startNode:{overview:'gate'},makeGraph:()=>({nodes:[{id:'gate'}]}),
    catalog:()=>({gate:{title:'涡流汇聚',en:'Eddy Fusion',desc:'把海浪的速度压入张量',rows:[['通道','37']]}})};
  const other={...novel,id:'private-graph',name:'private-secret',fromData:true};
  const r=createRetriever([...list,novel,other]);
  assert(r.directory(loc).some(m=>m.id===novel.id));
  assert(!JSON.stringify(r.directory(loc)).includes(other.name));
  const hit=await retrieve({scope:'search',query:'涡流汇聚',meaning:'Eddy Fusion'},'如何汇集海浪速度？',r);
  assert.equal(hit.models[0].model,novel.name);
  assert(hit.models[0].modules.some(n=>n.text.includes('37')));
  assert(!JSON.stringify(hit.models).includes(other.name));
  const shared=createRetriever([{...other,atlasPublic:true}]);
  assert.equal(shared.directory(loc)[0].id,other.id);
  const single=createRetriever([novel]);
  assert.equal((await retrieve(plan([novel.id],'Eddy'),undefined,single)).models.length,1);
});
test('Original graph vocabulary and linked modules survive a misleading semantic expansion',async()=>{
  const alt='minimax-m3.1-flash';
  const q='m3.1和step的选块逻辑什么区别？';
  const dir=retriever.directory(loc,q);
  for(const model of [alt,id])assert(dir.find(d=>d.id===model).matches.some(label=>label.includes('选块')));
  const r=await retrieve(plan([alt,id],'专家选择 路由机制',{meaning:'通过打分选择专家',fields:['overview'],
    aspects:['专家选择','路由策略']}),q);
  for(const [model,name] of [[alt,'分组选块'],[id,'选块与回读']]){
    const mod=r.models.find(d=>d.id===model).modules;
    assert(mod.some(d=>d.title===name));
    assert(mod.some(d=>d.text.includes('当前块')));
    if(model===id)assert(mod.some(d=>d.title==='按 KV 组打分'));
  }
  const fresh={...list[0],id:'temporary',name:'新图谱',views:{overview:'总览',detail:'视图'},
    layerViews:[],makeGraph:v=>({nodes:[{id:v}]}),catalog:()=>({overview:{title:'粒子汇聚',open:'detail',desc:'收集微粒'},
      detail:{title:'聚合器',desc:'粒子汇聚的第二阶段'}})};
  const result=await retrieve(plan([fresh.id],'别的事物'),'粒子汇聚是什么',createRetriever([fresh]));
  assert(result.models[0].modules.some(c=>c.title==='聚合器'));
});
test('Layers resolve independently, scopes are generic and bibliography entries are data',async()=>{
  const p=plan([ds,id]);p.targets[0].layers=[25];p.targets[1].layers=['L3'];
  const r=await retrieve(p);
  assert(r.models[0].modules.length&&r.models[0].modules.every(d=>d.layer==='L25'));
  assert(r.models[1].modules.length&&r.models[1].modules.every(d=>d.layer==='L3'));
  const missing=await retrieve({scope:'selected',targets:[{id,layers:[999]}],query:'注意力'});
  assert(missing.models[0].gap);assert.equal(missing.models[0].modules.length,0);
  const refs=await retrieve({scope:'general',papers:['Attention Is All You Need','FlashAttention']},'论文');
  assert.deepEqual(refs.primaryPapers.map(p=>p.firstAuthor),['Ashish Vaswani','Tri Dao']);
  const [a,b]=refs.primaryPapers;
  assert(a.source&&b.source&&a.source!==b.source);
  const verified=verify({checks:[[a.source,a.firstAuthor],[b.source,String(b.preprintYear)],[b.source,a.firstAuthor]]},refs.selection.sources);
  assert.equal(verified.checks.length,2);assert.equal(verified.rejected,1);
  const combined=await retrieve(plan([id],'注意力',{papers:[a.id]}));
  assert(!combined.selection.refs.some(ref=>ref.id===combined.primaryPapers[0].source));
  assert.deepEqual(retriever.papersFor(['javascript:alert(1)']),[]);
});
test('Generic numeric and quote checks reject fabricated or unsafe operands and sources',()=>{
  assert.equal(calculate('(41-1)*13','41 13'),520);
  assert.equal(calculate('1,000+3','1000 3'),undefined);
  for(const s of ['41*99','1/0','(41','0/0','globalThis.x=1','42**2','8*13'])
    assert.equal(calculate(s,'41 13'),undefined);
  const result=verify({checks:[['S1','容量=41'],['S2','假设'],['S1','不存在']],
    math:[['容量','41*13',['S1']],['错误项','41*99',['S1']]]},new Map([['S1',{card:{text:'容量=41 宽度=13'}}]]));
  assert.equal(result.math[0].value,533);assert.equal(result.rejected,3);assert.equal(result.checks.length,1);
});
test('Numeric ordering is calculated from the two cited sources, independently of prose and query',()=>{
  const sources=new Map([['S2',{model:'nova',card:{text:'length=91 lanes=1,024 rate=2.5'}}],
    ['S3',{model:'vela',card:{text:'length=37 lanes=1024 rate=7'}}]]);
  const reviewed=verify({order:[['长度','S2','91','S3','37'],['并行度','S2','1024','S3','1024'],
    ['速率','S2','2.5','S3','7'],['串用证据','S2','37','S3','91'],['伪造来源','S0','91','S3','37']]},sources);
  assert.deepEqual(reviewed.order.map(x=>x.relation),['nova [S2] 91 > 37 [S3] vela',
    'nova [S2] 1024 = 1024 [S3] vela','nova [S2] 2.5 < 7 [S3] vela']);
  assert.equal(reviewed.rejected,2);
});
test('Planner selects tools, carries previous targets, requests extra evidence and never rewrites the answer',async()=>{
  const stages=[],trace=[];
  const turn={q:'下一步？',deep:false,quote:''};
  const prev={q:'上一轮',a:'内容',state:'done',retrieval:{ids:[ds,kimi]},loc};
  const settings={index:retriever,loc,turn,book:{...book,history:[prev]},signal:new AbortController().signal,web:false,
    progress:s=>trace.push(s),onText:s=>trace.push(s)};
  await runAgent({...settings,choose:async(url,device,req)=>{
    stages.push(req.stage);
    if(req.stage==='plan'){
      assert.deepEqual(req.context.previousTargets,[ds,kimi]);
      return {next:'audit',grant:'one',result:plan([qwen,id],'注意力',{audit:true})};
    }
    assert.equal(req.grant,'one');
    const first=req.context.retrieval.models[0].modules[0];
    return {next:'answer',grant:'two',result:{checks:[[first.source,first.title]],more:['输入张量']}};
  },answer:async(url,device,req,signal,emit)=>{
    assert.equal(req.grant,'two');assert.equal(req.context.review.checks.length,1);assert(!req.web);
    assert(JSON.stringify(req.context).length<=7200);
    stages.push(req.stage);emit('回答原样保留');return false;
  }});
  assert.deepEqual(stages,['plan','audit','answer']);assert.equal(trace.at(-1),'回答原样保留');
  assert.deepEqual(turn.retrieval.ids,[qwen,id]);assert(turn.refs.length>0);
  await runAgent({...settings,choose:async()=>({result:{scope:'general',reply:'无需检索'}}),
    answer:()=>assert.fail('direct answer must make only one call')});
  assert.equal(trace.at(-1),'无需检索');
});
test('Pipe tables render comparison columns with escaped cells and preserve code fences',()=>{
  const raw='| 项目 | **A** | B |\n|---|:---|---:|\n| 块数 | 16 | 512 |\n| 标签 | <img onerror=bad> | a\\|b |';
  const table=format(raw);
  assert(table.includes('<table>')&&table.includes('<strong>A</strong>'));
  assert(!table.includes('<img'));assert(table.includes('&lt;img'));assert(table.includes('a|b'));
  assert.equal(table.match(/<td>/g).length,6);
  assert(!format('\x60\x60\x60text\n'+raw+'\n\x60\x60\x60').includes('<table>'));
});
