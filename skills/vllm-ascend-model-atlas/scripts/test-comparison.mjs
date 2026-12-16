// Node 24. Load the real catalog offline, without starting the assistant service.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {createRetriever} from '../assets/plugins/atlas/compare.js';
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
function prepare(q,last,here=loc,prev){
  const search=retriever.search(here,q,last,prev);
  const req=requestFor(here,book,q,false,'',search);
  assert(JSON.stringify(req.context).length<=7200);
  assert(!req.web);
  return {...req.context.retrieval,context:req.context,state:search.state,refs:search.refs};
}
test('Every pair of registered models has bounded, attributable attention evidence',()=>{
  let count=0;
  for(const [i,a] of list.entries())for(const b of list.slice(i+1)){
    const q='对比 '+a.name+' 和 '+b.name+' 的注意力结构和公式';
    const result=prepare(q);
    assert.deepEqual(result.models.map(x=>x.model),[a.name,b.name],q);
    assert.equal(result.focus,'注意力');
    for(const m of result.models){
      assert(m.modules.some(d=>d.description&&d.parameters?.length),q);
      assert(m.modules.some(d=>d.equation),q);
    }
    for(const ref of result.refs){
      const p=new URLSearchParams(ref.route),m=models.get(p.get('model')),view=p.get('view');
      const i=p.has('step')?Number(p.get('step'))-1:p.has('layer')?Number(p.get('layer')):m.defaultLayer;
      assert(m.makeGraph(view,i,false).nodes.some(n=>n.id===p.get('op')));
    }
    count++;
  }
  assert.equal(count,list.length*(list.length-1)/2);
});
test('Names, version variants, families and previous model require no picker',()=>{
  const ids=(q,prev)=>prepare(q,undefined,loc,prev).state.ids;
  assert.deepEqual(ids('对比GLM5.3与5.3 Flash'),['glm-5.3','glm-5.3-flash']);
  assert.deepEqual(ids('比较 DS V4 flash 和 pro'),['deepseek-v4-flash','deepseek-v4-pro']);
  assert.deepEqual(ids('compare Step 5 and Kimi K3.1 Pro attention'),[id,kimi]);
  assert.deepEqual(ids('对比 Qwen4 与阶跃星辰5 的专家'),[qwen,id]);
  assert.deepEqual(ids('Kimi的KDA'),[kimi]);
  assert.equal(ids('和 DeepSeek 比较一下').length,4);
  assert.equal(ids('GLM 和 DeepSeek 的专家路由').length,6);
  assert.equal(ids('对比 Kimi 和 Qwen4、GLM5.3 以及Step 5').length,4);
  assert.deepEqual(ids('和上一个模型有什么不同',kimi),[id,kimi]);
  assert.equal(ids('能看到哪些模型？').length,models.size);
});
test('Step shorthand resolves independently of the current graph and carries block units into follow-ups',()=>{
  const mini='minimax-m3.1-flash';
  const question='m3.1和step的选块逻辑什么区别？';
  for(const m of list){
    const here={...loc,id:m.id,details:{model:m.name},topic:'概览',view:'overview'};
    const first=prepare(question,undefined,here);
    assert.deepEqual(first.state.ids,[mini,id],m.name);
    assert(!first.context.progress);
    const last={state:'done',retrieval:first.state};
    const next=prepare('那它们每组最多能读多少个历史 token？当前块算在预算内吗？',last,here);
    for(const result of [first,next]){
      assert.deepEqual(result.state.ids,[mini,id]);
      const [a,b]=result.models;
      assert(a.modules.some(n=>n.module==='保留当前块'));
      assert(b.modules.some(n=>n.module==='选块与回读'));
      assert.match(a.blockBudget.calculation,/15 个历史块 × 128 token = 1920/);
      assert.match(b.blockBudget.calculation,/512 个历史块 × 8 token = 4096/);
      assert.equal(a.blockBudget.maxHistoryTokens,1920);
      assert.equal(a.blockBudget.maxTotalTokens,2048);
      assert.equal(b.blockBudget.maxHistoryTokens,4096);
      assert.equal(b.blockBudget.maxTotalTokens,4104);
      assert(!JSON.stringify(b).includes('4,099'));
      assert.match(a.blockBudget.config,/MiniMaxAI\/MiniMax-M3\.1-Flash\/.*config\.json$/);
      assert.match(b.blockBudget.config,/stepfun-ai\/Step-5-Preview\/.*config\.json$/);
      assert.equal(result.refs.filter(r=>r.calculation).length,2);
    }
    assert.deepEqual(prepare('当前块算在预算内吗？',last,here).state.ids,[mini,id]);
    assert.deepEqual(prepare('那它们的索引头数分别是多少？',last,here).state.ids,[mini,id]);
    assert.deepEqual(prepare('只看当前模型的选块',last,here).state.ids,[m.id]);
  }
  const pair=prepare(question).context;
  const bad='简单说：M3.1 是“小块多、历史 + 当前块一起算进同一个 16 块名额”；Step 5 是“大块少、历史块和当前块分开算，当前块额外读取”。';
  const result=retriever.checkBlockOrder('先做索引。'+bad+'\n下文。',pair);
  assert.match(result,/先做索引。MiniMax-M3.1-Flash 的块更大（每块 128 token），Step 5 的块更小（每块 8 token）。\n下文。/);
  for(const good of ['M3.1 的块更大，Step 5 的块更小。','说 M3.1 块小而 Step 5 块大是错误的。','| M3.1 小块 | Step 大块 |']){
    assert.equal(retriever.checkBlockOrder(good,pair),good);
  }
  const example=prepare('Step 5 在位置 8194 的当前块示例').models[0];
  assert(example.modules.some(x=>x.exampleNote&&JSON.stringify(x).includes('4,099')));
  assert.equal(example.blockBudget.maxTotalTokens,4104);
  for(const name of ['Step','Step 5','step5','StepFun','阶跃','阶跃星辰5','STEP-5']){
    assert.deepEqual(prepare(name+' 和 m3.1 的块大小').state.ids,[id,mini]);
  }
  for(const q of ['Explain step-by-step how Kimi works','请 step by step 解释 Kimi','Kimi的训练step是什么意思','Kimi optimizer.step()']){
    assert.deepEqual(prepare(q).state.ids,[kimi],q);
  }
  assert(!prepare('训练step的含义是什么').state.ids.includes(id));
  assert.deepEqual(prepare('Compare the Step 5 and Qwen4').state.ids,[id,qwen]);
});
test('Independent topics and layer numbers, missing evidence, and configuration facts',()=>{
  const [k,s]=prepare('Kimi 的 KDA 和 Step 5 的 SWA 有什么差异').models;
  assert(k.modules.some(n=>n.module==='线性注意力'));
  assert(s.modules.some(n=>n.module.includes('滑窗')||n.module.includes('滑动窗口')));
  const [a,b]=prepare('对比 DeepSeek V4.1 Flash 的 L25 和 Step 5 的 L3 稀疏注意力').models;
  assert(a.modules.some(n=>n.layer==='L25'&&n.description.includes('L24')));
  assert(b.modules.some(n=>n.layer==='L3'));
  assert(!a.modules.some(n=>n.layer&&n.layer!=='L25'));
  const two=prepare('DeepSeek V4.1 Flash 的 L24 和 L25 注意力有什么区别');
  assert.equal(two.models.length,1);
  assert.deepEqual(two.models[0].modules.map(x=>x.layer),['L24','L25']);
  const within=prepare('Kimi的KDA和DSA有什么区别');
  assert.deepEqual(within.models[0].modules.map(x=>x.mode),['KDA','DSA']);
  const g=prepare('Step 5 与 GLM-5.4 的 MoE').models[1];
  assert.equal(g.modules.length,0);assert(g.note);
  assert(prepare('Step5的hidden_size是多少').models[0].exact.some(([k])=>k.endsWith('hidden_size')));
  assert.equal(prepare('Step5第999层的注意力').models[0].modules.length,0);
});
test('Search the full atlas, answer open questions and follow up within a single book',()=>{
  const initial=prepare('与DS V4.1的稀疏索引有什么区别？').state;
  assert.deepEqual(initial.ids,[id,ds]);
  const last={q:'对比',a:'回答',state:'done',retrieval:initial};
  const current=prepare('那它们的专家路由呢？',last);
  assert.equal(current.focus,'专家路由');
  assert.deepEqual(current.state.ids,[id,ds]);
  assert(!JSON.stringify(current.context).includes('Kimi'));
  assert.deepEqual(prepare('单独讲解这里的公式',last).state.ids,[id]);
  assert(prepare('这里的输出是什么？').context.progress);
  for(const q of ['为什么天空是蓝色的？','请解释马尔可夫链','为什么要用RAG？','苹果和橘子有什么区别？','RAG有哪些常见做法？']){
    const open=prepare(q,last);
    assert.equal(open.models.length,0,q);
    assert(!open.context.progress&&!open.context.module);
    assert.match(open.scope,/开放问题/);
  }
  for(const q of ['哪些模型复用了 KV？','不同模型如何实现压缩？','所有模型的参数量和上下文长度']){
    const result=prepare(q,last);assert.equal(result.models.length,list.length);assert(!result.partial);
  }
  const memory=prepare('哪些模型有 Engram？');
  assert.deepEqual(memory.models.filter(m=>m.modules.length).map(x=>x.model),[models.get(ds).name]);
  assert(prepare('KDA是什么').state.ids.includes(kimi));
  assert(prepare('GDN是什么').state.ids.includes(qwen));
});
test('Paper requests get distinct primary records even when web citations are incomplete',()=>{
  const question='请联网查原始论文 Attention Is All You Need 和 FlashAttention 的第一作者与年份';
  const a=prepare(question);
  assert.deepEqual(a.primaryPapers.map(p=>p.firstAuthor),['Ashish Vaswani','Tri Dao']);
  assert.deepEqual(a.primaryPapers.map(p=>p.preprintYear),[2017,2022]);
  assert.deepEqual(a.state.ids,[]);
  assert.deepEqual(prepare('那它们呢？',{state:'done',retrieval:a.state}).primaryPapers,a.primaryPapers);
  assert.deepEqual(prepare('FlashAttention-2 的论文').state.papers,['2307.08691']);
  assert.deepEqual(retriever.papersFor(['javascript:alert(1)','9999.12345']),[]);
  assert.equal(prepare('给我讲解一个不相关的概念').primaryPapers,undefined);
});
test('Pipe tables render comparison columns with escaped cells and preserve code fences',()=>{
  const raw='| 项目 | **A** | B |\n|---|:---|---:|\n| 块数 | 16 | 512 |\n| 标签 | <img onerror=bad> | a\\|b |';
  const table=format(raw);
  assert(table.includes('<table>')&&table.includes('<strong>A</strong>'));
  assert(!table.includes('<img'));assert(table.includes('&lt;img'));assert(table.includes('a|b'));
  assert.equal(table.match(/<td>/g).length,6);
  assert(!format('\x60\x60\x60text\n'+raw+'\n\x60\x60\x60').includes('<table>'));
});
test('Other private graphs stay local and single-model sites work',()=>{
  const custom={...models.get(qwen),id:'example-local',name:'Example Local',fromData:true};
  const scoped=createRetriever([...list,custom]);
  for(const q of ['比较 Example Local 的 KV','支持哪些模型？','哪些模型使用 GDN？']){
    const search=scoped.search(loc,q);
    assert(!search.state.ids.includes(custom.id));
    assert(!JSON.stringify(search.collect(7000)).includes(custom.name));
  }
  assert.deepEqual(createRetriever([models.get(id)]).search(loc,'本层做什么？').state.ids,[id]);
});
test('Even wide requests preserve selection and recent history within the service budget',()=>{
  const q='所有模型路由专家的权重、输入输出维度、公式和代码';
  const selected='选'.repeat(350);
  const here={...loc,details:{...loc.details,implementation:{code:'a'.repeat(820)},note:'注'.repeat(260),
    equations:[['x'.repeat(360),'a'.repeat(100)]],description:'描'.repeat(490)}};
  const long={title:'专家',page:'路由',picked:here.picked};
  const past={seen:Array(5).fill(long),known:[long],history:Array(8).fill({loc:long,q:'q',a:'a',state:'done'})};
  const search=retriever.search(here,q,undefined,undefined,selected);
  const req=requestFor(here,past,q,true,selected,search);
  assert(JSON.stringify(req.context).length<=7200);
  assert.equal(req.context.selection,selected);
  assert(req.context.progress.understoodHere);
  assert.equal(req.history.length,4);
  assert.equal(req.context.retrieval.models.length,models.size);
});
