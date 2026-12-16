// Node 24. Load the real catalog offline, without starting the assistant service.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {createComparison} from '../assets/plugins/atlas/compare.js';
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
const models=vm.runInContext('models',ctx),list=[...models.values()],compare=createComparison(list);
const id='step-5',ds='deepseek-v4.1-flash',kimi='kimi-k3.1-pro',qwen='qwen4-35b-a3b';
const loc={id,view:'sparse',topic:'选块与回读',slot:'L3',page:'稀疏注意力',section:'概览',total:16,picked:'sparse/select/3',
  details:{model:'Step 5',module:'选块与回读',english:'Grouped Top-k',layer:'L3'}};
const book={history:[],known:[],seen:[]};
function prepare(q,pins=[],last,here=loc){
  const p=compare.resolve(here,q,pins,last);
  assert(!p.issue,p.issue);
  return requestFor(here,book,q,false,'',p.ids?budget=>compare.collect(p,here,q,budget):undefined).context;
}
test('All registered model pairs get separate, bounded evidence for the requested topic',()=>{
  let count=0;
  for(const [i,a] of list.entries())for(const b of list.slice(i+1)){
    const q='对比 '+a.name+' 和 '+b.name+' 的注意力结构和公式';
    const data=prepare(q);
    assert.deepEqual(data.comparison.models.map(x=>x.model),[a.name,b.name],q);
    assert.equal(data.comparison.focus,'注意力');
    for(const m of data.comparison.models){
      assert(m.modules.some(d=>d.description&&d.parameters.length),q);
      assert(m.modules.some(d=>d.equation),q);
    }
    assert(JSON.stringify(data).length<=7200);
    count++;
  }
  assert.equal(count,list.length*(list.length-1)/2);
});
test('Variants, compact names, ambiguous series, previous model and local selections',()=>{
  assert.deepEqual(compare.resolve(loc,'对比GLM5.3与5.3 Flash').ids,['glm-5.3','glm-5.3-flash']);
  assert.deepEqual(compare.resolve(loc,'比较 DS V4 flash 和 pro').ids,['deepseek-v4-flash','deepseek-v4-pro']);
  assert.deepEqual(compare.resolve(loc,'compare Step 5 and Kimi K3.1 Pro attention').ids,[id,kimi]);
  assert.deepEqual(compare.resolve(loc,'对比 Qwen4 与阶跃星辰5 的专家').ids,[qwen,id]);
  assert(compare.resolve(loc,'和 DeepSeek 比较一下').candidates.includes(ds));
  assert(compare.resolve(loc,'比较其他模型').issue);
  assert(compare.resolve(loc,'对比 Kimi 和 Qwen4、GLM5.3 以及Step 5').issue);
  assert.deepEqual(compare.resolve(loc,'和上一个模型有什么不同',[],undefined,kimi).ids,[id,kimi]);
  assert.equal(compare.directory(loc,'能看到哪些模型？').length,models.size);
  assert.deepEqual(prepare('这里的区别是什么',[kimi,qwen]).comparison.models.map(m=>m.model),[id,kimi,qwen].map(compare.label));
});
test('Focus and layers belong to their own models; absent module evidence stays absent',()=>{
  const [k,s]=prepare('Kimi 的 KDA 和 Step 5 的 SWA 有什么差异').comparison.models;
  assert(k.modules.some(n=>n.module==='线性注意力'));
  assert(s.modules.some(n=>n.module.includes('滑窗')||n.module.includes('滑动窗口')));
  const [a,b]=prepare('对比 DeepSeek V4.1 Flash 的 L25 和 Step 5 的 L3 稀疏注意力').comparison.models;
  assert(a.modules.some(n=>n.layer==='L25'&&n.description.includes('L24')));
  assert(b.modules.some(n=>n.layer==='L3'));
  assert(!a.modules.some(n=>n.layer&&n.layer!=='L25'));
  const g=prepare('Step 5 与 GLM-5.4 的 MoE').comparison.models[1];
  assert.equal(g.modules.length,0);assert(g.note);
});
test('Follow-up fetches a new topic. No unrelated graph or study data enters the request',()=>{
  const initial=compare.resolve(loc,'与DS V4.1的稀疏索引有什么区别？');
  assert.deepEqual(initial.ids,[id,ds]);
  const last={q:'对比',a:'回答',state:'done',comparison:initial};
  const current=prepare('那它们的专家路由呢？',[],last);
  assert.equal(current.comparison.focus,'专家路由');
  assert.deepEqual(current.comparison.models.map(x=>x.model),[id,ds].map(compare.label));
  assert(!JSON.stringify(current).includes('Kimi'));
  assert(!prepare('单独讲解这里的公式',[],last).comparison);
  assert(!prepare('这里的输出是什么？').comparison);
  assert(!prepare('那它们呢？',[],{...last,state:'error'}).comparison);
  const custom={...models.get(qwen),id:'example-local',name:'Example Local',fromData:true};
  const scoped=createComparison([...list,custom]);
  assert(scoped.resolve(loc,'和 Example Local 比较').issue);
  assert(!scoped.directory(loc,'支持哪些模型？').includes(custom.name));
  assert.deepEqual(scoped.resolve(loc,'对比一下',[custom.id]).ids,[id,custom.id]);
  assert(!createComparison([models.get(id)]).resolve(loc,'比较 Kimi').ids);
});
test('A full three-model request fits the API limit and preserves the current selection',()=>{
  const q='对比路由专家的权重、输入输出维度和公式';
  const p=compare.resolve(loc,q,[kimi,qwen]);
  const selected='选'.repeat(350);
  const here={...loc,details:{...loc.details,implementation:{code:'a'.repeat(820)},note:'注'.repeat(260),
    equations:[['x'.repeat(360),'a'.repeat(100)]],description:'描'.repeat(490)}};
  const long={title:'专家',page:'路由',picked:here.picked};
  const past={seen:Array(5).fill(long),known:[long],history:Array(8).fill({loc:long,q:'q',a:'a',state:'done',comparison:p})};
  const req=requestFor(here,past,q,true,selected,n=>compare.collect(p,here,q,n));
  assert(JSON.stringify(req.context).length<=7200);
  assert.equal(req.context.selection,selected);
  assert(req.context.progress.understoodHere);
  assert.equal(req.history.length,4);
  assert(req.history[0].q.includes(kimi));
  assert.equal(req.context.comparison.models.length,3);
  for(const m of req.context.comparison.models)assert(m.modules[0].parameters.length);
});
