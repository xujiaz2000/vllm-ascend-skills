import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {DatabaseSync} from 'node:sqlite';
import service from '../assets/assistant-service/worker.mjs';
const origin='https://atlas.example.org';
globalThis.fetch=async()=>{throw Error('No network in offline tests')};
const rand=()=>crypto.randomUUID();
const env={ATLAS_SITE_ORIGIN:origin,ATLAS_PASSPHRASE:rand(),ATLAS_SIGNING_KEY:rand(),DEEPSEEK_API_KEY:rand()};
const sql=new DatabaseSync(':memory:');
sql.exec(readFileSync(new URL('../assets/assistant-service/schema.sql',import.meta.url),'utf8'));
env.DB={prepare:q=>({bind:(...args)=>({first:()=>sql.prepare(q).get(...args),run:async()=>sql.prepare(q).run(...args)})})};
const send=(path,data,originHeader=origin,options=env)=>service.fetch(new Request('https://unit.test/v1/'+path,
  {method:'POST',headers:{Origin:originHeader},body:JSON.stringify(data)}),options,{waitUntil(){}});
const login=()=>send('unlock',{passphrase:env.ATLAS_PASSPHRASE});
test('Access, origin, no plain conversations in D1, bounded usage and signed requests',async t=>{
  // Keep all requests in the same rate-limit bucket even across a wall-clock boundary.
  const start=Date.now();
  t.mock.method(Date,'now',()=>start);
  const denied=await send('unlock',{},'https://other.example.org');
  assert(!denied.headers.has('access-control-allow-origin'));
  assert.equal((await send('unlock',{},origin,{...env,ATLAS_SITE_ORIGIN:undefined})).status,503);
  assert.equal((await send('unlock',{},origin,{...env,ATLAS_SITE_ORIGIN:'*'})).status,503);
  const invalid=await send('unlock',{passphrase:'wrong'});
  assert.equal(invalid.status,401);
  assert.equal((await send('unlock',{passphrase:env.ATLAS_PASSPHRASE},'https://example.org')).status,403);
  assert.equal((await send('unlock',{},origin,{...env,ATLAS_DISABLED:'1'})).status,503);
  assert.equal((await send('ask',{id:'wrong'})).status,401);
  assert.equal((await send('ask',{payload:'q'.repeat(66000)})).status,400);
  const checks=[];
  globalThis.fetch=async (url,opts)=>{
    checks.push(url);assert.equal(opts.method,'GET');assert.equal(opts.redirect,'manual');assert(!opts.body);
    return Response.json({data:[{id:'deepseek-flash'}],is_available:true,balance_infos:[{hidden:true}]});
  };
  const ready=await send('unlock',{passphrase:env.ATLAS_PASSPHRASE,verifyOnly:true});
  assert.deepEqual(await ready.json(),{models:{status:200,ok:true},available:{status:200,ok:true}});
  assert.deepEqual(checks,['https://api.deepseek.com/models','https://api.deepseek.com/user/balance']);
  const valid=await login();assert.equal(valid.status,200);
  assert.equal(valid.headers.get('access-control-allow-origin'),origin);
  const {id,secret}=await valid.json();
  const signKey=await crypto.subtle.importKey('raw',Buffer.from(secret,'hex'),{name:'HMAC',hash:'SHA-256'},false,['sign']);
  async function envelope(opts={}){
    const payload=JSON.stringify({nonce:rand().replaceAll('-',''),time:Date.now(),question:'什么是注意力？',
      context:{model:'Qwen',view:'主干层'},history:[{q:'头',a:'例子'}],...opts});
    const signature=Buffer.from(await crypto.subtle.sign('HMAC',signKey,Buffer.from('atlas:ask:v1\n'+payload))).toString('hex');
    return {id,signature,payload};
  }
  // A plan can issue only one continuation per stage. A fresh nonce cannot
  // replay a grant, alter the question, enable web access or skip an audit.
  let steps=0;
  globalThis.fetch=async(url,options)=>{
    const data=JSON.parse(options.body);
    assert(!data.tools);
    steps++;
    if(data.stream)return new Response('data: {"choices":[{"delta":{"content":"完成"},"finish_reason":"stop"}]}\n\n',
      {headers:{'Content-Type':'text/event-stream'}});
    assert.equal(data.response_format.type,'json_object');
    assert(data.max_tokens<=(steps===1?420:680));
    const value=steps===1?{scope:'selected',targets:[{id:'a'}],audit:true,secret:'NEVER EXPOSE'}:{checks:[['S1','原文']],order:[['宽度','S1',37,'S2','8','ignored']]};
    return Response.json({choices:[{message:{content:steps===1?JSON.stringify(value):"```json\n"+JSON.stringify(value)+"\n```"}}]});
  };
  const first=await (await send('ask',await envelope({stage:'plan'}))).json();
  assert.equal(first.next,'audit');assert(!JSON.stringify(first).includes('NEVER EXPOSE'));
  const check={stage:'audit',grant:first.grant};
  for(const diff of [{question:'changed'},{deep:true},{web:true},{stage:'answer'},{grant:'x'}])
    assert.equal((await send('ask',await envelope({...check,...diff}))).status,401);
  const second=await (await send('ask',await envelope(check))).json();
  assert.equal(second.next,'answer');assert.deepEqual(second.result.checks,[['S1','原文']]);
  assert.deepEqual(second.result.order,[['宽度','S1','37','S2','8']]);
  assert.equal((await send('ask',await envelope(check))).status,409);
  const final={stage:'answer',grant:second.grant};
  assert((await (await send('ask',await envelope(final))).text()).includes('完成'));
  assert.equal((await send('ask',await envelope(final))).status,409);
  assert.equal(steps,3);
  assert.equal(sql.prepare("SELECT SUM(hits) AS n FROM atlas_counters WHERE bucket LIKE 'all:%'").get().n,1);
  sql.exec("DELETE FROM atlas_counters WHERE bucket LIKE 'ask:%' OR bucket LIKE 'all:%'");
  let calls=0;
  globalThis.fetch=async (url,options)=>{
    assert.equal(url,'https://api.deepseek.com/chat/completions');
    assert.equal(options.redirect,'manual');assert.equal(options.method,'POST');
    const req=JSON.parse(options.body);
    assert.equal(req.model,'deepseek-flash');assert(req.messages[0].content.includes('ELI5'));assert.equal(req.messages[1].role,'user');
    assert(!options.body.includes(env.DEEPSEEK_API_KEY));assert(!options.body.includes(env.ATLAS_PASSPHRASE));
    calls++;
    if(req.tools){
      assert.deepEqual(req.tools,[{type:'deepseek_web_search'}]);assert.equal(req.thinking.type,'disabled');
      assert.equal(req.tool_choice,undefined);assert(req.messages[0].content.includes('联网搜索'));

      if(calls===10)return new Response('provider details',{status:400});
      const link={url:'https://example.org/report',title:'论文',snippet:'hidden excerpt'};
      const call={type:'deepseek_web_search',kind:'search',status:calls===8?'failed':'completed',
        sources:calls===7?[]:[link,{url:'javascript:alert(1)'},{url:'https://localhost/'},{url:'https://127.0.0.1/'}],
        action:{queries:['hidden query']},signature:'hidden credential'};
      const frames=[{delta:{content:'答复'}}];
      if(calls!==9){
        frames.unshift({server_tool_event:{type:'call_started',call:{type:call.type,kind:call.kind}}});
        const done={server_tool_event:{type:'call_completed',call}};
        if(calls!==6)frames.push(done);
        if(calls!==5)frames.push({delta:{server_tool_calls:[{index:0,calls:[call]}]}});
        if(calls===4)frames.push({delta:{annotations:[link,link,{url:'data:text/plain,abc'}].map(item=>({
          type:'url_citation',url_citation:{...item,start_index:0,end_index:2}
        }))}});
      }
      frames.push({delta:{},finish_reason:'stop'});
      return new Response(frames.map(choice=>'data: '+JSON.stringify({choices:[choice]})+'\n\n').join(''),
        {headers:{'Content-Type':'text/event-stream'}});
    }
    assert(!('tools' in req));assert(req.messages[0].content.includes('未开启互联网搜索'));
    if(calls===2)return new Response('provider details',{status:402});
    if(calls===3)return Response.redirect('https://example.invalid/');
    const content=Buffer.from(': comment\n\ndata: {"choices":[{"delta":{"reasoning_content":"skip"}}]}\n\ndata: {"choices":[{"delta":{"content":"甲乙"}}]}\r\n\r\ndata: {"choices":[{"delta":{"content":"丁"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n');
    return new Response(new ReadableStream({start(c){for(let i=0;i<content.length;i+=5)c.enqueue(content.subarray(i,i+5));c.close()}}),{headers:{'content-type':'text/event-stream'}});
  };
  const request=await envelope();
  assert.equal((await send('ask',{...request,payload:request.payload+' '})).status,401);
  assert.equal((await send('ask',request,origin,{...env,ATLAS_PASSPHRASE:rand()})).status,401);
  assert.equal((await send('ask',await envelope({time:1}))).status,409);
  const stream=await send('ask',request);
  assert.equal(stream.status,200);
  const chunks=(await stream.text()).trim().split('\n').map(x=>JSON.parse(x));
  assert.equal(chunks.map(c=>c.text||'').join(''),'甲乙丁');assert(chunks.at(-1).done);
  assert.equal((await send('ask',request)).status,409);
  assert.equal((await (await send('ask',await envelope())).json()).error,'balance');
  assert.equal((await (await send('ask',await envelope())).json()).error,'upstream');
  assert.equal((await send('ask',await envelope({web:'true'}))).status,400);
  assert.equal((await send('ask',await envelope({web:true}),origin,{...env,ATLAS_WEB_DISABLED:'1'})).status,503);
  for(const status of ['cited','results','results','empty','failed','unused']){
    const context={model:'全站图谱'};
    const response=await send('ask',await envelope({web:true,context}));
    const raw=await response.text();
    assert(!/hidden|javascript:|localhost|127\.0\.0\.1|data:text/.test(raw));
    const frames=raw.trim().split('\n').map(x=>JSON.parse(x));
    assert(frames.at(-1).done);
    const reports=frames.filter(f=>f.web).map(f=>f.web);
    if(status!=='unused')assert.equal(reports[0].status,'searching');
    assert.equal(reports.at(-1).status,status);
    assert.equal(reports.at(-1).sources.length,['cited','results'].includes(status)?1:0);
  }
  assert.equal((await (await send('ask',await envelope({web:true}))).json()).error,'web_offline');
  assert.equal((await send('ask',await envelope())).status,429);
  assert.equal(calls,10);
  sql.exec("UPDATE atlas_counters SET hits = CASE WHEN bucket LIKE 'all:%' THEN 200 ELSE 1 END");
  assert.equal((await (await send('ask',await envelope())).json()).error,'day_limit');
  for(let i=0;i<5;i++)await send('unlock',{passphrase:'no'});
  assert.equal((await login()).status,429);
  const records=JSON.stringify(sql.prepare('SELECT * FROM atlas_counters').all());
  for(const s of [env.ATLAS_PASSPHRASE,env.DEEPSEEK_API_KEY,secret,'注意力'])assert(!records.includes(s));
});
