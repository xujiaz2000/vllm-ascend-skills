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
  let calls=0;
  globalThis.fetch=async (url,options)=>{
    assert.equal(url,'https://api.deepseek.com/chat/completions');
    assert.equal(options.redirect,'manual');assert.equal(options.method,'POST');
    const req=JSON.parse(options.body);
    assert.equal(req.model,'deepseek-flash');assert(req.messages[0].content.includes('ELI5'));assert.equal(req.messages[1].role,'user');
    assert(!options.body.includes(env.DEEPSEEK_API_KEY));assert(!options.body.includes(env.ATLAS_PASSPHRASE));
    calls++;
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
  for(let i=0;i<7;i++)await (await send('ask',await envelope())).text();
  assert.equal((await send('ask',await envelope())).status,429);
  assert.equal(calls,10);
  sql.exec("UPDATE atlas_counters SET hits = CASE WHEN bucket LIKE 'all:%' THEN 200 ELSE 1 END");
  assert.equal((await (await send('ask',await envelope())).json()).error,'day_limit');
  for(let i=0;i<5;i++)await send('unlock',{passphrase:'no'});
  assert.equal((await login()).status,429);
  const records=JSON.stringify(sql.prepare('SELECT * FROM atlas_counters').all());
  for(const s of [env.ATLAS_PASSPHRASE,env.DEEPSEEK_API_KEY,secret,'注意力'])assert(!records.includes(s));
});
