// The device key can sign Atlas questions. It cannot be exported or used as a provider API key.
const encoder=new TextEncoder();
const hex=bytes=>Array.from(new Uint8Array(bytes),n=>n.toString(16).padStart(2,'0')).join('');
const errors={
  grant:'本轮授权已过期，请重新提问。',
  invalid:'内容太长或格式不符，请缩短问题再试。',
  web_offline:'联网搜索暂不可用。可关闭联网搜索后重新提问。',
  offline:'Atlas 已暂停服务。图谱和本地记录仍然可用。',
  service:'服务暂时不可用，请稍后重试。',
  origin:'请从 Model Atlas 的 GitHub Pages 正式网址打开助手。',
  login_limit:'口令尝试次数过多，请稍后再试。',wrong_passphrase:'口令不正确，请重新输入。',
  device:'本机授权已失效，请重新解锁。',clock:'设备时间偏差过大，请检查系统时间。',
  minute_limit:'提问有点快，请稍等一分钟。',day_limit:'今天的共享提问额度已用完，北京时间零点恢复。',
  provider_key:'DeepSeek 密钥未通过验证，请联系站点维护者。',balance:'DeepSeek 账户余额不足，请联系站点维护者。',
  provider_access:'DeepSeek 暂未接受服务请求，请联系站点维护者。',
  duplicate:'问题已提交，请稍后再试。',busy:'DeepSeek 正忙，请稍后重试。',
  interrupted:'回答传输中断，请重试。',timeout:'等待回答超时，请重试。',
  upstream:'DeepSeek 暂未返回可用回答，请稍后重试。',network:'连接失败，请检查网络后重试。'
};
function failure(code){return Object.assign(new Error(errors[code]||errors.network),{code})}
async function post(url,body,signal){
  try{
    return await fetch(url,{method:'POST',credentials:'omit',redirect:'error',cache:'no-store',
      referrerPolicy:'no-referrer',headers:{'Content-Type':'text/plain;charset=UTF-8'},body:JSON.stringify(body),signal});
  }catch(e){if(signal.aborted)throw signal.reason;throw failure('network')}
}
async function parse(res){try{return await res.json()}catch{throw failure('service')}}
export async function authorize(url,passphrase,signal){
  const res=await post(url+'/v1/unlock',{passphrase},signal);
  const d=await parse(res);
  if(!res.ok)throw failure(d.error);
  if(!/^[a-f0-9]{48}$/.test(d.id)||!/^[a-f0-9]{64}$/.test(d.secret))throw failure('service');
  const bytes=Uint8Array.from(d.secret.match(/../g),s=>parseInt(s,16));
  const key=await crypto.subtle.importKey('raw',bytes,{name:'HMAC',hash:'SHA-256'},false,['sign']);
  bytes.fill(0);
  return {id:d.id,key,offset:d.serverTime-Date.now()};
}

async function signed(url,device,request,signal,retimed=false){
  const payload=JSON.stringify({...request,time:Date.now()+device.offset,nonce:hex(crypto.getRandomValues(new Uint8Array(16)))});
  const signature=hex(await crypto.subtle.sign('HMAC',device.key,encoder.encode('atlas:ask:v1\n'+payload)));
  const res=await post(url+'/v1/ask',{id:device.id,payload,signature},signal);
  if(!res.ok){
    const d=await parse(res);
    if(!retimed&&d.error==='clock'&&Number.isSafeInteger(d.serverTime)){
      device.offset=d.serverTime-Date.now();
      return signed(url,device,request,signal,true);
    }
    throw failure(d.error);
  }
  return res;
}

export async function decide(url,device,request,signal){
  const response=await signed(url,device,request,signal);
  if(!response.headers.get('content-type')?.includes('application/json'))throw failure('service');
  const step=await parse(response);
  if(!step?.result||!step.result.reply&&(!['audit','answer'].includes(step.next)||typeof step.grant!=='string'))throw failure('service');
  return step;
}

export async function ask(url,device,request,signal,onText,onWeb=()=>{}){
  const res=await signed(url,device,request,signal);
  if(!res.body||!res.headers.get('content-type')?.includes('ndjson'))throw failure('service');
  const reader=res.body.getReader(),decoder=new TextDecoder();
  let data='';
  try{
    while(true){
      const {done,value}=await reader.read();
      if(done)throw failure('interrupted');
      data+=decoder.decode(value,{stream:true});
      const lines=data.split('\n');data=lines.pop();
      for(const line of lines){
        if(!line.trim())continue;
        const entry=JSON.parse(line);
        if(entry.error)throw failure(entry.error);
        if(request.web&&entry.web)onWeb(entry.web);
        if(entry.text)onText(entry.text);
        if(entry.done)return !!entry.truncated;
      }
    }
  }catch(e){if(signal.aborted)throw signal.reason;throw errors[e.code]?e:failure('interrupted')}
  finally{reader.releaseLock()}
}

const DB='model-atlas-device-v1';
export function deviceRecord(op,record){
  return new Promise((resolve,reject)=>{
    const open=indexedDB.open(DB,1);
    open.onupgradeneeded=()=>open.result.createObjectStore('devices');
    open.onblocked=open.onerror=()=>reject(new Error('无法使用本机存储'));
    open.onsuccess=()=>{
      const db=open.result;
      try{
        const tx=db.transaction('devices',op==='read'?'readonly':'readwrite');
        const table=tx.objectStore('devices');
        const req=op==='read'?table.get('atlas'):op==='save'?table.put(record,'atlas'):table.delete('atlas');
        tx.oncomplete=()=>{db.close();resolve(req.result)};
        tx.onabort=()=>{db.close();reject(tx.error)};
      }catch(e){db.close();reject(e)}
    };
  });
}
