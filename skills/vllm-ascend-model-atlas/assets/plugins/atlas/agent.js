import {ask,decide} from './client.js';
import {requestFor} from './study.js';

const lengthOf=v=>JSON.stringify(v).length;
const compact=s=>String(s).normalize('NFKC').replace(/\s/g,'').toLowerCase();
const figures=s=>String(s).normalize('NFKC').replace(/(?<=\d),(?=\d{3}\b)/g,'').match(/\d+(?:\.\d+)?/g)||[];

// Bounded arithmetic grammar. A number must occur in the referenced material.
// No interpreter, dynamic code, variables, property access or remote tools.
export function calculate(input,material){
  if(typeof input!=='string'||input.length>85)return;
  const s=input.replace(/×/g,'*').replace(/÷/g,'/').replace(/\s+/g,'');
  const parts=s.match(/\d+(?:\.\d+)?|[()+*/-]/g);
  if(!parts||parts.length>45||parts.join('')!==s||!/[+*/-]/.test(s))return;
  const valid=new Set(figures(material).map(Number));
  let cursor=0,grounded=false;
  function atom(){
    const token=parts[cursor++];
    if(token==='('){
      const x=sum();
      if(parts[cursor++]!==')')throw Error();
      return x;
    }
    if(token==='-')return -atom();
    const x=Number(token);
    if(!Number.isFinite(x)||x>1e15)throw Error();
    if(valid.has(x))grounded=true;
    else if(x!==0&&x!==1)throw Error();
    return x;
  }
  function product(){
    let x=atom();
    while(parts[cursor]==='*'||parts[cursor]==='/'){
      const op=parts[cursor++],v=atom();
      if(op==='/'&&!v)throw Error();
      x=op==='*'?x*v:x/v;
    }
    return x;
  }
  function sum(){
    let x=product();
    while(parts[cursor]==='+'||parts[cursor]==='-'){
      const op=parts[cursor++],v=product();
      x=op==='+'?x+v:x-v;
    }
    return x;
  }
  try{
    const result=sum();
    if(grounded&&cursor===parts.length&&Number.isFinite(result)&&Math.abs(result)<=Number.MAX_SAFE_INTEGER)
      return Number(result.toPrecision(13));
  }catch{/* Invalid calculations are not facts. */}
}

export function verify(result,sources){
  const checks=[],math=[],order=[];
  const evidence=id=>{
    const card=sources.get(id)?.card;
    return card?[card.title,card.text,card.io,card.equation,card.code].filter(Boolean).join(' '):'';
  };
  for(const [id,quote] of result.checks||[]){
    if(quote.length>=2&&compact(evidence(id)).includes(compact(quote)))checks.push([id,quote]);
  }
  // The planner proposes comparable measurements. Compute the direction from
  // the two cited values; a number from another source cannot validate a side.
  function measurement(id,literal){
    const row=sources.get(id);
    if(!row||!/^\d+(?:\.\d+)?$/.test(literal))return;
    const value=Number(literal);
    if(value>Number.MAX_SAFE_INTEGER||!figures(evidence(id)).some(x=>Number(x)===value))return;
    return {value,owner:row.model||row.card.title};
  }
  for(const [label,a,x,b,y] of result.order||[]){
    if(!label||a===b)continue;
    const left=measurement(a,x),right=measurement(b,y);
    if(!left||!right)continue;
    const sign=left.value===right.value?'=':left.value<right.value?'<':'>';
    order.push({label,relation:left.owner+' ['+a+'] '+left.value+' '+sign+' '+right.value+' ['+b+'] '+right.owner});
  }
  for(const [label,expression,ids] of result.math||[]){
    if(!label||!ids.length||ids.some(id=>!sources.has(id)))continue;
    const value=calculate(expression,ids.map(evidence).join(' '));
    if(value!==undefined)math.push({label,expression,value,sources:ids});
  }
  const rejected=(result.checks?.length||0)+(result.math?.length||0)+(result.order?.length||0)-checks.length-math.length-order.length;
  return {checks,math,order,rejected,gaps:result.gaps||[],incomplete:!!result.incomplete||(!checks.length&&!math.length&&!order.length&&rejected>0)};
}
function withReview(context,review){
  context.review={checks:[],math:[],order:[],gaps:[],rejected:review.rejected,incomplete:review.incomplete};
  for(const k of ['order','math','checks','gaps'])for(const item of review[k]){
    context.review[k].push(item);
    if(lengthOf(context)>7140)context.review[k].pop();
  }
}
async function supplement(index,loc,plan,more,request,search,signal){
  if(!more?.length||lengthOf(request.context)>6630)return;
  const extra=await index.search(loc,more.join(' '),{...plan,query:more.join(' '),aspects:more,
    targets:plan.targets?.map(t=>({...t,query:''})),meaning:''},signal);
  const data=extra.collect(4500);
  for(const doc of data.models){
    const dest=request.context.retrieval.models.find(d=>d.id===doc.id);
    if(!dest)continue;
    for(const card of doc.modules){
      const item=extra.sources.get(card.source);
      if(!item||search.refs.some(r=>r.route===item.ref.route))continue;
      const source='S'+(search.sources.size+1);
      const moreCard={...card,source};
      dest.modules.push(moreCard);
      if(lengthOf(request.context)>7140){dest.modules.pop();continue}
      const ref={...item.ref,id:source};
      search.refs.push(ref);
      search.sources.set(source,{card:moreCard,ref,model:doc.id});
      break;
    }
  }
}

// Only the active book is available to this workflow. Tool decisions and
// one-use grants are ephemeral. No assistant response is rewritten after generation.
export async function runAgent({index,loc,book,turn,previousModel,signal,endpoint,device,web,
  progress,onText,onWeb,choose=decide,answer=ask}){
  const {q,deep,quote}=turn;
  const last=book.history.findLast(t=>t.state==='done');
  const initial=requestFor(loc,book,q,deep,quote);
  const directory=index.directory(loc,q);
  const allowed=new Set(directory.map(m=>m.id));
  const context={model:loc.model,page:loc.page,module:loc.topic,section:loc.section,layer:loc.slot,
    selection:quote||undefined,previousModel:allowed.has(previousModel)?previousModel:undefined,
    previousTargets:(Array.isArray(last?.retrieval?.ids)?last.retrieval.ids:[]).filter(id=>allowed.has(id)).slice(0,36),
    previousTopic:String(last?.retrieval?.focus||'').slice(0,150),directory:[]};
  for(const item of directory){
    context.directory.push(item);
    if(lengthOf(context)>7000){context.directory.pop();context.partial=true;break}
  }
  const base={question:q,deep,web};
  progress('正在分析问题…');
  let step=await choose(endpoint,device,{...base,context,history:initial.history.slice(-2),stage:'plan'},signal);
  signal.throwIfAborted();
  const plan=step.result;
  if(plan.reply&&!web){
    turn.retrieval={ids:[]};onText(plan.reply);return false;
  }
  progress('正在检索图谱…');
  const search=await index.search(loc,q,plan,signal);
  const request=requestFor(loc,book,q,deep,quote,search,step.next==='audit'?1750:0);
  request.web=web;
  turn.retrieval=search.state;
  turn.refs=search.refs;
  if(plan.incomplete)turn.notice='本轮规划结果不完整，已使用全站检索。';
  if(step.next==='audit'){
    progress('正在核对证据与计算…');
    step=await choose(endpoint,device,{...request,history:[],stage:'audit',grant:step.grant},signal);
    signal.throwIfAborted();
    const review=verify(step.result,search.sources);
    withReview(request.context,review);
    const more=step.result.more?.length?step.result.more:review.incomplete?[q.slice(0,150)]:[];
    if(more.length){
      progress('正在补查相关资料…');
      await supplement(index,loc,plan,more,request,search,signal);
    }
    turn.review=request.context.review;
  }
  signal.throwIfAborted();
  progress(web?'准备联网回答…':'正在生成回答…');
  return answer(endpoint,device,{...request,stage:'answer',grant:step.grant},signal,onText,onWeb);
}
