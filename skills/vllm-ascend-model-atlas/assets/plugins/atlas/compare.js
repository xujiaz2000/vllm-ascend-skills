// Read registered graph data on demand. No navigation, network or study storage.
const clean=(s,n=140)=>String(s??'').replace(/<\/?[a-z][^>]*>/gi,' ').replace(/\s+/g,' ').trim().slice(0,n);
const key=s=>String(s??'').normalize('NFKC').toLowerCase().replace(/[\s_‐‑–—-]+/g,'');
const size=x=>JSON.stringify(x).length;
const distinct=xs=>[...new Set(xs)];
const familyNames={deepseek:['深度求索','ds'],glm:['智谱'],qwen:['千问','通义千问'],mimo:['小米'],
  kimi:['月之暗面'],minimax:['稀宇'],stepfun:['阶跃星辰','阶跃']};
const comparing=/对比|对照|比较|相比|比一下|异同|区别|差别|差异|不同|相同|相似|一样|哪个|优劣|谁更|compare|versus|\bvs\b/i;
const follow=/它们|两者|二者|三者|前者|后者|这两|这几|各自|分别|刚才|继续|再讲|接着|展开说|上面|^再详细|^详细一点|^深入|^为什么[呢?？]*$|举个例子|整理成表|用表格|呢[?？。]*$|^那|^还有|both|their|them|which|what about/i;
const inventory=/哪些(?:具体)?(?:模型|型号|系列)|(?:能看到|可以看到|支持|图谱里有|收录了|可对比).{0,8}(?:多少|几款|其他|其它)(?:个|款)?模型|what models|which models/i;

// Exact spellings take precedence over shorter names (GLM-5.3 vs GLM-5.3-Flash).
// A family or abbreviated version is usable only if it uniquely identifies a model.
function aliases(list){
  const map=new Map();
  function add(s,id,priority=0){
    const token=key(s);
    if(token.length<2)return;
    const old=map.get(token);
    if(!old||old.priority<priority)map.set(token,{priority,ids:new Set([id])});
    else if(old.priority===priority)old.ids.add(id);
  }
  for(const m of list){
    add(m.name,m.id,3);add(m.id,m.id,3);
    if(m.fromData)continue;
    const family=key(m.series),nicknames=familyNames[m.logo]||[];
    const long=key(m.name),tail=long.startsWith(family)?long.slice(family.length):'';
    const simple=key(m.name.replace(/[- ]\d+b[- ]a\d+b$/i,'')).slice(family.length).replace(/(?:flashnext|flash|pro)$/,'');
    for(const name of [family,...nicknames]){
      add(name,m.id);
      if(tail)add(name+tail,m.id,2);
      if(simple)add(name+simple,m.id,1);
      if(/^v\d/.test(tail)){
        add(name+tail.slice(1),m.id,2);add(name+simple.slice(1),m.id,1);
      }
    }
    if(/^[vkm]\d/.test(tail)){
      add(tail,m.id,1);
      add(simple,m.id);
    }
    if(m.logo==='stepfun')for(const name of ['阶跃','阶跃星辰','stepfun'])add(name+long.replace(/^step/,''),m.id,2);
  }
  return [...map].sort(([a],[b])=>b.length-a.length);
}
function mentions(q,table){
  // Expand only adjacent, coordinated variant names. Never interpret a standalone
  // "Pro" or an unrelated decimal as a model.
  const raw=q.normalize('NFKC').toLowerCase()
    .replace(/((?:deepseek|ds|mimo)?[ -]?v\d+(?:\.\d+)?)[ -]?(flash|pro)(\s*(?:和|与|跟|、|\/|vs|and)\s*)(pro|flash)/g,'$1$2$3$1$4')
    .replace(/(glm|智谱|qwen|千问)([ -]?\d+(?:\.\d+)?(?:[ -]?flash)?)(\s*(?:和|与|跟|、|\/|vs|and)\s*)(\d+\.\d+)/g,'$1$2$3$1$4');
  const s=key(raw),ids=[],unclear=[],spans=[],breaks=new Set();
  let offset=0;
  for(const c of raw){if(key(c))offset+=c.length;else breaks.add(offset)}
  for(let i=0;i<s.length;i++){
    if(!breaks.has(i)&&/[a-z0-9]/.test(s[i-1]||'')&&/[a-z0-9]/.test(s[i])&&s.slice(i-2,i)!=='vs')continue;
    for(const [word,group] of table){
      if(!s.startsWith(word,i))continue;
      const rest=s.slice(i+word.length);
      if(/^\.\d|^\d/.test(rest))continue;
      if(!breaks.has(i+word.length)&&/^[a-z]/.test(rest)&&!(/^(?:vs|and|with|moe|mla|attention|kv|dsa|swa|mtp|rope|gqa)/.test(rest)||/[\u3400-\u9fff]$/.test(word)))continue;
      if(group.ids.size===1){
        const [id]=group.ids;
        ids.push(id);spans.push({id,start:i,end:i+word.length});
      }
      else unclear.push([...group.ids]);
      i+=word.length-1;
      break;
    }
  }
  const clauses=new Map(spans.map(({id,end},i)=>[id,s.slice(end,spans[i+1]?.start)]));
  return {ids:distinct(ids),unclear,clauses};
}

// Match the architectural role across graph families. View IDs alone are not portable.
const roles=[
  ['位置编码',/rope|旋转位置|位置编码|位置嵌入|rotary/i],
  ['归一化',/rmsnorm|layernorm|归一化|qk.?norm/i],
  ['共享专家',/共享专家|shared expert/i],
  ['路由专家',/路由专家|routed expert/i],
  ['专家路由',/路由|选(?:择)?专家|router|routing|expert selection/i],
  ['稀疏索引',/索引|选块|选位|选址|选取位置|选择稀疏位置|块选|微块|候选打分|块摘要|分组打分|indexer|index\b|block select|region score/i],
  ['压缩',/压缩|compress|池化|pooling/i],
  ['KV 缓存',/缓存|键值|潜向量|潜表示|kv\b|kv.?cache|cache|\bmla\b/i],
  ['多词预测',/草稿|多词预测|多[ -]?token|投机|mtp|dspark|dflash|draft|speculative/i],
  ['线性注意力',/线性注意力|状态递推|linear attention|kda\b|gdn\b|delta.?net/i],
  ['滑动窗口',/滑窗|滑动窗口|窗口注意力|swa\b|sliding window/i],
  ['稀疏注意力',/稀疏(?:全)?注意力|稀疏聚合|稀疏选|稀疏索引|选块|sparse|dsa\b|qsa\b|csa2?\b|hca\b|msa\b/i],
  ['注意力',/注意力|attention|gqa\b|attn\b|多头|查询头|qkv/i],
  ['混合专家',/专家|moe\b|mixture of experts|expert(s)?\b/i],
  ['前馈网络',/前馈|ffn|mlp\b|swiglu|激活函数|feed.?forward/i],
  ['残差连接',/残差|超连接|attnres|mhc\b|residual|hyper.?connection/i],
  ['视觉编码',/视觉|图像|图片|vision|vit\b|visual/i],
  ['音频编码',/音频|语音|audio|codec/i],
  ['嵌入',/嵌入|词表|embedding|engram|n.?gram/i],
  ['输出头',/输出头|语言头|lm.?head|词表投影|词表输出|logits/i],
  ['主干层',/主干层|解码层|层结构|transformer 层|decoder layer|block 结构/i]
];
const roleOf=s=>roles.find(([,re])=>re.test(s))?.[0];
const scopeOf=(loc,q,prior)=>{
  const primary=roleOf(q);
  if(primary)return primary;
  if(/整体|总览|架构全貌|参数量|规模|总体|全局结构|哪些模块|哪些结构|overview/i.test(q))return '架构总览';
  if(prior&&roles.some(([k])=>k===prior))return prior;
  if(loc.view==='overview'&&/主干|总览|架构/.test(loc.topic))return '架构总览';
  return roleOf(loc.topic+' '+loc.details.english)||roleOf(loc.page)||'架构总览';
};
const pairs=(xs,n=5)=>Array.from(xs||[]).slice(0,n).map(([a,b])=>[clean(a,35),clean(b,72)]);
const layerNumber=s=>s?.match(/(?:\bL\s*|第\s*)(\d{1,3})(?:\s*层|\b)/i)?.[1];
function examples(m,v,number){
  if(!m.layerViews.includes(v))return [m.defaultLayer];
  const valid=m.levels(v);
  if(number!==undefined){
    return valid.filter(l=>m.label(l.id).match(/^L(\d+)/i)?.[1]===number).map(l=>l.id).slice(0,2);
  }
  const picks=new Map();
  for(const i of [m.defaultLayer,...m.searchLayers||[],...valid.map(l=>l.id)]){
    if(!m.validLayer(v,i))continue;
    const l=m.layers[i],type=[l.mode,l.dense,l.moe,l.ff].join('/');
    if(!picks.has(type))picks.set(type,i);
    if(picks.size>=6)break;
  }
  return [...picks.values()];
}
function terms(q){
  return distinct(q.toLowerCase().match(/[a-z][a-z0-9]{1,14}|[一-龥]{2,}/g)||[])
    .filter(x=>!['和','对比','比较','不同','the','and','vs','with'].includes(x));
}
function evidence(m,loc,q,focus,number){
  const pattern=roles.find(([name])=>name===focus)?.[1],results=[];
  const user=key(q),tokens=terms(q);
  const here=m.id===loc.id;
  const same=here&&number===undefined&&loc.slot?layerNumber(loc.slot):undefined;
  for(const [view,label] of Object.entries(m.views)){
    const layered=m.layerViews.includes(view);
    const indices=examples(m,view,number);
    if(same!==undefined&&view===loc.view)indices.unshift(...examples(m,view,same));
    for(const i of distinct(indices)){
      const cat=m.catalog(i,0,0,view);
      const graph=m.makeGraph(view,i,false);
      for(const {id,sub} of graph.nodes){
        const d=id&&cat[id];if(!d)continue;
        const name=clean(d.title),en=clean(d.en),path=clean(label);
        const title=name+' '+en;
        const match=pattern?.test(title),inView=pattern?.test(path);
        const exact=[name,en].some(t=>key(t).length>=2&&user.includes(key(t)));
        const mentionsView=key(path).length>=2&&user.includes(key(path));
        const direct=focus==='架构总览'&&view==='overview';
        const related=match||inView||exact||mentionsView||direct;
        if(!related)continue;
        const hits=tokens.filter(t=>(title+' '+sub+' '+(layered?m.layers[i]?.mode:'')).toLowerCase().includes(t));
        let score=(exact?45:0)+(mentionsView?16:0)+(match?18:0)+(inView?8:0)+(direct?8:0)+Math.min(hits.length,3)*4;
        if(m.startNode[view]===id)score+=3;
        if(focus==='混合专家'&&view==='moe'&&/路由|共享|router|专家选择|潜空间降维/i.test(title))score+=12;
        if(focus==='混合专家'&&/router|路由打分|专家选择|选择专家/i.test(title))score+=10;
        if(focus==='注意力'&&view==='layer'&&match&&!/归一化|残差|写回|混合$/.test(name))score+=16;
        if(focus==='注意力'&&/归一化|残差|写回|前混合|后混合|视觉/.test(name+path))score-=15;
        if(focus==='稀疏索引'&&/索引|选位|选块/.test(name))score+=9;
        if(layered&&number!==undefined)score+=12;
        if(here&&view===loc.view&&name===loc.topic&&(!layered||loc.slot===m.label(i)))score+=6;
        if(name===focus||name===loc.topic&&roleOf(loc.topic)===focus)score+=5;
        if(d.open&&match)score+=3;
        const layer=layered?clean(m.label(i),32):undefined;
        const item={view:path,layer,module:name,description:clean(d.desc,165),parameters:pairs(d.rows,6)};
        if(/公式|推导|计算式|formula/i.test(q)||loc.section==='公式')item.equation=clean(d.eqs?.[0]?.[0],260);
        if(/维度|形状|输入|输出|shape|张量|权重|I\/O/i.test(q)||loc.section?.startsWith('I/O')){
          item.inputs=pairs(d.ins,3);item.outputs=pairs(d.outs,3);
          item.dimensions=Object.fromEntries(distinct([...d.ins,...d.outs].flatMap(r=>r[1].split(' '))).filter(s=>m.symbols[s]).slice(0,8).map(s=>[s,clean(m.symbols[s][0],18)]));
          if(/权重|weight/i.test(q))item.weights=d.w.slice(0,2).map(w=>[clean(w.key,110),w.dtype,w.shape]);
        }
        results.push({item,score,identity:name});
      }
    }
  }
  const ranked=results.sort((a,b)=>b.score-a.score);
  const used=new Set(),out=[];
  for(const row of ranked){
    if(used.has(row.identity))continue;
    used.add(row.identity);out.push(row.item);
    if(out.length===5)break;
  }
  return out;
}

function material(m,loc,q,focus,number){
  const modes={};
  for(const l of m.layers){const mode=clean(l.mode,32);modes[mode]=(modes[mode]||0)+1}
  const data={model:clean(m.name,66),focus,summary:clean(m.summary),metrics:pairs(m.metrics,6),
    modes:Object.entries(modes).slice(0,9),facts:pairs(m.facts,8)};
  let modules=[];
  try{modules=evidence(m,loc,q,focus,number)}
  catch{data.note='本次未能读取模块，只有模型概览。'}
  if(number!==undefined&&!modules.some(n=>n.layer)){
    data.note='图谱未收录指定层的对应模块。';
  }
  if(!modules.length&&!data.note)data.note='图谱中未匹配到此模块。资料缺失不能证明模型没有该模块。';
  return {...data,modules};
}

// Keep every requested model in the budget, cutting secondary detail first.
function fit(data,budget){
  const docs=data.models;
  const fits=()=>size(data)<=budget;
  if(!fits())for(const doc of docs)delete doc.facts;
  while(!fits()&&docs.some(doc=>doc.modules.length>1)){
    const longest=docs.filter(doc=>doc.modules.length>1).sort((a,b)=>size(b)-size(a))[0];
    longest.modules.pop();
  }
  if(!fits())for(const doc of docs)delete doc.modes;
  if(!fits())for(const doc of docs)for(const item of doc.modules){
    delete item.weights;delete item.dimensions;delete item.inputs;delete item.outputs;
  }
  if(!fits())for(const doc of docs){
    delete doc.metrics;
    for(const item of doc.modules){
      item.description=clean(item.description,90);item.parameters=item.parameters.slice(0,3);delete item.equation;
    }
  }
  return data;
}

export function createComparison(list){
  const byId=new Map(list.map(m=>[m.id,m])),table=aliases(list);
  const label=id=>byId.get(id)?.name;
  const readable=(ids,current)=>ids.filter(id=>byId.has(id)&&id!==current);
  const options=current=>list.filter(m=>m.id!==current).map(m=>({id:m.id,name:m.name,custom:!!m.fromData}));
  const directory=(loc,q)=>inventory.test(q)?list.filter(m=>!m.fromData||m.id===loc.id).map(m=>clean(m.name,66)):undefined;
  function resolve(loc,question,chosen=[],previous,previousModel){
    if(list.length<2)return {};
    const pinned=readable(chosen,loc.id),found=mentions(question,table);
    const compare=comparing.test(question);
    const last=previous?.state==='done'&&previous.comparison;
    const followUp=last&&!inventory.test(question)&&(follow.test(question)||compare)&&!found.ids.length&&!/只(?:看|讲|说|解释)|不(?:需要|用|再)?对比/.test(question);
    const prior=followUp?last.focus:undefined;
    let ids=distinct([...pinned,...found.ids]);
    const ambiguous=found.unclear.find(group=>!ids.some(id=>group.includes(id))&&!(pinned.length&&group.includes(loc.id)));
    if((compare||ids.length)&&ambiguous){
      return {issue:'请选定具体型号再发送。',candidates:ambiguous};
    }
    if(!ids.length&&previousModel&&byId.has(previousModel)&&/(上一个|上个|刚才的?|之前的?)模型/.test(question))ids=[previousModel];
    if(!ids.length&&followUp&&Array.isArray(last.ids))ids=last.ids.filter(id=>byId.has(id));
    if(!ids.length||ids.length===1&&ids[0]===loc.id){
      if(inventory.test(question))return {};
      if(/其他模型|其它模型|别的模型|其他架构|别的架构|另一个模型|对比模型|不同模型|other models/i.test(question))
        return {issue:'选择想和当前图谱对比的型号。'};
      return {};
    }
    if(pinned.length||ids.length===1)ids=distinct([loc.id,...ids]);
    if(ids.length>3)return {issue:'一次最多对比 3 款模型，请缩小范围后发送。'};
    if(ids.some(id=>id!==loc.id&&byId.get(id)?.fromData&&!pinned.includes(id)))
      return {issue:'如需发送自定义模型的结构摘要，请在此处明确选择该型号。'};
    const outside=!ids.includes(loc.id)&&!roleOf(question)&&!prior&&!/这里|当前|这个|该模块|此处|这一层/.test(question);
    const focus=outside?'架构总览':scopeOf(loc,question,prior);
    // "Compare Kimi's KDA with Step 5's SWA" names two different module types.
    // A single trailing topic like "A 和 B 的注意力" applies to both.
    const parts=ids.map(id=>found.clauses.get(id)||'');
    const topics=parts.map(roleOf),numbers=parts.map(layerNumber);
    const plan={ids,focus};
    if(topics.filter(Boolean).length>=2)plan.topics=topics;
    else if(followUp&&!roleOf(question)&&Array.isArray(last.topics)&&last.ids?.join()===ids.join())plan.topics=last.topics;
    if(numbers.filter(Boolean).length>=2)plan.numbers=numbers;
    else if(followUp&&!layerNumber(question)&&Array.isArray(last.numbers)&&last.ids?.join()===ids.join())plan.numbers=last.numbers;
    return plan;
  }
  function collect(plan,loc,question,budget){
    if(!plan?.ids)return;
    const number=layerNumber(question);
    const data={
      focus:plan.topics?distinct(plan.topics.filter(Boolean)).join(' / '):plan.focus,
      scope:'本轮对比对象仅为下列模型。每项摘自对应图谱，层号分属各自模型。当前页面只用于理解指代，资料不足处标明未知。',
      models:plan.ids.map((id,i)=>material(byId.get(id),loc,question,plan.topics?.[i]||plan.focus,
        plan.numbers?plan.numbers[i]:number))
    };
    return fit(data,budget);
  }
  return {label,options,resolve,collect,directory};
}
