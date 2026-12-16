// Read registered graph data on demand. No navigation, network or study storage.
const clean=(s,n=140)=>String(s??'').replace(/<\/?[a-z][^>]*>/gi,' ').replace(/\s+/g,' ').trim().slice(0,n);
const key=s=>String(s??'').normalize('NFKC').toLowerCase().replace(/[\s_‐‑–—-]+/g,'');
const size=x=>JSON.stringify(x).length;
const distinct=xs=>[...new Set(xs)];
const familyNames={deepseek:['深度求索','ds'],glm:['智谱'],qwen:['千问','通义千问'],mimo:['小米'],
  kimi:['月之暗面'],minimax:['稀宇'],stepfun:['阶跃星辰','阶跃','step']};
const comparing=/对比|对照|比较|相比|比一下|异同|区别|差别|差异|不同|相同|相似|一样|哪个|优劣|谁更|compare|versus|\bvs\b/i;
const follow=/它们|两者|二者|三者|前者|后者|这两|这几|各自|分别|刚才|继续|再讲|接着|展开说|上面|^再详细|^详细一点|^深入|^为什么[呢?？]*$|举个例子|整理成表|用表格|呢[?？。]*$|^那|^还有|both|their|them|which|what about/i;
const inventory=/哪些(?:具体)?(?:模型|型号|系列)|(?:能看到|可以看到|支持|图谱里有|收录了|可对比).{0,8}(?:多少|几款|其他|其它)(?:个|款)?模型|what models|which models/i;

// Exact spellings take precedence over shorter names (GLM-5.3 vs GLM-5.3-Flash).
// A family without an exact version expands to all its published variants.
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
    // A registry series can differ from the product name (StepFun / Step 5).
    const long=key(m.name),prefix=[family,...nicknames].map(key).find(n=>n&&long.startsWith(n));
    const tail=prefix?long.slice(prefix.length):'';
    const simple=prefix?key(m.name.replace(/[- ]\d+b[- ]a\d+b$/i,'')).slice(prefix.length).replace(/(?:flashnext|flash|pro)$/,''):'';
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
  }
  return [...map].sort(([a],[b])=>b.length-a.length);
}
function mentions(q,table){
  // Expand only adjacent, coordinated variant names. Never interpret a standalone
  // "Pro" or an unrelated decimal as a model.
  const raw=q.normalize('NFKC').toLowerCase()
    // Mask the ordinary English noun in instructions, training and code.
    .replace(/\bstep[\s-]+by[\s-]+step\b|\b(?:training|optimizer|gradient|time|decoding|first|next|each|one|last|single|every|a|the)[\s-]+step\b(?![\s-]*\d)|(?:训练|优化器|迭代|第一个|每个|解码)\s*step\b|\bstep(?=\s*(?:计数|步数|大小|长度|函数|参数|学习率|的含义)|[\s-]+(?:size|count|function|number|decay|of|in)\b)|\bstep\s*\(/g,' ')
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
  ['稀疏索引',/索引|选块|块大小|块长|当前块|历史块|选择.{0,4}块|选位|选址|选取位置|选择稀疏位置|块选|微块|候选打分|块摘要|分组打分|indexer|index\b|block select|region score/i],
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
const layerNumbers=s=>distinct([...s.matchAll(/(?:\bL\s*|第\s*|layers\.)(\d{1,3})(?:\s*层|\b)/gi)].map(m=>m[1])).slice(0,6);
const layerNumber=s=>layerNumbers(s)[0];
function examples(m,v,number){
  if(!m.layerViews.includes(v))return [m.defaultLayer];
  const valid=m.levels(v);
  if(number!==undefined){
    return valid.filter(l=>m.label(l.id).match(/^L(\d+)/i)?.[1]===number).map(l=>l.id).slice(0,2);
  }
  const picks=new Map();
  for(const i of [m.defaultLayer,...m.searchLayers||[],...valid.map(l=>l.id)]){
    if(!m.validLayer(v,i))continue;
    const l=m.layers[i],type=[l.mode,l.dense,l.moe,l.ff,l.mem,l.p].join('/');
    if(!picks.has(type))picks.set(type,i);

  }
  return [...picks.values()];
}
// A local, per-plugin index. Cache one example per layer pattern and resolve exact
// layer queries separately. Only keep compact searchable strings, never chat logs.
const across=/全站|全图谱|(?:所有|全部|各种|多少款|哪(?:几|些|款|个)|其它|其他|不同|各|别的|每[个款]?)(?:的|款|个)?(?:模型|型号|系列|图谱|架构)|which models|all models|other models/i;
const namedMechanism=/\b(?:kda|gdn|qsa|dsa|csa2?|hca|msa|mla|gqa|swa|engram|dflash|dspark|mtp|mhc)\b/ig;
const pointing=/正在(?:读|看|学)|这里|这[一]?层|这个|这段|这块|本层|本模型|这个模型|当前(?!\s*(?:块|位置|词元|查询|时刻|窗口|token|key|kv))|该模块|此处|这一|刚选|接下来|学过|进度|已懂|这条|该层|上一个模型|this (?:layer|model|node)|here\b/i;
const overview=/总体|架构|总览|整体|全貌|结构|有哪些模块|参数量|规模|上下文长度|多少层|多大|overview|parameter count/i;
const stop=/^(?:语言|言模|大语|flash|pro|deepseek|kimi|qwen|glm|step|stepfun|mimo|minimax|next|the|at|on|is|this|what|why|how|are|in|for|can|and|compare|with|their|them|which|vs|model|models|does|use|all|about|不同|对比|比较|如何|差别|什么|区别|请问|效果|一下|为什么|哪些|模型|介绍|其他|这个|这些|还有|那个|解释|怎样|有没|没有|多少|常见|能否|原因|方式|原理|设计|讲讲|相关|实现|资料|公开|举例|真的|怎么|是否|需要|详细|现在|简要|目前|最新|知道|一下|注意|里面|一样|问题|几个|什么是|为什么是)$/;
function terms(q){
  const words=[];
  for(const part of q.toLowerCase().match(/[a-z][a-z0-9_.-]*|[\u3400-\u9fff]{2,}/g)||[]){
    if(part.length<2||stop.test(part)||/^[a-z]+\d/.test(part))continue;
    if(/^[a-z]/.test(part)){words.push(part);continue}
    if(part.length<=6)words.push(part);
    for(let i=0;i<part.length-1;i++)words.push(part.slice(i,i+2));
  }
  return distinct(words).filter(w=>!stop.test(w)).sort((a,b)=>b.length-a.length).slice(0,24);
}
const shortList=(xs,n=500)=>clean(Array.isArray(xs)?xs.flat().join(' '):xs,n);
function scan(m,number){
  const entries=[];
  for(const [view,label] of Object.entries(m.views)){
    const layered=m.layerViews.includes(view);
    if(number!==undefined&&!layered)continue;
    for(const i of examples(m,view,number)){
      const cat=m.catalog(i,0,0,view);
      for(const {id,sub} of m.makeGraph(view,i,false).nodes){
        const d=id&&cat[id];if(!d)continue;
        const name=clean(d.title),en=clean(d.en),path=clean(label);
        const heading=(name+' '+en).toLowerCase();
        const text=[sub,clean(d.desc,480),clean(d.note),shortList(d.rows),shortList(d.ins),shortList(d.outs),
          layerInfo(m,i,layered),shortList(d.eqs),shortList(d.w?.map(w=>w.key)),clean(d.snips?.[0]?.code,520)].join(' ').toLowerCase();
        entries.push({view,path,id,i,name,en,heading,text,layered,open:!!d.open});
      }
    }
  }
  return entries;
}
function layerInfo(m,i,enabled){
  const l=enabled&&m.layers[i];
  return l?[l.mode,l.note,shortList(l.detail,120)].join(' '):'';
}

// Retrieve a literal configuration property or weight without copying a whole
// configuration, tensor index, source file or another model's private state.
function literalFacts(m,q){
  const facts=[];
  for(const field of distinct(q.match(/[a-zA-Z][\w.]*[_.][\w.]+/g)||[]).slice(0,8)){
    if(/\.(weight|bias|scale|weight_scale_inv)$/.test(field)){
      try{
        const meta=m.weights?.meta?.(field);
        if(Array.isArray(meta)&&m.weights.shard(field))facts.push([clean(field,120),clean(JSON.stringify(meta),130)]);
      }catch{/* This key is absent. */}
    }else if(/^[a-z][a-z0-9_]+$/i.test(field)){
      for(const [prefix,obj] of [['',m.config],['text_config.',m.config?.text_config],['vision_config.',m.config?.vision_config]]){
        const value=obj?.[field];
        if(Object.hasOwn(obj||{},field)&&['number','string','boolean'].includes(typeof value))facts.push([prefix+clean(field,65),clean(value,100)]);
      }
    }
  }
  return facts.slice(0,5);
}
function rank(m,rows,loc,q,focus,number){
  const pattern=roles.find(([name])=>name===focus)?.[1],tokens=terms(q).map(word=>({
    word,test:/^[a-z]/.test(word)?new RegExp('(?:^|[^a-z0-9])'+word.replaceAll('.','\\.')+'(?=$|[^a-z0-9])') :null
  })),query=key(q);
  const mechanisms=distinct(q.toLowerCase().match(namedMechanism)||[]);
  const blocks=focus==='稀疏索引'&&/选块|块大小|块长|当前块|历史块|块选|每块|块数|块摘要|每组选|block(?:s| size| select)/i.test(q);
  const results=[];
  for(const row of rows){
    const {heading,text,path,name,en,view,i,id,open}=row;
    // A worked example of a partly filled block is useful when requested.
    // Its positional read count is not the model's maximum.
    if(m.id==='step-5'&&view==='blocks'&&id==='current'&&
       !/举例|例子|示例|例如|演示|位置\s*[\d,]+|\b8,?194\b|example/i.test(q)&&
       !(loc.id===m.id&&loc.view===view&&loc.topic===name))continue;
    const mechanism=mechanisms.some(term=>(heading+' '+path+' '+text).toLowerCase().includes(term));
    const match=pattern?.test(heading),inView=pattern?.test(path);
    const exact=[name,en].some(t=>key(t).length>=2&&query.includes(key(t)));
    const mentionsView=key(path).length>=2&&query.includes(key(path));
    const direct=focus==='架构总览'&&view==='overview';
    let score=(exact?55:0)+(mentionsView?16:0)+(match?22:0)+(inView?8:0)+(direct?12:0);
    let hit=0;
    for(const {word:term,test} of tokens){
      if(test?test.test(heading):heading.includes(term))hit+=term.length>2?20:12;
      else if(test?test.test(text):text.includes(term))hit+=term.length>2||/^(kv|复用|共享|重用|压缩)$/.test(term)?8:2;
    }
    if(mechanism)score+=32;
    // Include how scores are formed, what is kept, and how the budget is
    // counted. Projection names alone often contain more literal 'index' hits.
    if(blocks){
      if(/分组选块|选块与回读|块索引器|块选择|选块预算|block select/i.test(heading))score+=36;
      if(/组打分|块评分|块排名/.test(name))score+=20;
      if(/当前块|历史块|块内最大|块摘要|组打分|block (?:score|pool)/i.test(heading))score+=26;
      if(/当前块|块内最大|块大小|每块|块排名|块长|完整历史块/.test(text))score+=14;
      if(/当前块|名额|算在|预算|最多|多少个历史/i.test(q)&&/当前块|历史块|选块与回读/.test(name))score+=28;
    }
    if(!score&&hit<7&&number===undefined)continue;
    if(mechanisms.length&&!mechanism&&!exact&&!mentionsView&&!mechanisms.some(t=>String(m.summary).toLowerCase().includes(t)))continue;
    if(focus==='线性注意力'&&!match&&!inView&&!mechanism&&!/线性注意力|\bkda\b|\bgdn\b/i.test(text))continue;
    if(['混合专家','专家路由','路由专家','共享专家'].includes(focus)&&!match&&!inView&&!exact&&!mentionsView)continue;
    if(focus==='线性注意力'&&view==='layer'&&/线性注意力/.test(name))score+=25;
    score+=Math.min(50,hit);
    if(m.startNode[view]===id)score+=3;
    if(focus==='混合专家'&&view==='moe'&&/路由|共享|router|专家选择|潜空间降维/i.test(heading))score+=12;
    if(focus==='混合专家'&&/router|路由打分|专家选择|选择专家/i.test(heading))score+=10;
    if(focus==='注意力'&&view==='layer'&&match&&!/归一化|残差|写回|混合$/.test(name))score+=20;
    if(focus==='注意力'&&/归一化|残差|写回|前混合|后混合|视觉/.test(name+path))score-=15;
    if(focus==='稀疏索引'&&/索引|选位|选块/.test(name))score+=9;
    if(/复用|共享|重用|reuse|sharing/i.test(q)){
      if(/复用|重用|reuse|共用|共享.{0,5}(?:KV|索引)/i.test(heading+' '+text))score+=16;
      if(/复用|重用|reuse|共用/i.test(heading))score+=30;
    }
    if(number!==undefined&&view==='layer')score+=5;
    if(m.id===loc.id&&view===loc.view&&name===loc.topic&&(!row.layered||loc.slot===m.label(i)))score+=5;
    if(name===focus)score+=5;
    if(open&&match)score+=3;
    results.push({row,score});
  }
  const ranked=results.sort((a,b)=>b.score-a.score),used=new Set(),best=[];
  for(const {row,score} of ranked){
    if(used.has(row.name))continue;
    if(score<Math.max(7,best[0]?.score*.32||0))break;
    used.add(row.name);best.push({row,score});
    if(best.length===5)break;
  }
  return best;
}
function excerpt(m,row,q,section){
  const {name,path,layered,i,view,id}=row;
  const d=m.catalog(i,0,0,view)[id];
  const layer=layered?clean(m.label(i),32):undefined;
  const item={view:path,layer,mode:layered?clean(m.layers[i].mode,36):undefined,module:name,description:clean(d.desc,220),parameters:pairs(d.rows,6)};
  if(m.id==='step-5'&&view==='blocks'&&['current','top'].includes(id)){
    item.exampleNote='位置相关的例子，当前块只出现了部分词元。每组总计是这个位置的实际读取量。总上限见 blockBudget.maxTotalTokens。';
  }
  if(/公式|推导|计算式|formula/i.test(q)||section==='公式')item.equation=clean(d.eqs?.[0]?.[0],260);
  if(/维度|形状|输入|输出|shape|张量|权重|I\/O|weight/i.test(q)||section?.startsWith('I/O')){
    item.inputs=pairs(d.ins,3);item.outputs=pairs(d.outs,3);
    item.dimensions=Object.fromEntries(distinct([...d.ins,...d.outs].flatMap(r=>r[1].split(' '))).filter(s=>m.symbols[s]).slice(0,8).map(s=>[s,clean(m.symbols[s][0],18)]));
    if(/权重|weight/i.test(q))item.weights=d.w.slice(0,2).map(w=>[clean(w.key,110),w.dtype,w.shape]);
  }
  if(/实现|代码|源码|code\b|\.py\b/i.test(q)&&d.snips?.[0]?.code)item.implementation=String(d.snips[0].code).slice(0,440);
  return item;
}
// An implementation may use "topk" for blocks while a paper uses k for
// tokens. Bind the units to the verified checkpoint and its selection kernel.
// Never infer them just from a field name shared with an unrelated model.
function blockBudget(m){
  if(m.fromData)return;
  const cfg=m.config?.text_config||m.config;
  const config=m.links?.find(([,url])=>/^https:\/\/huggingface\.co\/[^?#]+\/config\.json$/.test(url))?.[1];
  if(m.id==='step-5'){
    const s=cfg?.sparse_config;
    if(s?.attention_impl!=='sparse_gqa'||!Number.isInteger(s.topk)||!Number.isInteger(s.region_block_size))return;
    const n=s.topk,b=s.region_block_size;
    if(n<1||b<1)return;
    return {config,field:'sparse_config.topk',unit:'完整历史块 / KV 组',
      tokensPerBlock:b,maxHistoryTokens:n*b,maxTotalTokens:(n+1)*b,
      rule:'Step 5 Preview 稀疏层按块选取，当前块的可见前缀额外加入。配置 topk 是块数，官方技术解读中以 token 表示的 k 已经等于 topk × region_block_size。',
      calculation:n+' 个历史块 × '+b+' token = '+(n*b)+' token，另加当前块 1–'+b+' token，总上限 '+(n*b)+' + '+b+' = '+((n+1)*b)+' token'};
  }
  if(m.id==='minimax-m3.1-flash'){
    const s=cfg?.sparse_attention_config;
    if(s?.sparse_local_block!==1||s.sparse_init_block!==0||!Number.isInteger(s.sparse_topk_blocks)||!Number.isInteger(s.sparse_block_size))return;
    const n=s.sparse_topk_blocks,b=s.sparse_block_size;
    if(n<1||b<1)return;
    return {config,field:'sparse_attention_config.sparse_topk_blocks',unit:'含当前块的总块数 / KV 组',
      tokensPerBlock:b,maxHistoryTokens:(n-1)*b,maxTotalTokens:n*b,
      rule:'当前块强制占一个名额，只读其因果可见部分。每组最多 '+n+' 块，共至多 '+(n*b)+' token。',
      calculation:(n-1)+' 个历史块 × '+b+' token = '+((n-1)*b)+' token，另读预算内的当前块 1–'+b+' token，总上限 '+((n-1)*b)+' + '+b+' = '+(n*b)+' token'};
  }
}
function reference(m,row){
  const view=row?.view||'overview',op=row?.id||m.startNode[view];
  const params=new URLSearchParams({model:m.id,view,op});
  if(row?.layered)params.set(m.stepNumbers?'step':'layer',row.i+(m.stepNumbers?1:0));
  const title=[m.name,row?.layered&&m.label(row.i),row?.name||m.views[view]].filter(Boolean).join(' · ');
  return {title,route:String(params)};
}
// Fit a fair share of the budget for every requested model. Wide searches
// retain the best excerpt or an explicit gap per model before adding detail.
function fit(data,budget){
  const docs=data.models;
  const fits=()=>size(data)<=budget;
  if(!fits())for(const doc of docs)delete doc.facts;
  if(!fits())for(const doc of docs)delete doc.summary;
  if(!fits()&&docs.length>4)for(const doc of docs)doc.modules.splice(1);
  while(!fits()&&docs.some(doc=>doc.modules.length>1)){
    const longest=docs.filter(doc=>doc.modules.length>1).sort((a,b)=>size(b)-size(a))[0];
    longest.modules.pop();
  }
  if(!fits())for(const doc of docs)delete doc.modes;
  if(!fits())for(const doc of docs){
    if(doc.focus!=='架构总览'&&doc.modules.length)delete doc.metrics;
    for(const item of doc.modules){
      item.description=clean(item.description,115);item.parameters=item.parameters.slice(0,3);
      delete item.inputs;delete item.outputs;delete item.weights;delete item.dimensions;
      if(item.implementation)item.implementation=clean(item.implementation,110);
      if(item.equation)item.equation=clean(item.equation,120);
    }
  }
  if(!fits())for(const doc of docs){
    if(doc.metrics)doc.metrics=doc.metrics.slice(0,4);
    for(const item of doc.modules){delete item.implementation;delete item.equation;delete item.parameters;item.description=clean(item.description,70)}
  }
  if(!fits())delete data.blockOrder;
  while(!fits()&&docs.length){docs.pop();data.partial=true}
  return data;
}
// Curated primary records are independent of the provider's web citations.
// Only known IDs can turn into links, including when a conversation is restored.
const literature=[
  ['1706.03762','Attention Is All You Need','Ashish Vaswani',/attention is all you need|transformer\s*(?:原始论文|原论文|原文)/i],
  ['2205.14135','FlashAttention','Tri Dao',/\bflash[ -]?attention(?:[ -]?1)?(?![ -]?\d)\b/i],
  ['2307.08691','FlashAttention-2','Tri Dao',/\bflash[ -]?attention[ -]?2\b/i],
  ['2407.08608','FlashAttention-3','Jay Shah',/\bflash[ -]?attention[ -]?3\b/i],
  ['2305.13245','GQA','Joshua Ainslie',/\bgqa\b|分组查询注意力/i],
  ['2405.04434','DeepSeek-V2','DeepSeek-AI',/deepseek[ -]?v2(?!\.\d)/i],
  ['2412.19437','DeepSeek-V3 Technical Report','DeepSeek-AI',/deepseek[ -]?v3(?!\.\d)/i],
  ['2606.19348','DeepSeek-V4','DeepSeek-AI',/deepseek[ -]?v4(?!\.\d)/i],
  ['2606.13392','MiniMax Sparse Attention','Xunhao Lai',/minimax sparse attention|\bmsa\b/i],
  ['2510.26692','Kimi Linear','Kimi Team',/kimi[ -]?linear/i]
];
function papersFor(ids){
  if(!Array.isArray(ids))return [];
  return literature.filter(([id])=>ids.includes(id)).map(([id,title,author])=>({
    title,firstAuthor:author,preprintYear:2000+Number(id.slice(0,2)),url:'https://arxiv.org/abs/'+id
  }));
}
function requestedPapers(q){
  const request=/论文|文献|原文|作者|年份|首发|哪年|技术报告|arxiv|authors?|papers?|publications?/i.test(q);
  return literature.filter(([id,,,title])=>q.includes(id)||request&&title.test(q)).map(([id])=>id);
}

export function createRetriever(list){
  const byId=new Map(list.map(m=>[m.id,m])),table=aliases(list),index=new Map();
  // Check only an unambiguous, two-sided reversal in a plain sentence.
  // Do not rewrite questions, negations, quoted code, tables or outside topics.
  function checkBlockOrder(answer,context){
    const order=context.retrieval?.blockOrder;
    if(!order||answer.includes('\x60\x60\x60'))return answer;
    const {larger,smaller,summary}=order;
    const large=/大块|块(?:长|粒度)?(?:更|较)?大|粒度(?:更|较)?粗/;
    const small=/小块|块(?:长|粒度)?(?:更|较)?小|粒度(?:更|较)?细/;
    return answer.replace(/[^。！\n]+。?/g,sentence=>{
      if(sentence.length>360||/[|？?不非否错误假如`]/.test(sentence)||!large.test(sentence)||!small.test(sentence))return sentence;
      const {ids,clauses}=mentions(sentence,table);
      if(ids.length!==2||!ids.includes(larger)||!ids.includes(smaller))return sentence;
      const big=clauses.get(larger),little=clauses.get(smaller);
      if(!small.test(big)||large.test(big)||!large.test(little)||small.test(little))return sentence;
      return summary;
    });
  }
  function search(loc,question,previous,previousModel,quote=''){
    const allowed=m=>!m.fromData||m.id===loc.id;
    const visible=list.filter(allowed);
    const found=mentions(question,table);
    const explicit=distinct([...found.ids,...found.unclear.flat()]);
    const compare=comparing.test(question);
    const global=across.test(question)||inventory.test(question)||
      !!(roleOf(question)&&/所有|全部|哪些|哪几|哪款|有哪些/.test(question));
    const last=previous?.state==='done'&&(previous.retrieval||previous.comparison);
    const namedPapers=requestedPapers(question);
    // Short questions about a previous choice often omit both the subject
    // and a pronoun, e.g. “当前块算在预算内吗？”.
    const budgetFollow=['稀疏索引','稀疏注意力'].includes(last?.focus)&&
      /当前块|历史块|块大小|块长|每组|选块预算|名额|索引头/.test(question);
    const followUp=last&&!namedPapers.length&&!explicit.length&&!global&&!quote&&!pointing.test(question)&&
      (budgetFollow||follow.test(question)||/^(?:再看|再说)/.test(question))&&!/只(?:看|讲|说|解释)|不(?:需要|用|再)?对比/.test(question);
    const changeModel=explicit.length&&last&&/^(?:换成|那|再看)|呢[?？。]*$/.test(question);
    const prior=followUp||changeModel?last.focus:undefined;
    let ids=explicit.filter(id=>allowed(byId.get(id)));
    const excluded=ids.length!==explicit.length;
    const back=previousModel&&byId.has(previousModel)&&allowed(byId.get(previousModel))&&/(上一个|上个|刚才的?|之前的?)模型/.test(question);
    if(back)ids=distinct([...ids,previousModel]);
    if(!ids.length&&followUp&&Array.isArray(last.ids))ids=last.ids.filter(id=>byId.has(id)&&allowed(byId.get(id)));
    const q=question+' '+quote;
    const requested=layerNumbers(question),number=requested[0];
    const methods=distinct(question.toLowerCase().match(namedMechanism)||[]).slice(0,4);
    const internal=requested.length>1||methods.length>1;
    const local=!!quote||pointing.test(question)||!ids.length&&!global&&!followUp&&(
      number!==undefined||/^(?:为什么[呢？?]*$|怎么理解[呢？?]*$|它(?:是什么|有什么用|怎么|为什么)|怎么做的|举个例子|举例说明|解释一下[？?]*$|详细讲讲[？?]*$|输入和输出的维度怎么变|再深入一点|继续讲解|这样做)/.test(question)||
      /上面|下一个|本页|从哪开始|公式里|学什么|走一遍|看不懂|推荐问题/.test(question)||
      loc.topic?.length>=2&&question.includes('「'+loc.topic+'」'));
    const implicitPeer=/^(?:比较|对比|跟|与|和|相比)|相比|比起来|[与和跟].*(?:区别|不同|差异)|^compare/i.test(question);
    const includeHere=local||!!(compare&&implicitPeer&&!internal&&!followUp&&!global&&
      (ids.length===1||found.unclear.length===1&&!found.ids.length));
    if(includeHere&&(!global||ids.length))ids=distinct([loc.id,...ids]);
    if(ids.length&&/其他模型|其它模型|其他架构|别的模型|other models/i.test(question)){
      ids=distinct([...ids,...visible.map(m=>m.id)]);
    }
    const broad=!ids.length&&!excluded;
    let focus=roleOf(q)||(overview.test(q)?'架构总览':prior);
    if(!focus&&includeHere)focus=scopeOf(loc,q,prior);
    if(!focus&&(!broad||global))focus='架构总览';
    const parts=ids.map(id=>found.clauses.get(id)||'');
    const topics=parts.map(roleOf),numbers=parts.map(layerNumber);
    const same=followUp&&Array.isArray(last.ids)&&last.ids.join()===ids.join();
    const perTopic=topics.filter(Boolean).length>=2?topics:same&&!roleOf(q)&&Array.isArray(last.topics)?last.topics:undefined;
    const perLayer=numbers.some(Boolean)&&numbers.filter(Boolean).length>=2?numbers:
      same&&!number&&Array.isArray(last.numbers)?last.numbers:undefined;
    const layers=ids.length===1&&requested.length>1?requested:
      same&&!number&&Array.isArray(last.layers)?last.layers.filter(l=>/^\d{1,3}$/.test(l)).slice(0,6):undefined;
    const papers=namedPapers.length?namedPapers:followUp&&Array.isArray(last.papers)?last.papers:[];
    const primary=papersFor(papers);
    const selected=broad?(primary.length?[]:visible):ids.map(id=>byId.get(id)).filter(Boolean);
    const ranked=selected.map((m,k)=>{
      const topic=perTopic?.[k]||focus;
      const layer=perLayer?perLayer[k]:number;
      const literals=literalFacts(m,q);
      let matches=[],failed=false;
      try{
        if(layer===undefined&&!index.has(m.id))index.set(m.id,scan(m));
        const rows=n=>n===undefined?index.get(m.id):scan(m,n);
        if(layers){
          matches=layers.flatMap(n=>rank(m,rows(n),loc,q,topic,n).slice(0,1));
        }else if(methods.length>1&&!perTopic){
          const candidates=rows(layer);
          matches=methods.flatMap(term=>rank(m,candidates,loc,term,roleOf(term),layer).slice(0,1));
        }else matches=rank(m,rows(layer),loc,q,topic,layer);
      }catch{failed=true}
      const score=(matches[0]?.score||0)+(literals.length?100:0);
      return {m,topic,layer,matches,score,literals,failed};
    });
    let picked=ranked;
    if(broad){
      picked=ranked.sort((a,b)=>b.score-a.score);
      if(!global)picked=picked.filter(r=>r.score>=Math.max(focus?10:16,ranked[0]?.score*.48)).slice(0,5);
    }
    const state={ids:picked.map(r=>r.m.id),focus,topics:perTopic,layers,papers:primary.length?papers:undefined,
      numbers:perLayer||(number!==undefined?picked.map(()=>number):undefined)};
    const refs=[];
    function collect(budget){
      const data={focus:perTopic?distinct(perTopic.filter(Boolean)).join(' / '):methods.length>1?methods.join(' / '):focus,
        primaryPapers:primary.length?primary:undefined,
        scope:primary.length?'图谱收录的原始文献，按标题或编号匹配。区分预印本年份与正式发表年份，区分图谱原文和本轮实际查到的网页。':!picked.length?'开放问题，未找到直接相关的图谱资料':broad&&!global?'全站检索的相关示例，非完整清单':
          broad?'全部公开图谱，按相关性排序':'按问题指定的型号检索',
        models:picked.map(({m,topic,layer,matches,literals,failed})=>{
          const modes={};
          for(const l of m.layers){const mode=clean(l.mode,32);modes[mode]=(modes[mode]||0)+1}
          const doc={model:clean(m.name,66),focus:topic,summary:clean(m.summary),metrics:pairs(m.metrics,6),
            modes:Object.entries(modes).slice(0,9),facts:pairs(m.facts,8)};
          if(literals.length)doc.exact=literals;
          if(picked.length<=4&&['稀疏索引','稀疏注意力'].includes(topic)&&matches.length&&
            matches.some(({row})=>row.view==='indexer'||row.view==='sparse'||row.view==='blocks'||/分组选块/.test(row.name))){
            doc.blockBudget=blockBudget(m);
          }
          const count=layers?.length||(picked.length>5?1:picked.length>2?3:5);
          doc.modules=matches.slice(0,count).map(({row})=>excerpt(m,row,q,includeHere?loc.section:''));
          if(failed)doc.note='只能读取概览。';
          else if(!doc.modules.length&&!literals.length)doc.note=layer!==undefined?'未匹配到指定层。':'未匹配到对应模块。';
          return doc;
        })};
      if(data.models.length===2&&data.models.every(m=>m.blockBudget)){
        const [big,small]=[...data.models].sort((a,b)=>b.blockBudget.tokensPerBlock-a.blockBudget.tokensPerBlock);
        const a=big.blockBudget.tokensPerBlock,b=small.blockBudget.tokensPerBlock;
        if(a>b)data.blockOrder={
          larger:picked[data.models.indexOf(big)].m.id,smaller:picked[data.models.indexOf(small)].m.id,
          summary:big.model+' 的块更大（每块 '+a+' token），'+small.model+' 的块更小（每块 '+b+' token）。'
        };
      }
      if(excluded)data.note='其他页面的自定义图谱未参与检索。';
      fit(data,budget);
      refs.length=0;
      for(const [k,doc] of data.models.entries()){
        const {m,matches}=picked[k];
        if(doc.modules.length||doc.exact||doc.focus==='架构总览'){
          const ref=reference(m,doc.modules.length?matches[0].row:null);
          if(doc.blockBudget)ref.calculation=doc.blockBudget.calculation;
          refs.push(ref);
        }
      }
      if(data.models.length<=3)for(const [k,doc] of data.models.entries()){
        const {m,matches}=picked[k];
        for(const {row} of matches.slice(1,doc.modules.length))refs.push(reference(m,row));
      }
      return data;
    }
    return {includeHere,state,refs,collect};
  }
  return {search,papersFor,checkBlockOrder};
}
