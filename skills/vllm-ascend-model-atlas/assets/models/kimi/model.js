"use strict";
// The 1-based layer lists in Kimi-K3.1-Pro are normalized once to the
// zero-based IDs in the checkpoint. Attention residuals use groups of 12 layers.
(() => {
  const [{config,hf,hub,sha,weights,weight,count}]=kimi31Checkpoints;
  const tc=config.text_config;
  const rev='c0baa60a1d83834f78f48697d86de013640f66d3';
  const base='https://github.com/vllm-project/vllm/blob/'+rev+'/vllm/';
  const path=base+'models/kimi_k3/nvidia/';
  const refs={m:path+'model.py',k:path+'kda.py',d:path+'dsa.py',r:path+'ops/attn_res.py',
    v:base+'model_executor/models/kimi_k25_vit.py',a:base+'model_executor/layers/activation.py'};
  const blog='https://www.kimi.com/en/blog/kimi-k3-1-pro',cfg=['模型配置',hub+'config.json'],card=['模型卡',hub+'README.md'];
  const layerCount=tc.num_hidden_layers,group=tc.attn_res_block_size;
  const dsa=new Set(tc.dsa_config.dsa_layers.map(i=>i-1));
  const layers=Array.from({length:layerCount},(_,id)=>{
    const sparse=dsa.has(id),mode=sparse?'DSA':'KDA';
    const block=Math.floor(id/group),fresh=id%group===0;
    const first=block*group,last=Math.min(layerCount-1,first+group-1);
    const ff=id?'Latent MoE':'Dense';
    return {id,sparse,mode,block,fresh,first,last,color:sparse?'blue':'teal',
      note:(sparse?'Gated DSA':'KDA')+' · '+ff+' · 第 '+(block+1)+' 块',
      detail:[id+1,sparse?'本层 Top-2048':'递归状态',ff,'L'+first+'–'+last+(fresh?' · 写槽 '+block:'')]};
  });
  const views={overview:'架构总览',input:'输入与嵌入',vision:'MoonViT-V2',layer:'解码层',res:'跨深度残差',
    kda:'线性注意力',state:'状态递推',dsa:'门控稀疏注意力',index:'稀疏选位',mla:'潜在注意力',
    dense:'稠密前馈',moe:'潜空间专家',expert:'路由专家',shared:'共享专家',packed:'MXFP4 存储',head:'输出头'};
  const startNode={overview:'body',input:'merge',vision:'vit',layer:'attention',res:'resScore',
    kda:'update',state:'write',dsa:'index',index:'indices',mla:'decode',dense:'situ',moe:'downLatent',
    expert:'situ',shared:'situ',packed:'pack',head:'readAll'};
  const parents={input:['overview','merge'],vision:['input','vision'],layer:['overview','body'],
    res:['layer','resA'],kda:['layer','attention'],state:['kda','update'],dsa:['layer','attention'],
    index:['dsa','index'],mla:['dsa','mla'],dense:['layer','ff'],moe:['layer','ff'],expert:['moe','routed'],
    shared:['moe','shared'],packed:['expert','gate'],head:['overview','out']};
  const layerViews=Object.keys(views).filter(v=>!['overview','input','vision','head'].includes(v));
  function validLayer(v,i){
    if(!layers[i])return false;
    if(['kda','state'].includes(v))return !layers[i].sparse;
    if(['dsa','index','mla'].includes(v))return layers[i].sparse;
    if(v==='dense')return i===0;
    if(['moe','shared','expert','packed'].includes(v))return i>0;
    return true;
  }
  const nav=[
    {label:'输入与嵌入',ic:'input',view:'input',tone:'mint',children:[
      {label:'文本嵌入',view:'input',node:'text'},{label:'MoonViT-V2',view:'vision',badge:'×27'},{label:'图像投影',view:'vision',node:'project'}]},
    {label:'解码主干',ic:'layers',view:'layer',tone:'blue',badge:'×93',expanded:true,children:[
      {label:'稠密层',view:'layer',layer:0,range:[0,0],badge:'L0'},
      {label:'混合注意力',view:'layer',layer:1,range:[1,90],badge:'L1 – 90'},
      {label:'连续 DSA',view:'layer',layer:91,range:[91,92],badge:'L91 – 92'}]},
    {label:'输出头',ic:'output',view:'head',tone:'gold'},
    {section:'注意力与残差'},
    {label:'跨深度残差',ic:'layers',view:'res',tone:'pink',badge:'AttnRes'},
    {label:'线性注意力',ic:'wave',view:'kda',tone:'teal',badge:'×69',children:[
      {label:'短卷积',view:'kda',node:'conv'},{label:'状态递推',view:'state'},{label:'全秩输出门',view:'kda',node:'gateK'}]},
    {label:'门控稀疏注意力',ic:'grid',view:'dsa',tone:'blue',badge:'×24',expanded:true,children:[
      {label:'稀疏选位',view:'index',badge:'Top-k'},{label:'潜在注意力',view:'mla',badge:'NoPE'},{label:'输出门控',view:'dsa',node:'gateD'}]},
    {section:'前馈网络'},
    {label:'稠密前馈',ic:'square',view:'dense',tone:'teal',badge:'L0'},
    {label:'潜空间专家',ic:'graph',view:'moe',tone:'purple',badge:'896 选 16',children:[
      {label:'路由专家',view:'expert',badge:'MXFP4'},{label:'共享专家',view:'shared',badge:'×2'},{label:'权重打包',view:'packed',badge:'4 bit'}]}
  ];
  const symbols={
    B:['B','批大小'],S:['S','包含视觉占位位置的输入长度'],T:['T','当前可见的前缀长度'],H:[7168,'语言隐藏宽度'],V:[163840,'词表大小'],
    P:['P','单张图像的视觉块数'],Y:['P/4','单张图像合并后的视觉位置数'],W:[1024,'视觉隐藏宽度'],L:[93,'主干层数'],
    N:[96,'KDA 与稀疏注意力的头数'],D:[128,'KDA 每头宽度、DSA 内容键宽度与值宽度'],F:[192,'DSA 的查询和完整键宽度'],R:[64,'跨头共享的独立键通道，NoPE 不旋转'],
    Q:[1536,'查询投影秩'],C:[512,'KV 内容潜向量维度'],I:[32,'索引查询头数'],J:[128,'索引头宽度'],K:['≤2048','因果候选位置数'],
    G:['1–9','当前 AttnRes 的历史块和局部前缀总数'],E:[896,'每层路由专家总数'],A:[16,'激活路由专家数'],U:[3584,'路由分支的潜空间宽度'],
    M:[3072,'单个专家中间宽度'],Z:['Z','分配到所选专家的位置数'],ε:[1e-5,'RMSNorm 稳定项']
  };
  weights.placeholder='如 layers.92.self_attn.indexer 或 experts.895';
  weights.note='路由专家使用 MXFP4，每个 U8 打包两个 4 位权重。每 32 个权重另存一份缩放码。';
  const t=String.raw,rows=s=>s.split('|').map(pair=>pair.split('~'));
  const resEq=t`u=\sum_{j}\operatorname{softmax}_j(w^\top\operatorname{RMSNorm}(b_j))\,b_j`;
  const situ=t`h=4\tanh(g/4)\odot\sigma(g)\odot25\tanh(u/25)`;
  const deltaEq=t`S_t=\bar S_t+\beta_t k_t(v_t-\bar S_t^\top k_t)^\top`;
  const scoreEq=t`s_j=\sum_{h=1}^{32}w_h\,\operatorname{ReLU}\left(\langle q_h^I,k_j^I\rangle\right)`;
  const gateEq=t`y=W_o[\sigma(W_g x)\odot\operatorname{concat}_h(o_h)]`;
  function catalog(i=3,e=0,v=0,view='overview'){
    const l=layers[i],mods={},model='language_model.model.',x='隐藏状态~B S H',now='当前层~L'+i;
    const bind=(root,...keys)=>keys.map(k=>weight(root+k));
    const at=j=>model+'layers.'+j+'.',block=(...k)=>bind(at(i),...k);
    const mo=(...k)=>bind(at(i||1)+'block_sparse_moe.',...k);
    const routed=(...k)=>mo(...k.map(key=>'experts.'+e+'.'+key));
    const sparse=(...k)=>bind(at(l.sparse?i:3)+'self_attn.',...k);
    const lin=(...k)=>bind(at(l.sparse?0:i)+'self_attn.',...k);
    const vit=(...keys)=>bind('vision_tower.encoder.blocks.'+v+'.',...keys);
    const make=(tone,ic)=>(id,title,en,desc,r,input,output,eq,note,code,ref,extra={})=>{
      const [f,a,b]=ref,url=refs[f]+'#L'+a+'-L'+b;
      mods[id]={id,title,en,tone,ic,desc,rows:rows(r),ins:rows(input),outs:rows(output),
        eqs:[[eq,note],...(extra.more||[])],snips:[{n:'伪代码 · '+en,code,url,label:refs[f].split('/').at(-1)+' · L'+a+'–'+b}],
        links:[cfg,['vLLM 实现',url]],w:[],...extra};
    };
    const inp=make('mint','input'),vis=make('teal','vision'),main=make('blue','layers'),res=make('pink','layers');
    const kda=make('teal','wave'),dsa=make('blue','grid'),idx=make('mint','search'),moe=make('purple','graph'),head=make('gold','output');
    const layerRef=['m',803,954],moeRef=['m',417,568],stateRef=['k',1007,1094],attRef=['d',425,573],resRef=['m',966,1028],mixRef=['r',67,160];
    inp('text','文本嵌入','Token Embedding','分词后按 ID 查找每个位置对应的语言向量。输入表与输出矩阵权重独立。',
      '词表~163,840|宽度~7,168|BOS / EOS~163584 / 163586','Token ID~B S',x,t`X_{b,s}=W_{\rm emb}[t_{b,s}]`,
      '文本词表按配置中的实际行数展示。','x = embed_tokens(input_ids)',['m',1083,1180],
      {open:'input',openNode:'text',art:'text',w:bind(model,'embed_tokens.weight')});
    vis('vision','视觉输入','MoonViT-V2','图像经 27 层视觉编码器处理，合并空间位置后再投影到语言宽度。图中使用单张图像说明。',
      '编码器~401M|视觉深度~27|通道~1,024|每块~14 × 14','图像块~P 3 14 14','视觉位置~Y H',
      t`Z_v=\operatorname{Project}(\operatorname{Merge}(V_{26}\circ\cdots\circ V_0(Z_0)))`,
      '401M 为模型卡中视觉编码器的标称规模。','z = moonvit(image)\ny = projector(merge(z))',['m',1890,1951],
      {art:'vision',open:'vision',links:[card,cfg]});
    inp('merge','图文融合','Embedding Merge','占位符为图像序列留出空间。把与文本同宽的结果写入这些位置，再进入解码器。纯文本请求省略图像处理。',
      '占位符 ID~163605|合并后宽度~7,168|输入~文本、图像',x+'|图像特征~Y H',x,t`X[t=163605]\gets Z_v`,
      '一张图像对应多个语言序列位置。','x = embed(ids)\nx[ids == 163605] = visual_features',['m',1849,1960],{open:'input',art:'fuse'});
    const z='视觉特征~P W';
    vis('patch','图像切块','Patch Embedding','对 14 × 14 的 RGB 图像块做投影。位置嵌入按目标网格进行双线性插值。',
      '图像块~14 × 14|基础位置表~64 × 64|通道~1,024','图像块~P 3 14 14',z,
      t`Z_0=\operatorname{Conv}_{14\times14}(I)+\operatorname{Interp}(P_{\rm pos})`,
      '单图在空间网格内定位。','z = patch_proj(patches) + bilinear(pos_embed, grid)',['v',101,225],
      {w:bind('vision_tower.patch_embed.','proj.weight','pos_emb.weight')});
    vis('vit','视觉注意力','Vision Attention','合并 QKV 投影输出 4,608 个分量，每组有 12 个 128 维头。注意力输出再从 1,536 维投影回 1,024 维。',
      '视觉层~'+v+' / 26|注意力头~12|每头~128',z,z,t`Z'=Z+W_o[\operatorname{softmax}(QK^\top/\sqrt{128})V]`,
      '注意力的总头宽大于视觉主干宽度。','q,k,v = split(qkv(norm0(z)), 3)\nz += out(vision_attention(q,k,v))',['v',346,506],
      {vision:true,w:vit('norm0.weight','wqkv.weight','wo.weight')});
    vis('vff','视觉前馈','Vision MLP','视觉塔每个块使用两层线性映射和 GELU，保留残差路径。可按视觉层号切换权重。',
      '视觉层~'+v+' / 26|中间宽度~4,096|激活~GELU',z,z,t`Z''=Z'+W_1\operatorname{GELU}(W_0\operatorname{Norm}(Z'))`,
      '视觉编码器的激活与语言主干不同。','z += fc1(gelu(fc0(norm1(z))))',['v',298,345],{vision:true,w:vit('norm1.weight','mlp.fc0.weight','mlp.fc1.weight')});
    vis('space','空间合并','Spatial Merge','视觉塔末端归一化后，把相邻 2 × 2 的特征排在一起。对单张图片，合并后的位置数减少到四分之一。',
      '空间合并~2 × 2|每组~4 × 1,024',z,'合并结果~Y 4096',t`Y=P/4,\quad Z'_j=[Z_{j,1};Z_{j,2};Z_{j,3};Z_{j,4}]`,
      '这里按相邻位置重排，无需额外的投影参数。','z = final_norm(z)\nz = group_2x2(z).reshape(-1,4096)',['v',633,654],
      {w:bind('vision_tower.encoder.','final_layernorm.weight')});
    vis('project','图像投影','PatchMergerV2','两次线性变换之间应用 GELU，最后对 7,168 维特征做 RMSNorm。',
      '输入~4,096|中间层~4,096|输出~7,168','合并结果~Y 4096','视觉位置~Y H',t`Z_v=\operatorname{RMSNorm}(W_2\operatorname{GELU}(W_0Z'))`,
      '该模块使视觉位置与输入词向量同宽。','visual = post_norm(proj2(gelu(proj0(z))))',['v',868,932],{w:bind('mm_projector.','proj.0.weight','proj.2.weight','post_norm.weight')});
    main('body','混合注意力主干','KDA + Gated DSA','前 92 层由 23 组「三层 KDA、再一层 Gated DSA」组成。最后再接一层 DSA，于是 L91 和 L92 都能直接检索长前缀。L0 使用稠密前馈，其余 92 层使用潜空间专家。',
      '层数~93|KDA / DSA~69 / 24|主干宽度~7,168|残差分块~每 12 层',x,x,
      t`\mathcal D=\{4j+3\mid0\le j\le22\}\cup\{92\}`,
      '图谱与权重键从 0 开始。配置 dsa_layers 从 1 开始，因此需要减 1。',
      'dsa_ids = {n-1 for n in dsa_layers}\nfor i in range(93):\n    attn = dsa[i] if i in dsa_ids else kda[i]\n    x = block(x, attn, dense if i==0 else moe[i])',layerRef,
      {art:'decoder',open:'layer',openLayer:3,range:[0,92],ticks:[0,23,47,71,92],links:[card,cfg],
        sources:[['L0 · 稠密','layer','ff',0],['L3 · 首次 DSA','layer','attention',3],['L92 · 末层','layer','attention',92]]});
    res('depth','注意力残差','Block AttnRes','每个位置沿层深维护历史块与当前前缀。注意力和前馈子层分别学习如何读出它们，输出头前还有一次独立读出。',
      '分组大小~12 层|历史槽位~8|末组~L84–92',x,x,resEq,
      'bⱼ 是当前 token 的不同深度表示。权重对块归一化，与检索其他 token 的注意力相互独立。',
      'banks, prefix = [], embedding\nfor layer in layers:\n    prefix = attn_res_block(layer, banks, prefix)',resRef,
      {art:'loop',open:'res',openLayer:12,sources:[['L12 · 首次跨块','res','bank',12],['末端读出','head','readAll',92]]});
    head('out','文本输出','LM Head','末端跨块读出后做 RMSNorm，使用独立的输出矩阵预测下一个词元。此版检查点的 num_nextn_predict_layers 为 0。',
      '序列上限~1,048,576|词表~163,840|额外预测层~0',x,'词表分数~B S V',
      t`z=W_{\rm lm}\operatorname{Norm}(u)`,'u 是最终深度混合后的表示。','u = output_attn_res(banks, prefix)\nlogits = lm_head(norm(u))',['m',1406,1445],{art:'out',open:'head',w:bind('language_model.','lm_head.weight','model.norm.weight')});

      // At L0, L12, ... the attention input also becomes a completed slot.
    const bCount=Math.ceil(i/group),mCount=l.block+1,bLabel='L'+l.first+' – '+l.last;
    const slot=s=>'槽位 '+s+' · '+(s===0?'嵌入':'L'+((s-1)*12)+'–'+(s*12-1));
    for(const a of [true,false]){
      const prefix=a?'self_attention_res_':'mlp_res_';
      const n=a?bCount:mCount;
      res(a?'resA':'resF',a?'注意力前读出':'前馈前读出',a?'Attention Read':'FFN Read',
        (a&&l.fresh?'先读取历史与进入本层的前缀，同时把该前缀固化为新槽位。':'将当前块前缀与已写入的历史槽位共同打分。')+'读出结果经过本子层独立的 RMSNorm。',
        now+'|历史槽位~'+n+'|含当前前缀~'+(n+1)+' 个来源','残差来源~B S G H',x,resEq,
        '评分的 RMSNorm 与读出后预归一化使用不同的增益。','u = attn_res(history, prefix, score_weight)\nx = sublayer_norm(u)',resRef,
        {open:'res',w:block(prefix+'norm.weight',prefix+'proj.weight',a?'input_layernorm.weight':'post_attention_layernorm.weight')});
    }
    const kMode=!l.sparse;
    (kMode?kda:dsa)('attention',kMode?'线性注意力':'门控稀疏注意力',kMode?'Kimi Delta Attention':'Gated DSA',
      kMode?'通过通道衰减与差分写入更新有限大小的状态矩阵。':'检索至多 2,048 个历史位置，在潜在注意力输出上施加全秩门控。',now+'|配置层号~'+(i+1)+'|头数~96',x,x,
      kMode?t`o_t=S_t^\top q_t/\sqrt{128}`:gateEq,kMode?'每头独立维护状态。':'输出门在投影回主干之前施加。',
      kMode?'y = kda(x, conv, state)':'y = gated_dsa(x, cache)',layerRef,{open:kMode?'kda':'dsa'});
    res('appendA','块内累加','Attention Delta',l.fresh?'进入新块后，上一块的表示已经保存。用本层注意力输出作为新前缀。':'把注意力输出加到块内前缀，再交给前馈子层做跨块读出。',
      now+'|所在块~'+bLabel+'|开始新块~'+(l.fresh?'是':'否'),l.fresh?'注意力结果~B S H':x+'|注意力结果~B S H','前缀~B S H',
      l.fresh?t`s'\gets y_A`:t`s'\gets s+y_A`,'块边界写槽在本层注意力读取时进行。',l.fresh?'prefix = attn_out':'prefix += attn_out',resRef);
    moe('ff',i?'潜空间专家':'稠密前馈',i?'Latent MoE':'Dense SiTU-GLU',i?'路由专家仅在 3,584 维空间内执行，两个共享专家仍读取完整的 7,168 维输入。':'仅 L0 使用一个覆盖所有位置的稠密网络。后续 92 层使用混合专家。',
      now+'|中间宽度~'+(i?'3,072 / 专家':'33,792')+'|激活~SiTU-GLU',x,x,
      i?t`y=E_s(x)+W_u\operatorname{Norm}\left(\sum_{e\in A}a_eE_e(W_dx)\right)`:situ,
      i?'路由结果在升维前归一化。':'门和内容同时使用平滑限幅。',i?'y = shared(x) + up(norm(routed(down(x))))':'y = dense(x)',layerRef,{open:i?'moe':'dense'});
    res('appendF','累加前馈结果','FFN Delta','将前馈输出累加到块内前缀。参考后端可延迟到下一次读出时完成这一步加法。',
      now+'|下一次读出~'+(i===92?'输出头':'L'+(i+1)),'前缀~B S H|前馈输出~B S H','更新前缀~B S H',t`s''=s'+y_F`,'跨块注意力改变子层输入，局部前缀保留块内累加。',
      'prefix += ffn_output',mixRef);
    res('bank','历史块存储','Block States','L0 记录输入嵌入，L12、24、…、84 记录上一块的末端前缀。当前 L'+i+' 的注意力可以读取 '+bCount+' 个历史槽以及当前前缀。',
      now+'|当前块~'+bLabel+'|前馈可读历史~'+mCount+' 个|边界动作~'+(l.fresh?'写入槽 '+l.block:'继续累加'),x,'历史与当前前缀~B S G H',
      t`n_A=\lceil i/12\rceil,\quad n_F=\lfloor i/12\rfloor+1`,'n 表示不含当前前缀的历史槽位数。',
      'readable = ceil(i / 12)\nif i % 12 == 0:\n    bank[i//12] = prefix',resRef,
      {sources:[...Array.from({length:bCount},(_,b)=>[slot(b),'layer',b?'appendF':'resA',b?b*12-1:0]).slice(-2),['块末 L'+l.last,'layer','appendF',l.last]]});
    res('resScore','按深度打分','Depth Scores','对每个历史向量和当前前缀分别做 RMSNorm，再与子层自己的打分向量做内积。评分只在同一 token 的候选深度之间比较。',
      now+'|注意力候选~'+(bCount+1)+'|前馈候选~'+(mCount+1),'来源~B S G H','分数~B S G',t`z_j=w^\top \operatorname{RMSNorm}(b_j)`,'存储的投影是每个子层一行 7,168 维权重。',
      'scores = score_proj(score_norm(stack(sources)))',mixRef,
      {w:block('self_attention_res_proj.weight','self_attention_res_norm.weight','mlp_res_proj.weight','mlp_res_norm.weight')});
    res('resMix','跨深度读出','Weighted Read','沿来源维进行 Softmax，用得到的系数混合原始向量。只有一个来源时权重就是 1。',
      '归一化轴~深度来源|读出宽度~7,168','分数~B S G|原始向量~B S G H',x,resEq,'归一化用于打分，值分支使用原始向量。',
      'u = sum(softmax(scores)*sources, dim=depth)',mixRef);
    res('resNorm','子层归一化','Pre-Norm','读出的向量经过独立的预归一化，送入对应的注意力或前馈计算。',
      '宽度~7,168|ε~10⁻⁵',x,x,t`x=\frac{u\odot\gamma}{\sqrt{\|u\|^2/H+\epsilon}}`,'两处预归一化分别保存参数。','x = rms_norm(u)',resRef,{w:block('input_layernorm.weight','post_attention_layernorm.weight')});

    const state='状态~B N D D',kWidth='头数~96|每头~128',kSeq='B S N D';
    kda('qkv','三路投影','KDA QKV','每个位置从 7,168 维分别生成查询、键和值。每路拆成 96 个 128 维头。',
      kWidth+'|投影宽度~12,288',x,'Q、K、V~3 '+kSeq,t`(q_t,k_t,v_t)=(W_qx_t,W_kx_t,W_vx_t)`,
      '线性注意力使用独立的 Q、K、V 权重。','q,k,v = q_proj(x),k_proj(x),v_proj(x)',['k',952,1005],
      {w:lin('q_proj.weight','k_proj.weight','v_proj.weight')});
    kda('conv','局部卷积','Causal Convolution','每条投影各有宽度为 4 的逐通道卷积。经过激活后，对 Q 和 K 分别按头做 L2 归一化。',
      '核宽~4|通道~12,288|卷积精度~F32 权重','Q、K、V~3 '+kSeq,'局部特征~3 '+kSeq,
      t`\tilde u_t=\operatorname{SiLU}\left(\sum_{j=0}^{3}c_j\odot u_{t-j}\right)`,
      '增量解码只需沿用上几个位置的卷积状态。','q,k,v = conv_silu(q,k,v)\nq,k = l2(q),l2(k)',['k',1452,1548],
      {w:lin('q_conv1d.weight','k_conv1d.weight','v_conv1d.weight')});
    kda('decay','状态控制门','Decay & Delta Gates','衰减分支通过秩 128 的投影控制 12,288 个通道，每个头另有一个标量更新门。',
      '对数衰减下界~−5|更新门~96|衰减投影秩~128',x,'衰减~B S N D|更新门~B S N',
      t`f=W_b^f W_a^f x,\quad\log a=-5\sigma(e^{A_{\log}}\odot(f+b))`,
      '公式使用每头有效的衰减参数。文件中 A_log 保存 128 项，参考实现按实际头数取相应切片。',
      'f = f_b(f_a(x))\na = exp(-5 * sigmoid(exp(A_log) * (f+dt_bias)))\nbeta = sigmoid(b_proj(x))',['k',1535,1550],
      {w:lin('f_a_proj.weight','f_b_proj.weight','A_log','dt_bias','b_proj.weight'),links:[cfg,['A_log 加载',refs.k+'#L92-L114']]});
    kda('update','状态递推','Kimi Delta Rule','每头在固定大小的矩阵中压入历史信息。先衰减，随后重写与当前键相关的方向，再用当前查询读取。',
      kWidth+'|每层每序列~1,572,864 个状态元素',state+'|局部特征~3 B S N D|衰减~B S N D|更新门~B S N','新状态~B N D D|读取值~B S N D',
      deltaEq,'以键为行、值为列展示单步等价式。实际实现可按块并行。',
      'S = decay(S, a)\nS += beta * outer(k, v-S.T@k)\no = S.T @ q / sqrt(128)',stateRef,{open:'state'});
    kda('forget','通道衰减','State Decay','针对不同键通道分别控制上一状态的保留比例。',
      kWidth,state+'|衰减~B N D',state,t`\bar S_t=\operatorname{diag}(a_t)S_{t-1}`,'对每一行应用不同系数。','S = a[:,None] * S',stateRef);
    kda('error','预测误差','Value Error','当前键从旧记忆中检索出预测值，实际值与预测值的差将用于修正状态。',
      kWidth,state+'|键、值~2 B N D','误差~B N D',t`r_t=v_t-\bar S_t^\top k_t`,'完整状态维度固定，不沿 token 序列扩张。','r = v - S.T @ k',stateRef);
    kda('write','差分写入','Rank-one Update','用当前键与预测误差的外积更新状态，每头的 β 控制写入比例。',
      kWidth+'|更新秩~1',state+'|键~B N D|误差~B N D|系数~B N',state,deltaEq,
      '当误差很小时，写入也很小。','S += beta * outer(k, r)',stateRef);
    kda('read','当前读出','State Readout','本位置的查询读取包含当前位置的状态。',
      kWidth,state+'|查询~B N D','结果~B N D',t`o_t=S_t^\top q_t/\sqrt{128}`,'缩放因子来自单头维度。','o = S.T @ q / sqrt(128)',['k',400,437]);
    kda('gateK','全秩输出门','Gated RMSNorm','直接从 7,168 维输入计算 12,288 个门值。每头读出先做 RMSNorm，再乘 Sigmoid 门并投影回主干。',
      '门投影~7,168 → 12,288|头归一化~128','读取值~B S N D|输入~B S H',x,
      t`y=W_o[\operatorname{RMSNorm}(o)\odot\sigma(W_gx)]`,'门投影与生成衰减的低秩投影彼此独立。',
      'gate = sigmoid(g_proj(x))\ny = o_proj(o_norm(o)*gate)',['k',890,1005],
      {w:lin('g_proj.weight','o_norm.weight','o_proj.weight')});

    dsa('query','低秩查询','Query Projection','先映射到 1,536 维，再归一化并展开为 96 个 192 维的查询头。索引查询也读取这一潜向量。',
      '投影秩~1,536|查询头~96 × 192|位置旋转~关闭',x,'查询潜向量~B S Q|完整查询~B S N F',
      t`c_q=\operatorname{Norm}(W_a^Qx),\quad q=W_b^Q c_q`,'本版本 mla_use_nope 为 true。保留完整通道但不对语言查询做 RoPE。',
      'cq = rms_norm(q_a(x))\nq = q_b(cq).reshape(B,S,96,192)',attRef,{w:sparse('q_a_proj.weight','q_a_layernorm.weight','q_b_proj.weight')});
    dsa('latent','缓存潜向量','Latent KV','每位置生成 512 维压缩内容和 64 维跨头共享的键。配置字段 qk_rope_head_dim 描述独立通道的宽度，本模型通过 NoPE 关闭旋转。',
      '压缩内容~512|独立键~64|合计~576|旋转~无',x,'缓存内容~B T C|共享键~B T R',
      t`[u_t;r_t]=W_a^{KV}x_t,\quad c_t=\operatorname{RMSNorm}(u_t)`,'逻辑缓存包含 576 个分量，另有索引键。',
      'u,r = split(kv_a(x),[512,64])\ncache.append(kv_norm(u), r)',attRef,{w:sparse('kv_a_proj_with_mqa.weight','kv_a_layernorm.weight')});
    idx('index','稀疏选位','DSA Indexer','每一层 Gated DSA 均有自己的索引器。它从当前可见的历史位置中选出至多 2,048 个候选，在 96 个主头之间共享位置集合。',
      '索引头~32 × 128|预算~2,048|索引旋转维度~0',x+'|查询潜向量~B S Q','位置~B S K',
      scoreEq,'32 个检索头的分数组合决定候选集合。权重已包含缩放。',
      'ids = indexer(x, cq, causal=True, topk=2048)',['d',332,405],{open:'index'});
    idx('iq','索引查询','Index Query','低秩查询经过独立投影生成 32 个检索头，同时原始隐藏向量生成 32 个头权重。',
      '投影~1,536 → 4,096|索引头数~32',x+'|查询潜向量~B S Q','检索查询~B S I J|权重~B S I',
      t`q^I=W_q^Ic_q,\quad w=W_wx/\sqrt{32\cdot128}`,'缩放因子并入每头权重。',
      'q_i = wq_b(cq).reshape(B,S,32,128)\nw = weights_proj(x) / 64',['d',332,403],
      {w:sparse('indexer.wq_b.weight','indexer.weights_proj.weight')});
    idx('ik','索引键','Index Key','每个历史位置生成一个 128 维键，经带偏置的 LayerNorm 处理，供全部索引头比较。',
      '每位置~128|归一化~LayerNorm|旋转~无',x,'检索键~B T J',t`k_j^I=\operatorname{LayerNorm}(W_k^I x_j)`,
      '索引键和主 KV 缓存分开存储。','key_cache.append(k_norm(wk(x)))',['d',155,190],
      {w:sparse('indexer.wk.weight','indexer.k_norm.weight','indexer.k_norm.bias')});
    idx('score','候选打分','Weighted ReLU','对每个检索头的相似度取正值，再按照当前查询生成的权重合并。',
      '检索头~32|比较轴~前缀位置','查询~B S I J|键~B T J|头权重~B S I','排名分数~B S T',
      scoreEq,'这里只计算排序分数，概率由主头在选中位置上另行计算。','s = sum_heads(w * relu(q_i @ k_i.T))',['d',372,424]);
    idx('indices','因果选位','Causal Top-k','按查询位置屏蔽未来，再返回可见范围中分数最高的位置下标。前缀不足 2,048 时可保留全部。',
      'Top-k~2,048|更新~每个 DSA 层','排名分数~B S T','位置~B S K',
      t`\mathcal I_t=\operatorname{TopK}_{j\le t}(s_j,\min(2048,T))`,'最后两个 DSA 层也分别计算自己的候选集合。',
      'ids = topk(causal_mask(s), min(2048, T))',['d',372,424],
      {sources:[['L91 · 选位','index','iq',91],['L92 · 选位','index','iq',92]]});
    dsa('mla','潜在注意力','Sparse MLA','利用入选下标读取压缩 KV。每个头依据自己的查询和解压后的键值计算输出。',
      '主头~96|Q / K~192|V~128','查询~B S N F|位置~B S K|压缩内容~B T C|共享键~B T R','每头输出~B S N D',
      t`o_h=\operatorname{softmax}(q_hK_{\mathcal I,h}^\top/\sqrt{192})V_{\mathcal I,h}`,'为便于对照维度，图中按逻辑展开，不要求后端物化所有张量。',
      'o = sparse_mla(q, cache, ids, scale=1/sqrt(192))',['d',624,680],{open:'mla'});
    dsa('decode','解压入选 KV','Gather & Expand','将 512 维缓存内容展开为每头 128 维的内容键和 128 维的值。拼入 64 维共享键后，完整键宽度为 192。',
      '每头~128 + 128|跨头共享~64|完整键宽~192','缓存内容~B T C|共享键~B T R|位置~B S K','键~B S K N F|值~B S K N D',
      t`[k^C_{jh};v_{jh}]=W^{KV}_{b,h}c_j,\quad k_{jh}=[k^C_{jh};r_j]`,'Wᵇ 的输出通道总数为 96 × 256 = 24,576。',
      'kc,v = split(kv_b(c[ids]), [128,128])\nk = concat(kc, broadcast(r[ids]))',attRef,{w:sparse('kv_b_proj.weight')});
    dsa('softmax','候选归一化','Sparse Softmax','对每个头独立计算查询与候选键的点积，然后在入选位置内归一化。',
      '头数~96|缩放维度~192','查询~B S N F|键~B S K N F','概率~B S N K',
      t`p_{hj}=\operatorname{softmax}_{j\in\mathcal I}(q_h^\top k_{jh}/\sqrt{192})`,'候选位置相同，不同主头的分布仍可不同。',
      'p = softmax(q @ k.T / sqrt(192), dim=-1)',attRef);
    dsa('reduce','值聚合','Weighted Sum','用各头自己的概率加权 128 维值向量。',
      kWidth,'概率~B S N K|值~B S K N D','结果~B S N D',t`o_h=\sum_{j\in\mathcal I}p_{hj}\,v_{jh}`,'沿候选维度求和。',
      'o = p @ v',['d',624,680]);
    dsa('gateD','稀疏输出门','DSA Output Gate','每个位置产生 12,288 个独立门值，逐元素调制拼接后的 96 个头，再投影到主干宽度。',
      '全秩门~7,168 → 12,288|输出~7,168','每头结果~B S N D|子层输入~B S H',x,gateEq,
      '这道 Sigmoid 门不参与稀疏位置排名。','gate = sigmoid(g_proj(x))\ny = o_proj(o.flatten(-2)*gate)',['d',752,774],{w:sparse('g_proj.weight','o_proj.weight')});

    moe('route','原宽度路由','Expert Router','选择专家时保留 7,168 维输入。Sigmoid 打分加校正偏置确定 16 个入选专家，再按未加偏置的分数归一化。',
      '总数~896|激活~16|缩放系数~1.0',x,'专家编号~B S A|混合系数~B S A',
      t`p=\sigma(W_rx),\quad A=\operatorname{Top16}(p+b),\quad a_e=\frac{p_e}{\sum_{j\in A}p_j}`,
      '校正项只改变排序。','p = sigmoid(gate(x))\nids = topk(p + bias,16)\na = normalize_sum(gather(p,ids))',['m',624,707],
      {w:mo('gate.weight','gate.e_score_correction_bias')});
    moe('downLatent','潜空间降维','Latent Down Projection','只为路由分支把输入宽度减半，所有入选专家读取同一低维表示。路由器和共享专家仍然读取完整的主干输入。',
      '原始宽度~7,168|潜空间宽度~3,584|精度~BF16',x,'路由特征~B S U',t`z=W_{\downarrow}x,\quad W_{\downarrow}\in\mathbb R^{3584\times7168}`,
      '降维发生在将位置分发到专家之前。','z = routed_expert_down_proj(x)',moeRef,{w:mo('routed_expert_down_proj.weight')});
    moe('routed','路由专家','Latent Experts','896 个路由专家各自有三份 MXFP4 矩阵。每个位置只送往 16 个入选专家。在 I/O 页选择专家编号可以定位对应的存储。',
      '当前查看~专家 '+e+'|潜空间~3,584|中间宽度~3,072','潜向量~B S U|专家编号~B S A','专家结果~B S A U',
      t`E_e(z)=W_2^e\,\operatorname{SiTU\text{-}GLU}(W_1^ez,W_3^ez)`,'系数会在专家返回后应用。',
      'outputs = dispatch_and_run(z,ids,experts)',moeRef,{expert:true,open:'expert',w:routed('w1.weight_packed','w2.weight_packed','w3.weight_packed')});
    moe('shared','双共享专家','Shared Experts','每个位置都经过两个共享专家，两个中间投影按输出维合并成 6,144。这里没有潜空间压缩。',
      '专家数~2|中间宽度~2 × 3,072|精度~BF16',x,'共享输出~B S H',t`y_s=E_{s1}(x)+E_{s2}(x)`,
      '合并矩阵与两个专家结果相加等价。','shared = shared_experts(x)',['m',504,525],
      {open:'shared',w:mo('shared_experts.gate_proj.weight','shared_experts.up_proj.weight','shared_experts.down_proj.weight')});
    moe('blend','潜空间合并','Weighted Mixture','先把 16 个路由结果按分数合成为单个 3,584 维向量，随后对这个向量进行 RMSNorm。',
      '路由条数~16|合并宽度~3,584|潜空间归一化~开启','专家结果~B S A U|系数~B S A','路由结果~B S U',
      t`u=\operatorname{RMSNorm}\!\left(\sum_{e\in A}a_e E_e(z)\right)`,'独立的潜空间增益参数长度为 3,584。',
      'u = routed_norm(sum(a[...,None] * outputs,dim=-2))',['m',334,367],{w:mo('routed_expert_norm.weight')});
    moe('restore','回到主干','Latent Up Projection','只在加权合并后升维一次，把结果投影回共享分支所在的 7,168 维空间。',
      '输入~3,584|输出~7,168|精度~BF16','潜空间结果~B S U','路由输出~B S H',
      t`y_r=W_{\uparrow}u`,'升维矩阵独立于降维矩阵。','routed = routed_expert_up_proj(u)',['m',334,367],{w:mo('routed_expert_up_proj.weight')});
    moe('sum','双分支合并','MoE Output','同宽的路由结果和共享结果相加，作为前馈子层的变化量，写入当前残差块。',
      '路由分支~16 个专家|共享分支~2 个专家','路由输出~B S H|共享输出~B S H',x,t`y=y_s+y_r`,'两条分支可以并行计算。','output = shared + routed',['m',768,801]);

    const expert=view==='expert',dense=view==='dense',width=expert?'U':'H',axis=expert?'Z':'B S';
    const inner=dense?33792:expert?3072:6144,context=dense?'稠密层~L0':expert?'专家编号~'+e:'共享专家~2';
    const dims=context+'|中间宽度~'+fmt(inner);
    const proj=(name,num)=>expert?routed('w'+num+'.weight_packed','w'+num+'.weight_scale'):
      dense?bind(at(0)+'mlp.',name+'_proj.weight'):mo('shared_experts.'+name+'_proj.weight');
    const matRef=expert?['m',370,389]:['m',228,333];
    for(const gate of [true,false]){
      const key=gate?'gate':'up';
      moe(key,gate?'门投影':'上投影',gate?'Gate Matrix':'Up Matrix',
        (gate?'门分支控制每个中间通道的幅度。':'内容分支提供被门控的特征。')+(expert?'双击可查看 MXFP4 存储与缩放。':'此处直接使用 BF16 权重。'),
        dims,'输入~'+axis+' '+width,'投影~'+axis+' '+inner,gate?t`g=W_1z`:t`u=W_3z`,
        '稠密层和共享专家在主干空间运行，路由专家在潜空间运行。',key+' = '+key+'_proj(z)',matRef,
        {w:proj(key,gate?1:3),expert,open:expert?'packed':null});
    }
    moe('situ','平滑限幅门控','SiTU-GLU','先用双曲正切平滑限制门分支和内容分支，再乘上原始门值的 Sigmoid。三种前馈路径共享这套激活规则。',
      dims+'|门限幅~4|内容限幅~25','门~'+axis+' '+inner+'|内容~'+axis+' '+inner,'门控结果~'+axis+' '+inner,
      situ,'系数对应 activation_situ_beta 和 activation_situ_linear_beta。',
      'g = 4*tanh(gate/4)*sigmoid(gate)\nu = 25*tanh(up/25)\nh = g*u',['a',162,191]);
    moe('down','下投影','Down Matrix','将门控特征投影回该分支的输入宽度。'+(expert?'路由专家仍然输出潜向量，需合并后升维。':'输出已经处于主干宽度。'),
      dims+'|输出宽度~'+(expert?'3,584':'7,168'),'门控结果~'+axis+' '+inner,'分支输出~'+axis+' '+width,
      t`y=W_2h`,'矩阵按输出维、输入维存储。','y = down_proj(h)',matRef,{w:proj('down',2),expert});
    const packing=['m',370,389];
    moe('pack','双值打包','MXFP4 Payload','以所选专家的 w1 为例，逻辑矩阵为 3,072 × 3,584。每字节打包两个 4 位值，最后一维减半。',
      '专家编号~'+e+'|逻辑值~11,010,048 个|负载~5,505,024 B','逻辑权重~M U','字节~M 1792',
      t`B_{\rm payload}=3072\cdot3584/2=5\,505\,024`,'此处不含缩放数据。','payload = read_tensor("w1.weight_packed")',packing,
      {expert:true,w:routed('w1.weight_packed')});
    moe('scale','分组缩放码','Block Scale','沿输入通道每 32 个权重共享一个 8 位缩放码，因此每行需要 112 项。',
      '专家编号~'+e+'|组宽~32|缩放~344,064 B','每组逻辑值~M 112 32','缩放码~M 112',
      t`B_{\rm scale}=3072\cdot3584/32=344\,064`,'w2 的输入宽度为 3,072，对应每行 96 个缩放码。',
      'scale_codes = read_tensor("w1.weight_scale")',packing,{expert:true,w:routed('w1.weight_scale')});
    moe('dequant','逻辑权重还原','Group Rescaling','先解析每个 4 位浮点值，再应用本组缩放系数。推理内核可以边乘边解码，无需把完整矩阵预先展开。',
      '逻辑宽度~3,584|平均存储~4.25 bit / 值','打包数据~M 1792|缩放码~M 112','逻辑权重~M U',
      t`w_{ij}=\operatorname{FP4}(q_{ij})\times\operatorname{Scale}(c_{i,\lfloor j/32\rfloor})`,'平均位数按 4 + 8/32 计算，未计入文件头和对齐。',
      'w = decode_fp4(payload) * repeat(decode_scale(scale_codes),32)',packing);
    head('readAll','全深度读出','Output AttnRes','最后汇合 8 个历史槽位和末段前缀。历史中有输入嵌入及前 7 个完整块，末段由 L84–92 的 9 层组成。',
      '历史槽~8|当前末段~9 层|来源数~9','历史槽~B S 8 H|末段~B S H',x,resEq,
      '此处使用独立的输出打分向量。','u = output_mix([*bank, prefix])',['m',1406,1419],
      {w:bind(model,'output_attn_res_norm.weight','output_attn_res_proj.weight'),sources:[['末段起点 L84','res','bank',84],['末层 L92','layer','appendF',92]]});
    head('norm','最终归一化','Final RMSNorm','将最终跨块读出按主干宽度归一化。参考实现可延后至计算词表分数时执行。',
      '宽度~7,168|ε~10⁻⁵',x,x,t`u'=\gamma\odot u/\sqrt{\|u\|^2/H+\epsilon}`,'最终的归一化增益与块内读出参数相互独立。',
      'u = norm(u)',['m',1438,1441],{w:bind(model,'norm.weight')});
    head('lm','词表投影','Vocabulary Projection','将需要生成的位置投影到 163,840 维的词表，得到未归一化分数。',
      '词表大小~163,840|权重类型~BF16|输入输出矩阵~独立',x,'分数~B S V',
      t`z=u'W_{\rm lm}^\top`,'实现可只处理当前用于采样的位置。','scores = lm_head(u)',['m',1616,1701],{w:bind('language_model.','lm_head.weight')});
    head('next','下一词元','Token Selection','对末位置分数应用请求指定的采样规则。生成的 token 追加到当前序列，再进行下一步推理。',
      '词表~163,840|终止 ID~163586','末位置分数~B V','下一词元~B',t`p=\operatorname{softmax}(z/\tau),\quad\tau>0`,
      '正温度示例，解码策略由调用方指定。','next_id = sample(last_logits, sampling_params)',['m',1616,1740],{links:[card,cfg]});
    return mods;
  }

  function makeGraph(view,i=3,mobile=false){
    const l=layers[i];
      const {node,n,tensor,mark,path,arc,line,finish,nodes,edges,labels}=graphKit();
      // Each row contains independent paths. For a merge or fork the connections
      // point to distinct ports on the same module so arrowheads do not overlap.
      const flow=(rows,pairs=[],bypass=[])=>{
        const wide=rows.some(r=>r.length>2);
        const width=wide?700:rows.some(r=>r.length===2)?600:bypass.length?530:420;
        const pitch=rows.length>6?91:rows.length<5?118:103;
        const grid=rows.map((row,j)=>row.map(([key,name,sub,ext],i)=>{
          const cnt=row.length,x=width*(i+.5)/cnt,y=48+j*pitch;
          const w=cnt===3?218:cnt===2?250:280;
          if(key)n(key,x,y,name,sub,w);else tensor(x,y,name,sub,w,ext);
          return {x,y,w,h:key?58:46};
        }));
        for(let j=1;j<grid.length;j++){
          const r=grid[j-1],q=grid[j];
          const links=pairs[j-1]||Array.from({length:Math.max(q.length,r.length)},(_,i)=>[Math.min(i,r.length-1),Math.min(i,q.length-1)]);
          for(const [a,b,kind] of links){
            const u=r[a],v=q[b];
            const dx=r.length===1?(b-(q.length-1)/2)*58:0,ex=q.length===1?(a-(r.length-1)/2)*58:0;
            arc(u.x+dx,u.y+u.h/2,v.x+ex,v.y-v.h/2,kind);
          }
        }
        for(const [a,b,side,kind='skip'] of bypass){
          const u=grid[a][side<0?0:grid[a].length-1],v=grid[b][side<0?0:grid[b].length-1];
          const edge=side<0?16:width-16;
          path('M'+(u.x+side*u.w/2)+' '+u.y+'H'+edge+'V'+v.y+'H'+(v.x+side*v.w/2),kind);
        }
        return finish(width,96+(grid.length-1)*pitch);
      };
      const stretch=(width,height)=>{
        if(mobile){
          for(const item of nodes){item.y*=1.26;item.h*=1.26}
          for(const item of labels)item.y*=1.26;
          for(const edge of edges)edge.t='scale(1 1.26)';
          height*=1.26;
        }
        return finish(width,height);
      };

    const x=[null,'隐藏状态','[B, S, 7,168]'],out=[null,'子层输出','[B, S, H]'];
    const row=(...items)=>items.map(item=>[item]);
    switch(view){
      case 'overview':{
        node('text',159,50,246,74,'文本输入','Text Tokens','main');
        node('vision',481,50,254,74,'视觉输入','MoonViT-V2 · 27 层','main');
        node('merge',320,161,312,70,'图文融合','Embedding Merge','main');
        node('body',168,335,290,88,'混合主干','69 KDA + 24 DSA','main','×93');
        node('depth',483,335,244,88,'块间残差','Block AttnRes','main');
        node('out',320,539,322,76,'文本输出','深度读出 + LM Head','main');
        arc(159,87,288,126);arc(481,87,352,126);
        arc(273,196,168,291);arc(367,196,483,291,'shared');
        mark(481,226,'嵌入槽','blue');
        path('M220 291V273Q220 261 232 261H416Q428 261 428 273V291','shared');
        mark(320,261,'分块写入','blue');
        path('M428 379V397Q428 409 416 409H232Q220 409 220 397V379','shared');
        mark(320,409,'逐子层读出','blue');
        arc(150,379,274,501);arc(500,379,366,501,'shared');
        mark(150,467,'末块前缀');mark(502,467,'8 个历史槽','blue');
        return stretch(640,605);
      }
      case 'input':return flow([
        [[null,'文本 ID','[B, S]'],[null,'输入图像','RGB']],
        [['text','文本嵌入','163,840 × 7,168'],['vision','视觉编码与投影','MoonViT-V2']],
        [['merge','占位替换','ID 163605']],[[null,'送入解码主干','[B, S, H]']]
      ]);
      case 'vision':return flow(row([null,'图像块','[P, 3, 14, 14]'],['patch','图像投影与定位','Patch Embed'],
        ['vit','视觉注意力 ×27','12 × 128'],['vff','视觉前馈 ×27','GELU · 4,096'],
        ['space','空间合并','2 × 2 → 1'],['project','图像投影','4,096 → 7,168'],[null,'视觉位置','[Y, H]']));
      case 'layer':return flow(row([null,'L'+i+' · 块内前缀','第 '+(l.block+1)+' 个残差块'],
        ['resA','注意力前读出','AttnRes + RMSNorm'],['attention',l.sparse?'门控稀疏注意力':'线性注意力',l.sparse?'Gated DSA':'KDA'],
        ['appendA',l.fresh?'新块起点':'块内累加',l.fresh?'Reset Prefix':'Update Prefix'],['resF','前馈前读出','AttnRes + RMSNorm'],
        ['ff',i?'潜空间专家':'稠密前馈',i?'896 选 16 + 2 共享':'SiTU-GLU · 33,792'],['appendF','累加前馈结果','Update Prefix'],
        [null,'输出前缀','[B, S, H]']),[],[...(l.fresh?[]:[[0,3,-1]]),[3,6,1]]);
      case 'res':return flow([
        [[null,'历史槽 · 注意力前',Math.ceil(i/group)+' 个槽',true],[null,'进入 L'+i+' 的前缀',i===0?'词嵌入':l.fresh?'上一块末端':'L'+l.first+' – '+(i-1)]],
        [['bank',l.fresh?'写入历史槽 '+l.block:'块内继续累加','前馈前 · '+(l.block+1)+' 个历史槽']],[['resScore','跨深度打分','RMSNorm + Linear']],
        [['resMix','加权读出','Depth Softmax']],[['resNorm','子层归一化','RMSNorm']],[out]
      ],[],[[1,3,-1,'shared']]);
      case 'kda':return flow([[x],[['qkv','三路投影','96 × 128'],['decay','状态控制门','Decay + Delta']],
        [['conv','局部卷积','Conv1D · 4'],[null,'衰减与更新','a, β']],
        [['update','状态递推','Delta Rule']],[['gateK','全秩输出门','RMSNorm + Gate']],[out]],[],[[0,4,1]]);
      case 'state':return flow(row([null,'上一步状态','[B, 96, 128, 128]',true],['forget','通道衰减','Decay'],['error','预测误差','Value Error'],
        ['write','差分写入','Delta Update'],['read','读取当前状态','Readout'],[null,'单步结果','[B, 96, 128]']),[],[[1,3,1]]);
      case 'dsa':return flow([[x],[['query','低秩查询','Q · 1,536'],['latent','缓存潜向量','512 + 64']],
        [['index','稀疏选位','Top-2048'],[null,'本层缓存','NoPE · 576']],
        [['mla','潜在注意力','96 × 128']],[['gateD','全秩门控与投影','12,288 → 7,168']],[out]
      ],[],[[1,3,-1,'shared'],[0,4,1]]);
      case 'index':return flow([
        [[null,'查询潜向量','[B, S, Q]'],x],[['iq','检索查询与头权重','32 × 128'],['ik','索引键','128 d']],
        [['score','候选打分','Weighted ReLU']],[['indices','因果 Top-k','最多 2,048 个位置']],[[null,'候选下标','[B, S, K]']]
      ],[[[0,0],[1,0],[1,1]]]);
      case 'mla':return flow([
        [[null,'入选下标','[B, S, K]'],[null,'本层缓存','512 + 64',true]],
        [['decode','解压入选 KV','K · 192 / V · 128']],[['softmax','候选归一化','Softmax · 1 / √192']],
        [['reduce','值聚合','Weighted Sum']],[[null,'逐头输出','[B, S, 96, 128]']]
      ],[],[[1,3,1,'shared']]);
      case 'moe':return flow([[x],[['route','选择路由专家','896 选 16'],['downLatent','潜空间降维','7,168 → 3,584'],['shared','共享专家','7,168 · BF16']],
        [[null,'混合系数','[B, S, 16]'],['routed','路由专家','3,584 · MXFP4'],[null,'共享输出','[B, S, H]']],
        [['blend','合并与归一化','3,584 · RMSNorm']],[['restore','升维回主干','3,584 → 7,168']],
        [['sum','双分支相加','Routed + Shared']],[out]],
        [null,[[0,0],[0,1],[1,1],[2,2]],[[0,0],[1,0]]],[[2,5,1]]);
      case 'expert':case 'shared':case 'dense':{
        const mid=view==='dense'?'33,792':view==='expert'?'3,072':'6,144',f=view==='expert'?'3,584':'7,168';
        return flow([[[null,views[view]+' · 输入',f+' d']],
          [['gate','门投影',f+' → '+mid],['up','上投影',f+' → '+mid]],
          [['situ','平滑限幅门控','SiTU-GLU · 4 / 25']],[['down','下投影',mid+' → '+f]],[[null,'分支输出',f+' d']]]);
      }
      case 'packed':return flow([
        [[null,'路由专家 · w1','3,072 × 3,584']],
        [['pack','4 位权重打包','U8 · 3,072 × 1,792'],['scale','分组缩放码','U8 · 3,072 × 112']],
        [['dequant','逻辑权重还原','FP4 × Scale']],[[null,'参与门投影','3,584 → 3,072']]
      ]);
      case 'head':return flow([
        [[null,'历史槽位','嵌入 + 7 个完整块',true],[null,'末块前缀','L84 – 92']],
        [['readAll','全深度读出','AttnRes · 9 个来源']],[['norm','最终归一化','RMSNorm']],
        [['lm','词表投影','7,168 → 163,840']],[['next','下一词元','Token Selection']],[[null,'输出 ID','[B]']]
      ]);
    }
  }
  registerModel({
    highlights:[['混合注意力','layer','attention',91],['块间残差','res','bank',12],['潜空间专家','moe','downLatent',3]],
    guide(view,i){
      const l=layers[i];
      if(view==='layer')return layerGuide(view,[[0,'稠密'],[2,'KDA'],[3,'DSA'],[91,'DSA'],[92,'末层']],
        (i>=91?'L91 和 L92 连续执行 DSA。':'每组前三层用 KDA，第四层用 DSA。')+(i?'本层使用潜空间 MoE。':'只有 L0 使用稠密前馈。'));
      if(view==='res')return layerGuide(view,[[0,'嵌入'],[11,'块末'],[12,'写槽'],[84,'末块'],[92,'末层']],
        'L'+i+' · 注意力前可读 '+Math.ceil(i/group)+' 个历史槽，前馈前可读 '+(l.block+1)+' 个。两者都另有当前前缀。');
    },
    series:'Kimi',released:'2026-10-24',
    id:'kimi-k3.1-pro',name:'Kimi K3.1 Pro',logo:'kimi',summary:'2.8T · KDA + Gated DSA · 图文',
    about:'采用 Moonshot AI 的 Kimi-K3.1-Pro 检查点 '+sha.slice(0,7)+'。将官方配置中从 1 开始的层列表转换到权重键使用的 L0–92。已逐项核对 96 个分片头与官方索引。图中张量以逻辑维度为主，文件精度和打包形状见权重页。伪代码可对照固定版本 vLLM。',
    links:[['技术博客',blog,'report'],['模型配置',cfg[1],'settings'],['vLLM',refs.m,'github'],['Hugging Face',hf,'hf']],
    resources:[card,['视觉处理器',hub+'preprocessor_config.json'],['权重清单',weights.indexUrl],['KDA',refs.k],['Gated DSA',refs.d],['AttnRes',refs.r],['SiTU-GLU',refs.a+'#L162-L191'],['模型许可',hub+'LICENSE']],
    metrics:[
      ['总参数','2.8T','模型卡公布的参数总规模，路由专家以 MXFP4 打包存储。'],
      ['激活参数','104B','模型卡公布的每 token 激活规模，含使用的路由专家与共享分支。'],
      ['上下文长度','1M','官方上下文窗口为 1,048,576 个 token。'],
      ['主干层数','93','L0 稠密前馈，其余 92 层使用潜空间专家。另有 27 层 MoonViT-V2。'],
      ['路由专家','896 <i>选</i> 16','两个共享专家在 7,168 维主干空间工作，路由专家在 3,584 维潜空间工作。'],
      ['KDA / DSA','69 <i>/</i> 24','三层 KDA 后接一层 Gated DSA，循环 23 次，末尾再接一层 Gated DSA。']
    ],
    facts:[['残差机制','Block AttnRes · 12 层 / 块'],['主干宽度','7,168'],['路由宽度','3,584'],['专家中间宽度','3,072'],['视觉主干','MoonViT-V2 · 401M'],['量化训练','MXFP4 权重 / MXFP8 激活'],['权重索引',fmt(count)+' 项']],
    views,startNode,nav,parents,layers,validLayer,layerViews,catalog,makeGraph,config,symbols,weights,
    aliases:{hidden_size:'H',num_hidden_layers:'L',vocab_size:'V',routed_expert_hidden_size:'U',num_attention_heads:'N',kv_lora_rank:'C',q_lora_rank:'Q',moe_intermediate_size:'M',num_experts:'E',num_experts_per_token:'A',index_num_heads:'I',index_head_dim:'J'},
    configLinks:[cfg,card],expertCount:896,visionCount:27,defaultLayer:3,entry:'layer',searchLayers:[0,1,3,12,91,92],
    bands:Array.from({length:8},(_,b)=>({name:'残差块 '+(b+1)+' · L'+b*group+'–'+Math.min(92,(b+1)*group-1),from:b*group,to:Math.min(92,(b+1)*group-1)})),
    legend:'跨块读出',scheduleTitle:'主干层级调度表',scheduleColumns:['配置层号','注意力状态','前馈','AttnRes 块'],
    scheduleDescription:'图谱层号对应权重键，配置层号对应官方 KDA / DSA 列表。前七个残差块各 12 层，末块 9 层。L91 和 L92 连续使用 Gated DSA。',
    codeVersion:'vLLM · '+rev.slice(0,7),codeNote:'示意伪代码展示逻辑计算，省略并行、融合和缓存调度细节。点击源码行号查看参考实现。'
  });
})();
