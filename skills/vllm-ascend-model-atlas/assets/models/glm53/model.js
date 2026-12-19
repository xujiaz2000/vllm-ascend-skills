"use strict";
// Z.ai GLM-5.3 and GLM-5.3-Flash have separate checkpoints and different attention schedules.
(() => {
  const rev='c0baa60a1d83834f78f48697d86de013640f66d3';
  const base='https://github.com/vllm-project/vllm/blob/'+rev+'/vllm/';
  const t=String.raw, rows=s=>s.split('|').map(a=>a.split('~'));
  const rms=t`\operatorname{RMSNorm}(x)=\frac{x\odot\gamma}{\sqrt{H^{-1}\sum_j x_j^2+\epsilon}}`;
  const rank=t`s_j=\sum_{h=1}^{32} w_h\,\operatorname{ReLU}\big(\langle q_h^I,k_j^I\rangle\big)`;
  const routing=t`p=\sigma(W_rx),\quad A=\operatorname{Top8}(p+b)`;
  const ffnEq=t`E(x)=W_d[\operatorname{SiLU}(g)\odot u]`;
  const kGate=t`\log a_t=-5\,\sigma\!\left(e^{A_{\log}}\odot(f_t+b_t)\right)`;
  const stepEq=t`\bar S_t=\operatorname{diag}(a_t)S_{t-1},\quad S_t=\bar S_t+\beta_t k_t(v_t-\bar S_t^\top k_t)^\top`;
  const hcEq=t`X' = C^\top X + b\,F(a^\top X)^\top`;
  const project='https://github.com/zai-org/GLM-5';
  for(const [idx,checkpoint] of glm53Checkpoints.entries()){
    const flash=idx===1;
    const {hf,hub,sha,config,weights,weight,count}=checkpoint;
    const tc=config.text_config||config;
    const {num_hidden_layers:L,hidden_size:H,n_routed_experts:E,q_lora_rank:Q,qk_rope_head_dim:R,qk_nope_head_dim:D}=tc;
    const id=flash?'glm-5.3-flash':'glm-5.3',name=flash?'GLM-5.3-Flash':'GLM-5.3';
    const root=flash?'model.language_model.':'model.',firstIndex=flash?3:0;
    const blog='https://z.ai/blog/'+id, card=['模型卡',hub+'README.md'], cfg=['模型配置',hub+'config.json'];
    const repo=['智谱 · 规格对照',project],architecture=['技术博客',blog];
    const paths={
      model:flash?'models/glm5next/common/model':'models/deepseek_v32/nvidia/model',
      attn:flash?'models/glm5next/common/attention':'models/deepseek_v32/attention',
      mtp:flash?'models/glm5next/common/mtp':'models/deepseek_v32/nvidia/mtp',
      moe:flash?'models/glm5next/common/model':'model_executor/models/deepseek_v2',
      act:'model_executor/layers/activation',kda:'models/glm5next/common/kda',mhc:'model_executor/layers/mhc',
      vision:'models/glm5next/common/multimodal',pool:'models/glm5next/nvidia/ops/kpool_compress',
      topk:'models/glm5next/nvidia/sparse_indexer'
    };
    const refs=Object.fromEntries(Object.entries(paths).map(([k,path])=>[k,base+path+'.py']));
    const ref=(f,a,b)=>[refs[f]+'#L'+a+'-L'+b,paths[f].split('/').at(-1)+'.py · L'+a+'–'+b];
    const dec=flash?ref('model',469,567):ref('model',59,171);
    const attention=flash?ref('attn',406,611):ref('attn',126,331);
    const indexer=flash?ref('attn',216,403):ref('attn',489,603);
    const mixture=flash?ref('moe',244,367):ref('moe',294,456);
    const mlp=flash?ref('moe',191,242):ref('moe',247,292);
    const draft=flash?ref('mtp',58,119):ref('mtp',59,162);
    const head=flash?ref('model',997,1060):ref('model',173,326);
    const language=flash?ref('model',1386,1480):ref('model',173,229);
    const hc=ref('model',728,800);
    const ka=ref('kda',411,563);
    let lastSource=null;
    const layers=Array.from({length:L},(_,i)=>{
      const linear=flash&&tc.layer_types[i]==='linear_attention';
      const dense=tc.mlp_layer_types[i]==='dense',own=!linear&&tc.indexer_types[i]==='full';
      if(own)lastSource=i;
      const origin=linear?null:lastSource;
      const mode=linear?'KDA':flash?'DSA':own?'建索引':'复用';
      const color=linear?'teal':flash?'purple':own?'blue':'mint';
      const how=linear?'递归状态':flash?'IndexPool ×4':own?'本层计算':'复用 L'+origin;
      const ff=dense?'Dense':'MoE';
      const detail=[linear?'KDA':'DSA',how,linear?'本层状态':'本层 KV',ff];
      return {id:i,mode,linear,dense,own,origin,color,note:how+' · '+ff,detail};
    });
    const firstMoE=layers.find(l=>!l.dense).id;
    const validLayer=(v,i)=>{
      if(!layers[i])return false;
      if(['kda','state'].includes(v))return layers[i].linear;
      if(['dsa','index','scores','pool'].includes(v))return !layers[i].linear;
      if(['moe','expert','shared'].includes(v))return !layers[i].dense;
      if(v==='dense')return layers[i].dense;
      return true;
    };
    const views={overview:'架构总览',input:'输入与嵌入',layer:'解码层',dsa:'稀疏注意力',index:'稀疏索引',scores:'注意力聚合',
      dense:'稠密前馈',moe:'混合专家',expert:'路由专家',shared:'共享专家',head:'输出头',mtp:'多词预测'};
    const startNode={overview:'trunk',input:flash?'combine':'embed',layer:'attention',dsa:'select',index:'indices',scores:'gather',
      dense:'act',moe:'route',expert:'act',shared:'act',head:'lm',mtp:'draftBlock'};
    const parents={input:['overview',flash?'combine':'embed'],layer:i=>['overview',i<3?'warm':'experts'],dsa:['layer','attention'],
      index:['dsa','select'],scores:['dsa','aggregate'],moe:['layer','ffn'],dense:['layer','ffn'],expert:['moe','routed'],
      shared:['moe','always'],head:['overview','out'],mtp:['overview','draft']};
    if(flash){
      Object.assign(views,{vision:'视觉编码器',mhc:'多流残差',kda:'线性注意力',state:'状态递推',pool:'四键池化'});
      Object.assign(startNode,{vision:'vit',mhc:'balance',kda:'memory',state:'correct',pool:'pooling'});
      Object.assign(parents,{vision:['input','vision'],mhc:['layer','preAttn'],kda:['layer','attention'],state:['kda','memory'],pool:['index','pool']});
    }
    const layerViews=Object.keys(views).filter(k=>!['overview','input','vision','head','mtp'].includes(k));
    const nav=[
      {label:'输入与嵌入',ic:'input',tone:'mint',view:'input',children:flash?[
        {label:'文本嵌入',view:'input',node:'embed'},{label:'视觉编码器',view:'vision',badge:'×24'},{label:'视觉投影',view:'vision',node:'project'}]:null},
      {label:'解码主干',ic:'layers',tone:'blue',view:'layer',badge:'×'+L,expanded:true,children:[
        {label:'稠密前馈层',view:'layer',layer:0,range:[0,2],badge:'L0 – 2'},
        {label:'混合专家层',view:'layer',layer:3,range:[3,L-1],badge:'L3 – '+(L-1)}]},
      {label:'输出头',ic:'output',tone:'gold',view:'head'},
      {label:'多词预测',ic:'spark',tone:'pink',view:'mtp',badge:'MTP'},
      {section:'注意力与残差'},
      ...(flash?[{label:'多流残差',ic:'layers',tone:'pink',view:'mhc',badge:'mHC'},
        {label:'线性注意力',ic:'wave',tone:'teal',view:'kda',badge:'×34',children:[
          {label:'状态递推',view:'state'},{label:'输出门控',view:'kda',node:'kGate'}]}]:[]),
      {label:'稀疏注意力',ic:'grid',tone:'blue',view:'dsa',badge:flash?'×11':'×78',expanded:true,children:[
        {label:'查询投影',view:'dsa',node:'query'},{label:'KV 潜向量',view:'dsa',node:'latent'},
        {label:'稀疏索引',view:'index',badge:'Top-k'},
        flash?{label:'四键池化',view:'pool',badge:'4 → 1'}:{label:'跨层复用',view:'index',layer:3,node:'reuse',badge:'L2 → 3'},
        {label:'注意力聚合',view:'scores'}]},
      {section:'前馈网络'},
      {label:'稠密前馈',ic:'square',tone:'teal',view:'dense',badge:'×3'},
      {label:'混合专家',ic:'graph',tone:'purple',view:'moe',badge:E+' 选 8',children:[
        {label:'路由专家',view:'expert'},{label:'共享专家',view:'shared',badge:'×1'}]}
    ];
    const symbols={
      B:['B','批大小'],S:['S','当前输入长度，包含占位符对应的视觉位置'],T:['T','含当前位置的可见前缀长度'],
      H:[H,'语言主干隐藏宽度'],V:[tc.vocab_size,'词表大小'],L:[L,'主干层数'],N:[64,'主注意力头数'],
      D:[D,'每头独立的内容键宽度'],R:[R,'主注意力共享的位置通道宽度'],Q:[Q,'查询降维宽度'],
      C:[512,'压缩 KV 的内容宽度'],F:[256,'每头输出宽度，也是查询总宽度'],I:[32,'索引查询头数'],J:[128,'单个索引头宽度'],
      K:[flash?'≤2051':'≤2048',flash?'展开后的整池位置数与 0 至 3 个尾部位置之和':'当前查询可见的候选位置数'],
      E:[E,'路由专家总数'],A:[8,'每位置激活的路由专家数'],M:[2048,'单个专家中间宽度'],U:[12288,'稠密层中间宽度'],
      Z:['Z','进入所选专家的位置数'],ε:[tc.rms_norm_eps,'语言 RMSNorm 的稳定项']
    };
    if(flash)Object.assign(symbols,{G:[4,'残差流数'],P:['P','折叠时间维后的图像块总数'],Y:['P/4','空间合并后的视觉位置数'],W:[1024,'视觉隐藏宽度'],O:['⌊T/4⌋','完整索引池数'],Dk:[128,'KDA 每头维度']});
    weights.note='FP8 矩阵使用 128 × 128 分块，缩放值另存为 weight_scale_inv。包含额外的 MTP 层 L'+L+'。';
    weights.placeholder=flash?'如 index_kpool 或 hc_attn':'如 layers.2.self_attn.indexer';
    function catalog(i=3,e=0,v=0,view='overview'){
      const mods={};
      const def=(id,title,en,tone,ic,desc,r,input,output,eq,note,code,reference,extra={})=>{
        const [url,label]=reference;
        mods[id]={id,title,en,tone,ic,desc,rows:rows(r),ins:rows(input),outs:rows(output),
          eqs:[[eq,note],...(extra.more||[])],snips:[{n:'伪代码 · '+en,code,url,label}],
          links:[cfg,['vLLM 实现',url]],w:[],...extra};
      };
      const l=layers[i],dsa=l.linear?firstIndex:i,linear=l.linear?i:0;
      const src=layers[dsa].origin,own=layers[dsa].own;
      const ll=n=>root+'layers.'+n+'.', bind=(prefix,...names)=>names.map(k=>weight(prefix+k));
      const main=(...keys)=>bind(root,...keys),block=(...keys)=>bind(ll(i),...keys);
      const att=(...keys)=>bind(ll(dsa)+'self_attn.',...keys);
      const index=(...keys)=>bind(ll(src)+'self_attn.indexer.',...keys);
      const kda=(...keys)=>bind(ll(linear)+'self_attn.',...keys);
      const moe=(...keys)=>bind(ll(l.dense?firstMoE:i)+'mlp.',...keys);
      const mtp=(...keys)=>bind(ll(L),...keys);
      const x='隐藏状态~B S H',state=flash?'残差流~B S G H':x;
      const m0='当前层~L'+i,routeName='路由专家~'+E+' 选 8|共享专家~1';
      const summary=flash?'34 层 KDA 逐步更新状态，11 层 DSA 检索全局历史。每层注意力和前馈子层分别使用四流 mHC。':'所有层均执行稀疏注意力。21 层构建 Top-k，其他 57 层沿用组首的下标。各层独立生成和保存自己的 KV。';
      const summaryCode=flash?'for i in range(45):\n    attn = dsa if i % 4 == 3 else kda\n    x = mhc(x, attn[i])\n    x = mhc(x, dense[i] if i < 3 else moe[i])':
        'for i in range(78):\n    if indexer_types[i] == "full":\n        ids = indexer[i](norm1[i](x))\n    x += mla[i](norm1[i](x), ids)\n    x += ffn[i](norm2[i](x))';
      def('text','文本输入','Text Tokens','mint','token','文本先经分词，得到包含对话控制符的整数序列。检查点的词表同时覆盖对话和特殊符号。',
        '词表大小~154,880|填充 ID~154820|终止 ID~154820 / 154827 / 154829','文本序列~B','Token ID~B S',
        t`0\le t_{b,s}<154880`,'每个整数索引词表的一行。','ids = tokenizer.apply_chat_template(messages)',[hub+'chat_template.jinja','对话模板'],
        {art:'text',open:'input',openNode:'text',links:[card,['对话模板',hub+'chat_template.jinja']]});
      def('embed','文本嵌入','Token Embedding','mint','input','从嵌入矩阵中逐位置取出隐藏向量。输入表和语言模型头是两份独立的权重。',
        '词表~154,880|隐藏宽度~'+fmt(H)+'|共享输出权重~否','Token ID~B S',x,t`X_{b,s}=W_{\rm emb}[t_{b,s},:]`,
        '取行操作保留批次和位置维度。','x = embed_tokens(input_ids)',language,
        {art:'fuse',open:'input',openNode:'embed',w:main('embed_tokens.weight')});
      def('warm','稠密前馈层','Dense Layers','blue','layers',flash?'最初三层都用 KDA，每个位置都经过同一个 12,288 维前馈网络。L3 才首次切换到稀疏注意力和混合专家。':'前三层各自建立检索索引，并通过稠密前馈处理所有位置。L2 的 Top-k 还会供 L3、L4、L5 复用。',
        '层号~L0 – L2|注意力~'+(flash?'KDA':'DSA')+'|前馈宽度~12,288',state,state,t`X_3=(B_2\circ B_1\circ B_0)(X_0)`,
        'Bᵢ 表示第 i 个解码层。','for block in layers[:3]:\n    x = block(x)',dec,{art:'encoder',range:[0,2],open:'layer',openLayer:0});
      def('trunk',flash?'混合注意力主干':'稀疏解码主干',flash?'KDA + DSA':'DSA + MoE','purple','layers',
        '主干由 3 层稠密前馈和 '+(L-3)+' 层混合专家组成，每层先算注意力，再算前馈。'+summary,
        '层数~'+L+'|隐藏宽度~'+fmt(H)+'|稠密层 / 专家层~3 / '+(L-3)+'|'+routeName,state,state,
        flash?t`\mathcal D=\{3,7,\dots,43\},\quad 45=34+11`:t`\mathcal I=\{0,1\}\cup\{2+4j:0\le j\le18\}`,
        flash?'D 表示执行 DSA 的层号。最后的 L44 单独执行 KDA。':'I 表示有索引器的主干层。其余层复用最近的一组下标。',summaryCode,dec,
        {art:'decoder',range:[0,L-1],open:'layer',openLayer:3,openLabel:'查看 L3 的层内计算',ticks:flash?[0,3,15,31,44]:[0,2,26,50,77],
          sources:flash?[['L3 · 首次 DSA','dsa','select',3],['L44 · 尾层 KDA','kda','memory',44]]:[['L2 · 建立索引','index','indices',2],['L3 · 复用下标','index','reuse',3]],links:[cfg,repo]});
      def('experts','混合专家层','MoE Layers','purple','graph','从 L3 开始，所有前馈子层都改用稀疏专家。'+(flash?'第一层专家块配合 DSA，其余按 KDA 和 DSA 的调度交替执行。':'L3、L4、L5 的稀疏注意力共享 L2 的候选下标，前馈专家仍然逐层独立。'),
        '层数~'+(L-3)+'|'+routeName,state,state,t`X_L=(B_{L-1}\circ\cdots\circ B_3)(X_3)`,
        '每个解码层先运行注意力，再经过稀疏前馈。','for block in layers[3:]:\n    x = block(x)',dec,{art:'decoder',range:[3,L-1],open:'layer',openLayer:3});
      def('out','输出头','Language Head','gold','output',(flash?'用四条残差流的平均值作为最终表示。':'')+'最后一次 RMSNorm 后，将选定位置投影到词表，解码器从中获得下一个 token。',
        '输入宽度~'+fmt(H)+'|词表~154,880|输出~文本',state,'词表分数~B S V',t`z=W_{\rm lm}\operatorname{RMSNorm}(x)`,
        '推理时可以只选择需要产生 logits 的位置。','logits = lm_head(norm(x))',head,{art:'out',open:'head',w:[weight('lm_head.weight'),...main('norm.weight')]});
      def('draft','多词预测','Multi-Token Prediction','pink','spark','检查点在主干末尾另存一层 MTP。推测解码时，它联合已知 token 和上一步隐藏状态，给出后续候选供主模型验证。',
        '额外层~L'+L+'|注意力~DSA|前馈~MoE|主干调度~不计入','Token ID~B S|前步状态~B S H','候选分数~B S V',
        t`p_{\rm draft}=\operatorname{softmax}(W_{\rm lm}\,\hat h)`,'候选的接受与否由主模型验证。','h = mtp(token_ids, previous_hidden)\ndraft_logits = lm_head(h)',draft,
        {art:'draft',open:'mtp',w:mtp('eh_proj.weight','shared_head.norm.weight')});

      // Two residual sites per block. In Flash their mHC matrices are distinct.
      for(const a of [true,false]){
        const tag=a?'注意力':'前馈',sym=a?'A':'F',code=a?'attn':'ffn',pre=a?'preAttn':'preFfn';
        const ln=a?'input_layernorm.weight':'post_attention_layernorm.weight';
        const hcKeys=['hc_'+code+'_fn','hc_'+code+'_scale','hc_'+code+'_base'];
        def(pre,tag+'前归一化',flash?'mHC Read + RMSNorm':'Pre-RMSNorm','gold','sliders',
          flash?'根据当前四条流计算输入混合权重，读出单个隐藏向量再归一化。两次子层调用使用独立的 mHC 和归一化权重。':'先在隐藏维度上做均方根归一化。原始残差仍沿旁路送往相加节点。',
          m0+'|宽度~'+fmt(H)+'|ε~10⁻⁵',state,x,rms,'逐位置除以均方根，再乘可学习的向量。',
          'u = rms_norm('+(flash?'mhc_read(X)':'x')+')',flash?hc:dec,
          {w:block(ln,...(flash?hcKeys:[])),open:flash?'mhc':null});
        def(a?'postAttn':'postFfn',tag+'写回',flash?'mHC Write':'Residual Add','pink','layers',
          flash?'流间经过约束矩阵混合，子层输出再按独立写入门分配到四条流。':'将子层输出逐元素加到原始残差。下一子层只在自己的输入处归一化。',
          m0+'|流数~'+(flash?4:1),state+'|子层输出~B S H',state,flash?hcEq:t`x'=x+${sym}(\operatorname{RMSNorm}(x))`,
          flash?'C 是每个位置自己的 4 × 4 混合矩阵。':'输入和子层输出同宽。',flash?'X = C.T @ X + outer(post, output)':'x = residual + output',
          flash?hc:dec,{open:flash?'mhc':null,openNode:flash?'write':null});
      }
      def('attention',l.linear?'线性注意力':'稀疏注意力',l.linear?'Kimi Delta Attention':'DeepSeek Sparse Attention',l.linear?'teal':'blue','grid',
        l.linear?'用短卷积和逐通道衰减更新每个头的小型状态矩阵。状态大小不随历史长度增加。':
        (own?'在本层建立候选位置。':'从 L'+src+' 取得 Top-k 位置。')+'在本层的多头潜在注意力中，只读取这些位置对应的键值。',
        m0+'|路径~'+l.mode+'|头数~64|'+(l.linear?'单头维度~128':'每头 Q / V~256 / 256'),x,x,
        l.linear?t`o_t=S_t^\top q_t/\sqrt{128}`:t`o=\operatorname{softmax}(qK_{\mathcal I}^\top/16)V_{\mathcal I}`,
        l.linear?'递推状态先更新再读取，式中省略输出门控。':'I 表示同一查询的各头共享的前缀下标。',
        l.linear?'x = kda(x, conv_state, recurrent_state)':'x = sparse_mla(x, positions, kv_cache)',l.linear?ka:attention,{open:l.linear?'kda':'dsa'});
      def('ffn',l.dense?'稠密前馈':'混合专家',l.dense?'Dense SwiGLU':'Mixture of Experts','purple','graph',
        l.dense?'L0–2 采用相同拓扑。每层都持有自己的三份前馈矩阵。':'每个位置由路由器挑选 8 个专家，同时经过独立的共享专家，最后在隐藏空间合并。',
        m0+'|'+(l.dense?'中间宽度~12,288':routeName),x,x,l.dense?ffnEq:t`y=E_s(x)+\sum_{e\in A}a_e E_e(x)`,
        l.dense?'g 和 u 分别来自门投影和上投影。':'共享专家直接相加，8 个路由分支先加权。',
        l.dense?'y = dense(x)':'y = shared(x) + routed_mixture(x)',l.dense?mlp:mixture,{open:l.dense?'dense':'moe'});
      def('query','低秩查询','Query Projection','blue','grid','首个投影把隐藏向量压到 '+fmt(Q)+' 维。归一化后，第二个投影生成 64 个查询头。'+
        (flash?'全部 256 维都作为内容特征，不旋转。':'每头分为 192 维内容和 64 维 RoPE 通道。'),
        '低秩宽度~'+fmt(Q)+'|头数~64|头宽~256|位置通道~'+R,x,'查询潜向量~B S Q|查询头~B S N F',
        t`c_q=\operatorname{RMSNorm}(W_a^Q x),\quad q=W_b^Q c_q`,'生成索引的层还要复用查询潜向量。',
        'c_q = q_norm(q_a(x))\nq = q_b(c_q).reshape(B, S, 64, 256)'+(flash?'':'\nq = rotate_last(q, 64, positions)'),attention,
        {w:att('q_a_proj.weight','q_a_layernorm.weight','q_b_proj.weight')});
      def('latent','KV 潜向量','Latent KV Cache','teal','cache',flash?'每个位置保留 512 个内容分量。池化只发生在索引器里，主注意力仍使用逐 token 的 KV。':'每个位置保留 512 维内容和 64 维旋转键。即使共享选位下标，78 层也各自维护 KV 缓存。',
        '缓存宽度~'+(512+R)+'|内容~512|位置~'+R+'|BF16 每位置~'+fmt((512+R)*2)+' B',x,'缓存内容~B T C'+(flash?'':'|共享旋转键~B T R'),
        flash?t`c_t=\operatorname{RMSNorm}(W_a^{KV}x_t)`:t`[u_t;r_t]=W_a^{KV}x_t,\quad c_t=\operatorname{RMSNorm}(u_t)`,
        '缓存尺寸按逻辑分量计算，不含索引和分配开销。',flash?'cache.append(kv_norm(kv_a(x)))':'u, r = split(kv_a(x), [512, 64])\ncache.append(kv_norm(u), rope(r, positions))',attention,
        {w:att('kv_a_proj_with_mqa.weight','kv_a_layernorm.weight')});
      def('select',own?'稀疏选位':'跨层复用',own?'Lightning Indexer':'Shared Top-k','mint','search',
        own?(flash?'先在四个位置间池化，再对至多 512 个池展开位置，额外保留未满一池的尾部。':'用独立的小头对历史位置打分，取出至多 2,048 个因果候选。'):
        'L'+dsa+' 没有索引器权重。读取 L'+src+' 写出的下标，再访问本层的 KV 缓存。',
        '选位来源~L'+src+'|KV 来源~L'+dsa+'|预算~2,048'+(flash?' + 尾部':''),own?'隐藏状态~B S H|查询潜向量~B S Q':'源层位置~B S K','候选位置~B S K',
        own?rank:t`\mathcal I^{(${dsa})}_t=\mathcal I^{(${src})}_t`,
        own?'头权重吸收缩放常数。':'同一组下标可在多层中重复读取。',own?'ids = indexer(x, c_q, prefix_len)':'ids = index_buffer['+src+']',indexer,
        {open:'index',sources:own?[]:[['追溯 L'+src,'index','indices',src]]});
      def('indexQ','索引查询','Indexer Query','mint','search','索引器从降维后的查询状态形成 32 个检索头。原始隐藏状态再映射为每头一个打分权重。',
        '索引器~L'+src+'|查询头~32 × 128|权重~32','查询潜向量~B S Q|隐藏状态~B S H','索引查询~B S I J|头权重~B S I',
        t`q^I=W_q^Ic_q,\qquad w=\frac{W_w x}{\sqrt{32\cdot128}}`,'缩放常数可并入每头权重。','q_i = index_q(c_q).view(B, S, 32, 128)\nw = weights_proj(x) / 64',indexer,
        {w:index('wq_b.weight','weights_proj.weight')});
      def('indexK','索引键','Indexer Key','teal','cache','每个位置为全部索引头提供一个 128 维键。'+(flash?'经过 LayerNorm 后进入 IndexPool。':'同一索引器内的查询和键使用配套的位置旋转。'),
        '宽度~128|归一化~LayerNorm|位置旋转~'+(flash?'关闭':'64 维'),x,'索引键~B T J',
        t`k_t^I=\operatorname{LayerNorm}(W_k^I x_t)`,'主 KV 潜向量由另一组独立矩阵生成。','k_i = k_norm(index_k(x))'+(flash?'':'\nq_i, k_i = index_rope(q_i, k_i, positions)'),indexer,
        {w:index('wk.weight','k_norm.weight','k_norm.bias')});
      def('idxDot','候选打分','Weighted ReLU','mint','wave','各索引头计算相似度并经过 ReLU。按当前查询的 32 个权重相加，得到候选排名所用的一维分数。',
        '检索单位~'+(flash?'每 4 个位置一池':'单个位置')+'|检索头数~32','查询~B S I J|键~B '+(flash?'O':'T')+' J|权重~B S I','分数~B S '+(flash?'O':'T'),
        rank,'这里只筛选位置。注意力概率由主头重新计算。','score = sum_heads(w * relu(q_i @ k_i.T))',indexer);
      def('indices','候选下标','Causal Top-k','mint','search',flash?'以每个查询当前可见的长度为准，选至多 512 个完整池，再展开为 token 下标并拼上尾段。':'只在因果前缀中排序。生成的下标既供本层使用，也能供后续共享层读取。',
        '主预算~2,048|排序单位~'+(flash?'池':'token')+'|输出上限~'+(flash?'2,051':'2,048'),'分数~B S '+(flash?'O':'T'),'下标~B S K',
        flash?t`K=4\min(512,\lfloor T/4\rfloor)+(T\bmod 4)`:t`\mathcal I_t=\operatorname{TopK}_{j\le t}(s_j,\min(2048,T))`,
        flash?'最后一个未满的池最多包含 3 个位置。':'短前缀会保留全部可见位置。',
        flash?'ids = expand(topk(score, min(512, T//4)))\nids += range(T//4 * 4, T)':'ids = topk(causal(score), min(2048, T))',
        flash?ref('topk',413,505):indexer,{sources:!flash&&own?layers.filter(s=>s.origin===i&&!s.own).map(s=>['L'+s.id+' 复用','index','reuse',s.id]):[]});
      if(!flash){
        def('reuse','读取组首下标','Index Reuse','mint','cache','当前层从共享缓冲区读取选位结果。L0、L1 单独计算，L2 起每四层有一个索引器。',
          '来源层~L'+src+'|当前位置~L'+i+'|保留上限~2,048','组首下标~B S K','本层下标~B S K',t`a(i)=2+4\lfloor(i-2)/4\rfloor,\quad i\ge 2`,
          '例如 L5 读取 L2 的下标，L6 重新计算。','ids = shared_topk.read(source_layer='+src+')',indexer,{sources:[['追溯 L'+src,'index','indices',src]]});
      }
      if(!own)mods.indices={...mods.reuse,id:'indices',title:'共享选位结果',en:'Shared Indices',desc:'选位下标保持原值，各层使用独立的缓存键。读取相同的候选位置后，注意力概率仍然逐层重算。'};
      def('aggregate','稀疏聚合','Sparse MLA','blue','grid','查询与选中前缀的键计算点积，按头归一化，再对对应的值向量加权求和。',
        '查询头数~64|Q / K 宽度~256|V 宽度~256','查询头~B S N F|候选位置~B S K|内容缓存~B T C'+(flash?'':'|旋转键~B T R'),'注意力输出~B S N F',
        t`o_h=\sum_{j\in\mathcal I}\operatorname{softmax}_j(q_h^\top k_{hj}/16)\,v_{hj}`,'公式按逻辑展开，内核可以把解压矩阵吸收到其他投影中。','y = sparse_mla(q, cache, ids, scale=1/16)',attention,{open:'scores'});
      def('gather','读取入选 KV','Gather & Decode','teal','cache','按照已选下标访问本层缓存。展开后，每个头均有自己的内容键和值向量。'+(flash?'':'再拼接该位置共享的 64 维旋转键。'),
        '位置来源~L'+src+'|缓存来源~L'+dsa+'|每头展开~'+D+' + 256','位置~B S K|缓存~B T C'+(flash?'':'|旋转键~B T R'),'逻辑键~B S K N F|逻辑值~B S K N F',
        t`[k_{hj}^{C};v_{hj}]=W_{b,h}^{KV}c_j,\quad j\in\mathcal I_t`,'逻辑展开便于理解维度。后端可直接在低秩空间中计算。','keys, values = split(kv_b(cache[ids]), ['+D+', 256])'+(flash?'':'\nkeys = concat(keys, cached_rope[ids])'),attention,
        {w:att('kv_b_proj.weight'),sources:[['选位依据 · L'+src,'index','indices',src]]});
      def('prob','候选归一化','Scaled Softmax','blue','wave','沿候选位置维度做归一化。每个头共享同一批位置，但使用自己的查询、键和概率。',
        '缩放因子~1 / 16|归一化轴~候选位置','查询~B S N F|逻辑键~B S K N F','每头概率~B S N K',
        t`p_{hj}=\frac{\exp(q_h^\top k_{hj}/16)}{\sum_{r\in\mathcal I}\exp(q_h^\top k_{hr}/16)}`,'每头查询宽度是 256，平方根为 16。','p = softmax(q @ keys.T / 16, dim=-1)',attention);
      def('acc','加权求和','Value Reduction','blue','layers','每个候选位置的值根据当前头的注意力概率贡献到输出。聚合后不再保留历史位置维度。',
        '头数~64|每头输出~256','概率~B S N K|逻辑值~B S K N F','每头输出~B S N F',
        t`o_h=\sum_{j\in\mathcal I}p_{hj}v_{hj}`,'每个查询位置输出 64 组特征。','o = p @ values',attention);
      def('oproj','输出投影','Output Projection','blue','output','把 64 个头的输出拼接成 16,384 维向量，投影到主干宽度，交给残差路径。',
        '输入宽度~16,384|输出宽度~'+fmt(H),'每头输出~B S N F',x,t`y=W_o[o_1;\dots;o_{64}]`,'逻辑维度按所有并行分区合并后表示。','y = o_proj(o.flatten(-2))',attention,{w:att('o_proj.weight')});

      def('route','专家路由','Sigmoid Router','purple','graph','路由分数来自隐藏状态的线性投影。先做 Sigmoid，再加专家校正偏置选择 8 个候选。偏置只影响排序。',
        routeName+'|路由精度~FP32',x,'路由概率~B S E|专家编号~B S A',routing,'原始分数在选定专家间重新归一化。',
        'p = sigmoid(gate(x).float())\nids = topk(p + correction_bias, 8)',mixture,{w:moe('gate.weight','gate.e_score_correction_bias')});
      def('routeWeight','路由系数','Renormalize','purple','sliders','取入选 8 个专家的原始分数，在该集合内归一化，并乘以路由缩放因子。',
        '选择数~8|系数和~2.5','原分数~B S E|专家编号~B S A','混合系数~B S A',
        t`a_e=2.5\,p_e\Big/\sum_{j\in A}p_j`,'缩放只作用于路由分支。','selected = gather(p, ids)\na = 2.5 * selected / selected.sum(-1, keepdim=True)',mixture);
      def('routed','路由专家','Routed Experts','purple','chip','将位置分发给选定专家。I/O 页可以切换专家编号，查看三份具体矩阵、FP8 存储形状及分片。',
        routeName+'|当前查看~专家 '+e+'|中间宽度~2,048',x+'|专家编号~B S A','路由输出~B S A H',
        ffnEq,'每个专家有独立的门投影、上投影和下投影。','outputs = dispatch_and_run(x, ids, experts)',mixture,
        {expert:true,open:'expert',w:moe(...['gate','up','down'].map(p=>'experts.'+e+'.'+p+'_proj.weight'))});
      def('always','共享专家','Shared Expert','teal','chip','共享专家不参与 Top-k，每个位置都会通过它。共享范围在同一层内，不同层的参数独立。',
        '专家数~1|中间宽度~2,048|覆盖~全部位置',x,'共享输出~B S H',ffnEq,'共享分支具有独立的前馈参数。',
        'shared = shared_experts(x)',mixture,{open:'shared',w:moe('shared_experts.gate_proj.weight','shared_experts.up_proj.weight','shared_experts.down_proj.weight')});
      def('mix','专家合并','Combine','purple','layers','沿专家维按路由系数求和，再加上共享分支输出。合并结果恢复为每位置一条隐藏向量。',
        '路由分支~8|共享分支~1|输出宽度~'+fmt(H),'路由输出~B S A H|混合系数~B S A|共享输出~B S H',x,
        t`y=E_s(x)+\sum_{e\in A}a_eE_e(x)`,'输出交给本层的第二个残差写回。','y = shared + sum(a[..., None] * outputs, dim=-2)',mixture);
      const routed=view==='expert',dense=view==='dense',prefix=dense?'':routed?'experts.'+e+'.':'shared_experts.';
      const proj=key=>bind(ll(dense?(l.dense?i:0):(l.dense?firstMoE:i))+'mlp.'+prefix,key+'_proj.weight',key+'_proj.weight_scale_inv');
      const ffshape=routed?'Z':'B S',mid=dense?'U':'M',fWidth=dense?'12,288':'2,048';
      const ffTag=(dense?'路径~稠密':routed?'专家编号~'+e:'路径~共享')+'|中间宽度~'+fWidth;
      for(const gate of [true,false]){
        const key=gate?'gate':'up';
        def(key,gate?'门投影':'上投影',gate?'Gate Projection':'Up Projection','purple','grid',
          gate?'门分支根据输入生成逐通道开关。它控制中间特征的强弱，与选择专家的路由门分属两组参数。':'内容分支保留独立的线性特征，随后与激活的门分支逐元素相乘。',
          ffTag+'|权重~FP8','输入~'+ffshape+' H','投影~'+ffshape+' '+mid,gate?t`g=W_gx`:t`u=W_ux`,
          '权重按输出宽度、输入宽度排列。',key+' = '+key+'_proj(x)',mlp,{expert:routed,w:proj(key)});
      }
      def('act',flash?'限幅激活':'门控激活',flash?'Clamped SwiGLU':'SwiGLU','pink','wave',
        flash?'门投影的上界为 10，内容分支上下限为 ±10。限幅后将 SiLU 门值与内容相乘。':'对门投影施加 SiLU，再与上投影逐元素相乘。',
        ffTag+'|限幅~'+(flash?'10':'无'),'门~'+ffshape+' '+mid+'|内容~'+ffshape+' '+mid,'门控特征~'+ffshape+' '+mid,
        flash?t`u'=\operatorname{clip}(u,-10,10),\quad h=\operatorname{SiLU}(\min(g,10))\odot u'`:t`h=g\odot\sigma(g)\odot u`,
        '两条分支具有相同的中间宽度。',flash?'h = silu(minimum(gate, 10)) * clip(up, -10, 10)':'h = silu(gate) * up',flash?ref('act',207,257):mlp);
      def('down','下投影','Down Projection','purple','output','将门控后的中间特征还原到隐藏宽度。FP8 权重及其分块缩放值可在 I/O 中分别查看。',
        ffTag+'|输出宽度~'+fmt(H),'门控特征~'+ffshape+' '+mid,'输出~'+ffshape+' H',t`y=W_dh`,'路由分支会在位置重排后参与混合。','y = down_proj(h)',mlp,{expert:routed,w:proj('down')});
      def('norm','最终归一化','Final RMSNorm','gold','sliders','把主干末层的隐藏向量按位置归一化，控制词表投影前的特征幅度。',
        'ε~10⁻⁵|宽度~'+fmt(H),x,'归一化状态~B S H',rms,'末层有独立的增益参数。','x = rms_norm(x)',head,{w:main('norm.weight')});
      def('lm','词表投影','LM Head','gold','grid','每个词表项对应一个分数，主模型和多词预测分支可以使用同一输出矩阵。',
        '词表~154,880|精度~BF16',x,'分数~B S V',t`z=xW_{\rm lm}^\top`,'矩阵第一维是词表大小。','logits = lm_head(x)',head,{w:[weight('lm_head.weight')]});
      def('sample','下一词元','Token Sampling','gold','spark','使用当前末位置的分数生成下一词元。页面列出 generation_config.json 的默认值，实际请求可覆盖。',
        'temperature~1.0|top_p~0.95','末位置分数~B V','词元~B',t`p=\operatorname{softmax}(z/\tau)`,'Top-p 保留累计概率达到阈值的最小高概率集合，重新归一化后抽样。','token = sample(top_p(softmax(last_logits), 0.95))',[hub+'generation_config.json','生成配置']);
      def('eh','双路归一化','Embedding + Hidden','pink','input','分别归一化新词元的嵌入和来自主干或上一草稿步的状态，按特征维拼接。',
        '附加层~L'+L+'|拼接宽度~'+fmt(2*H),'嵌入~B S H|前步状态~B S H','拼接~B S '+(2*H),
        t`u=[\operatorname{Norm}_e(e_t);\operatorname{Norm}_h(h_{t-1})]`,'参考后端会在起始位置将嵌入置零。',
        'e = zero_at_start(embed(ids), positions)\nu = concat(enorm(e), hnorm(previous))',draft,{w:mtp('enorm.weight','hnorm.weight')});
      def('ehProj','联合投影','EH Projection','pink','grid','学习如何把词元和前步两路信息组合回单个主干宽度。',
        '输入宽度~'+fmt(2*H)+'|输出宽度~'+fmt(H),'拼接~B S '+(2*H),x,t`x=W_{eh}u`,'该投影只用于额外的多词预测层。','x = eh_proj(u)',draft,{w:mtp('eh_proj.weight')});
      def('draftBlock','草稿解码层','MTP Decoder','pink','layers',
        '索引中 L'+L+' 保存额外一层 DSA 和混合专家。'+(flash?'这层不使用 KDA 和四流 mHC。':'该层持有独立的索引器权重。'),
        '主干外层号~L'+L+'|注意力~DSA|'+routeName,x,x,t`h'=B_{\rm MTP}(x)`,'一次草稿步调用该层一次。','x = draft_decoder(x, positions)',draft,
        {w:mtp('input_layernorm.weight','self_attn.indexer.wq_b.weight','self_attn.q_b_proj.weight','mlp.gate.weight')});
      def('draftHead','草稿预测','Shared Output Head','gold','spark','独立的草稿归一化后使用共享词表投影。归一化结果还可作为下一草稿步的输入。',
        '下一个词元~候选|词表~154,880',x,'草稿状态~B S H|候选分数~B S V',t`\hat h=\operatorname{Norm}_{d}(h'),\quad z_d=W_{\rm lm}\hat h`,
        '推测步数由运行时决定，配置中的 1 表示一套额外层参数。','h = draft_norm(x)\nreturn lm_head(h), h',draft,{w:[...mtp('shared_head.norm.weight'),weight('lm_head.weight')]});

      if(flash){
        const vis=(...k)=>bind('model.visual.',...k),vit=(...k)=>vis(...k.map(n=>'blocks.'+v+'.'+n));
        const vref=ref('vision',577,620),z='视觉特征~P W',y='视觉位置~Y H';
        def('vision','视觉输入','Vision Transformer','teal','vision','图像与视频进入同一个视觉主干。处理器按 14 × 14 空间块和 2 帧的时间块组织输入，视觉编码后合并相邻特征。',
          '深度~24|通道~1,024|注意力头~16','视觉块~P 3 2 14 14',y,t`Z_{24}=(V_{23}\circ\cdots\circ V_0)(Z_0)`,'先在视觉空间建模，再映射至语言宽度。','z = patch_embed(pixel_values)\nfor block in blocks:\n    z = block(z)\nreturn merge(z)',vref,{art:'vision',open:'vision',links:[cfg,['处理器',hub+'processor_config.json']]});
        def('patch','时空切块','Patch Embedding','teal','vision','三维卷积的核一次覆盖两帧和 14 × 14 像素。P 为处理器形成的视觉块总数。',
          '时间核~2|空间核~14 × 14|输出通道~1,024','视觉块~P 3 2 14 14',z,t`Z_0=\operatorname{Conv3D}_{2,14,14}(I)`,'视觉处理器补齐后的输入按块处理。','z = conv3d(patches).flatten(1)',ref('vision',63,90),{w:vis('patch_embed.proj.weight','patch_embed.proj.bias')});
        def('vit','视觉注意力','ViT Attention','teal','grid','每个视觉块将 QKV 合并投影，分别归一化 Q 和 K 并施加视觉位置旋转。每头 64 维。',
          '当前视觉层~'+v+' / 23|头数~16|每头~64',z,z,t`Z'=Z+W_o[\operatorname{softmax}(QK^\top/8)V]`,'Q、K、V 来自预归一化后的视觉特征。','q,k,v = qkv(norm1(z))\nq,k = visual_rope(q_norm(q),k_norm(k))\nz += proj(attention(q,k,v))',ref('vision',130,241),
          {vision:true,w:vit('norm1.weight','attn.qkv.weight','attn.q_norm.weight','attn.k_norm.weight','attn.proj.weight')});
        def('vitFfn','视觉前馈','Vision MLP','teal','grid','对每个视觉位置独立完成带限幅的门控前馈，再走一次残差连接。I/O 页可定位 24 个视觉块各自的权重。',
          '当前视觉层~'+v+' / 23|中间宽度~4,096|限幅~10',z,z,t`Z''=Z'+\operatorname{MLP}(\operatorname{RMSNorm}(Z'))`,'包含两路上行投影和一路下行投影。','z += vision_mlp(norm2(z))',ref('vision',242,299),{vision:true,w:vit('norm2.weight','mlp.gate_proj.weight','mlp.up_proj.weight','mlp.down_proj.weight')});
        def('resize','空间合并','Spatial Downsample','teal','vision','24 个视觉块后做 RMSNorm，重排空间相邻项，再用 2 × 2 卷积减少视觉位置数。',
          '合并比~4 → 1|输出通道~4,096',z,y,t`Y=P/4,\quad Z_d=\operatorname{Conv2D}_{2,2}(\operatorname{Norm}(Z_{24}))`,'四个相邻位置换成一个语言宽度的特征。','z = downsample(regroup_2x2(post_norm(z)))',vref,{w:vis('post_layernorm.weight','downsample.weight','downsample.bias')});
        def('project','视觉投影','Patch Merger','teal','input','线性投影、LayerNorm、GELU 后接门控前馈，对合并后的视觉内容做最终转换。',
          '投影宽度~4,096|中间宽度~10,240',y,y,t`Z_v=\operatorname{MLP}(\operatorname{GELU}(\operatorname{LN}(WZ_d)))`,'输出按占位顺序送往文本序列。','z = gelu(layer_norm(proj(z)))\nz = merger_mlp(z)',ref('vision',301,350),{w:vis('merger.proj.weight','merger.post_projection_norm.weight','merger.gate_proj.weight','merger.up_proj.weight','merger.down_proj.weight')});
        def('combine','视觉文本融合','Embedding Merge','mint','input','把 4,096 维视觉特征放到图像、视频占位位置，保留其他文本嵌入。纯文本时可省略视觉分支。',
          '图像 ID~154854|视频 ID~154855|隐藏宽度~4,096',x+'|'+y,x,t`X[\mathcal P_{\rm vis}]\gets Z_v`,'占位符数量与合并后的视觉位置数匹配。','x[image_or_video_mask] = visual_features',ref('model',1386,1595),{art:'fuse',open:'input'});
        def('expand','扩为四流','mHC Expand','pink','layers','进入第一层前，把同一隐藏向量复制为四行，后续各层再动态读写。', '副本数~4|单流宽度~4,096',x,state,
          t`X_0=\mathbf1_4 x^\top`,'初值相同，后续的写入系数各自独立。','X = repeat(x, streams=4)',ref('mhc',1039,1042));
        def('collapse','四流收束','mHC Contract','pink','layers','L44 结束后逐通道平均四条残差流，再做最终 RMSNorm。','输入流~4|输出流~1',state,x,
          t`x=\tfrac14\sum_{r=1}^4 X_r`,'参考实现的 hc_contract 为算术平均。','x = mean(X, dim=-2)',ref('mhc',1044,1046));
        def('signals','混合信号','Dynamic Mixing','pink','sliders','将四流展平，归一化后投影为 24 个控制量。每层为注意力和前馈子层各保存一套参数。',
          m0+'|展平宽度~16,384|读 / 写 / 混合~4 / 4 / 16',state,'控制量~B S 24',t`z=\alpha\odot W\,\operatorname{RMS}(\operatorname{vec}(X))+b`,
          '三个缩放系数按读、写、混合三组广播。','read, write, matrix = split(hc_fn(X), [4,4,16])',ref('model',579,605),{w:block('hc_attn_fn','hc_attn_base','hc_attn_scale','hc_ffn_fn','hc_ffn_base','hc_ffn_scale')});
        def('coeff','读写门','Read & Write Gates','pink','wave','读门把四条流汇成一条子层输入，写门决定每条流接收多少子层结果。',
          '读门~4|写门~4|写门倍率~2','控制量~B S 24','读门~B S G|写门~B S G',t`a=\sigma(z_a)+\epsilon,\quad b=2\sigma(z_b)`,'此处 ε 取 hc_eps，即 10⁻⁶。','a = sigmoid(read) + eps\nb = 2 * sigmoid(write)',ref('model',802,833));
        def('balance','流间平衡','Sinkhorn','pink','grid','把 16 个混合量重排成 4 × 4，交替进行行列归一化，使混合矩阵接近双随机矩阵。',
          '矩阵~4 × 4|迭代次数~20|ε~10⁻⁶','混合量~B S 16','混合矩阵~B S G G',
          t`C=\operatorname{Sinkhorn}_{20}(z_C),\qquad C\mathbf 1\approx C^\top\mathbf1\approx\mathbf1`,'有限次迭代近似满足行和列约束。','C = sinkhorn(matrix.view(4,4), iterations=20)',ref('model',802,833));
        def('read','子层计算','Read & Compute','blue','chip','读门加权汇合四条流，按当前子层执行归一化及注意力或前馈运算。',
          m0+'|入口~4 路|运算宽度~4,096',state+'|读门~B S G',x,t`y=F(a^\top X)`,'F 包含对应子层的预归一化。','y = sublayer(norm(a @ X))',hc);
        def('write','写回四流','mHC Write','pink','layers','一条路径用混合矩阵更新旧流，另一条路径把子层结果乘写门，再把两者相加。',
          m0+'|输入输出~4 条流',state+'|写门~B S G|混合矩阵~B S G G|子层输出~B S H',state,hcEq,'每个位置都独立计算混合矩阵和门向量。','X = C.T @ X + outer(b, y)',hc);

        const kshape='B S N Dk',kState='状态~B N Dk Dk',kdim='注意力头~64|每头~128';
        def('qkv','三路投影','KDA QKV','teal','grid','三组独立矩阵分别从 4,096 扩展到 8,192，拆为逐头的查询、键和值。',kdim,x,'Q、K、V~3 '+kshape,t`(q,k,v)=(W_qx,W_kx,W_vx)`,'这里保留三条逻辑分支。','q,k,v = q_proj(x), k_proj(x), v_proj(x)',ka,{w:kda('q_proj.weight','k_proj.weight','v_proj.weight')});
        def('conv','局部卷积','Short Convolution','teal','wave','逐通道因果卷积覆盖当前位置和前三个位置。卷积激活后，每头的查询和键分别做 L2 归一化。',
          '核宽~4|分支~Q / K / V|激活~SiLU','Q、K、V~3 '+kshape,'局部特征~3 '+kshape,t`u_t=\operatorname{SiLU}\left(\sum_{j=0}^3 c_j\odot x_{t-j}\right)`,
          '各分支有独立的逐通道核。','q,k,v = short_conv_silu(q,k,v)\nq,k = l2(q),l2(k)',ref('kda',794,850),{w:kda('q_conv1d.weight','k_conv1d.weight','v_conv1d.weight')});
        def('decay','衰减与更新门','Bounded Decay','gold','sliders','产生逐通道的对数衰减率与逐头的更新系数。前者由秩 128 的两级投影生成，后者经过 Sigmoid。',
          '对数衰减下界~−5|更新门~64|衰减值~8,192',x,'衰减~'+kshape+'|更新门~B S N',kGate,'对结果取指数得到正的遗忘系数。',
          'f = f_b(f_a(x))\na = exp(-5 * sigmoid(exp(A_log)*(f+dt_bias)))\nbeta = sigmoid(b_proj(x))',ref('kda',703,708),{w:kda('f_a_proj.weight','f_b_proj.weight','A_log','dt_bias','b_proj.weight')});
        def('memory','状态递推','Delta Rule','teal','cache','每个头用 128 × 128 的状态保存历史，先通道衰减，再用键对应的值预测误差做秩一更新。',
          kdim+'|状态元素 / 序列~1,048,576',kState+'|局部特征~3 '+kshape+'|更新门~B S N|衰减~'+kshape,'新状态~B N Dk Dk|读出~'+kshape,
          stepEq,'以键为行、值为列，逐位置表示递推。参考内核可以按块并行计算。','S = decay(S, a)\nS += beta * outer(k, v - S.T @ k)\ny = S.T @ q / sqrt(128)',ref('kda',1023,1046),{open:'state'});
        def('forget','衰减旧状态','State Decay','teal','cache','逐个键通道控制旧状态的保留程度。','行数~128|列数~128',kState+'|衰减~B N Dk',kState,t`\bar S_t=\operatorname{diag}(a_t)S_{t-1}`,'对每一行广播不同的衰减。','S = a[:, None] * S',ref('kda',703,708));
        def('delta','值预测误差','Value Error','gold','wave','使用当前键查询衰减后的记忆，再以实际值减去预测值。',kdim,kState+'|键、值~2 B N Dk','误差~B N Dk',t`\Delta_t=v_t-\bar S_t^\top k_t`,'历史预测越接近目标，更新越小。','delta = v - S.T @ k',ref('kda',1023,1046));
        def('correct','秩一更新','Rank-one Update','teal','grid','键向量与误差做外积，更新门控制写入强度。',kdim,kState+'|键~B N Dk|误差~B N Dk|更新门~B N',kState,t`S_t=\bar S_t+\beta_t k_t\Delta_t^\top`,'更新后的状态将传给下一位置。','S += beta * outer(k, delta)',ref('kda',1023,1046));
        def('lookup','状态读出','State Readout','teal','output','每头的当前查询从更新后的状态中读出 128 维结果。',kdim,kState+'|查询~B N Dk','读出~B N Dk',t`o_t=S_t^\top q_t/\sqrt{128}`,'除以头宽的平方根。','y = S.T @ q / sqrt(128)',ref('kda',1023,1046));
        def('kGate','输出门控','Gated RMSNorm','gold','sliders','状态读出做逐头 RMSNorm，再用低秩门产生的 Sigmoid 值调制，投影回 4,096 维。',
          '门投影~4,096 → 128 → 8,192|输出~4,096','读出~'+kshape+'|输入~B S H',x,t`y=W_o[\operatorname{Norm}(o)\odot\sigma(W_b^gW_a^g x)]`,
          '输出门与衰减门使用不同的参数。','y = o_proj(norm(o)*sigmoid(g_b(g_a(x))))',ka,{w:kda('g_a_proj.weight','g_b_proj.weight','o_norm.weight','o_proj.weight')});

        const pooled='池化键~B O J';
        def('pool','索引池化','IndexPool','mint','layers','连续 4 个索引键合并为一个加权表示。主注意力缓存仍逐 token 保留。',
          '池宽~4|索引键宽~128|池数~⌊T / 4⌋','索引键~B T J|历史特征~B T H',pooled,t`\bar k_g=\sum_{r=0}^3\alpha_{g,r}\odot k^I_{4g+r}`,'在同一池内按通道归一化。','pooled = index_pool(keys, gate, ape, size=4)',ref('pool',141,231),{open:'pool'});
        def('poolGate','位置门控','Pooling Gate','gold','sliders','每个位置投影出 128 个门值，再加上该位置在 4 个槽中的可学习偏置。','通道数~128|位置偏置~4 × 128','历史特征~B T H','槽位打分~B O 4 J',
          t`u_{g,r}=W_g x_{4g+r}+p_r`,'通道权重可以在不同位置之间变化。','score = group(gate(x),4) + slot_bias',ref('attn',240,255),{w:index('index_kpool_compress_gate','index_kpool_compress_ape')});
        def('pooling','四键合一','Weighted Pool','mint','layers','沿池内位置做 Softmax，再对四个原始索引键逐通道求加权和。','压缩比~4 → 1|保留通道~128','槽位打分~B O 4 J|完整键组~B O 4 J',pooled,t`\alpha_{g,:,d}=\operatorname{softmax}_r(u_{g,:,d}),\quad \bar k_{g,d}=\sum_r\alpha_{g,r,d} k^I_{4g+r,d}`,'压缩只影响检索阶段。','pooled = sum(softmax(score, dim=-2)*groups, dim=-2)',ref('pool',141,231));
        def('poolPick','检索完整池','Pool Top-k','mint','search','对完整池的压缩键打分。2,048 个位置的预算对应最多 512 个池。','整池预算~512|池宽~4',pooled+'|查询~B S I J','池编号~B S ≤512',
          t`\mathcal G_t=\operatorname{TopK}(s,\min(512,\lfloor T/4\rfloor))`,'按当前查询的因果前缀截断。','pools = topk(score(q, pooled), min(512,T//4))',ref('topk',413,430));
        def('tail','补齐尾部','Expand + Tail','blue','layers','展开选中池的 4 个位置，同时加入未满池的可见尾段。',
          '完整池位置~≤2,048|尾部~0 – 3|总上限~2,051','池编号~B S ≤512|可见长度~B S','候选下标~B S K',
          t`\mathcal I_t=\{4g+r\mid g\in\mathcal G_t,0\le r<4\}\cup[4\lfloor T/4\rfloor,T)`,
          '按零基 token 编号表示。','ids = [4*g+r for g in pools for r in range(4)]\nids.extend(range((T//4)*4, T))',ref('pool',797,852));
      }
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

      const x=[null,'隐藏状态','[B, S, H]'],out=[null,'子层输出','[B, S, H]'];
      const layerIn=[null,'L'+i+' · 输入',flash?'[B, S, 4, H]':'[B, S, H]'];
      const layerOut=[null,'L'+i+' · 输出',layerIn[2]];
      const row=(...items)=>items.map(item=>[item]);
      switch(view){
        case 'overview':{
          if(flash){
            node('text',164,48,236,68,'文本输入','Text Tokens','main');
            node('vision',476,48,248,68,'视觉输入','Vision · 24 层','main');
            node('combine',320,151,316,68,'多模态嵌入','Embedding Merge','main');
            arc(164,82,293,117);arc(476,82,347,117);
          }else{
            node('text',320,48,304,68,'文本输入','Text Tokens','main');
            node('embed',320,151,304,68,'文本嵌入','154,880 × 6,144','main');
            line(320,82,117);
          }
          // The schedule describes the two ranges. Only those ranges execute.
          node('warm',175,273,294,80,'稠密前馈层','L0 – 2 · '+(flash?'KDA':'DSA'),'main','×3');
          node('experts',175,405,294,80,'混合专家层','L3 – '+(L-1),'main','×'+(L-3));
          n('trunk',495,339,'主干共 '+L+' 层',flash?'34 KDA + 11 DSA':'21 建索引 · 57 复用',252,94);
          node('out',163,546,273,74,'输出头','Norm + LM Head','main');
          node('draft',477,546,274,74,'多词预测','MTP · L'+L,'main','×1');
          arc(320,185,175,233);line(175,313,365);
          path('M322 273H335Q345 273 345 283V395Q345 405 335 405H322','shared');
          path('M345 339H369','shared');
          edges.at(-1).marker=edges.at(-2).marker=false;
          mark(494,268,'层级分布','blue');
          arc(154,445,163,509);arc(217,445,477,509,'draft');
          mark(359,477,'末层特征','pink');
          path('M299.5 546H340','draft');
          return stretch(640,600);
        }
        case 'input':return flash?flow([
          [['text','文本分词','Token ID'],[null,'图像与视频','Visual Inputs']],
          [['embed','文本嵌入','H = 4,096'],['vision','视觉编码器','ViT + Merger']],
          [['combine','多模态融合','按占位位置替换']],
          [['expand','扩为四流','4 × 4,096']],
          [[null,'进入解码主干','[B, S, G, H]']]
        ]):flow(row([null,'对话消息','Messages'],['text','文本分词','Token ID'],['embed','词表查找','154,880 × 6,144'],[null,'送入 L0','[B, S, 6,144]']));
        case 'vision':return flow(row([null,'图像与视频','Pixel Values'],['patch','时空切块','2 × 14 × 14'],['vit','视觉注意力 ×24','16 heads · 64 d'],['vitFfn','视觉前馈 ×24','1,024 → 4,096 → 1,024'],['resize','空间合并','Conv2D · 2 × 2'],['project','视觉投影','GELU + SwiGLU'],[null,'语言空间','[Y, H]']));
        case 'layer':return flow(row(layerIn,['preAttn',flash?'四流读出 + 归一化':'注意力前归一化','RMSNorm'],
          ['attention',l.linear?'线性注意力':'稀疏注意力',l.linear?'KDA · 64 × 128':flash?'DSA · IndexPool':l.own?'DSA · 计算索引':'DSA · 复用 L'+l.origin],
          ['postAttn',flash?'四流写回':'注意力残差',flash?'mHC Post':'Residual Add'],
          ['preFfn',flash?'四流读出 + 归一化':'前馈前归一化','RMSNorm'],
          ['ffn',l.dense?'稠密前馈':'混合专家',l.dense?'SwiGLU · 12,288':'MoE · '+E+' 选 8'],
          ['postFfn',flash?'四流写回':'前馈残差',flash?'mHC Post':'Residual Add'],layerOut),[],[[0,3,-1],[3,6,1]]);
        case 'dsa':return flow([
          [x],[['query','低秩查询','Q · '+fmt(Q)],['latent','KV 潜向量','C · '+(512+R)]],
          [['select',l.own?'稀疏选位':'复用索引',flash?'IndexPool ×4':'来源 L'+l.origin],[null,'本层缓存','L'+i+' · KV']],
          [['aggregate','稀疏注意力','Sparse MLA']],[['oproj','输出投影','16,384 → '+fmt(H)]],[out]
        ],[null,[[0,0,l.own?'':'shared'],[1,1]]],[[1,3,-1,'shared']]);
        case 'index':return l.own?flow([
          [[null,'查询潜向量','[B, S, Q]'],x],
          [['indexQ','索引查询与头权重','32 × 128'],['indexK','索引键','128 d']],
          ...(flash?[[[null,'索引查询','[B, S, I, J]'],['pool','索引池化','IndexPool ×4']]]:[]),
          [['idxDot','候选打分','Weighted ReLU']],[['indices','因果 Top-k',flash?'512 池 + 尾部':'最多 2,048 个位置']],[[null,'供本层检索','[B, S, K]']]
        ],[[[0,0],[1,0],[1,1]]]):flow([
          [[null,'组首位置','L'+l.origin+' · Top-k',true]],[['reuse','复用组首下标','L'+l.origin+' → L'+i]],
          [['indices','共享选位结果','最多 2,048 个下标']],[['gather','读取本层 KV','L'+i+' · KV Cache']],[[null,'入选键值','至多 2,048 个位置']]
        ],[[[0,0,'shared']]]);
        case 'scores':return flow([
          [[null,'候选下标','[B, S, K]'],[null,'本层缓存','L'+i+' · KV',true]],
          [['gather','读取入选 KV','KV Decode']],[['prob','候选归一化','Softmax · 1 / 16']],[['acc','加权求和','64 × 256']],[[null,'逐头结果','[B, S, N, F]']]
        ],[],[[1,3,1,'shared']]);
        case 'moe':return flow([
          [x],[['route','选择路由专家',E+' 选 8'],['always','共享专家','Shared ×1']],
          [['routeWeight','归一化与缩放','× 2.5'],['routed','路由专家','激活 8 个']],
          [['mix','专家合并','Weighted Sum + Shared']],[out]
        ],[null,[[0,0],[0,1]]],[[1,3,1]]);
        case 'expert':case 'shared':case 'dense':{
          const d=view==='dense'?'12,288':'2,048';
          return flow([[[null,views[view]+' · 输入',view==='expert'?'[Z, H]':'[B, S, H]']],
            [['gate','门投影','H → '+d],['up','上投影','H → '+d]],
            [['act',flash?'限幅门控':'门控激活',flash?'SwiGLU · Limit 10':'SwiGLU']],[['down','下投影',d+' → H']],[[null,'前馈输出',view==='expert'?'[Z, H]':'[B, S, H]']]]);
        }
        case 'mtp':return flow([
          [[null,'当前词嵌入','[B, S, H]'],[null,'前步状态','[B, S, H]',true]],
          [['eh','双路归一化','Norm + Concat']],[['ehProj','联合投影','2H → H']],[['draftBlock','草稿解码层','DSA + MoE · L'+L]],
          [['draftHead','草稿预测','Norm + LM Head']],[[null,'送往主模型验证','Draft Proposals']]
        ]);
        case 'head':return flow(row([null,'主干末层输出',flash?'[B, S, G, H]':'[B, S, H]'],...(flash?[['collapse','四流收束','Mean · 4 → 1']]:[]),
          ['norm','最终归一化','RMSNorm'],['lm','词表投影','H → 154,880'],['sample','下一词元','Top-p · 0.95'],[null,'输出 ID','[B]']));
        case 'mhc':return flow([[layerIn],[['signals','混合信号','16,384 → 24']],
          [['coeff','读写门','4 + 4'],['balance','流间平衡','Sinkhorn ×20']],
          [['read','子层计算','Attention / FFN'],[null,'流间矩阵','4 × 4']],
          [['write','写回四流','Mix + Write']],[layerOut]
        ],[],[[0,4,-1]]);
        case 'pool':return flow(row([null,'历史特征与索引键','Prefix'],['poolGate','位置门控','Linear + Slot Bias'],['pooling','四键合一','Weighted Pool'],['poolPick','检索完整池','Top-512'],['tail','展开并补齐尾部','2,048 + 0…3'],[null,'候选下标','[B, S, K]']));
        case 'kda':return flow([[x],[['qkv','三路投影','Q / K / V'],['decay','衰减与更新门','a, β']],
          [['conv','局部卷积','Conv1D · 4'],[null,'门值','每通道 / 每头']],
          [['memory','状态递推','64 × 128 × 128']],[['kGate','输出门控','Gated RMSNorm']],[out]
        ],[],[[0,4,1]]);
        case 'state':return flow(row([null,'上一步状态','[B, N, Dk, Dk]',true],['forget','按通道衰减','Decay'],['delta','预测误差','Value Error'],['correct','秩一更新','Delta Rule'],['lookup','状态读出','Readout'],[null,'单步输出','[B, N, Dk]']),[],[[1,3,1]]);
      }
    }
    registerModel({
      highlights:flash?[['混合主干','layer','attention',3],['四键池化','pool','tail',3],['四流 mHC','mhc','balance',3]]:
        [['索引复用','index','reuse',3],['注意力','dsa','select',2],['前馈切换','layer','ffn',3]],
      guide(view,i){
        const l=layers[i];
        if(flash&&view==='layer')return layerGuide(view,[[2,'KDA'],[3,'DSA'],[4,'KDA'],[43,'DSA'],[44,'尾层']],
          (l.linear?'KDA 更新递推状态':'DSA 通过 IndexPool 检索本层 KV')+'，随后运行'+(l.dense?'稠密前馈':'混合专家')+'。两步都使用四流 mHC。');
        if(!flash&&['layer','dsa','index'].includes(view)){
          const base=Math.min(L-8,2+8*Math.max(0,Math.floor((i-2)/8)));
          const steps=[base,base+1,base+3,base+4].map(j=>[j,layers[j].mode]);
          return layerGuide(view,steps,'L'+i+(l.own?' 自行计算 Top-k':' 复用 L'+l.origin+' 的位置下标')+'，读取 L'+i+' 自己的 KV。前馈使用'+(l.dense?'稠密层':'MoE')+'。');
        }
      },
      examples:flash?{pool:{
        label:'可见长度 T',min:1,max:tc.max_position_embeddings,initial:2053,
        presets:[[7,'短序列'],[2048,'满预算'],[2053,'有尾段']],
        run(T){
          const complete=Math.floor(T/4),keep=Math.min(512,complete),tail=T%4,total=keep*4+tail;
          return {mask:{label:'未满池',count:4,used:tail},note:'T = '+fmt(T)+' · 按通道加权池化只用于检索，展开后回读 '+fmt(total)+' 个原始 KV 位置。',
            sub:{pooling:fmt(complete)+' 个整池 + '+tail+' 位',poolPick:'入选 '+keep+' 个完整池',tail:keep+' × 4 + '+tail+' = '+fmt(total)},
            rows:[['可见长度 T',fmt(T)],['选中整池 / 尾部',keep+' / '+tail+' 位']],last:{sub:'K = '+fmt(total)}};
        }
      }}:{},
      series:'GLM',released:flash?'2026-08-26':'2026-08-14',
      id,name,logo:'glm',summary:flash?'320B · KDA + DSA · 多模态':'744B · 共享索引 DSA · 文本',
      about:`智谱 ${name} · 检查点 ${sha.slice(0,7)}。主干从 L0 开始，额外的 L${L} 用于 MTP。已比对官方索引与 ${weights.files.length} 个分片头，收录 ${fmt(count)} 个张量条目。展示参数规模采用智谱公布口径。代码为计算步骤简化示例，可跳转固定版本 vLLM 对照。`,
      links:[['技术博客',blog,'report'],['模型配置',cfg[1],'settings'],['vLLM',refs.model,'github'],['Hugging Face',hf,'hf']],
      resources:[repo,card,['权重清单',weights.indexUrl],['稀疏注意力',refs.attn],['MTP',refs.mtp],...(flash?[['KDA',refs.kda],['四键池化',refs.pool],['视觉编码器',refs.vision]]:[])],
      metrics:[
        ['参数规模',flash?'320B':'744B','智谱官方模型规格。完整检查点还包含额外草稿层以及量化缩放等数据，存储条目并非主干参数计数。'],
        ['激活参数',flash?'18B':'40B','按智谱给出的每 token 激活参数规模。'],
        ['上下文长度','1M','检查点 max_position_embeddings 为 1,048,576。服务端上限可能随接口和套餐不同。'],
        ['主干层数',String(L),'L0–2 为稠密前馈，L3 起是 MoE。MTP 单独列出。'],
        ['路由专家',E+' <i>选</i> 8','每层另有 1 个共享专家。'],
        flash?['KDA / DSA','34 <i>/</i> 11','从 L0 起每三层 KDA 后接一层 DSA，最后 L44 为 KDA。']:['索引器','21 <i>/</i> 78','L0、L1 独立，L2 起每四层共享 Top-k 位置。']
      ],
      facts:[['主干宽度',fmt(H)],['索引头','32 × 128'],['KV 潜表示',flash?'512':'512 + 64'],['稠密前馈','12,288'],['专家宽度','2,048'],['权重索引',fmt(count)+' 项'],['MTP','L'+L+' · 1 层'],['许可',flash?'MIT':'GLM-5.3']],
      layers,config,symbols,weights,catalog,makeGraph,views,startNode,layerViews,nav,parents,validLayer,
      aliases:{hidden_size:'H',vocab_size:'V',num_hidden_layers:'L',num_attention_heads:'N',q_lora_rank:'Q',kv_lora_rank:'C',index_n_heads:'I',index_head_dim:'J',n_routed_experts:'E',num_experts_per_tok:'A',num_experts_per_token:'A'},
      configLinks:[cfg,repo],expertCount:E,visionCount:flash?24:0,defaultLayer:3,entry:'layer',searchLayers:flash?[0,3,4,44]:[0,2,3,6,77],
      bands:[{name:'稠密前馈 · L0–2',from:0,to:2},{name:'混合专家 · L3–'+(L-1),from:3,to:L-1}],
      scheduleTitle:'主干层级调度表',scheduleColumns:['注意力','选位来源','状态 / KV','前馈'],
      scheduleDescription:(flash?'四层一组，先连续三层 KDA，再做一层带 IndexPool 的 DSA。L44 为额外一层 KDA。':'前两层分别建立索引，L2 起每四层一组，组内只共享下标。')+' 每一行对应检查点中的同号层。MTP 位于调度表外。',
      legend:'层级分布',codeVersion:'vLLM · '+rev.slice(0,7),codeNote:'伪代码省略了张量并行、算子融合和存储布局转换。点击文件行号可查看对应版本的参考实现。',
    });
  }
})();
