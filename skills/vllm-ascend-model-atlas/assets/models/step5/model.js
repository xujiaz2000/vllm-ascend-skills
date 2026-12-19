"use strict";
// Step 5 continues the architecture of Step 5 Preview. All tensor shapes,
// layer indices and implementation details below are for the public Preview.
(() => {
  const {hf,hub,sha,config,weights,weight,count}=step5Checkpoint;
  const tc=config.text_config,vc=config.vision_config,sc=tc.sparse_config;
  const rev='e4580829dd97eaa587af00172a367cec52e00606';
  const npu='https://github.com/vllm-project/vllm-ascend/blob/'+rev+'/vllm_ascend/models/step5/';
  const files={m:hub+'inference/model.py',k:hub+'inference/kernel.py',v:hub+'inference/vision_encoder.py',
    a:npu+'model.py',s:npu+'sparse_attention.py',t:npu+'mtp.py'};
  const launch=['Step 5 发布','https://www.stepfun.com/news/step-5'];
  const blog=['Preview 技术解读','https://platform.stepfun.com/blog/inside-step-5-preview'];
  const cfg=['Preview 配置',hub+'config.json'],card=['Preview 模型卡',hub+'README.md'];
  const layers=tc.layer_types.slice(0,tc.num_hidden_layers).map((type,id)=>{
    const sparse=sc.apply_to_layer_types.includes(type),moe=tc.moe_layer_list.includes(id);
    const mode=sparse?'Sparse':'SWA',ff=moe?'MoE':'Dense';
    const dtype=moe?weights.meta('model.layers.'+id+'.moe.up_proj.weight')[0]:'BF16';
    const rotation=Math.round(tc.head_dim*tc.partial_rotary_factors[id]);
    const prec=dtype==='F8_E4M3'?'FP8':dtype;
    return {id,sparse,moe,mode,rotation,prec,ff,color:sparse?'blue':'teal',note:mode+' · '+ff+' · '+prec,
      detail:[sparse?'每组 ≤512 块 + 当前块':'最近 512 位',rotation+' / 192',ff,prec]};
  });
  const views={overview:'架构总览',input:'图文输入',vision:'视觉编码',vit:'视觉层',layer:'解码层',
    qkv:'分组查询投影',swa:'滑窗注意力',sparse:'稀疏注意力',index:'块摘要与打分',blocks:'选块与回读',
    moe:'混合专家',expert:'路由专家',shared:'共享专家',dense:'稠密前馈',head:'语言输出',mtp:'多词预测'};
  const startNode={overview:'body',input:'merge',vision:'vit',vit:'visualAttn',layer:'attention',qkv:'rotate',
    swa:'window',sparse:'select',index:'pool',blocks:'current',moe:'route',expert:'activate',shared:'activate',
    dense:'activate',head:'lm',mtp:'draft0'};
  const parents={input:['overview','merge'],vision:['input','vision'],vit:['vision','vit'],layer:['overview','body'],
    qkv:i=>[layers[i].sparse?'sparse':'swa','projections'],swa:['layer','attention'],sparse:['layer','attention'],
    index:['sparse','indexer'],blocks:['sparse','select'],moe:['layer','ff'],expert:['moe','routed'],
    shared:['moe','shared'],dense:['layer','ff'],head:['overview','out'],mtp:['overview','draft']};
  const layerViews=['layer','qkv','swa','sparse','index','blocks','moe','expert','shared','dense'];
  function validLayer(v,i){
    const l=layers[i];
    if(!l)return false;
    if(['sparse','index','blocks'].includes(v))return l.sparse;
    if(v==='swa')return !l.sparse;
    if(['moe','expert','shared'].includes(v))return l.moe;
    return v!=='dense'||!l.moe;
  }
  const nav=[
    {label:'图文输入',ic:'input',view:'input',tone:'mint',children:[
      {label:'文本嵌入',view:'input',node:'text'},{label:'视觉编码',view:'vision',badge:'ViT ×47'},
      {label:'视觉投影',view:'vision',node:'project'}]},
    {label:'解码主干',ic:'layers',view:'layer',tone:'blue',expanded:true,badge:'×92',children:[
      {label:'滑窗 + 稠密',view:'layer',layer:0,range:[0,2],badge:'L0 – 2'},
      {label:'交替 + MoE',view:'layer',layer:3,range:[3,90],badge:'L3–90'},
      {label:'稀疏 + 稠密',view:'layer',layer:91,range:[91,91],badge:'L91'}]},
    {label:'语言输出',ic:'output',view:'head',tone:'gold'},
    {label:'多词预测',ic:'layers',view:'mtp',tone:'pink',badge:'MTP ×3'},
    {section:'门控注意力'},
    {label:'分组查询投影',ic:'graph',view:'qkv',tone:'blue',badge:'64 / 4'},
    {label:'滑窗注意力',ic:'wave',view:'swa',tone:'teal',badge:'×69',children:[
      {label:'环形缓存',view:'swa',node:'ring'},{label:'最近 512 位',view:'swa',node:'window'}]},
    {label:'稀疏注意力',ic:'grid',view:'sparse',tone:'blue',badge:'×23',expanded:true,children:[
      {label:'块摘要与打分',view:'index',badge:'8 位/块'},{label:'选块与回读',view:'blocks',badge:'Top-512'},
      {label:'逐头门控',view:'sparse',node:'gate'}]},
    {section:'前馈网络'},
    {label:'混合专家',ic:'graph',view:'moe',tone:'purple',badge:'352 选 8',children:[
      {label:'路由专家',view:'expert'},{label:'共享专家',view:'shared',badge:'×1'}]},
    {label:'稠密前馈',ic:'square',view:'dense',tone:'gold',badge:'×4'}
  ];
  const symbols={B:['B','批大小'],S:['S','含视觉占位的序列长度'],T:['T','本次参与计算的位置数'],H:[4096,'语言隐藏宽度'],
    V:[128896,'词表行数'],L:[92,'主干层数'],N:[64,'查询头数'],G:[4,'KV 组数'],D:[192,'注意力头宽度'],
    I:[16,'索引查询头数'],J:[256,'索引向量宽度'],R:[8,'每个区域的词元数'],C:['C','完整历史块数'],
    K:['≤512','每组选中的历史块数'],P:['≤4104','每组可读位置数（含当前块前缀）'],W:['≤512','实际滑窗长度'],
    E:[352,'路由专家总数'],A:[8,'每个词元激活的路由专家数'],M:[1536,'单个专家中间宽度'],F:[13824,'稠密层中间宽度'],
    Z:['Z','当前专家收到的词元数'],U:[1536,'视觉通道数'],Y:['Y','图像特征总长度'],ε:[1e-5,'归一化稳定项']};
  const t=String.raw,rows=s=>s.split('|').map(r=>r.split('~'));
  const rms=t`R(x)=\frac{(1+w)\odot x}{\sqrt{\operatorname{mean}(x^2)+10^{-5}}}`;
  const read=t`\begin{aligned}s_h&=q_hK_{g,\mathcal P_g}^{\top}/\sqrt{192}\\a_h&=\operatorname{softmax}(s_h)V_{g,\mathcal P_g}\end{aligned}`;
  const gate=t`\begin{aligned}\tilde a_h&=\sigma(W_gx)_h\,a_h\\y&=W_o[\tilde a_1;\ldots;\tilde a_{64}]\end{aligned}`;
  const pool=t`c_{b,d}=\sum_{r=0}^7\frac{e^{z_{8b+r,d}}}{\sum_{u=0}^7e^{z_{8b+u,d}}}k^I_{8b+r,d}`;
  const score=t`s_{g,b}=\sum_{h=4g}^{4g+3}\frac{w_h}{2}\max(0,\langle q_h^I,c_b\rangle)`;
  const top=t`B_g=\operatorname{TopK}_{b<\lfloor p/8\rfloor}(s_{g,b},512)`;
  const cap=t`\begin{aligned}a'&=\min(\operatorname{SiLU}(a),7)\\b'&=\operatorname{clip}(b,-7,7)\\f(a,b)&=a'\odot b'\end{aligned}`;
  const act=t`y=W_d\,f(W_g x,W_u x)`;
  const attKeys=['q_proj.weight','k_proj.weight','v_proj.weight','q_norm.weight','k_norm.weight','g_proj.weight','o_proj.weight'];
  const mlpKeys=['gate_proj.weight','up_proj.weight','down_proj.weight'];
  const ref=(file,a,b)=>files[file]+'#L'+a+'-L'+b;
  const allKeys=weights.keys();
  const drafts=Array.from({length:tc.num_nextn_predict_layers},(_,j)=>allKeys.filter(k=>k.startsWith('model.layers.'+(layers.length+j)+'.')).map(weight));
  function catalog(i=3,e=0,v=0,view='overview'){
    const l=layers[i],mods={},x='隐藏状态~T H',qkv='查询~T N D|键~T G D|值~T G D',att='各头结果~T N D';
    const bind=(prefix,...keys)=>keys.map(k=>weight(prefix+k)),base='model.layers.'+i+'.';
    const block=(...keys)=>bind(base,...keys),sa=(...keys)=>bind(base+'self_attn.',...keys);
    const vi=(...keys)=>bind('vision_model.',...keys),vit=(...keys)=>vi(...keys.map(k=>'transformer.resblocks.'+v+'.'+k));
    const make=(tone,ic)=>(id,title,en,desc,r,ins,outs,eq,note,code,src,extra={})=>{
      const [f,a,b]=src,url=ref(f,a,b),label=files[f].split('/').at(-1)+' · L'+a+'–'+b;
      const source=['a','s','t'].includes(f)?'vLLM Ascend':'Preview 源码';
      mods[id]={id,title,en,tone,ic,desc,rows:rows(r),ins:rows(ins),outs:rows(outs),eqs:[[eq,note],...(extra.more||[])],
        snips:[{n:en,code,url,label}],links:[[source,url],cfg],w:[],...extra};
    };
    const inp=make('mint','input'),vis=make('teal','vision'),main=make('blue','layers'),res=make('pink','layers');
    const sw=make('teal','wave'),sp=make('blue','grid'),idx=make('mint','search'),mo=make('purple','graph'),out=make('gold','output');
    const now='当前层~L'+i,detail='视觉层 ID~'+v+'（0–46）',rot='RoPE~前 '+l.rotation+' 维|θ~'+fmt(tc.rope_theta[i]);
    const decoder=['m',2113,2143],sparse=['m',1686,1739],swa=['m',1741,1829],routing=['m',2020,2030];
    const width='隐藏宽度~4,096',stride='卷积核~3 × 3|步幅 / 填充~2 / 1';
    inp('text','文本嵌入','Token Embedding','分词后，每个 ID 查到一行 4,096 维向量。输入表和输出分类矩阵各有自己的权重。',
      '词表~128,896|BOS~0|EOS~1 或 2','词元 ID~B S','文本向量~B S H',t`x_{b,s}=W_{\rm emb}[t_{b,s}]`,
      '图像占位位置稍后由视觉向量替换。','x = embed_tokens(input_ids)',['m',2255,2268],
      {art:'text',open:'input',openNode:'text',w:[weight('model.embed_tokens.weight')]});
    vis('vision','视觉编码器','Perception Encoder','整图提供全局布局，局部裁块补足小字和细节。它们共用视觉编码器，分别下采样后投影到语言空间。',
      '编码层~47|整图~169 位|每个裁块~81 位','整图~3 728 728|裁块~n 3 h w','图像序列~Y H',t`Y=81n+169`,
      '一张图带两个裁块时，共占用 331 个视觉位置，另计边界标记。','images = concat(encode(crops), encode(overview))',['m',2368,2423],
      {art:'vision',open:'vision',sources:[['视觉层','vit','visualAttn'],['下采样','vision','down1']]});
    inp('merge','图文融合','Placeholder Replacement','依次用局部裁块和整图特征填入图像占位位置。其他位置保留文本向量，纯文本输入可直接进入解码器。',
      '占位 ID~128001|顺序~局部 → 整图|'+width,'文本向量~B S H|图像特征~Y H','融合序列~B S H',
      t`X[\mathrm{ids}=128001]\leftarrow F_{\rm image}`,'占位数量必须与投影后的向量数相等。',
      'mask = ids == 128001\nassert sum(mask) == len(features)\nx[mask] = features',['m',2425,2451],{art:'fuse',open:'input'});
    main('body','混合注意力主干','Hybrid Decoder','Step 5 延续 Preview 的架构。每四层用三层滑窗读近处，再用一层稀疏注意力查远处。图中的参数、权重和实现来自公开的 Step 5 Preview。',
      '主干~92 层 · 23 组|注意力~69 滑窗 + 23 稀疏|前馈~88 MoE + 4 稠密|'+width,'融合序列~B S H','末层状态~B S H',
      t`X_{j+1}=D_j(X_j),\quad j=0,\ldots,91`,'从 L3 进入首个同时包含稀疏注意力与专家路由的解码层。',
      'for layer in backbone[:92]:\n    x = layer(x, positions, cache)',['m',2182,2204],
      {art:'decoder',range:[0,91],open:'layer',openLayer:3,links:[launch,blog,cfg],
       sources:[['L0 · 滑窗','layer','attention',0],['L3 · 选块','sparse','select',3],['L88 · BF16','moe','routed',88],['L91 · 稠密','layer','ff',91]]});
    out('out','语言输出','Language Model Head','末层状态经过归一化和词表投影，得到预测下一个词元的分数。生成时可只保留每个请求末位的结果。',
      '输出词表~128,896|输入宽度~4,096','末层状态~B S H','末位分数~B V',t`\ell=W_{\rm lm}R(x_{\rm last})`,
      '只有需要所有位置的分数时才做完整序列投影。','logits = lm_head(last(norm(x)))',['m',2255,2269],
      {art:'out',open:'head',w:[weight('model.norm.weight'),weight('lm_head.weight')]});
    res('draft','多词预测','Multi-Token Prediction','可选的 MTP 分支用上一步隐藏状态和候选词元继续预测。权重索引从 L92 另列三个草稿模块，主干仍是 92 层。',
      '模块~L92 – L94|注意力~滑窗|前馈~稠密','前一步状态~T H|词元嵌入~T H','候选分数~T V',
      t`\begin{aligned}v_j&=[R_e(e_j);R_h(h_{j-1})]\\h_j&=D_{92+j}(W_jv_j)\end{aligned}`,'候选需经目标模型验证，实际接收长度取决于验证结果。',
      'for block in mtp_layers:\n    state, proposal = draft(block, state, token)\n    token = proposal',['t',46,111],
      {art:'loop',open:'mtp',links:[['昇腾 MTP',files.t],['权重索引',weights.indexUrl],cfg]});

    vis('patch','图像切片','Patch Embedding','以边长 14 像素的网格切分图像。每格由卷积生成一个向量，整图得到 52 行 52 列，无额外分类词元。',
      '整图~728 × 728|卷积核 / 步幅~14 / 14|输出通道~1,536','整图~3 728 728','视觉序列~2704 U',
      t`P=(728/14)^2=2704`,'裁块使用各自的输入尺寸计算网格。','x = flatten_grid(conv14(image, stride=14))',['v',468,482],
      {w:vi('conv1.weight')});
    vis('pos','位置与预归一化','Grid Position','给每个位置加上可学习的二维网格向量。尺寸变化时先插值，再进入视觉层。',
      '位置数~2,704|归一化~LayerNorm','视觉序列~2704 U','视觉状态~2704 U',
      t`X_0=\operatorname{LN}(X+P_{\rm grid})`,'此处加绝对位置，后续视觉注意力还会旋转查询与键。',
      'x = ln_pre(x + resize_grid(pos, h, w))',['v',446,493],{w:vi('positional_embedding','ln_pre.weight','ln_pre.bias')});
    vis('vit','视觉 Transformer','Vision Transformer','每个网格位置都能看到整张输入图。47 个视觉层依次更新特征，并保持位置数量不变。',
      '视觉层~0 – 46|注意力头~16|每头~96 维','视觉状态~2704 U','视觉特征~2704 U',
      t`X_{j+1}=\operatorname{ViTBlock}_j(X_j)`,'展开后在「输入输出」中选择视觉层，权重键会随之变化。',
      'for block in vision_blocks:\n    x = block(x, grid)',['v',320,358],{open:'vit'});
    const visual='视觉状态~2704 U';
    vis('visualAttn','二维视觉注意力','2D RoPE Attention','一次投影产生 Q、K、V。查询与键使用二维旋转位置编码，注意力可同时读取上下左右的图像区域。',
      detail+'|头数 × 头宽~16 × 96|掩码~双向',visual,'注意力输出~2704 U',
      t`\begin{aligned}s_h&=Q_hK_h^\top/\sqrt{96}\\a_h&=\operatorname{softmax}(s_h)V_h\\A&=W_o[a_1;\ldots;a_{16}]\end{aligned}`,'图像没有自回归的先后限制。',
      'q, k, v = qkv(ln_1(x))\nq, k = rope_2d(q, k, grid)\na = out_proj(attend(q, k, v, causal=False))',['v',244,266],
      {vision:true,w:vit('ln_1.weight','ln_1.bias','attn.in_proj_weight','attn.in_proj_bias','attn.out_proj.weight','attn.out_proj.bias')});
    vis('visualFF','视觉前馈','QuickGELU MLP','视觉层独立变换每个网格的通道，先扩展至 8,960 维，再投影回 1,536 维。',
      detail+'|中间宽度~8,960|激活~QuickGELU',visual,'前馈输出~2704 U',
      t`f(u)=u\odot\sigma(1.702u)`,'激活函数作用在第一次线性变换之后。',
      'h = c_fc(ln_2(x))\nm = c_proj(quick_gelu(h))',['v',186,199],
      {vision:true,w:vit('ln_2.weight','ln_2.bias','mlp.c_fc.weight','mlp.c_fc.bias','mlp.c_proj.weight','mlp.c_proj.bias')});
    for(const j of [1,2]){
      const title=j===1?'注意力':'前馈';
      vis('vs'+j,title+'残差','LayerScale '+j,'逐通道缩放'+title+'分支，再加回子层输入。每个视觉层为两条分支各存一组缩放参数。',
        detail+'|缩放向量~1,536|初始值~0.1',visual+'|分支输出~2704 U',visual,
        t`X'=X+\gamma\odot F(X)`,'缩放系数在训练过程中学习，沿网格位置共享。',
        'x = x + ls_'+j+'.gamma * branch',['v',306,317],{vision:true,w:vit('ls_'+j+'.gamma')});
      vis('down'+j,'第'+(j===1?'一':'二')+'次下采样','Downsampler '+j,'步幅为 2 的卷积把网格的长宽各缩小约一半，同时将通道数翻倍。',
        stride+'|整图网格~'+(j===1?'52² → 26²':'26² → 13²'),j===1?'特征图~U 52 52':'特征图~3072 26 26',
        j===1?'特征图~3072 26 26':'特征图~6144 13 13',t`(C,H,W)\mapsto(2C,\lceil H/2\rceil,\lceil W/2\rceil)`,
        '整图走完两次下采样，剩下 13 × 13 个位置。','x = vit_downsampler'+j+'(x)',['v',434,444],
        {w:vi('vit_downsampler'+j+'.weight','vit_downsampler'+j+'.bias')});
    }
    vis('project','映射到语言空间','Vision Projector','把网格摊平成序列。每个位置用同一个无偏置矩阵变为语言主干需要的宽度。',
      '整图~169 位|每个裁块~81 位|投影~6,144 → 4,096','整图特征~6144 13 13','视觉向量~169 H',
      t`F=\operatorname{Flatten}_{HW}(X)W_p^\top`,'输出可以直接填入图像占位位置。',
      'features = vit_large_projector(flatten_grid(x))',['m',2368,2379],
      {w:[weight('vit_large_projector.weight')],sources:[['回到融合','input','merge']]});

    for(const j of [0,1]){
      const name=j?'前馈':'注意力';
      main(j?'normF':'normA',name+'前归一化','Zero-centered RMSNorm','先按均方根调整向量长度，再逐通道乘以 1 加可学习权重。主残差流另行保留。',
        now+'|稳定项~1e−5|缩放参数~FP32',x,'归一化向量~T H',rms,'权重为零时，对应通道的乘数为 1。',
        'x = rms_norm(residual, 1 + weight, eps=1e-5)',['m',955,976],
        {w:block(j?'post_attention_layernorm.weight':'input_layernorm.weight')});
      res(j?'addF':'addA',name+'残差相加','FP32 Residual','将'+name+'分支的更新量加到保留的主路径上。连续多层累加时，残差流维持 FP32 精度。',
        now+'|残差~FP32|'+width,'残差~T H|分支结果~T H',x,t`r'=r+\operatorname{FP32}(\Delta x)`,'两个输入具有相同的位置数和隐藏宽度。',
        'residual = residual + '+(j?'ffn_out':'attention_out')+'.float()',decoder);
    }
    const searchAtt=l.sparse?'稀疏':'滑窗',attMaker=l.sparse?sp:sw;
    attMaker('attention','门控'+searchAtt+'注意力',l.sparse?'Gated Sparse GQA':'Gated SWA',
      l.sparse?'在全历史范围内按 KV 组寻找相关的块，再从原始 KV 中精读这些位置。配置中的 full_attention 在这里启用了 sparse_gqa。':
      '每个查询最多看最近 512 个位置。连续三层滑窗更新局部信息，之后的稀疏层从更远处找线索。',
      now+'|查询 / KV~64 / 4|'+rot,x,'注意力更新~T H',gate,'每个查询头都有独立的门控标量。',
      'a = '+(l.sparse?'sparse_gqa':'sliding_gqa')+'(x, positions, cache)\ny = o_proj(head_gate(x) * a)',l.sparse?sparse:swa,
      {open:l.sparse?'sparse':'swa',w:sa(...attKeys),sources:[['QKV 投影','qkv','rotate',i],['对比滑窗','swa','window',i-i%4],['对比稀疏','sparse','select',i-i%4+3]]});
    (l.moe?mo:out)('ff',l.moe?'混合专家前馈':'稠密前馈',l.moe?'Mixture of Experts':'Dense FFN',
      l.moe?'给每个位置选出八个路由专家，另有一个始终计算的共享专家。两个分支合并后返回残差流。':
      '本层所有词元使用相同的前馈权重。开头三层和末层采用这条路径。',
      now+'|中间宽度~'+(l.moe?'1,536 / 专家':'13,824')+'|矩阵存储~'+l.prec,x,'前馈更新~T H',
      l.moe?t`y=E_s(x)+\sum_{j\in A}p_jE_j(x)`:act,'两类前馈都对 SwiGLU 的中间结果限幅。',
      l.moe?'y = shared(x) + routed(x, top_k=8)':'y = mlp(x)',decoder,
      {open:l.moe?'moe':'dense',w:l.moe?block('moe.gate.weight','moe.router_bias'):bind(base+'mlp.',...mlpKeys)});
    main('projections','分组查询投影','Grouped-Query Attention','64 个查询头分为四组。同组的 16 个查询头共享一份键和值，各自得到不同的注意力分布。',
      now+'|每组查询~16 头|头宽~192|'+rot,x,qkv,t`g(h)=\lfloor h/16\rfloor,\quad 0\le h<64`,'共享 K 和 V 可以减少每个位置需要存储的内容。',
      'q, k, v = project_qkv(x, heads=64, kv_heads=4, dim=192)',['m',1591,1625],
      {open:'qkv',w:sa(...attKeys.slice(0,5))});
    main('query','查询投影','Query Projection','每个输入位置产生 64 个查询向量，每个头可以寻找不同的上下文线索。',
      '输出宽度~12,288|拆头~64 × 192',x,'查询~T N D',t`Q=\operatorname{reshape}(XW_q^\top,T,64,192)`,'查询只用于当前计算。',
      'q = q_proj(x).view(T, 64, 192)',['m',1591,1625],{w:sa('q_proj.weight')});
    main('kv','键值投影','Key & Value','分别生成四个键向量和四个值向量。原始 KV 供后续查询使用，值向量不做旋转。',
      '每路宽度~768|拆头~4 × 192',x,'键~T G D|值~T G D',t`K=XW_k^\top,\quad V=XW_v^\top`,'键用于匹配，值承载读出的内容。',
      'k, v = k_proj(x), v_proj(x)',['m',1591,1625],{w:sa('k_proj.weight','v_proj.weight')});
    main('qknorm','逐头归一化','QK Norm','查询和键分别沿每头的 192 个通道做 RMSNorm，两个分支各有一组缩放参数。值向量直接通过。',
      now+'|归一化维度~192',qkv,qkv,t`\hat Q=R_q(Q),\quad \hat K=R_k(K)`,'缩放参数跨同类各头共享。',
      'q, k = q_norm(q), k_norm(k)',['m',1591,1625],{w:sa('q_norm.weight','k_norm.weight'),more:[[rms,'与主干使用相同的零中心参数化。']]});
    main('rotate','旋转位置编码','Partial RoPE',l.sparse?'稀疏注意力只旋转每头前 64 维，余下 128 维保留内容信息。用于选块的索引器另有 32 维位置编码。':
      '滑窗注意力旋转每头全部 192 维。查询与键使用各自词元的绝对位置计算旋转角。',
      now+'|'+rot,qkv,qkv,t`\begin{aligned}r&=\operatorname{RoPE}_p(\hat q_{:d})\\q'_p&=[r;\hat q_{d:}]\end{aligned}\quad d=`+l.rotation,
      '键使用相同的分段规则。','q, k = rope(q, k, positions, dim='+l.rotation+', theta='+tc.rope_theta[i]+')',['m',1551,1573],
      {sources:[['查看'+searchAtt+'读取',l.sparse?'sparse':'swa',l.sparse?'read':'window',i]]});
    attMaker('gate','逐头门控','Head-wise Sigmoid Gate','归一化后的子层输入还会产生 64 个介于 0 和 1 之间的门值。每个门控制对应查询头全部 192 个通道。',
      '门数~64|激活~Sigmoid|广播~每头 192 维',x+'|'+att,'门控结果~T N D',
      t`\tilde a_h=\sigma(W_gx)_h\cdot a_h`,'门值来自当前输入，扩展到头内各通道。',
      'g = sigmoid(g_proj(x))\na = a * g[..., None]',['m',1627,1644],{w:sa('g_proj.weight')});
    attMaker('oproj','注意力输出投影','Output Projection','拼接门控后的 64 个查询头，压回残差路径所需的 4,096 维。',
      '拼接宽度~12,288|输出宽度~4,096','门控结果~T N D','分支更新~T H',gate,'经投影后的输出才能与主路径相加。',
      'y = o_proj(flatten_heads(a))',['m',1627,1644],{w:sa('o_proj.weight')});

    if(!l.sparse){
      sw('ring','环形 KV 缓存','Ring Buffer','逐词解码时，当前位置写入固定大小的缓存。走完一圈，再用新值覆盖已经离开窗口的最旧位置。',
        '窗口~512|每位置原始 KV~3,072 B|单层满窗~1.5 MiB','新键值~2 G D','有效缓存~2 W G D',
        t`\operatorname{slot}(p)=p\bmod512`,'按单请求 BF16 计算，2 路 × 4 组 × 192 维 × 2 字节。图示为参考实现的逻辑容量。',
        'cache[p % 512] = (k, v)',['m',978,1016]);
      sw('window','因果滑动窗口','Sliding Window Attention','保留当前位置和之前最多 511 个位置。多个窗口连续叠加，局部信息可逐层传递。',
        '可见上限~512 个词元|位置 p = 600~89 – 600|每组查询~16 头','查询~N D|窗口 KV~2 W G D','当前头输出~N D',
        t`\mathcal P_g=\{\max(0,p-511),\ldots,p\}`,'序列开头不足 512 位时，只使用已有前缀。',
        'positions = range(max(0, p - 511), p + 1)\na = gqa(q, read_ring(positions))',swa,
        {more:[[read,'对窗口内的键计算匹配度，再加权读取对应的值。']],links:[['滑窗实现',ref('m',1741,1829)],['昇腾实现',ref('a',804,863)]]});
    }else{
      const pointers='每组历史块号~G K',scores='分组得分~G C';
      const iq='索引查询~I J|头权重~I',ik='索引键~R J|聚合分数~R J';
      sp('raw','保留原始键值','Token KV Cache','稀疏层保存各位置的真实键和值。摘要用于查找位置，精读时仍需访问原始 KV。',
        '每位置 KV~2 × 4 × 192|BF16~3,072 B / 位置|范围~完整历史','当前 KV~2 G D','可寻址 KV~2 (p+1) G D',
        t`\mathrm{KV}[p]\leftarrow(K_p,V_p)`,'只读取少数位置可以节省注意力计算，缓存仍随上下文增长。',
        'kv_cache.write(p, key, value)',['m',1699,1715],{links:[['写入 KV',ref('m',1699,1715)],['昇腾缓存',ref('s',628,717)]]});
      idx('indexer','块索引器','Sparse Indexer','独立的小投影把每八个词元概括成一个向量。四个 KV 组分别给这些摘要打分，因此不同组可以关注不同的历史片段。',
        '索引头~16 个查询 / 1 个键|索引宽度~256|每组~4 个索引头',x,scores,score,
        '索引头的数量和宽度与主注意力分开设置。','q_i, k_i, z, w = indexer(x)\nscores = group_score(q_i, summaries(k_i, z), w)',['k',1921,2005],
        {open:'index',w:sa('sparse_indexer_q.weight','sparse_indexer_k.weight','sparse_indexer_z.weight','sparse_indexer_w.weight')});
      idx('iq','索引查询与头权重','Index Query','为当前位置生成 16 个索引查询，先逐头归一化再做 32 维旋转。另一路产生 16 个标量，决定各索引头对分组得分的贡献。',
        '查询~16 × 256|RoPE~32 维|每组头数~4','当前位置~H',iq,
        t`\begin{aligned}q^I&=\operatorname{RoPE}_{32}(R(W_q^I x))\\w&=W_w x\end{aligned}`,'头权重在分组求和前还要除以 2。',
        'q_i = rope32(rms(index_q(x)))\nw = index_w(x)',['k',1957,2005],
        {w:sa('sparse_indexer_q.weight','sparse_indexer_q_norm.weight','sparse_indexer_w.weight')});
      idx('ik','索引键与池化分数','Index Key & Z','四个组共用一份索引键。键先做带偏置的 LayerNorm，再做位置旋转。另一路 Z 提供逐通道的池化分数。',
        '键头~1|归一化~K 用 LayerNorm|Z~直接投影','连续 8 个输入~R H',ik,
        t`\begin{aligned}k^I&=\operatorname{RoPE}_{32}(\operatorname{LN}(W_k^I x))\\z&=W_zx\end{aligned}`,'每个位置提供 256 个池化分数，分别对应 256 个通道。',
        'k_i = rope32(layer_norm(index_k(x)))\nz = index_z(x)',['k',1957,2005],
        {w:sa('sparse_indexer_k.weight','sparse_indexer_k_norm.weight','sparse_indexer_k_norm.bias','sparse_indexer_z.weight')});
      idx('pool','每八位生成块摘要','Channel-wise Pooling','一个完整的块有八个索引键。每个通道分别在八个位置之间分配权重，再沿位置求和。一个块由此得到 256 个数。',
        '输入~8 × 256|输出~1 × 256|归一化轴~块内 8 个位置',ik,'一个块摘要~J',pool,
        '例如第 0 个通道只比较八个位置的第 0 个分数，其余通道各自独立。',
        'alpha = softmax(z.view(8, 256), dim=0)\nc = sum(alpha * k_i, dim=0)',['k',313,345],
        {links:[['池化内核',ref('k',313,345)],['昇腾块缓存',ref('s',628,717)]]});
      idx('score','按 KV 组打分','Grouped Region Score','组内四个索引头分别与块摘要做点积，负匹配度截为零，再乘头权重相加。四组各自得到一份块排名。',
        '组数~4|每组索引头~4|权重缩放~1 / √4',iq+'|历史摘要~C J',scores,score,
        '图示采用公开推理内核的打分式。ssmax_s 为检查点随附的缓冲项。',
        'for g in range(4):\n    h = slice(4*g, 4*g + 4)\n    scores[g] = (w[h] / 2) @ relu(q_i[h] @ c.T)',['k',474,498],
        {w:sa('ssmax_s'),sources:[['按得分选块','blocks','top',i]],links:[['分组打分',ref('k',474,498)],['权重缩放',ref('k',1948,2005)],['缓冲项',ref('m',1449,1457)]]});
      sp('select','选块与回读','Grouped Top-k','每组最多选 512 个完整历史块，再加上当前块中已经出现的位置。选出的块号展开成原始 KV 的读取地址。',
        '每块~8 位|历史上限~4,096 位 / 组|当前块~额外 1 – 8 位',scores,'各组位置~G P',top,
        '位置从零开始。当前块单独加入，不占用历史名额。',
        'history = topk(scores[:, :p//8], k=min(512, p//8))\npositions = expand(history) + current_prefix(p)',['k',924,980],
        {open:'blocks',links:[['选块内核',ref('k',924,1059)],['昇腾解码',ref('s',718,773)],['昇腾预填充',ref('s',839,905)]]});
      sp('top','历史块 Top-512','History Selection','在位置 p，当前块前有 ⌊p/8⌋ 个完整历史块。每组在自己的评分中选块，候选不足 512 时全部保留。',
        '块长~8 位|入选上限~512 块 / 组|展开上限~4,096 位',scores,pointers,top,
        '历史只有三个块时自然保留三个。刚开始的第一个块无需查历史。',
        'C = p // 8\nids = topk(scores[:, :C], min(C, 512))',['k',924,980]);
      sp('current','补入当前块前缀','Causal Tail','当前块从 8⌊p/8⌋ 开始，只能看到从块首到当前位置 p 的前缀。未来位置被屏蔽。',
        '位置编号~从 0 开始|前缀长度~1 – 8 位|每组上限~4,104 位',pointers+'|当前位置~1','各组位置~G P',
        t`\begin{aligned}K&=\min(512,\lfloor p/8\rfloor)\\P&=8K+(p\bmod8)+1\end{aligned}`,'每组最多读取 4,104 位。第一块内的位置只看该块已出现的前缀。',
        'start = 8 * (p // 8)\npositions = expand_blocks(ids, 8) + range(start, p + 1)',['k',953,1059]);
      sp('gather','按块号取原始 KV','Token Gather','每个块号先换成八个连续的词元位置。例如块 17 对应 136 至 143。随后按组从原缓存读取键值。',
        '地址单位~词元|每组查询头~16|单头宽度~192','各组位置~G P|原始 KV~2 (p+1) G D','所选 KV~2 G P D',
        t`\begin{aligned}H_g&=\bigcup_{b\in B_g}\{8b,\ldots,8b+7\}\\\mathcal P_g&=H_g\cup\{8\lfloor p/8\rfloor,\ldots,p\}\end{aligned}`,
        '图中按逻辑地址展开，融合内核可直接按块访问。','keys, values = kv_cache.read(group=g, positions=positions[g])',['k',1208,1342],
        {sources:[['逐词元注意力','sparse','read',i]]});
    }
    attMaker('read','逐词元注意力','Token Attention','查询头在本组可见的每个原始键上计算相似度，用 softmax 分配权重后读取值向量。',
      '缩放~1 / √192|查询头~64|每组~16 头','当前查询~N D|可见 KV~2 G '+(l.sparse?'P':'W')+' D','各头输出~N D',read,
      '分组共享读取范围，每个查询头仍有自己的注意力权重。','a = softmax(q @ k.T / sqrt(192)) @ v',l.sparse?['k',1208,1342]:swa);

    if(l.moe){
      mo('route','选择路由专家','Sigmoid Router','先以 FP32 算出 352 个分数并通过 sigmoid。给每个专家加上选择偏置，取分数最高的八个专家。',
        now+'|专家数~352|每词元激活~8|打分~FP32',x,'原始概率~T E|入选 ID~T A',
        t`\begin{aligned}s&=\sigma(W_rx)\\A&=\operatorname{Top8}(s+b)\end{aligned}`,'偏置影响入选名单，下一步计算贡献时会移除。',
        's = sigmoid(linear(x.float(), router.float()))\nids = topk(s + bias, 8)',routing,
        {w:block('moe.gate.weight','moe.router_bias'),links:[['路由实现',ref('m',2020,2030)],['昇腾 MoE',ref('a',864,1003)]]});
      mo('balance','还原与缩放','Routing Weights','从选中的分数中减掉对应偏置，按原始概率的和归一化，最后乘以 3。',
        '缩放~3.0|稳定项~1e−20|参与者~仅入选的 8 位','原始概率~T E|入选 ID~T A','路由权重~T A',
        t`p_j=3\,\frac{s_j}{\sum_{k\in A}s_k+10^{-20}},\quad j\in A`,'路由分支权重和约为 3。共享分支单独加入。',
        'chosen = gather(s, ids)\np = 3 * chosen / (sum(chosen, -1, keepdim=True) + 1e-20)',routing);
      mo('routed','路由专家分支','Routed Experts','每个入选专家处理分配给自己的词元。沿专家维取矩阵切片，再把输出按路由权重加回原位置。',
        now+'|激活~8 / 352|中间宽度~1,536|矩阵精度~'+l.prec,x+'|路由权重~T A|入选 ID~T A','加权输出~T H',
        t`r=\sum_{j\in A}p_jE_j(x)`,'展开后可切换专家 ID，查看堆叠矩阵的切片和分片。',
        'r = sum(p[j] * expert[j](x) for j in ids)',['m',2032,2078],
        {open:'expert',expert:true,w:bind(base+'moe.',...mlpKeys),note:'当前切片 ['+e+', :, :]。同层 352 个专家共用一个三维权重键。'});
      mo('shared','共享专家分支','Shared Expert','每个位置都经过一个共享专家。它有自己的一套门、上投影和下投影，始终使用 BF16 权重。',
        '数量~1|中间宽度~1,536|路由权重~无',x,'共享输出~T H',act,'共享专家直接接收与路由分支相同的输入。',
        'shared = share_expert(x)',decoder,{open:'shared',w:bind(base+'share_expert.',...mlpKeys)});
      mo('combine','分支相加','Expert Combination','把八个专家的加权结果和一个共享专家的输出相加，再返回解码层的前馈残差。',
        '路由专家~8|共享专家~1|合并~按位置相加','加权输出~T H|共享输出~T H','前馈更新~T H',
        t`y=E_s(x)+\sum_{j\in A}p_j E_j(x)`,'共享专家只加入一次。','y = routed.float() + shared.float()',['m',2113,2123]);
    }
    const routed=view==='expert'&&l.moe,shared=view==='shared'&&l.moe;
    if(routed||shared||!l.moe){
      const prefix=base+(routed?'moe.':shared?'share_expert.':'mlp.'),fp8=routed&&l.prec==='FP8';
      const size=routed||shared?'1,536':'13,824',shape=(routed?'Z ':'T ')+(routed||shared?'M':'F');
      const hidden=routed?'已分派的词元~Z H':x,kind=routed?'路由专家':shared?'共享专家':'稠密前馈';
      const f=routed||shared?mo:out,who=now+'|路径~'+kind+'|中间宽度~'+size;
      const extra=routed?{expert:true,note:'专家 '+e+' 对应堆叠权重的第 0 维切片 ['+e+', :, :]，下方显示完整张量。'}:{};
      function projection(key){
        return {...extra,w:bind(prefix,key+'.weight',...(fp8?[key+'.weight_scale_inv']:[]))};
      }
      const suffix=routed?'['+e+']':'',projRef=routed?['m',1902,1968]:['m',1874,1899];
      if(routed){
        mo('slice','专家权重切片',fp8?'FP8 Block Scaling':'BF16 Expert',
          fp8?'L3 至 L87 的路由矩阵使用 FP8。沿第零维选择专家后，每块 128 × 128 个权重对应一个 FP32 缩放值。':
          'L88 至 L90 的路由矩阵直接存为 BF16。专家仍沿第零维排列，这三层没有独立的 FP8 块缩放键。',
          now+'|专家 ID~'+e+'|矩阵~'+l.prec+'|缩放~'+(fp8?'128 × 128':'无'),hidden+'|专家 ID~1','门与上投影~2 M H|下投影~H M',
          fp8?t`W_{e,r,c}=Q_{e,r,c}\,S_{e,\lfloor r/128\rfloor,\lfloor c/128\rfloor}`:t`W^{(e)}=W[e,:,:]`,
          '这里只示意逻辑取值。融合算子可以边读取边计算。',fp8?'w = apply_block_scale(q'+suffix+', scale'+suffix+', block=128)':'w = weight'+suffix,projRef,
          {...extra,w:bind(prefix,...mlpKeys,...(fp8?mlpKeys.map(k=>k+'_scale_inv'):[])),
           sources:[['L87 · FP8','expert','slice',87],['L88 · BF16','expert','slice',88]]});
      }
      for(const isGate of [true,false]){
        const key=isGate?'gate_proj':'up_proj';
        f(isGate?'glinear':'ulinear',isGate?'门分支投影':'上投影',isGate?'Gate Projection':'Up Projection',
          isGate?'生成将要通过 SiLU 的门信号，决定哪些中间通道可以传递信息。':'将输入映射到与门分支相同的中间宽度，保留待筛选的内容。',
          who,hidden,'中间向量~'+shape,isGate?t`a=W_gx`:t`b=W_ux`,'两条投影读取同一份输入，分别学习不同的权重。',
          (isGate?'a':'b')+' = '+key+suffix+'(x)',projRef,projection(key));
      }
      f('activate','限幅 SwiGLU','Clamped SwiGLU','门分支先做 SiLU，再把上限设为 7。另一分支裁剪到 −7 至 7。最后逐元素相乘。',
        who+'|阈值~7','门分支~'+shape+'|上投影~'+shape,'激活~'+shape,cap,
        '门分支只限制上界，另一支同时限制上下界。',
        'g = minimum(silu(a.float()), 7)\nh = g * clamp(b.float(), -7, 7)',['m',1880,1899],
        routed?{sources:[['查看专家权重','expert','slice',i]]}:{});
      f('dlinear','下投影','Down Projection','把激活结果映射回残差流宽度。'+(routed?'每个路由专家的输出还要乘以对应的路由权重。':'该分支的输出宽度与输入相同。'),
        who,'激活~'+shape,routed?'专家结果~Z H':'分支结果~T H',act,'矩阵的输出维度为 4,096。',
        'y = down_proj'+suffix+'(h)',projRef,projection('down_proj'));
    }
    out('norm','最终归一化','Final RMSNorm','最后一次残差更新后，将末层状态转换为嵌入精度，做零中心 RMSNorm，送入词表头。',
      '缩放参数~4,096|稳定项~1e−5',x,'归一化状态~T H',rms,'各位置独立归一化。',
      'h = norm(residual.to(embedding_dtype))',['m',2199,2204],{w:[weight('model.norm.weight')]});
    out('lm','词表投影','Vocabulary Projection','生成时，取每个请求末位的隐藏向量，与词表矩阵的各行分别做内积。',
      '词表~128,896|偏置~无|存储~BF16','末位状态~B H','原始分数~B V',t`\ell_{b,v}=\langle h_b,W_{{\rm lm},v}\rangle`,
      '分数尚未归一化，推理策略决定怎样选词。','logits = lm_head(last_positions(h))',['m',2255,2269],{w:[weight('lm_head.weight')]});
    out('sample','选择下一个词元','Sampling','生成策略将词表分数转成下一个 ID。以贪心解码为例，选择当前分数最高的一项。',
      '示例策略~贪心|结束 ID~1 或 2','原始分数~B V','下一词元~B',t`t_{n+1}=\arg\max_v \ell_v`,
      '温度采样等策略可以产生其他结果。','next_id = argmax(logits, dim=-1)',['m',2300,2339],
      {sources:[['多词预测','mtp','draft0']]});
    drafts.forEach((w,j)=>{
      const layer=layers.length+j;
      res('draft'+j,'草稿模块 '+(j+1),'MTP · L'+layer,'分别归一化词元嵌入和前一步状态，拼接后映射回 4,096 维。用滑窗和稠密前馈更新状态，再通过该模块的预测头给出候选。',
        '权重层号~L'+layer+'|融合~8,192 → 4,096|注意力~SWA · 512|中间宽度~13,824','词元嵌入~T H|前一步状态~T H','草稿状态~T H|候选分数~T V',
        t`\begin{aligned}v_j&=[R_e(e_j);R_h(h_{j-1})]\\u_j&=W_{eh,j}v_j\\h_j&=D_j(u_j)\end{aligned}`,
        '下方权重按 Preview 的完整 MTP 分片列出。各模块有独立的层号。',
        'u = eh_proj(concat(enorm(embedding), hnorm(state)))\nh = draft_layers['+layer+'](u)\nlogits = shared_head(h)',['t',46,111],
        {w,links:[['昇腾 MTP',files.t],['完整 MTP 分片',weights.url(w[0].key)]]});
    });
    res('verify','验证草稿','Draft Verification','目标模型对候选序列进行验证。接受的词元可一起前进，未接受的候选不能直接写入最终输出。',
      '主干~92 层|草稿模块~3|接收长度~依验证而定','候选序列~B n|目标模型分数~B n V','接收长度~B',
      t`0\le n_{\rm accepted}\le n_{\rm proposed}`,'链接展示昇腾稀疏注意力在验证阶段的计算路径，具体接受策略由推理引擎决定。',
      'target_scores = target.verify(candidates)\naccepted = accept_prefix(candidates, target_scores)',['s',774,838]);
    return mods;
  }

  function makeGraph(view,i=3,mobile=false){
    const l=layers[i],{node,n,tensor,mark,arc,line,path,branch,finish,nodes,edges,labels}=graphKit();
    // One or two lanes. Each bypass connects matching left or right ports.
    const flow=(rows,skips=[])=>{
      const two=rows.some(r=>Array.isArray(r[0]));
      const w=two?600:skips.length?464:410,pitch=rows.length>6?91:rows.length>4?101:116;
      const grid=rows.map((r,j)=>{
        const cols=Array.isArray(r[0])?r:[r];
        return cols.map(([id,title,sub],k)=>{
          const x=w*(k+.5)/cols.length,y=49+j*pitch,width=cols.length===1?284:240;
          if(id)n(id,x,y,title,sub,width);else tensor(x,y,title,sub,width);
          return {x,y,width,h:id?58:46};
        });
      });
      for(let j=1;j<grid.length;j++){
        const from=grid[j-1],to=grid[j],count=Math.max(from.length,to.length);
        for(let k=0;k<count;k++){
          const a=from[k]||from[0],b=to[k]||to[0],dx=count===1?0:k?32:-32;
          arc(a.x+(from.length===1?dx:0),a.y+a.h/2,b.x+(to.length===1?dx:0),b.y-b.h/2);
        }
      }
      for(const [start,end,side,kind='skip'] of skips){
        const a=grid[start].at(side<0?0:-1),b=grid[end].at(side<0?0:-1),x=side<0?14:w-14;
        path('M'+(a.x+side*a.width/2)+' '+a.y+'H'+x+'V'+b.y+'H'+(b.x+side*b.width/2),kind);
      }
      return finish(w,98+(grid.length-1)*pitch);
    };
    const x=[null,'隐藏状态','[T, 4,096]'],y=[null,'分支输出','[T, 4,096]'];
    const qkv=['projections','QKV 投影','64 Q · 4 KV · 192 维'];
    const rot=['rotate','旋转位置编码','RoPE · '+l.rotation+' / 192 维'];
    const gateRow=['gate','逐头门控','64 × Sigmoid'],proj=['oproj','输出投影','12,288 → 4,096'];
    switch(view){
      case 'overview':{
        node('text',155,56,248,76,'文本输入','128,896 词表','main');
        node('vision',465,56,262,76,'视觉输入','ViT · 47 层','main');
        node('merge',310,183,324,74,'图文融合','4,096 维 · 占位替换','main');
        node('body',310,324,368,86,'混合注意力主干','69 SWA + 23 Sparse','main','×92');
        node('out',155,486,258,78,'语言输出','RMSNorm + LM Head','main');
        node('draft',465,486,266,78,'多词预测','MTP · 可选','main','×3');
        arc(155,94,276,146);arc(465,94,344,146);line(310,220,281);
        arc(278,367,155,447);arc(342,367,465,447,'draft');
        path('M284 486H332','draft');
        path('M465 525V562Q465 574 453 574H167Q155 574 155 562V525','draft');
        mark(310,574,'草稿验证','pink');
        mark(169,406,'主干特征');mark(460,406,'L92 – 94','pink');
        if(mobile){
          for(const p of nodes){p.y*=1.26;p.h*=1.26}
          for(const p of labels)p.y*=1.26;
          for(const edge of edges)edge.t='scale(1 1.26)';
        }
        return finish(620,mobile?775:615);
      }
      case 'input':return flow([
        [[null,'词元 ID','[B, S]'],[null,'整图与裁块','RGB']],
        [['text','文本嵌入','128,896 × 4,096'],['vision','视觉编码','169 + 81n 位']],
        ['merge','图文融合','替换 ID 128001'],[null,'融合序列','[B, S, 4,096]']]);
      case 'vision':return flow([[null,'整图示例','728 × 728 · RGB'],['patch','图像切片','52 × 52 · 1,536 维'],
        ['pos','位置与预归一化','绝对位置 + LayerNorm'],['vit','视觉 Transformer','47 层 · 双向注意力'],
        ['down1','第一次下采样','26 × 26 · 3,072 维'],['down2','第二次下采样','13 × 13 · 6,144 维'],
        ['project','映射到语言空间','169 × 4,096']]);
      case 'vit':return flow([[null,'视觉网格','2,704 × 1,536'],['visualAttn','二维视觉注意力','2D RoPE · 16 × 96'],
        ['vs1','注意力残差','LayerScale + Add'],['visualFF','视觉前馈','QuickGELU · 8,960'],
        ['vs2','前馈残差','LayerScale + Add'],[null,'视觉特征','2,704 × 1,536']],[[0,2,1],[2,4,-1]]);
      case 'layer':return flow([[null,'L'+i+' 输入','FP32 · [T, 4,096]'],['normA','注意力前归一化','RMSNorm'],
        ['attention',l.sparse?'门控稀疏注意力':'门控滑窗注意力',l.sparse?'Sparse GQA · Top-512':'SWA · 512 位'],
        ['addA','注意力残差','FP32 Add'],['normF','前馈前归一化','RMSNorm'],
        ['ff',l.moe?'混合专家前馈':'稠密前馈',l.moe?'352 选 8 + 1 共享 · '+l.prec:'SwiGLU · 13,824'],
        ['addF','前馈残差','FP32 Add']],[[0,3,1],[3,6,-1]]);
      case 'qkv':return flow([x,[['query','查询投影','64 × 192'],['kv','键值投影','2 × 4 × 192']],
        ['qknorm','逐头归一化','Q / K · RMSNorm'],rot,[null,'分组查询','16 个查询头共享一组 KV']]);
      case 'swa':return flow([x,qkv,['ring','环形 KV 缓存','缓存 512 个位置'],
        ['window','因果滑动窗口','[p − 511, p]'],gateRow,proj,y],[[1,3,-1],[0,4,1,'shared']]);
      case 'sparse':return flow([x,[qkv,['indexer','块索引器','8 位 → 1 个摘要']],
        [['raw','原始 KV 缓存','4 组 · 按词元保留'],['select','选块回读','Top-512 + 当前块']],
        ['read','逐词元注意力','每组至多 4,104 位'],gateRow,proj,y],[[1,3,-1],[0,4,1,'shared']]);
      case 'index':{
        tensor(288,46,'归一化输入','[T, 4,096]',260);
        n('iq',146,164,'索引查询与权重','16 × 256 · 16 个系数',246);
        n('ik',430,164,'索引键与分数','K / Z · 1 × 256',246);
        n('pool',430,282,'块摘要','8 × 256 → 256',246);
        n('score',288,412,'按 KV 组打分','4 组 · 每组 4 个索引头',286);
        tensor(288,521,'分组得分','[4, 完整历史块数]',262);
        arc(256,69,146,135);arc(320,69,430,135);line(430,193,253);
        path('M146 193V335Q146 347 158 347H244Q256 347 256 359V383');
        arc(430,311,320,383);line(288,441,498);
        return finish(576,570);
      }
      case 'blocks':return flow([[null,'位置 p = 8,194','1,024 个完整历史块'],
        ['top','历史块 Top-512','每组 512 × 8 = 4,096 位'],['current','补入当前块前缀','8,192 · 8,193 · 8,194'],
        ['gather','按块号取原始 KV','4,096 + 3 = 4,099 位'],[null,'各组分别精读','每组 16 个查询头']]);
      case 'moe':{
        tensor(290,48,'前馈输入','[T, 4,096]',252);
        n('route',150,161,'选择路由专家','Sigmoid + 偏置 · Top-8',248);
        n('balance',150,267,'还原与缩放','去偏置 · 归一化 × 3',248);
        n('routed',150,373,'路由专家','8 × 1,536 · '+l.prec,248);
        n('shared',430,373,'共享专家','1 × 1,536 · BF16',248);
        n('combine',290,492,'分支相加','路由结果 + 共享输出',268);
        arc(258,71,150,132);line(150,190,238);line(150,296,344);
        path('M322 71V90Q322 102 334 102H418Q430 102 430 114V344','shared');
        arc(150,402,258,463);arc(430,402,322,463,'shared');
        mark(430,268,'所有词元','purple');
        path('M164 48H14V373H26','skip');
        return finish(580,550);
      }
      case 'expert':case 'shared':case 'dense':{
        const d=view==='dense'?'13,824':'1,536';
        const first=view==='expert'?[[null,'已分派的词元','[Z, 4,096]'],['slice','专家权重切片',l.prec==='FP8'?'FP8 · 128 × 128':'BF16 · 无分块缩放']]:[x];
        return flow([...first,[['glinear','门分支投影','4,096 → '+d],['ulinear','上投影','4,096 → '+d]],
          ['activate','限幅 SwiGLU','SiLU · 上限 7'],['dlinear','下投影',d+' → 4,096'],
          [null,'分支结果',view==='expert'?'[Z, 4,096]':'[T, 4,096]']]);
      }
      case 'head':return flow([x,['norm','最终归一化','RMSNorm'],['lm','词表投影','4,096 → 128,896'],
        ['sample','选择下一个词元','采样或贪心'],[null,'预测 ID','[B]']]);
      case 'mtp':return flow([[null,'上一步状态与词元','Hidden + Embedding'],
        ...drafts.map((_,j)=>['draft'+j,'草稿模块 '+(j+1),'L'+(layers.length+j)+' · SWA + Dense']),
        ['verify','验证草稿','目标模型验证候选序列'],[null,'接收前缀','长度随验证结果变化']]);
    }
  }

  registerModel({
    highlights:[['稀疏选块','blocks','current',3],['分组打分','index','pool',3],['逐层精度','layer','ff',87]],
    guide(view,i){
      if(view==='layer'){
        const l=layers[i];
        return layerGuide(view,[[2,'稠密'],[3,'MoE'],[87,'FP8'],[88,'BF16'],[91,'稠密']],
          'L'+i+' · '+l.mode+' · '+(l.moe?'路由专家':'稠密矩阵')+'以 '+l.prec+' 存储。'+(l.moe?'共享专家为 BF16。':''));
      }
    },
    examples:{blocks:{
      label:'位置 p',min:0,max:tc.max_position_embeddings-1,initial:8194,
      presets:[[2,'首块'],[8194,'跨块'],[8199,'满块']],
      run(p){
        const b=Math.floor(p/8),keep=Math.min(512,b),tail=p%8+1,count=keep*8+tail;
        return {mask:{label:'当前块',count:8,used:tail},note:'从 0 编号。当前块不占历史名额，每组读取 '+keep+' × 8 + '+tail+' = '+fmt(count)+' 个位置。',
          first:{label:'位置 p = '+fmt(p),sub:fmt(b)+' 个完整历史块'},
          sub:{top:keep+' × 8 = '+fmt(keep*8)+' 位',current:fmt(b*8)+(tail>1?' – '+fmt(p):'')+(p<100000?' · 共 '+tail+' 位':''),gather:fmt(keep*8)+' + '+tail+' = '+fmt(count)+' 位'},
          rows:[['当前位置 p',fmt(p)],['当前块前缀',tail+' 位'],['每组可见位置',fmt(count)]]};
      }
    }},
    id:'step-5',name:'Step 5',logo:'stepfun',series:'StepFun',released:'2026-12-01',
    summary:'600B · 27B 激活 · Sparse GQA · Preview 参考',
    about:'阶跃星辰在 Step 5 发布说明中确认沿用 Step 5 Preview 的架构。图中定量数据、层级与权重以公开 Preview FP8 检查点 '+sha.slice(0,7)+' 为准。正式版的具体权重尚未单独核实。图示使用从 0 开始的层号，MTP 另列。',
    links:[[...launch,'report'],[...cfg,'settings'],['vLLM Ascend',files.a,'github'],['Preview',hf,'hf']],
    resources:[blog,card,['Preview 推理实现',files.m],['选块内核',files.k],['视觉编码器',files.v],
      ['昇腾稀疏注意力',files.s],['昇腾 MTP',files.t],['权重索引',weights.indexUrl],['StepFun 模型许可',hub+'LICENSE-CN.txt']],
    metrics:[
      ['总参数 · Preview','600B','Preview 模型卡给出的总参数量级。'],
      ['激活参数','27B','Preview 模型卡给出的单个词元激活参数量级。'],
      ['上下文长度','1M','公开配置的最大位置数为 1,048,576。'],
      ['主干层数','92','23 组，每组三层滑窗加一层稀疏注意力。末尾另列 3 个草稿模块。'],
      ['路由专家','352 <i>选</i> 8','每个专家层还有 1 个共享专家。首三层和末层均为稠密前馈。'],
      ['滑窗 / 稀疏','69 <i>/</i> 23','滑窗读最近 512 位，稀疏层每个 KV 组最多选 512 个历史块，另读当前块前缀。']
    ],
    facts:[['架构依据','Step 5 Preview · '+sha.slice(0,7)],['隐藏宽度','4,096'],['词表','128,896'],
      ['查询 / KV','64 / 4 · 每头 192 维'],['专家宽度','1,536'],['视觉编码','47 层 · 16 头'],
      ['多词预测','3 个草稿模块'],['权重索引',fmt(count)+' 项 · 26 个分片']],
    views,startNode,parents,nav,layers,validLayer,layerViews,catalog,makeGraph,config,symbols,weights,
    headerTitle:v=>views[v]+' · Preview',
    configClass:k=>k.includes('nextn')?'MTP':k.includes('sparse_config')?'稀疏索引':
      k.startsWith('vision_')||!k.includes('.')?'视觉':k.startsWith('quantization_')?'量化':'语言',
    aliases:{hidden_size:'H',vocab_size:'V',num_hidden_layers:'L',num_attention_heads:'N',num_attention_groups:'G',
      head_dim:'D',proxy_dim:'J',region_block_size:'R',moe_num_experts:'E',moe_top_k:'A',moe_intermediate_size:'M',intermediate_size:'F'},
    configLinks:[cfg,card,launch],expertCount:tc.moe_num_experts,visionCount:vc.layers,defaultLayer:3,entry:'layer',
    searchLayers:[0,3,4,87,88,91],
    bands:[{name:'稠密前馈 · L0–2',from:0,to:2},{name:'MoE · FP8 路由专家 · L3–87',from:3,to:87},
      {name:'MoE · BF16 路由专家 · L88–90',from:88,to:90},{name:'稠密前馈 · L91',from:91,to:91}],
    scheduleTitle:'主干层级调度表',scheduleColumns:['可见范围','旋转维度','前馈','前馈矩阵'],
    scheduleDescription:'Preview 配置中，L0–91 每四层按 SWA、SWA、SWA、Sparse 排列。full_attention 启用 sparse_gqa。L92–94 供 MTP 使用，未计入主干。',
    scheduleNote:'精度列展示路由专家或稠密矩阵的存储类型。共享专家始终使用 BF16。',
    codeVersion:'Preview · '+sha.slice(0,7),codeNote:'伪代码按公开推理实现与 vLLM Ascend '+rev.slice(0,7)+' 整理。点击行号查看来源。'
  });
})();
