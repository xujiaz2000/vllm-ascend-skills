"use strict";
(() => {
  function build(kind,data) {

    const {config:c,dflash:d,files,rev}=data;
    const pro=kind==='Pro',name='MiMo-V2.6-'+kind;
    const H=c.hidden_size,N=c.num_attention_heads,G=c.num_key_value_heads,E=c.n_routed_experts,L=c.num_hidden_layers;
    const V=c.vocab_size,U=c.intermediate_size,F=c.moe_intermediate_size,alpha=c.attention_value_scale;
    const qWidth=N*c.head_dim,oWidth=N*c.v_head_dim,taps=d.dflash_config.target_layer_ids;
    const eps=pro?'10⁻⁵':'10⁻⁶',params=pro?'1.02T':'309B',active=pro?'42B':'15B';
    const hf='https://huggingface.co/XiaomiMiMo/'+name,repo=hf+'-RL',hub=repo+'/blob/'+rev+'/';
    const vrev='5f7b3c4f6110c5c0153b35e9f37316767eb62861';
    const vbase='https://github.com/vllm-project/vllm/blob/'+vrev+'/vllm/model_executor/models/';
    const refs={model:hub+'modeling_mimo_v2.py',draft:hub+'dflash/dflash.py',vllm:vbase+'mimo_v2.py',mtp:vbase+'mimo_v2_mtp.py',
      config:hub+'config.json',audio:hub+'audio_tokenizer/config.json',dcfg:hub+'dflash/config.json',gen:hub+'generation_config.json'};
    const report=hub+'MiMo_V2_6_technical_report.pdf',card=['官方模型卡',hub+'README.md'],cfg=['模型配置',refs.config];
    const visLinks={links:[['MiMo ViT',refs.model+'#L783-L911'],cfg]};
    const audioLinks={links:[['分词器配置',refs.audio],['音频编码器',refs.model+'#L932-L1016']]};
    const draftLinks={links:[['草稿配置',refs.dcfg],['DFlash 推理',refs.draft+'#L269-L355']]};
    const mtpLinks={links:[['vLLM · MTP',refs.mtp+'#L51-L142'],['辅助权重',hub+'model_mtp.safetensors']]};
    const src=(f,a,b,n,code)=>({n,code,url:refs[f]+'#L'+a+'-L'+b,label:refs[f].split('/').at(-1)+' · L'+a+'–'+b});
    const impl=(a,b,n,code)=>src('model',a,b,n,code);
    const ds=(a,b,n,code)=>src('draft',a,b,n,code);
    const tx=String.raw;

    // Compact index. Expand the expert axis only when the full index is requested.
    const schema=new Map();
    for(const [pattern,type,shape,file,indices] of data.tensors){
      const bytes=shape.reduce((a,b)=>a*b,1)*({F32:4,BF16:2}[type]||1);
      const desc={info:[type,shape,bytes],file};
      if(indices.length)for(const i of indices)schema.set(pattern.replace('#',i),desc);
      else schema.set(pattern,desc);
    }
    const exKey=/\.experts\.(\d+)\./;
    const lookup=k=>{
      const match=k.match(exKey);
      if(match&&Number(match[1])>=E)return;
      return schema.get(match?k.replace(exKey,'.experts.*.'):k);
    };
    function shard(k){
      const index=lookup(k)?.file;
      if(index===-1){
        const e=+k.match(exKey)?.[1];
        return e<E?files[Math.floor(e/data.regions)]:undefined;
      }
      return files[index];
    }
    const weights={
      indexUrl:hub+'model.safetensors.index.json',files,dtypes:[...new Set(data.tensors.map(t=>t[1]))],
      indexes:[['主干与 MTP',hub+'model.safetensors.index.json'],['DFlash',hub+'dflash/model.safetensors.index.json'],['音频分词器',hub+'audio_tokenizer/model.safetensors']],
      fileLabel:(file,i)=>file.startsWith('dflash/')?'DFlash 草稿':file.startsWith('audio_')?'音频分词器':file.startsWith('model_mtp')?'主索引 · MTP':(i+1)+' · '+file.slice(10,-12),
      note:`RL 版，含独立 DFlash 和音频分词器。路由专家的 FP4 为 MXFP4，每字节存两个值，32 个值共用一个缩放量。`,
      placeholder:'搜索权重，如 qkv_proj、experts.1.、visual 或 quantizer',
      meta:key=>lookup(key)?.info,shard,url:key=>hub+shard(key),
      keys(){
        const names=[];
        for(const key of schema.keys()){
          if(key.includes('*'))for(let i=0;i<E;i++)names.push(key.replace('*',i));
          else names.push(key);
        }
        return names;
      }
    };
    function weight(key){
      const [type,dims]=weights.meta(key);
      if(type==='U8'&&key.endsWith('.weight'))return {key,dtype:'FP4',shape:[dims[0],dims[1]*2]};
      return {key,dtype:({F8_E4M3:'FP8',F32:'FP32'}[type]||type),shape:dims};
    }
    const layers=c.hybrid_layer_pattern.map((flag,id)=>{
      const sw=flag===1,mode=sw?'SWA':'GA',g=sw?c.swa_num_key_value_heads:G;
      const tap=taps.includes(id),dense=!c.moe_layer_freq[id],ff=dense?'稠密 FFN':`${E} 选 8`;
      return {id,mode,sw,g,tap,dense,color:sw?'teal':'blue',flag:tap?'D':'',
        note:`${mode} · ${ff}`+(tap?' · DFlash 取样':''),
        detail:[`${N} / ${g}`,sw?'128':'完整因果前缀',ff,tap?'取样':'—']};
    });
    const ga=layers.filter(l=>!l.sw).map(l=>l.id);
    const views={overview:'架构总览',input:'多模态输入',vision:'视觉编码器',visualAtt:'视觉注意力',
      audio:'音频编码器',codec:'音频分词器',layer:'主干层',attention:'混合注意力',project:'融合投影',
      scores:'分组查询注意力',moe:'混合专家',expert:'路由专家',dense:'稠密前馈',
      head:'输出头',draft:'DFlash 草稿',draftLayer:'草稿层',mtp:'辅助预测层'};
    const startNode={overview:'decoder',input:'fuse',vision:'visionSelf',visualAtt:'vwindow',
      audio:'audlocal',codec:'rvq',layer:'attention',attention:'kernel',project:'packing',
      scores:'prob',moe:'top',expert:'gateproj',dense:'gateproj',head:'lm',draft:'draftblock',draftLayer:'dkv',mtp:'eh'};
    const layerViews=['layer','attention','project','scores','moe','expert','dense'];
    const validLayer=(v,i)=>v==='dense'?i===0:v==='moe'||v==='expert'?i>=1:true;
    const symbols={
      B:['B','批大小'],S:['S','当前序列长度，已含多模态占位'],T:['T','可用前缀长度，含当前步'],H:[H,'语言隐藏宽度'],
      L:[L,'语言主干层数'],V:[V,'词表大小'],N:[N,'语言主干查询头数'],D:[192,'语言查询与键头宽'],Dᵥ:[128,'值头宽'],
      G:[G,'全局注意力 KV 头数'],Gₛ:[8,'滑窗注意力 KV 头数'],R:[64,'主干 RoPE 维度'],W:[128,'主干局部窗口长度'],
      E:[E,'路由专家数'],K:[8,'每个 token 激活的专家数'],F:[F,'路由专家中间宽度'],U:[U,'稠密层中间宽度'],
      'Nₑ':['Nₑ','分配给当前专家的 token 数'],ε:[eps,'主干 RMSNorm 稳定项'],
      P:['P','视觉时空块总数'],Z:['P/4','合并后视觉位置数'],I:[1280,'视觉特征宽度'],J:[4608,'视觉前馈中间宽度'],
      M:['M','Mel 时间帧数'],A:['⌈M/4⌉','音频离散帧数'],C:['⌈A/4⌉','送入主干的音频位置数'],Dₐ:[1024,'音频帧特征宽度'],
      Q:[8,'DFlash 块长度，含锚点'],Tₐ:['Tₐ','草稿网络读取的上下文长度'],Sₒ:['Sₒ','需要输出 logits 的位置数']
    };

    function catalog(i=1,expert=0,vi=0,view='overview'){

      const result={},l=layers[i],{sw,g,dense,tap}=l;
      const theta=sw?c.swa_rope_theta:c.rope_theta,Gsym=sw?'Gₛ':'G',kWidth=g*192,vWidth=g*128;
      const fullWidth=qWidth+kWidth+vWidth,tp=pro?8:4,rowsPer=fullWidth/tp,blockRows=tp*Math.ceil(rowsPer/128);
      const firstGa=ga[1],atMoE=Math.max(1,i),format=fmt;
      const visual=c.vision_config.vit_window_attn_types[vi],visualMode=visual===-1?'全局':visual===1?'列序滑窗':'行序滑窗';
      const pairs=str=>str.split('|').map(s=>s.split('~'));
      function def(id,title,en,tone,ic,desc,rows,ins,outs,eqs,snip,keys=[],extra={}){
        result[id]={id,title,en,tone,ic,desc,rows:pairs(rows),ins:pairs(ins),outs:pairs(outs),
          eqs:typeof eqs[0]==='string'?[eqs]:eqs,snips:Array.isArray(snip)?snip:[snip],
          w:keys.map(weight),links:[cfg],...extra};
      }
      const w=s=>'model.layers.'+i+'.'+s, wm=s=>'model.layers.'+atMoE+'.mlp.'+s;
      const wa=s=>w('self_attn.'+s),wv=s=>'visual.blocks.'+vi+'.'+s;
      const wd=s=>'layers.0.'+s,wp=s=>'model.mtp.layers.0.'+s;
      const ent='model.embed_tokens.weight',lm='lm_head.weight';
      const IN='输入~B S H',OUT='输出~B S H',attnIn='归一化输入~B S H';
      const qkvKeys=[wa('qkv_proj.weight'),wa('qkv_proj.weight_scale_inv')],sink=sw?[wa('attention_sink_bias')]:[];
      const route=wm('gate.weight'),corr=wm('gate.e_score_correction_bias');
      const tapDest=taps.map(idx=>['L'+idx,'layer','ffAdd',idx]);
      const xl=tx`x_{\ell+1}=r_\ell+\mathrm{FFN}_\ell(\mathcal N_f(r_\ell))`;
      const nnEq=[tx`\mathcal N_w(x)=\frac{w\odot x}{\sqrt{\frac1H\sum_{j=1}^H x_j^2+\varepsilon}}`,`先用 FP32 求均方值，再恢复输入精度并逐通道缩放。${kind} 的 ε 为 ${eps}。`];
      const normCode=impl(106,117,'MiMoV2RMSNorm','rms = sqrt(mean(square(x.float()), -1) + eps)\nout = weight * cast_like(x / rms, x)');
      const attEq=[tx`r_\ell=x_\ell+A_\ell(\mathcal N_a(x_\ell))`,'注意力和前馈子层各有独立的前置 RMSNorm 和残差加法。'];
      const blockCode=impl(394,442,'MiMoV2DecoderLayer','r = x + attention(input_norm(x))\nffn = moe if moe_layer_freq[layer] else dense\ny = r + ffn(post_attention_norm(r))');
      const ffnEq=[tx`\operatorname{FFN}(x)=W_d\big(\operatorname{SiLU}(W_g x)\odot W_u x\big)`,'门控分支先经过 SiLU，逐元素乘上另一支，再投影回主干。'];
      const ffnCode=impl(120,132,'MiMoV2MLP','g, u = gate_proj(x), up_proj(x)\nreturn down_proj(silu(g) * u)');
      const routeEq=[tx`\mathcal E_t=\operatorname{Top8}\big(\sigma(W_r x_t)+b\big)`,'先算各专家的独立分数，再用校正偏置决定选中哪八位专家。'];
      const normalEq=[tx`a_{te}=\frac{s_{te}}{\sum_{k\in\mathcal E_t}s_{tk}+10^{-20}}`,'混合系数用未加偏置的原始分数 s。配置将额外缩放留空，参考实现取 1。'];
      const gateCode=impl(152,184,'MiMoV2MoEGate','score = sigmoid(linear(x.float(), router.float()))\nids = topk(score + correction, 8).indices\nw = gather(score, ids)\nw = w / (sum(w, -1, keepdim=True) + 1e-20)');
      const visBias=visual===-1?[]:[wv('attn.sinks')];
      const qEq=[tx`[Q;K;V]=W_{qkv}x`,`${N} 个查询头各 192 维，${g} 组键和值分别为 192 和 128 维。投影共输出 ${format(fullWidth)} 维。`];
      const qCode=impl(368,380,'MiMoV2Attention · 逻辑拆分',`packed = qkv_proj(x)\nq, k, v = split(packed, [${qWidth}, ${kWidth}, ${vWidth}], -1)\nq = heads(q, ${N}, 192)\nk, v = heads(k, ${g}, 192), heads(v, ${g}, 128)`);
      const normScore=[sw?tx`p_{thj}=\frac{e^{s_{thj}}}{e^{b_h}+\sum_{u\in\mathcal J_t}e^{s_{thu}}}`:tx`p_{thj}=\frac{e^{s_{thj}}}{\sum_{u\in\mathcal J_t}e^{s_{thu}}}`,
        sw?'滑窗层为每个查询头附加一个可学习的空槽分数。它参与分母，但没有对应的值向量。':'全局层在完整因果前缀上做 softmax。没有额外注意力槽。'];
      const jt=sw?tx`\mathcal J_t=\{j:\max(0,t-127)\le j\le t\}`:tx`\mathcal J_t=\{j:0\le j\le t\}`;
      const kvScope=sw?'最近 128 个位置':'完整因果前缀';
      const probCode=impl(82,100,'eager_attention_forward',sw?'score = mask(qk * scale, window=128)\np = softmax(concat(score, sink_bias), -1)[..., :-1]\nout = p @ value':'score = causal_mask(qk * scale)\np = softmax(score, -1)\nout = p @ value');
      const tapString=taps.map(x=>'L'+x).join('、');

      // Multimodal overview
      def('text','文本输入','Token Embedding','blue','token',
        `将分词后的 ID 查表映射为 ${format(H)} 维向量。图像、视频和音频在序列中先占位，再由各自的编码结果覆盖。`,
        `词表~${format(V)}|隐藏宽度~${format(H)}|输入精度~BF16|输入输出表~独立`,
        'Token ID~B S','文本嵌入~B S H',
        [tx`X_{bt}=W_\mathrm{emb}[i_{bt},:]`,'每个位置的整数 ID 选中嵌入矩阵的一行。'],
        impl(1827,1836,'初始词嵌入','x = model.embed_tokens(ids)\nif media_present:\n    x = embed_modalities(ids, x, media)'),[ent],{open:'input',openNode:'text',art:'text'});
      def('vision','图像与视频','MiMo ViT','mint','vision',
        '图像和视频共用 28 层视觉编码器。局部层在行序或列序中读取相邻块，全局层交换一整个时空切片内的信息。每四个空间块合并为一个视觉位置。',
        `视觉主干~681M · 28 层|注意力~24 滑窗 + 4 全局|分块~2 × 16 × 16|输出宽度~${format(H)}`,
        '视觉块~P 3 2 16 16','视觉特征~Z H',
        [tx`Y=\mathrm{Merge}_{2\times2}\big(\mathrm{ViT}_{28}(\mathrm{Conv3D}(X))\big)`,'每个特征包含 2 帧与 16 × 16 像素块的信息，最后按空间邻域合并。'],
        impl(878,911,'MiMoVisionTransformer','features = patch_embed(pixel_values)\nfor block in blocks:\n    features = block_in_grid_order(features, grid)\nreturn merger(features)'),
        ['visual.patch_embed.proj.weight','visual.merger.mlp.2.weight'],{open:'vision',art:'vision',...visLinks});
      def('audio','音频输入','Audio Encoder','teal','wave',
        '音频分词器先把频谱编码成每秒约 25 帧的离散码。每帧有 20 个码本索引，按四帧一组送入独立的 6 层网络，每组产生一个语言位置。',
        `采样率~24 kHz|音频分词编码器~308M · 24 层|分组编码器~127M · 6 层|时间分辨率~约 6.25 个位置 / 秒`,
        'Mel 频谱~M 128','音频特征~C H',
        [tx`C=\left\lceil A/4\right\rceil,\quad A\approx25\,t_{\rm sec}`,'A 为音频离散帧数，末组不足四帧时复制最后一帧。'],
        impl(992,1016,'MiMoAudioEncoder','codes = audio_tokenizer.encode(mel)\npatches = pad_and_group(codes, 4)\nreturn project(local_encoder(embed(patches)))'),
        ['encoder.conv1.weight','audio_encoder.projection.mlp.2.weight'],{open:'audio',art:'encoder',...audioLinks});
      def('fuse','多模态融合','Embedding Fusion','teal','grid',
        '按类型分别匹配占位 ID，先检查占位数与对应特征行数，再原位写入视觉或音频向量。未传入媒体的普通文本可直接进入主干。',
        `图像 ID~151655|视频 ID~151656|音频 ID~151669|融合宽度~${format(H)}`,
        '初始嵌入~B S H|视觉向量~Z H|音频向量~C H','主干输入~B S H',
        [tx`X[I_m,:]\leftarrow Y_m,\quad |I_m|=\operatorname{rows}(Y_m)`,'每种模态 m 独立替换。已展开的序列长度 S 保持不变。'],
        [impl(554,577,'占位匹配','mask = ids == media_id\nassert mask.sum() == len(features)\nx[mask] = cast_like(features, x)'),impl(1771,1803,'模态分支','for media in (images, video, audio):\n    if present(media):\n        insert(x, ids, media.id, encode(media))')],
        [],{open:'input',art:'fuse'});
      def('front','首层 · 稠密前馈','Global + Dense FFN','blue','layers',
        '主干从 L0 开始。先用全局分组查询注意力读取完整因果前缀，再让所有位置通过同一套稠密 SwiGLU。',
        `层号~L0|Q / KV 头~${N} / ${G}|前馈宽度~16,384|DFlash~采集此层输出`,
        IN,OUT,[attEq,ffnEq],blockCode,['model.layers.0.self_attn.qkv_proj.weight','model.layers.0.mlp.gate_proj.weight'],
        {art:'encoder',open:'layer',openLayer:0,range:[0,0],sources:[['L0 · GA','attention','kernel',0],['L0 · FFN','dense','gateproj',0]]});
      def('decoder','混合专家主干','Hybrid Attention + MoE','purple','layers',
        `L1 至 L${L-1} 用滑窗层汇聚邻近信息，由间隔分布的全局层连通远端历史。每个位置激活 ${E} 位专家中的 8 位。点击色条可查看这一层对应的注意力、权重与路由。`,
        `主干~${L} 层，含 L0|总参数 / 激活~${params} / ${active}|滑窗 / 全局~${L-ga.length} / ${ga.length} 层|隐藏宽度~${format(H)}|专家中间宽度~2,048|共享专家~无`,
        'L0 输出~B S H','末层输出~B S H',[attEq,[xl,'从 L1 起，前馈子层采用带偏置的 Top-8 路由。']],
        [impl(1642,1679,'MiMoV2Model','for layer in layers:\n    mask, rope = by_attention_type(layer)\n    x = layer(x, mask, rope)\nreturn final_norm(x)'),blockCode],[],
        {art:'decoder',open:'layer',openLayer:atMoE,range:[1,L-1],rangeTitle:'专家层注意力分布',links:[card,cfg],
          sources:[['L1 · SWA','attention','kernel',1],[`L${firstGa} · GA`,'attention','kernel',firstGa],['专家路由','moe','top',atMoE]]});
      def('out','输出头','LM Head','gold','output',
        `末层输出经过 RMSNorm，再映射到 ${format(V)} 个词表分数。逐步解码通常只需要最后一个位置。`,
        `词表大小~${format(V)}|隐藏宽度~${format(H)}|输出权重~BF16|嵌入共享~否`,IN,'词表分数~B Sₒ V',
        [tx`Z=\mathcal N(X)W_{\rm lm}^{\top}`,'先选择所需位置，再计算这些位置的完整词表分数。'],
        impl(1838,1851,'MiMoV2ForCausalLM','h = model(inputs_embeds=x).last_hidden_state\nlogits = lm_head(h[:, selected, :])'),
        ['model.norm.weight',lm],{art:'out',open:'head'});
      def('draft','推测解码','DFlash','pink','bolt',
        '独立 DFlash 从主干取五个层输出，用一个已知词和七个掩码组成长度为 8 的块。草稿网络并行提议后续词，主模型按顺序核验。',
        `目标层~${tapString}|草稿网络~5 层 SWA|草稿窗口~1,024|每轮候选~最多 7 个`,
        '主干特征~B Tₐ H|已知词~B 1','草稿 ID~B 7',
        [tx`\widehat y_{1:7}=\operatorname{Draft}(h_{\mathcal I},y_0,\mathrm{mask}^{\times7})`,'候选数等于块长减一，实际接受数由主模型决定。'],
        ds(295,351,'DFlashDraftModel.spec_generate','ctx = extract_hidden(target, tap_ids)\ndraft = propose(ctx, seed, masks=7)\naccepted = target.verify(seed, draft)'),
        ['fc.weight','hidden_norm.weight'],{open:'draft',art:'draft',sources:tapDest,...draftLinks,
          note:'卡片展示模型卡中的五层 DFlash。主索引另含 model.mtp.layers.0–2 三组参数，详见推测解码下的「辅助预测层」。'});

      // Video and image encoder
      const vit={...visLinks,vision:true,tag:'ViT '+vi,note:`当前检查 ViT 第 ${vi} 层（零起点），采用${visualMode}注意力。可在 I/O 与权重中切换视觉层。`};
      def('patch','时空分块','3D Patch Embedding','mint','grid',
        '按时间和空间切分 RGB 输入，采用卷积核与步长相同的三维卷积。每个块包含 1,536 个输入值。',
        '通道~3|时间~2 帧|空间~16 × 16|输出维度~1,280',
        '像素块~P 3 2 16 16','块特征~P I',
        [tx`p_i=W_p\operatorname{vec}(X_i),\quad W_p\in\mathbb R^{1280\times1536}`,'卷积核刚好覆盖一个时空块，等价于对每个块做一次线性投影。'],
        impl(613,630,'MiMoVisionPatchEmbed','x = reshape(pixels, [-1, 3, 2, 16, 16])\nreturn conv3d(x, stride=(2,16,16)).reshape(-1,1280)'),
        ['visual.patch_embed.proj.weight'],visLinks);
      def('vorder','空间重排','Row / Column Order','teal','grid',
        '以 2 × 2 块为单位切换行序和列序，使相邻块沿不同方向交换信息。位置编码同步重排，离开列序时再恢复原顺序。',
        `当前 ViT 层~${vi} · ${visualMode}|全局层~0、9、18、27|局部层~每组先 4 层行序，再 4 层列序`,
        '块特征~P I|网格尺寸~3','重排特征~P I',
        [tx`\pi_{\rm col}(r,c)=cH_g+r`,'H_g 为合并单元的网格高度。每个单元内部四个块的顺序保持不变。'],
        impl(886,909,'ViT 位置顺序','if entering_column_order:\n    x = reorder(x, column_index)\nelif leaving_column_order:\n    x = reorder(x, argsort(column_index))'),
        [],vit);
      def('visionSelf','视觉注意力','Vision GQA','mint','vision',
        `ViT 第 ${vi} 层采用${visualMode}注意力。查询、键引入二维空间位置，随后按时间切片分别计算。局部层使用左右各 64 个位置的双向窗口。`,
        `查询 / KV~32 / 8 头|头维~64|当前模式~${visualMode}|输出维度~2,048 → 1,280`,
        '视觉残差~P I','更新后特征~P I',
        [tx`Y=X+\operatorname{GQA}_{\rm 2D}\big(\operatorname{RMSNorm}(X)\big)`,'每个 KV 头供四个查询头使用，子层输出加回输入。'],
        impl(753,765,'MiMoVisionBlock','h = x + attn(norm1(x), position=rope2d)\ny = h + mlp(norm2(h))'),
        [wv('norm1.weight'),wv('attn.qkv.weight'),...visBias,wv('attn.proj.weight')],{...vit,open:'visualAtt'});
      def('vff','视觉前馈','Vision SwiGLU','mint','chip',
        '视觉编码器每层都使用稠密的门控前馈网络，第一路经 SiLU 激活，第二路保留线性响应，合并后投影回 1,280 维。',
        '输入~1,280|中间宽度~4,608|输出~1,280|残差~逐位置相加',
        '注意力后残差~P I','层输出~P I',
        [tx`Y=X+f_d(\operatorname{SiLU}(f_g(Z))\odot f_u(Z))`,'Z 是 RMSNorm 结果。这里的 f 代表视觉前馈各自的仿射变换。'],
        impl(633,642,'MiMoVisionSwiGLUMLP','z = norm2(x)\ny = x + down_proj(silu(gate_proj(z)) * up_proj(z))'),
        [wv('norm2.weight'),...['gate','up','down'].flatMap(p=>['weight','bias'].map(b=>wv(`mlp.${p}_proj.${b}`)))],vit);
      def('vmerge','空间合并','Patch Merger','teal','grid',
        '每个块先归一化，再将同一 2 × 2 单元的四个块压成一行。两层投影之间使用 GELU，输出宽度与语言主干相同。',
        `输入宽度~4 × 1,280|中间宽度~5,120|输出宽度~${format(H)}|位置数~缩减为 1 / 4`,
        'ViT 输出~P I','视觉向量~Z H',
        [tx`Y=f_2\big(\operatorname{GELU}(f_1([\mathcal N(x_j)]_{j=1}^4))\big)`,'方括号表示沿特征轴拼接。'],
        impl(768,780,'MiMoVisionPatchMerger','merged = norm(x).reshape(-1, 5120)\nreturn fc2(gelu(fc1(merged)))'),
        ['visual.merger.ln_q.weight','visual.merger.mlp.0.weight','visual.merger.mlp.2.weight'],visLinks);
      def('vqkv','视觉 QKV','Vision Projection','mint','chip',
        '一次仿射变换生成 3,072 个通道，再拆成三组头。每个查询头与键头的特征宽度都为 64。',
        'Q~32 × 64|K~8 × 64|V~8 × 64|拼接宽度~3,072',
        '归一化块~P I','查询~P 32 64|键~P 8 64|值~P 8 64',
        [tx`[Q;K;V]=W_v X+b_v,\quad 3072=2048+512+512`,'视觉投影带偏置，输出按头重排。'],
        impl(685,692,'视觉投影','q, k, v = split(qkv(x), [2048,512,512], -1)'),
        [wv('attn.qkv.weight'),wv('attn.qkv.bias')],vit);
      def('vrope','二维位置编码','Spatial RoPE','blue','wave',
        '根据每个块的行、列坐标产生旋转角度，再把它们按当前窗口顺序排列。位置信息只作用在 Q 和 K。',
        '坐标~行与列|头维度~64|旋转基数~10,000',
        '查询~P 32 64|键~P 8 64|坐标~P 2','旋转后查询~P 32 64|旋转后键~P 8 64',
        [tx`Q'_p=R(r_p,c_p)Q_p,\quad K'_p=R(r_p,c_p)K_p`,'二维旋转同时包含高度和宽度方向的相对位置信息。'],
        impl(855,876,'rot_pos_emb','angles = concat(rope(row_id), rope(col_id))\nq, k = rotate(q, k, reorder(angles))'),
        [],vit);
      def('vwindow','视觉序列窗口','Vision Mask','teal','grid',
        `第 ${vi} 层为${visualMode}。每个时间切片独立算注意力，全局层可见整个切片，局部层在排列后的序列上截取对称窗口。`,
        `当前层~${vi} · ${visualMode}|局部半径~64|局部上限~129 个位置，含自身|全局层~0、9、18、27`,
        '切片查询~P 32 64|切片键~P 8 64','切片内可见掩码~P P',
        [tx`\mathcal J_i=\{j:\tau_j=\tau_i\ \land\ (\mathrm{GA}\ \lor\ |j-i|\le64)\}`,'τ 是时间切片编号。窗口边缘的可见位置会少于上限。掩码形状是拼接后的逻辑表示。'],
        impl(669,676,'窗口掩码','allowed = same_slice(i,j) and (full or abs(i-j)<=64)\nmask = 0 if allowed else -inf'),
        [],vit);
      def('vprob','视觉注意力归一化','Vision Softmax','mint','wave',
        visual===-1?'当前全局层在每个切片内部归一化，不使用局部偏置。':'参考实现对切片内第一列加每头偏置，原有窗口掩码仍然生效。这里的偏置作用在真实位置上，语言主干的 SWA 则额外添加空槽。',
        `每组查询~4|头内缩放~1 / 8|首列偏置~${visual===-1?'关闭':'开启'}`,
        '旋转后查询~P 32 64|旋转后键~P 8 64|掩码~P P|值~P 8 64','每头输出~P 32 64',
        [tx`A_h=\operatorname{softmax}\!\left(\frac{Q'_hK'_{g(h)}{}^\top}{8}+M+B_h\right)V_{g(h)}`,'局部视觉层的 B 只在各切片首列有值，全局视觉层 B 为零。'],
        impl(708,724,'视觉 GQA','mask = local_mask if not full else None\nif sinks is not None:\n    mask[..., 0] += sinks\nout = sdpa(q, repeat_kv(k), repeat_kv(v), mask)'),
        visBias,vit);
      def('vo','视觉输出投影','Vision Output','mint','output',
        '把各查询头得到的 64 维结果拼成 2,048 维，恢复到视觉主干宽度，保留原有块数。',
        '输入~32 × 64|输出~1,280|权重精度~BF16',
        '每头输出~P 32 64','视觉增量~P I',
        [tx`Z=\operatorname{Concat}_{h=1}^{32}(A_h)W_o^\top+b_o`,'输出作为增量加到视觉分支残差流。'],
        impl(726,728,'视觉输出','return proj(attn.reshape(-1, 2048))'),
        [wv('attn.proj.weight'),wv('attn.proj.bias')],vit);

      // Audio encoder, including tokenizer weights in a separate safetensors file.
      def('mel','声谱输入','Mel Spectrogram','teal','wave',
        '24 kHz 音频经加窗、频谱变换和 Mel 滤波器组得到 128 维特征。图中使用名义帧率，边界和补齐会影响实际长度。',
        '采样率~24,000 Hz|窗口~960 个采样点|帧移~240 个采样点|Mel 频带~128',
        '时域样本~样本数','Mel 谱~M 128',
        [tx`f_\mathrm{mel}=24000/240=100\ {\rm Hz}`,'相邻帧中心相隔 10 ms。'],
        {n:'处理器配置示意',url:refs.audio,label:'audio_tokenizer/config.json',code:'mel = mel_spectrogram(wave, sample_rate=24000,\n    n_fft=960, hop=240, bins=128)'},[],audioLinks);
      def('tokenizer','音频分词器','AudioTokenizer','teal','wave',
        '两次时间下采样将约 100 Hz 的频谱降至约 25 Hz。24 层因果编码器提取帧特征，残差向量量化器逐级记录最接近的码字。',
        '编码器~24 层 · 308M|隐藏宽度~1,024|码本~20 级|输出频率~约 25 Hz',
        'Mel 谱~M 128','离散码~A 20',
        [tx`C_\mathrm{rvq}=\operatorname{RVQ}(\operatorname{Encoder}(X_\mathrm{mel}))`,'每帧由 20 个整数表示。独立分词文件还包含音频解码器权重，此路线只用其编码侧。'],
        impl(1477,1497,'AudioTokenizerEncoder.encode','features = encoder.get_features(mel)\ncodes = residual_quantizer.encode(features.float())'),
        ['encoder.conv1.weight','encoder.down_sample_layer.0.weight','encoder.quantizer.vq.layers.0._codebook.embed'],{...audioLinks,open:'codec'});
      def('conv','卷积下采样','Mel Frontend','teal','chip',
        '两层一维卷积提取时序局部特征，第二层步长为 2。卷积后分别使用 GELU。',
        '卷积核~3 / 3|步长~1 / 2|宽度~128 → 1,024|帧率~100 → 50 Hz',
        'Mel 谱~M 128','编码特征~⌈M/2⌉ Dₐ',
        [tx`Z=\operatorname{GELU}\big(C_2(\operatorname{GELU}(C_1(X)))\big)`,'长度为 M 的输入经过有填充的卷积后得到向上取整的 M/2 个位置。'],
        impl(1425,1435,'音频卷积','z = gelu(conv1(mel))\nx = gelu(conv2(z, stride=2))'),
        ['encoder.conv1.weight','encoder.conv1.bias','encoder.conv2.weight','encoder.conv2.bias'],audioLinks);
      def('acode','因果音频编码','Audio Transformer','teal','layers',
        '24 层注意力交替使用局部和全局模式，局部层的左窗口参数为 128、右窗口为 0。第三层的输出还会接到编码器末端。',
        '深度~12 局部 + 12 全局|查询头~16 × 64|前馈宽度~4,096|位置基数~10,000',
        '声学帧~⌈M/2⌉ Dₐ','第三层输出~⌈M/2⌉ Dₐ|末层输出~⌈M/2⌉ Dₐ',
        [tx`h_{\ell+1}=B_\ell(h_\ell),\quad \ell=0,\ldots,23`,'从零编号，偶数层使用局部窗口，奇数层使用完整因果前缀。'],
        impl(1390,1403,'音频层型','for i in range(24):\n    window = (128,0) if i%2 == 0 else full_causal\n    h = block(h, window)'),
        ['encoder.layers.0.self_attn.q_proj.weight','encoder.layers.0.self_attn.k_proj.weight','encoder.layers.0.self_attn.v_proj.weight','encoder.layers.0.self_attn.out_proj.weight'],
        {...audioLinks,note:'权重示例选取第一个音频编码块。'});
      def('apool','跨层相加与降采样','Skip & Downsample','teal','wave',
        '取第三层和末层的输出逐元素相加后做 LayerNorm。若帧数为奇数，补零后再经卷积和 GELU，下采样到约 25 Hz。',
        '跳连~第三层 → 第二十四层|下采样~2 倍|通道~1,024',
        '早期与末端特征~2 ⌈M/2⌉ Dₐ','离散化前特征~A Dₐ',
        [tx`Y=\mathcal N_2(\operatorname{GELU}(C_{s=2}(\mathcal N_1(h_{24}+h_3))))`,'这里的下采样使用可训练的卷积。'],
        impl(1449,1474,'编码器跳连','z = layer_norm(last + third)\ny = norm(gelu(conv_stride2(pad_even(z))))'),
        ['encoder.layer_norm.weight','encoder.down_sample_layer.0.weight','encoder.down_sample_norm.weight'],audioLinks);
      def('rvq','残差向量量化','Residual VQ','teal','grid',
        '逐级选择与当前残差距离最小的码字，再减去这个码字。二十次选择留下每帧的二十个整数编码。',
        '量化级数~20|前两级码本~各 1,024 项|第三级~256 项|剩余 17 级~各 128 项',
        '每帧特征~A Dₐ','整数码~A 20',
        [[tx`k_j=\arg\min_k\|r_j-C_{jk}\|_2^2`,'初始残差为编码器输出。'],[tx`r_{j+1}=r_j-C_{j,k_j}`,'后一级只需表示前一级未表达的信息。']],
        impl(1192,1214,'ResidualVectorQuantization','residual = x\nfor book in codebooks:\n    k = nearest(residual, book)\n    codes.append(k)\n    residual -= book[k]'),
        [0,1,2,3,19].map(j=>`encoder.quantizer.vq.layers.${j}._codebook.embed`),audioLinks);
      def('agroup','四帧成组','Audio Patches','teal','grid',
        '每个音频片段单独对齐到四帧的整数倍，尾部不足时重复最后一帧的离散码。每个分组对应一个音频占位符。',
        '帧数 / 组~4|每帧通道~20|尾组补齐~复制末帧',
        '整数码~A 20','音频小组~C 4 20',
        [tx`C=\lceil A/4\rceil,\quad P_{it}=c_{\min(4i+t,A-1)}`,'以零为起点取帧，t 从 0 到 3。'],
        impl(540,551,'音频码分组','n = ceil(frames / 4)\ncodes = repeat_last_to_length(codes, 4*n)\nreturn codes.reshape(n,4,20)'),
        [],audioLinks);
      def('aembed','多码本嵌入','Code Embeddings','teal','token',
        '20 个通道分别在自己的语言侧嵌入表查向量，同一帧的各通道向量相加。此处使用的嵌入表与 RVQ 量化码本分开训练和存储。',
        '表数~20|单表~1,280 × 1,024|合并~沿通道求和',
        '分组离散码~C 4 20','帧嵌入~C 4 Dₐ',
        [tx`x_{it}=\sum_{j=1}^{20}E_j[P_{itj}]`,'通道合并后宽度仍为 1,024。'],
        impl(968,977,'通道嵌入','x = zeros(groups,4,1024)\nfor j in range(20):\n    x += embedding[j][codes[:,:,j]]'),
        [0,1,19].map(j=>`speech_embeddings.${j}.weight`),{...audioLinks,note:'示例列出通道 0、1、19。其余通道可在索引搜索 speech_embeddings。'});
      def('audlocal','音频组内编码','Audio Patch Encoder','teal','layers',
        '每个四帧小组独立运行 6 层 Qwen2 结构的 Transformer。帧与帧之间可双向注意，短组之间的长距离交互留给语言主干。',
        '深度~6 层|注意力~16 头 × 64 维|前馈宽度~4,096|RoPE 基数~640,000',
        '帧嵌入~C 4 Dₐ','帧隐藏状态~C 4 Dₐ',
        [tx`Y_i=\operatorname{Transformer}_{6}(X_{i,0:4})`,'把每组当作长度为 4 的独立序列，关闭 KV 缓存。'],
        [impl(944,954,'组内结构','patch_encoder = transformer(depth=6, dim=1024, heads=16)'),impl(979,984,'组内双向注意力','return patch_encoder(x, use_cache=False, is_causal=False)')],
        ['self_attn.q_proj.weight','self_attn.k_proj.weight','self_attn.v_proj.weight','mlp.gate_proj.weight'].map(x=>'audio_encoder.input_local_transformer.layers.0.'+x),{...audioLinks,note:'以组内编码器的首层权重为例。'});
      def('aproj','音频投影','Audio Projection','teal','output',
        '把四帧隐藏状态展平为 4,096 维，再经两层线性映射和 GELU 产生与语言嵌入等宽的特征。',
        `输入~4 × 1,024|中间宽度~16,384|输出~${format(H)}|偏置~无`,
        '帧隐藏状态~C 4 Dₐ','音频位置~C H',
        [tx`Z=W_2\operatorname{GELU}(W_1\operatorname{vec}(Y_i))`,'每组的输出向量填入一个音频占位。'],
        impl(919,929,'AudioProjection','x = frames.reshape(-1,4096)\nreturn linear2(gelu(linear1(x)))'),
        ['audio_encoder.projection.mlp.0.weight','audio_encoder.projection.mlp.2.weight'],audioLinks);

      // Decoder and layer-dependent attention
      def('anorm','注意力前归一化','RMSNorm','blue','wave',
        '每个位置独立计算均方根，缩放输入后送往 QKV 投影。残差支路保留原始输入。',
        `宽度~${format(H)}|稳定项~${eps}|统计精度~FP32`,IN,OUT,nnEq,normCode,[w('input_layernorm.weight')]);
      const alternate=sw?ga.find(idx=>idx>i)??ga.at(-1):i===L-1?i-1:i+1;
      const switchTo=[`对照 L${alternate} · ${sw?'GA':'SWA'}`,'attention','kernel',alternate];
      def('attention',sw?'局部滑窗注意力':'全局注意力',sw?'Sliding Window Attention':'Global Attention',sw?'teal':'blue','graph',
        `L${i} 读取${kvScope}，${N/g} 个查询头共享一组 KV。${sw?'每头带独立的 attention sink。':'可直接聚合长距离历史。'} 查询和键的前 64 维做旋转编码，值向量单独缩放。`,
        `Q / KV~${N} / ${g} 头|QK / V~192 / 128 维|窗口~${sw?'128':'全前缀'}|RoPE 基数~${format(theta)}|V 缩放~${alpha}`,
        attnIn,OUT,[attEq,[jt,'对每个查询位置 t，未来位置始终不可见。']],
        impl(302,355,'MiMoV2Attention',`q,k,v = project(x)\nq,k = rotate_prefix(q,k,64)\nk,v = cache.update(k,${alpha}*v)\ny = out_proj(gqa(q,k,v,${sw?'window=128, sink=bias':'causal=True'}))`),
        [...qkvKeys,...sink,wa('o_proj.weight')],{open:'attention',sources:[switchTo]});
      def('attAdd','注意力残差','Attention Residual','blue','plus',
        '把注意力增量逐元素加回本层入口。下一支前馈网络读取它归一化后的结果。',
        `层号~L${i}|宽度~${format(H)}|前馈分支~${dense?'稠密 SwiGLU':'Top-8 MoE'}`,
        '层输入~B S H|注意力增量~B S H','中间残差~B S H',attEq,
        impl(424,436,'注意力残差','r = x + attention(norm_a(x))'));
      def('ffnorm','前馈前归一化','Post-Attention RMSNorm','blue','wave',
        `用独立于注意力分支的缩放向量归一化中间残差，交给${dense?'稠密前馈网络':'路由器和激活专家'}。`,
        `宽度~${format(H)}|稳定项~${eps}|权重~独立缩放向量`,IN,OUT,nnEq,normCode,[w('post_attention_layernorm.weight')]);
      def('ffAdd','前馈残差','FFN Residual','blue','plus',
        `将前馈结果加回中间残差。${tap?'此层输出也是 DFlash 五个特征来源之一。':i<L-1?'随后进入下一层。':'随后进入最终归一化。'}`,
        `当前层~L${i}|输出宽度~${format(H)}|DFlash 特征~${tap?'采集':'未采集'}`,
        '中间残差~B S H|前馈增量~B S H','本层输出~B S H',[xl,'残差相加保持序列长度与隐藏宽度。'],
        impl(438,442,'前馈残差','return r + mlp(norm_f(r))'),[],{sources:tap?[['DFlash 特征','draft','tap',i]]:[]});
      def('packed','融合 QKV 投影','Fused QKV','blue','chip',
        `当前 ${l.mode} 层用一张 FP8 矩阵同时投影查询、键和值。${pro?'Pro 的两类注意力都保留 8 个 KV 头。':'Flash 的全局层使用 4 个 KV 头，滑窗层使用 8 个。'}`,
        `Q 区~${format(qWidth)}|K 区~${format(kWidth)}|V 区~${format(vWidth)}|总宽度~${format(fullWidth)}`,
        attnIn,`融合特征~B S ${fullWidth}`,qEq,qCode,qkvKeys,{open:'project'});
      def('packing','FP8 分块布局','Checkpoint Layout','blue','cache',
        `RL 索引记录保存分块数为 ${tp}。每个分块分别存放一段 Q、K、V，在块内按 128 行分配缩放值。下方按 vLLM 加载器说明物理布局，后续计算图按逻辑头排列。`,
        `每块行数~${format(rowsPer)}|每块 Q / K / V~${qWidth/tp} / ${kWidth/tp} / ${vWidth/tp}|缩放网格~${blockRows} × ${H/128}|权重格式~E4M3 + F32`,
        `FP8 权重~${fullWidth} H|逆缩放~${blockRows} ${H/128}`,`逻辑权重~${fullWidth} H`,
        [tx`n_{\rm scale}=${tp}\left\lceil \frac{${rowsPer}}{128}\right\rceil=${blockRows}`,'各分块独立向上取整，因此缩放行数可能超过对总行数直接取整的结果。'],
        src('vllm',603,687,'vLLM · FP8 QKV 分片',`segments = split_blocks(weight, count=${tp})\nq,k,v = gather_rows_by_head(segments)\nscales_per_block = ceil(${rowsPer}/128)`),
        qkvKeys,{links:[['vLLM · 分块逻辑',refs.vllm+'#L603-L687'],['原始索引',weights.indexUrl]]});
      for(const [key,t,en,num,dim,prefix,note] of [
        ['q','查询投影','Query',N,192,'N D','每个查询头独立发起检索。'],
        ['k','键投影','Key',g,192,Gsym+' D',`每组的键同时供 ${N/g} 个查询头比较。`],
        ['v','值投影','Value',g,128,Gsym+' Dᵥ','值通道宽度为 128，与查询、键宽度不同。']]){
        def(key,t,en,'blue','chip',note+' 这是融合矩阵的一个逻辑切片，权重索引指向整张矩阵。',
          `头数~${num}|每头宽度~${dim}|输出通道~${format(num*dim)}`,
          attnIn,`${en}~B S ${prefix}`,[tx`${key.toUpperCase()}=XW_${key}^\top,\qquad d_{\rm out}=${num}\times${dim}`,'头轴由本层投影宽度拆出。'],qCode,qkvKeys);
      }
      def('rope','部分旋转编码','Partial RoPE','blue','wave',
        `Q 和 K 的前 64 维按位置旋转，后 128 维保持原值。L${i} 使用基数 ${format(theta)}，旋转后的键再写入缓存。`,
        `参与维度~⌊192 × 0.334⌋ = 64|维度对~32 组|基数~${format(theta)}|位置范围~1,048,576`,
        `查询~B S N D|键~B S ${Gsym} D`,`旋转后查询~B S N D|旋转后键~B S ${Gsym} D`,
        [[tx`\omega_j=${theta}^{-2j/64},\quad 0\le j<32`,'每组维度使用不同频率。'],[tx`\tilde q_t=[R(t)q_{t,:64};\,q_{t,64:}]`,'键以相同方式变换。']],
        [impl(302,314,'位置旋转','q_r, q_pass = split(q, [64,128])\nk_r, k_pass = split(k, [64,128])\nq, k = rotate_and_concat(q_r,k_r,q_pass,k_pass)'),
         impl(475,490,'旋转频率',`omega = ${theta} ** (-arange(0,64,2)/64)`)]);
      def('vscale','值向量缩放','Value Scaling','teal','sliders',
        `本规格的注意力在缓存更新前把值向量乘 ${alpha}。这个常数独立于 QK 点积的缩放因子。`,
        `V 缩放~${alpha}|每头宽度~128|QK 缩放~1 / √192`,
        `原始值~B S ${Gsym} Dᵥ`,`缩放值~B S ${Gsym} Dᵥ`,
        [tx`\widetilde V=${alpha}V`,'线性缩放直接影响聚合结果的幅度。'],
        impl(302,304,'值缩放',`v = ${alpha} * v`));
      def('cache','键值缓存','KV Cache','teal','cache',
        `本层缓存的是 ${g} 个 KV 头的旋转后键和缩放后值。${sw?'窗口限制计算中可见的历史，实际保留多少缓存取决于后端。':'全局层在因果约束下使用完整前缀。'}`,
        `KV 头~${g}|每位置元素~${format(g*320)}|BF16 每位置~${format(g*640)} 字节|读取范围~${kvScope}`,
        `新键~B S ${Gsym} D|新值~B S ${Gsym} Dᵥ`,`键缓存~B T ${Gsym} D|值缓存~B T ${Gsym} Dᵥ`,
        [tx`m_{\rm BF16}=2\cdot${g}(192+128)=${g*640}\ \mathrm{bytes}`,'按一个批元素的一层、一个位置估算，未计对齐、分页和元数据。'],
        impl(312,315,'KV Cache','k,v = cache.update(rotated_key, scaled_value, layer_id)'),[],{sources:[switchTo]});
      def('kernel',sw?'滑窗分组注意力':'全局分组注意力',sw?'SWA + Sink':'Global GQA',sw?'teal':'blue','graph',
        `每 ${N/g} 个查询头对应一组 KV。当前位置读取${kvScope}，${sw?'各头还可把一部分概率留给空槽。':'并对所有可见值做加权求和。'}`,
        `Q / KV 头~${N} / ${g}|共享比~${N/g} : 1|QK 维度~192|V 维度~128|空槽~${sw?'每头一个':'关闭'}`,
        `查询~B S N D|键~B T ${Gsym} D|值~B T ${Gsym} Dᵥ`,'每头结果~B S N Dᵥ',
        [[jt,'可见位置集合同时约束查询键点积和归一化。'],normScore],
        probCode,sink,{open:'scores',sources:[switchTo]});
      def('oproj','注意力输出投影','Output Projection','blue','output',
        '将所有查询头得到的值按通道拼接，再映射回残差流。输出投影保留 BF16 精度。',
        `拼接~${N} × 128|总输入宽度~${format(oWidth)}|输出宽度~${format(H)}|精度~BF16`,
        '每头结果~B S N Dᵥ',OUT,[tx`Y=[O_1;\ldots;O_N]W_o^\top`,'拼接沿通道轴完成，每个位置独立投影。'],
        impl(346,356,'合并多头',`y = o_proj(heads.reshape(batch,seq,${oWidth}))`),[wa('o_proj.weight')]);
      def('group','分组复用','Grouped Queries','blue','layers',
        '逻辑上把每组键、值分配给多个查询头。优化实现可以直接按头索引读取，无需物化一整份重复的 KV。',
        `查询头数~${N}|KV 头数~${g}|每组查询~${N/g} 头`,
        `键~B T ${Gsym} D|值~B T ${Gsym} Dᵥ`,'展开键~B T N D|展开值~B T N Dᵥ',
        [tx`g(h)=\left\lfloor h/${N/g}\right\rfloor`,'h 从 0 开始，相邻查询头共享同一组 KV。'],
        impl(63,84,'repeat_kv',`group_id = head_id // ${N/g}\nkey = K[:, :, group_id]\nvalue = V[:, :, group_id]`));
      def('dot','缩放点积','Scaled Dot Product','blue','grid',
        '查询与同组的键做点积，头宽确定分数的缩放系数。值向量的 128 维不参与此点积。',
        '内积长度~192|缩放~1 / √192|目标~查询与键的相似度',
        '查询~B S N D|分组键~B T N D','逻辑分数~B N S T',
        [tx`s_{thj}=\tilde q_{th}^{\top}\tilde k_{j,g(h)}/\sqrt{192}`,'图中标注逻辑分数形状，分块内核可以边算边归约。'],
        impl(82,87,'注意力分数','scores = q @ transpose_last2(keys) / sqrt(192)'));
      def('mask','因果可见范围',sw?'Sliding Causal Mask':'Full Causal Mask','teal','grid',
        sw?'索引从 0 开始。位置 200 只能读取 73 至 200，包括自身共 128 个位置。':'在全局模式下位置 200 可以读取 0 至 200，包括自身共 201 个位置。',
        `层类型~${l.mode}|范围~${kvScope}|未来位置~不可见`,
        '逻辑分数~B N S T','掩码后分数~B N S T',
        [jt,'将集合之外的分数视为负无穷，使对应概率为零。'],
        impl(1642,1658,'因果掩码',`valid = ${sw?'(j <= t) & (j > t-128)':'j <= t'}\nscores = where(valid, scores, -inf)`),[],{sources:[switchTo]});
      def('prob',sw?'空槽归一化':'归一化','Softmax'+(sw?' + Sink':''),'teal','wave',
        sw?'将每头独立的可学习分数追加到真实分数末尾，一起做 softmax 后移除最后一列。真实位置的概率和可以小于 1。':'全局层未开启空槽，在可见位置上做标准 softmax。参考实现使用 FP32 计算归一化概率。',
        `空槽数~${sw?N:0}|计算精度~FP32|真实概率和~${sw?'≤ 1':'1'}`,
        `掩码后分数~B N S T${sw?'|空槽分数~N':''}`,'真实位置权重~B N S T',
        normScore,probCode,sink);
      def('reduce','值向量聚合','Value Aggregation','teal','output',
        '对每个查询头，把真实位置的注意力概率乘到同组的值向量并求和，最后得到 128 维结果。',
        `值宽度~128|查询头~${N}|拼接后~${format(oWidth)}`,
        '概率~B N S T|缩放后的值~B T N Dᵥ','输出~B S N Dᵥ',
        [tx`O_{th}=\sum_{j\in\mathcal J_t}p_{thj}\widetilde v_{j,g(h)}`,'值向量使用缓存中已经缩放过的版本。'],
        impl(96,102,'聚合输出','out = matmul(p_real, scaled_values)\nreturn transpose_to_BSND(out)'));

      // Dense L0 and routed expert paths
      const projection=(p,routed)=>{
        const base=routed?wm(`experts.${expert}.${p}_proj`):`model.layers.0.mlp.${p}_proj`;
        return [base+'.weight',base+(routed?'.weight_scale':'.weight_scale_inv')];
      };
      def('dense','稠密前馈网络','Dense FFN','blue','chip',
        'L0 每个位置共用一套前馈网络。门控和上投影把宽度扩展到 16,384，激活后逐元素相乘并压回语言隐藏宽度。',
        `层号~L0|中间维度~16,384|权重~FP8 E4M3|激活~SiLU`,
        attnIn,OUT,ffnEq,ffnCode,['gate','up','down'].flatMap(p=>projection(p,false)),{open:'dense',openLayer:0});
      def('moe','混合专家','Sparse MoE','purple','graph',
        `每个位置从 ${E} 位专家中选 8 位。专家前馈宽度都是 2,048，所有入选分支的总中间宽度等于首层的 16,384。`,
        `路由~${E} 选 8|共享专家~无|单专家~2,048 维|激活比例~${(800/E).toFixed(2)}%`,
        attnIn,OUT,[routeEq,normalEq],gateCode,[route,corr],{open:'moe',openLayer:atMoE});
      def('gate','路由打分','Sigmoid Router','purple','chip',
        `把每个位置投影为 ${E} 个标量，分别用 sigmoid 转成正分数。检查点中路由矩阵为 BF16，官方参考实现会转为 FP32 打分。`,
        `矩阵~${E} × ${format(H)}|权重~BF16|参考计算~FP32|分组~1`,
        attnIn,'各专家分数~B S E',[tx`s_{te}=\sigma(w_e^\top x_t)`,'独立计算每位专家分数，暂不归一化。'],
        impl(152,157,'Sigmoid Router','score = sigmoid(linear(x.float(),router.float()))'),[route]);
      def('top','选择八位专家','Top-8 + Bias','purple','sliders',
        '为每位专家加上独立校正项，只在排序时使用。当前配置只有一个候选组，因此所有专家直接参与前八名竞争。',
        `候选数~${E}|入选数~8|策略~noaux_tc|偏置精度~FP32`,
        '原始分数~B S E|校正偏置~E','路由 ID~B S K|入选原始分数~B S K',routeEq,gateCode,[corr]);
      def('mix','路由权重归一化','Renormalize','purple','wave',
        '按入选 ID 取回原始 sigmoid 分数，除以八个入选分数之和。校正偏置不进入加权系数。',
        '权重数~8|数值稳定项~10⁻²⁰|额外缩放~1.0',
        '入选原始分数~B S K','组合系数~B S K',normalEq,
        impl(174,184,'组合系数','selected = gather(score, ids)\nw = selected / (selected.sum(-1,keepdim=True)+1e-20)'));
      def('dispatch','按专家分发','Token Dispatch','purple','graph',
        '将批与序列展平，按路由 ID 把位置发给各个专家。保留原始位置与入选名次，汇合时再找到对应的混合系数。',
        `专家总数~${E}|每个位置~8 路|空专家~跳过`,
        '待处理位置~B S H|路由 ID~B S K','指定专家输入~Nₑ H|位置与名次~Nₑ 2',
        [tx`I_e=\{(t,k)\mid\mathrm{id}_{tk}=e\},\quad\sum_e|I_e|=8BS`,'Nₑ 等于集合大小，取决于这批输入。'],
        impl(196,206,'按专家聚合','pos, rank = where(ids == expert_id)\nx_e = flat_input[pos]'));
      const packNote='路由矩阵以 MXFP4 存储，每字节打包两个 FP4 值。U8 的 weight_scale 沿输入方向每 32 个参数保留一个缩放量。';
      def('expert','路由专家','Routed Expert','purple','chip',
        `每位专家用自己的一套 SwiGLU 处理分给它的位置。可在 I/O 与权重中切换 0 到 ${E-1} 号专家，并查看实际保存它的分片。`,
        `当前专家~${expert}|前馈宽度~2,048|存储~MXFP4|每分片专家数~${data.regions}`,
        '分配到的输入~Nₑ H','专家输出~Nₑ H',ffnEq,ffnCode,['gate','up','down'].flatMap(p=>projection(p,true)),
        {open:'expert',expert:true,note:packNote});
      def('combine','专家加权汇合','Weighted Scatter','purple','plus',
        '用每个位置自己的八个归一化权重加权专家输出，再按原始位置累加。主干在此结果上添加残差。',
        `汇合路数~8|输出宽度~${format(H)}|共享分支~无`,
        '选中专家结果~B S K H|混合权重~B S K',OUT,
        [tx`y_t=\sum_{e\in\mathcal E_t}a_{te}\operatorname{FFN}_e(x_t)`,'每个专家仅贡献它所接收位置的输出。'],
        impl(201,210,'加权回写','for e in active_experts:\n    pos,rank = where(ids == e)\n    y.index_add_(0,pos,ffn[e](x[pos]) * w[pos,rank,None])'));
      const routed=view==='expert',W=routed?F:U,ts=routed?'Nₑ':'B S',mid=routed?'F':'U';
      const fextra=routed?{expert:true,note:packNote}:{note:'首层 FFN 保留 FP8 权重，每个 128 × 128 分块对应一个 FP32 逆缩放值。'};
      for(const [p,title,en,symbol] of [['gate','门控投影','Gate Projection','g'],['up','上投影','Up Projection','u'],['down','下投影','Down Projection','d']]){
        const down=p==='down',a=down?W:H,b=down?H:W;
        def(p+'proj',title,en,routed?'purple':'blue','chip',
          (down?'把逐位置乘积压回语言隐藏宽度。':p==='gate'?'这一支控制各中间通道的通过量。':'这一支提供线性响应，与激活后的门控相乘。')+
          (routed?`当前绑定第 ${expert} 号专家。`:'L0 的所有位置共享此矩阵。'),
          `输入宽度~${format(a)}|输出宽度~${format(b)}|存储~${routed?'MXFP4':'FP8'}|偏置~无`,
          `输入~${ts} ${down?mid:'H'}`,`输出~${ts} ${down?'H':mid}`,
          [tx`Y=XW_${symbol}^\top,\quad W_${symbol}\in\mathbb R^{${b}\times${a}}`,'公式按逻辑矩阵尺寸表示。'],
          impl(120,132,'MiMoV2MLP · '+p,`y = ${p}_proj(x)`),projection(p,routed),fextra);
      }
      def('silu','门控激活','SiLU','purple','wave',
        '门控投影与自身的 sigmoid 值相乘。这个非线性只作用于门控支路。',
        `激活函数~SiLU|通道宽度~${format(W)}`,`门控~${ts} ${mid}`,`激活~${ts} ${mid}`,
        [tx`\operatorname{SiLU}(a)=a/(1+e^{-a})`,'逐通道计算，保持张量形状。'],ffnCode);
      def('product','逐元素门控','SwiGLU','purple','grid',
        '同一位置的两条分支逐通道相乘，结果传给下投影。两个分支各自使用独立权重。',
        `中间宽度~${format(W)}|运算~逐元素相乘`,`门控激活~${ts} ${mid}|线性响应~${ts} ${mid}`,`中间特征~${ts} ${mid}`,
        [tx`z=\operatorname{SiLU}(g)\odot u`,'两路形状完全相同。'],ffnCode);
      def('finalnorm','最终归一化','Final RMSNorm','gold','wave',
        `主干 L${L-1} 输出使用独立 RMSNorm，对每个位置的特征重新缩放。`,
        `隐藏维度~${format(H)}|稳定项~${eps}|权重精度~BF16`,
        IN,OUT,nnEq,impl(1663,1680,'主干出口','hidden = model.norm(last_layer_output)'),['model.norm.weight']);
      def('lm','词表投影','LM Head','gold','output',
        `将指定位置映射到 ${format(V)} 个未归一化分数。输入词嵌入与输出层的形状相同，但权重各自独立。`,
        `输入维度~${format(H)}|词表大小~${format(V)}|词表分数~Logits`,
        '最终特征~B S H','输出分数~B Sₒ V',[tx`Z=X_{\rm keep}W_{\rm lm}^{\top}`,'logits_to_keep 为 1 时只保留最后一个位置。'],
        impl(1849,1851,'裁剪位置后投影','h = last_hidden[:, selected, :]\nlogits = lm_head(h)'),[lm]);
      def('sample','生成下一个词','Token Selection','gold','spark',
        '展示随仓库发布的贪心配置。模型卡另给出了采样建议，实际解码策略由调用方决定。',
        '默认 do_sample~false|模型卡建议~温度 1.0 · top-p 0.95|停止 ID~151643、151645、151672',
        '最后位置分数~B V','Next Token~B',
        [tx`y_{t+1}=\arg\max_j Z_{tj}`,'贪心策略直接取最大分数，不需要显式计算 softmax。'],
        {n:'生成配置示意',code:'next_id = argmax(logits[:, -1, :], -1)',url:refs.gen,label:'generation_config.json'},[],
        {links:[['生成配置',refs.gen],card]});

      // DFlash and checkpoint MTP are separate predictors.
      const d0={...draftLinks,note:'权重按 DFlash 第 0 层展示。独立草稿网络共 5 层，完整键名可在权重索引中检索。'};
      def('tap','五层特征','Target Feature Taps','pink','layers',
        `从目标模型的 ${tapString} 取隐藏状态，沿特征轴拼接后用一层无偏置线性映射压回 ${format(H)} 维。点击下方层号可跳回对应残差输出。`,
        `层号~${tapString}|拼接宽度~${format(H*5)}|目标宽度~${format(H)}|归一化~hidden_norm`,
        '五路主干特征~5 B Tₐ H','上下文~B Tₐ H',
        [tx`C=\mathcal N(W_c[h_{\ell_1};\cdots;h_{\ell_5}])`,'位置一一对齐。参考实现从 hidden_states 的第 ℓ+1 项读取第 ℓ 层特征。'],
        [ds(200,209,'特征采样',`ids = [${taps.join(',')}]\nctx = cat([hidden[i+1] for i in ids], dim=-1)`),ds(252,266,'上下文投影','ctx = hidden_norm(fc(ctx))')],
        ['fc.weight','hidden_norm.weight'],{...draftLinks,sources:tapDest});
      def('noise','草稿块输入','Seed + Masks','pink','token',
        '主模型先生成一个已知词，用它占据块首，剩余七个位置填入专用掩码 ID。草稿参考实现复用目标模型的词嵌入表。',
        `块长~8|掩码 ID~${d.dflash_config.mask_token_id}|掩码数~7`,
        '已知词~B 1','查询块~B Q H',
        [tx`X^{(0)}=E([y_0,m,m,m,m,m,m,m])`,'唯一确定的输入是本轮的锚点 y₀。'],
        ds(316,333,'构造草稿块','ids = [seed] + [151675] * 7\nx = target.embed_tokens(ids)'),[ent],draftLinks);
      def('draftblock','并行草稿网络','DFlash × 5','pink','layers',
        '五层稠密 Transformer 共享同一份目标上下文作为条件。每层只为 8 个草稿位置生成查询，键值覆盖上下文和草稿块。',
        `草稿层数~5|滑窗配置~1,024|查询 / KV~${N} / 8|块内可见性~非因果`,
        '上下文~B Tₐ H|查询块~B Q H','归一化特征~B Q H',
        [tx`X^{(j+1)}=D_j(X^{(j)},C),\quad j=0,\ldots,4`,'可以在同一轮同时求出七个未知位置的分数。'],
        ds(252,266,'DFlashDraftModel.forward','ctx = norm_ctx(fc(taps))\nfor block in blocks:\n    x = block(x,ctx)\nreturn norm(x)'),
        ['norm.weight'],{...draftLinks,open:'draftLayer'});
      def('dquery','草稿查询','Block Queries','pink','chip',
        '查询来自当前草稿块。先做输入归一化，再做查询投影，按 128 维的头分别归一化。',
        `查询头数~${N}|每头~128|位置数~8`,
        '草稿块~B Q H','查询~B Q N 128',
        [tx`Q=\mathcal N_q\big(W_q\mathcal N(X)\big)`,'主干查询的 192 维与这里的 128 维对应两套投影。'],
        ds(96,100,'DFlash 查询',`q = q_norm(heads(q_proj(norm(x)), ${N},128))`),
        [wd('input_layernorm.weight'),wd('self_attn.q_proj.weight'),wd('self_attn.q_norm.weight')],d0);
      def('dkv','上下文与草稿 KV','Context + Block KV','pink','cache',
        '上下文与当前草稿状态分别经过相同的 K、V 投影，沿序列维拼接。键做逐头归一化，值保留投影结果。',
        'KV 头~8|各头宽~128|合并轴~时间轴',
        '上下文~B Tₐ H|草稿块~B Q H','键~B (Tₐ+8) 8 128|值~B (Tₐ+8) 8 128',
        [tx`K=\mathcal N_k([CW_k^\top; XW_k^\top]),\quad V=[CW_v^\top; XW_v^\top]`,'C 表示已投影的上下文，X 为草稿块归一化后的状态。'],
        ds(101,112,'DFlash KV','k = k_norm(concat(k_proj(ctx),k_proj(x),dim=1))\nv = concat(v_proj(ctx),v_proj(x),dim=1)'),
        [wd('self_attn.k_proj.weight'),wd('self_attn.v_proj.weight'),wd('self_attn.k_norm.weight')],d0);
      def('dattention','草稿块注意力','Block Attention','pink','graph',
        '查询在 8 个位置上并行更新，K、V 同时提供已知前缀和块内信息。配置使用宽度 1,024 的滑窗，块内允许双向交互。',
        `头宽~128|窗口配置~1,024|缩放~1 / √128|块内因果掩码~关闭`,
        '查询~B Q N 128|键值~2 B (Tₐ+8) 8 128|残差~B Q H','注意力后状态~B Q H',
        [tx`Y=X+W_o\operatorname{Attn}(R(Q),R(K),V)`,'旋转使用草稿位置索引。公式只展示共有运算，具体窗口处理依赖所用注意力后端。'],
        ds(113,134,'DFlash 注意力','q,k = rotate(q,k,positions)\ny = x + out_proj(attend(q,k,v,window=1024,causal=False))'),
        [wd('self_attn.o_proj.weight')],{...d0,note:'草稿配置声明 sink，分片也有该权重。随仓库的 dflash.py 此处未显式把 sink 传给注意力函数，图中不假定已经生效。'});
      def('dff','草稿稠密前馈','Draft FFN','pink','chip',
        '草稿层使用稠密门控前馈，配合前置 RMSNorm 和残差。五次循环结束后再做一次输出归一化。',
        `中间宽度~16,384|输出宽度~${format(H)}|权重~BF16`,
        '注意力后状态~B Q H','草稿层输出~B Q H',
        [tx`X'=Y+\operatorname{SwiGLU\!-\!FFN}(\mathcal N(Y))`,'所有草稿位置共用本层的同一套权重。'],
        ds(165,184,'DFlash 残差','y = x + block_attn(input_norm(x), ctx)\nreturn y + mlp(post_attention_norm(y))'),
        [wd('post_attention_layernorm.weight'),...['gate','up','down'].map(k=>wd('mlp.'+k+'_proj.weight'))],d0);
      def('dlm','草稿候选','Draft Tokens','pink','bolt',
        '只取掩码对应的七个特征，复用主模型输出矩阵得到七行词表分数。官方示例为各位置选取得分最高的候选。',
        `候选数~7|共享词表~${format(V)}|输入位置~1–7`,
        '草稿特征~B Q H','候选分数~B 7 V|候选 ID~B 7',
        [tx`\widehat y_{1:7}=\arg\max_v(X_{1:7}W_{\rm lm}^{\top})_v`,'锚点 ID 已知，跳过位置 0。'],
        ds(317,333,'草稿采样','logits = target.lm_head(draft_hidden[:,1:])\ndraft_ids = argmax(logits,-1)'),
        [lm],draftLinks);
      def('verify','主模型核验','Prefix Verification','gold','output',
        '主模型并行计算锚点及七个候选位置的预测。参考实现从第一个候选开始逐个比较，一旦不匹配，忽略后续候选，取主模型给出的下一个词。',
        `主干~${L} 层|核验块~8 个位置|接受前缀~0–7 个候选`,
        '候选~B 7|目标模型分数~B Q V','接受数量~B|下一锚点~B 1',
        [tx`a=\sum_{j=1}^{7}\prod_{k=1}^{j}\mathbf 1[\widehat y_k=y_k]`,'y 是根据主模型分布得到的 ID。第一个不一致位置之后的各项乘积都为 0。'],
        ds(335,355,'连续前缀长度','target_ids = sample(target([seed] + drafts))\naccepted = cumprod(drafts == target_ids[:-1]).sum()\nnext_seed = target_ids[accepted]'),[],draftLinks);
      def('eh','特征拼接投影','MTP Input Fusion','pink','grid',
        '主检查点另附 model_mtp.safetensors，包含编号 0、1、2 的三组辅助预测参数。此视图沿 vLLM 参考后端的首组路径，和独立 DFlash 分开看。',
        `文件中层组~3|vLLM ${vrev.slice(0,7)}~仅第 0 组|拼接宽度~${format(2*H)}|输出宽度~${format(H)}`,
        '词嵌入~B S H|上游隐藏状态~B S H','预测分支输入~B S H',
        [tx`h=W_{eh}[\mathcal N_e(e);\mathcal N_h(x)]`,'嵌入和前序隐藏状态各自归一化后沿隐藏维拼接。'],
        [src('mtp',121,132,'vLLM · MTP 首层','x = eh_proj(concat(enorm(embedding), hnorm(hidden)))'),src('mtp',170,212,'参考后端的层选择','num_mtp_layers = 1\nindex = step % num_mtp_layers')],
        ['enorm.weight','hnorm.weight','eh_proj.weight'].map(wp),mtpLinks);
      def('matt','辅助滑窗注意力','MTP Attention','pink','graph',
        '参考后端用主模型的 SWA 配置建立预测层，沿用主干的键值头数、局部旋转基数和窗口。',
        `查询 / KV~${N} / 8|窗口~128|QK / V~192 / 128`,
        IN,OUT,[tx`r=h+\mathrm{SWA}(\mathcal N(h))`,'这里按主索引 MTP 首组参数示意。'],
        src('mtp',79,108,'vLLM · MTP SWA','r = h + sliding_attention(norm(h), window=128)'),
        [wp('input_layernorm.weight'),wp('self_attn.qkv_proj.weight'),wp('self_attn.attention_sink_bias'),wp('self_attn.o_proj.weight')],mtpLinks);
      def('mff','辅助前馈与输出','MTP FFN + Head','pink','output',
        '稠密前馈产生的增量与输入合并，再经最终归一化。上层将相应词表投影传给 logits 处理模块。',
        `中间宽度~16,384|词表~${format(V)}|前馈存储~FP8`,
        IN,'预测特征~B S H|分数~B S V',
        [tx`Z=\mathcal N_{\rm out}(r+\mathrm{FFN}(\mathcal N_f(r)))W_{\rm lm}^{\top}`,'图中展示可在参考实现核实的单组预测，不推断三组一定串行执行。'],
        [src('mtp',134,142,'vLLM · MTP 输出','out = final_norm(r + mlp(pre_mlp_norm(r)))'),src('mtp',214,220,'预测分数','z = logits_processor(lm_head, out)')],
        ['pre_mlp_layernorm.weight','mlp.gate_proj.weight','mlp.up_proj.weight','mlp.down_proj.weight','final_layernorm.weight'].map(wp),mtpLinks);
      if(layers[i].tap){
        result.kernel.sources=[...(result.kernel.sources||[]),['DFlash 取样','draft','tap',i]];
      }
      return result;

    }

    function makeGraph(view,i=1,mobile=false){
      const {node,n,tensor,mark,path,line,arc,branch,chain,finish,nodes,labels,edges,groups}=graphKit();
      const {sw,dense,g,mode}=layers[i],full=qWidth+g*320,delta=pro?'128 Q':'64 Q';
      const main=(id,x,y,w,h,title,sub,badge='')=>node(id,x,y,w,h,title,sub,'main',badge);
      const col=(steps,gap=32,w=274)=>chain(steps,340,gap,w);
      let height;
      if(view==='overview'){
        height=617;
        main('text',115,51,205,76,'文本输入','Token IDs');
        main('vision',340,51,210,76,'图像视频','MiMo ViT');
        main('audio',565,51,205,76,'音频输入','Audio RVQ');
        main('fuse',340,168,304,74,'多模态融合','Embedding Fusion');
        main('front',340,294,338,86,'稠密首层','Global + Dense','L0');
        main('decoder',340,427,338,88,'混合专家主干',(L-ga.length)+' SWA + '+(ga.length-1)+' GA','×'+(L-1));
        main('out',182,563,235,80,'输出头','LM Head');
        main('draft',498,563,244,80,'推测解码','DFlash','×5');
        arc(115,89,262,131);line(340,89,131);arc(565,89,418,131);
        line(340,205,251);line(340,337,383);
        mark(408,228,`[B, S, ${H}]`);mark(409,360,`[B, S, ${H}]`);
        arc(305,471,182,523);mark(233,497,'最终特征');
        path('M509 294 H563 Q575 294 575 306 V523','shared');
        path('M509 427 H575','shared');
        mark(575,495,'五层特征','blue');
        path('M299.5 563H376','draft');mark(337,546,'锚点','pink');
        if(mobile){
          for(const b of nodes){b.y*=1.35;b.h*=1.35}
          for(const m of labels)m.y*=1.35;
          for(const e of edges)e.t='scale(1 1.35)';
          height*=1.35;
        }
      }else if(view==='input'){
        height=485;
        for(const [x,id,source,dim,op,sub,dx] of [
          [116,'text','Token IDs','[B, S]','词表查找',`S × ${H}`,-80],
          [340,'vision','RGB 时空块','[P, 3, 2, 16, 16]','视觉编码',`P / 4 × ${H}`,0],
          [564,'audio','Mel 帧','[M, 128]','音频编码',`C × ${H}`,80]
        ]){
          tensor(x,59,source,dim,196);line(x,82,150);n(id,x,179,op,sub,198);
          if(dx)arc(x,208,340+dx,282);else line(x,208,282);
        }
        n('fuse',340,311,'按占位 ID 写入','图像 · 视频 · 音频',260);
        line(340,340,406);tensor(340,429,'主干输入',`[B, S, ${H}]`);
      }else if(view==='vision'){
        col([[null,'视觉时空块','[P, 3, 2, 16, 16]'],['patch','3D Patch Embed','1536 → 1280'],
          ['vorder','行序 / 列序','2 × 2 单元重排'],['visionSelf','Vision GQA','32 Q · 8 KV · 64 dim'],
          ['vff','视觉 SwiGLU','1280 → 4608 → 1280'],['vmerge','空间合并',`5120 → ${H}`],[null,'视觉嵌入',`[P / 4, ${H}]`]],36);
        groups.push([169,nodes[2].y-47,342,nodes[4].y-nodes[2].y+94,'MiMo ViT  ×28']);
      }else if(view==='visualAtt'){
        col([[null,'视觉特征','[P, 1280]'],['vqkv','QKV 投影','2048 + 512 + 512'],
          ['vrope','空间 RoPE','行 / 列坐标'],['vwindow','窗口掩码','24 SWA + 4 GA'],
          ['vprob','视觉注意力','32 Q · 8 KV · 64 dim'],['vo','输出投影','2048 → 1280'],[null,'视觉增量','[P, 1280]']],32,268);
        branch(474,nodes[1].y,563,nodes[4].y);mark(563,nodes[3].y,'V');
      }else if(view==='audio'){
        col([[null,'音频波形','24 kHz'],['mel','Mel 频谱','128 bins · 100 Hz'],['tokenizer','音频分词器','24 层 · 20 级 RVQ'],
          ['agroup','四帧分组','25 Hz → 6.25 Hz'],['aembed','20 路嵌入相加','[C, 4, 1024]'],
          ['audlocal','组内 Transformer','6 层 · 16 个注意力头'],['aproj','音频投影',`4096 → 16384 → ${H}`],[null,'音频位置',`[C, ${H}]`]],25);
      }else if(view==='codec'){
        col([[null,'Mel 频谱','[M, 128]'],['conv','Conv1D × 2','100 Hz → 50 Hz'],['acode','因果编码器','12 SWA + 12 GA'],
          ['apool','跳连与降采样','50 Hz → 25 Hz'],['rvq','残差向量量化','20 级码本'],[null,'音频码','[A, 20]']],44,276);
        branch(478,nodes[2].y,565,nodes[3].y);mark(565,(nodes[2].y+nodes[3].y)/2,'第 3 层');
      }else if(view==='layer'){
        col([[null,'输入残差',`[B, S, ${H}]`],['anorm','RMSNorm','Attention'],
          ['attention',sw?'滑窗注意力':'全局注意力',`${N} Q · ${g} KV · ${mode}`],
          ['attAdd','残差相加','Attention + X'],['ffnorm','RMSNorm','FFN'],
          dense?['dense','稠密前馈','SwiGLU · 16384']:['moe','混合专家',`${E} 选 8 · MXFP4`],
          ['ffAdd','残差相加','FFN + Residual'],[null,'层输出',`[B, S, ${H}]`]],24,274);
        path(`M213 ${nodes[0].y} H129 q-12 0 -12 12 V${nodes[3].y-12} q0 12 12 12 H203`,'skip');
        branch(477,nodes[3].y,563,nodes[6].y);
        mark(117,nodes[1].y+37,'输入残差');mark(563,nodes[4].y+43,'中间残差');
      }else if(view==='attention'){
        height=615;
        tensor(340,42,'RMSNorm',`[B, S, ${H}]`);line(340,65,102);
        n('packed',340,131,'融合 QKV',`${H} → ${full}`,260);
        arc(305,160,168,203);arc(375,160,512,203);
        n('rope',168,232,'Partial RoPE','64 / 192 dim',239);n('vscale',512,232,'值缩放',`× ${alpha}`,239);
        arc(168,261,381,314);line(512,261,314);
        n('cache',445,343,'KV Cache',`${g} × (192 + 128)`,246);
        line(168,261,387);arc(168,387,287,425);arc(445,372,393,425);
        mark(166,344,'Q');mark(303,288,'K');mark(512,288,'V');
        n('kernel',340,454,sw?'SWA + Sink':'全局 GQA',`${delta} · ${g} KV`,260);
        line(340,483,528);n('oproj',340,557,'输出投影',`${oWidth} → ${H}`,260);
      }else if(view==='project'){
        height=505;
        tensor(340,45,'FP8 · QKV',`[${full}, ${H}]`);line(340,68,114);
        n('packing',340,143,'分块加载',`${pro?8:4} chunks · 128 × 128`,280);
        tensor(340,245,'逻辑投影结果',`[B, S, ${full}]`,242);line(340,172,222);
        tensor(96,245,'输入',`[B, S, ${H}]`,162,true);path('M177 245H219','shared');
        for(const [x,id,head,width,off] of [[116,'q',N,192,-76],[340,'k',g,192,0],[564,'v',g,128,76]]){
          if(off)arc(340+off,268,x,320);else line(x,268,320);
          n(id,x,349,id.toUpperCase()+' 切片',`${head} × ${width} 维`,192);
          line(x,378,421);tensor(x,444,id.toUpperCase(),`[B, S, ${head}, ${width}]`,186);
        }
      }else if(view==='scores'){
        height=594;
        tensor(165,48,'旋转后查询',`[B, S, ${N}, 192]`);tensor(492,48,'KV Cache',`${g} 组`,220,true);
        line(492,71,108);n('group',492,137,'分组复用',`每组 ${N/g} 个查询头`,235);
        arc(165,71,285,220);arc(492,166,395,220);
        n('dot',340,249,'缩放点积','1 / √192',248);line(340,278,319);
        n('mask',340,348,'因果掩码',sw?'最近 128 个位置':'完整前缀',248);line(340,377,418);
        n('prob',340,447,sw?'Softmax + Sink':'Softmax',sw?'追加虚拟列':'可见位置归一化',248);line(340,476,517);
        n('reduce',340,546,'值聚合',`[B, S, ${N}, 128]`,248);
        path('M609.5 137H627Q639 137 639 149V534Q639 546 627 546H464','skip');mark(639,342,'V');
        if(sw){tensor(103,447,'空槽偏置',`[${N}]`,150,true);path('M178 447H216','shared')}
      }else if(view==='moe'){
        height=600;
        tensor(340,42,'前馈输入',`[B, S, ${H}]`);arc(306,65,181,110);
        n('gate',181,139,'Sigmoid Router',`${H} → ${E}`,238);
        line(181,168,213);n('top',181,242,'Top-8 Experts','score + bias',238);
        line(181,271,316);n('mix',181,345,'归一化','8 个原始分数',238);
        arc(374,65,499,213);n('dispatch',499,242,'按 ID 分发','Gather',238);path('M300 242H380','shared');
        line(499,271,316);n('expert',499,345,'路由专家','SwiGLU · 2048',238);
        arc(181,374,302,424);arc(499,374,378,424);
        n('combine',340,453,'加权汇合','Weighted Scatter',252);line(340,482,525);tensor(340,548,'专家输出',`[B, S, ${H}]`);
        mark(340,227,'ID','blue');mark(499,144,'输入');mark(180,399,'权重');
      }else if(view==='expert'||view==='dense'){
        height=574;
        const routed=view==='expert',width=routed?F:U,sz=routed?`[Nₑ, ${H}]`:`[B, S, ${H}]`;
        tensor(340,46,'FFN Input',sz);arc(306,69,172,130);arc(374,69,508,130);
        n('gateproj',172,159,'Gate Projection',`${H} → ${width}`);n('upproj',508,159,'Up Projection',`${H} → ${width}`);
        line(172,188,233);n('silu',172,262,'SiLU','g · sigmoid(g)');
        arc(172,291,306,332);line(508,188,291);arc(508,291,374,332);
        n('product',340,361,'逐元素相乘',`${width} 维`);line(340,390,427);
        n('downproj',340,456,'Down Projection',`${width} → ${H}`);line(340,485,515);
        tensor(340,538,'FFN Output',sz);
      }else if(view==='head'){
        col([[null,`L${L-1} Output`,`[B, S, ${H}]`],['finalnorm','RMSNorm','Final Norm'],['lm','LM Head',`${H} → ${V}`],
          ['sample','Token 选择','Greedy / Sampling'],[null,'Next Token','[B]']],50);
      }else if(view==='draft'){
        height=560;
        n('tap',174,60,'主干取样 · 5 层',taps.map(k=>'L'+k).join(' '),266);
        n('noise',506,60,'草稿块','1 seed + 7 masks',246);
        arc(174,89,300,160);arc(506,89,380,160);
        n('draftblock',340,189,'DFlash × 5','SWA · 1024',252);
        line(340,218,274);n('dlm',340,303,'共享 LM Head','7 个并行候选',252);
        line(340,332,388);n('verify',340,417,'主模型核验','最长匹配前缀',252);
        line(340,446,486);tensor(340,509,'本轮结果','已接受前缀 + 新锚点',236);
        path('M629 60H636Q648 60 648 72V405Q648 417 636 417H466','draft');
        mark(626,249,'锚点','pink');
      }else if(view==='draftLayer'){
        height=557;
        tensor(165,46,'上下文特征',`[B, Tₐ, ${H}]`,225,true);tensor(515,46,'草稿状态',`[B, 8, ${H}]`);
        line(165,69,155);line(515,69,155);
        n('dkv',165,184,'Context + KV','8 heads · 128 dim',248);n('dquery',515,184,'草稿查询',`${N} heads · 128 dim`,236);
        arc(483,69,219,155);
        arc(165,213,306,270);arc(515,213,374,270);
        n('dattention',340,299,'非因果块注意力','SWA + Residual',259);line(340,328,384);
        n('dff',340,413,'Dense FFN','16384 + Residual',259);
        line(340,442,480);tensor(340,503,'草稿层输出',`[B, 8, ${H}]`);
      }else if(view==='mtp'){
        height=542;
        tensor(169,44,'当前词嵌入',`[B, S, ${H}]`);tensor(511,44,'上游状态',`[B, S, ${H}]`,216,true);
        arc(169,67,302,125);arc(511,67,378,125);
        n('eh',340,154,'拼接与投影',`${2*H} → ${H}`,264);
        line(340,183,239);n('matt',340,268,'SWA + Residual','window 128',264);
        line(340,297,353);n('mff',340,382,'FFN + Output','Dense · RMSNorm · LM Head',290);
        line(340,411,462);tensor(340,485,'辅助预测分数',`[B, S, ${V}]`,230);
      }
      return finish(680,height);
    }

    const aliases={hidden_size:'H',num_hidden_layers:'L',vocab_size:'V',n_routed_experts:'E',
      intermediate_size:'U',moe_intermediate_size:'F',num_experts_per_tok:'K',num_attention_heads:'N',
      layernorm_epsilon:'ε',num_key_value_heads:'G',swa_num_key_value_heads:'Gₛ',head_dim:'D',
      v_head_dim:'Dᵥ',sliding_window:'W','vision_config.hidden_size':'I','vision_config.intermediate_size':'J',
      'audio_config.input_local_dim':'Dₐ','dflash.block_size':'Q'};
    registerModel({
      highlights:[['滑窗与全局','attention','kernel',1],['五层取样','draft','tap',1],['音频编码','audio','audlocal',1]],
      guide(view,i){
        const l=layers[i];
        if(view==='layer'||view==='attention'||view==='project'||view==='scores'){
          return layerGuide(view,[[0,'首层 GA'],[1,'SWA'],[ga[1],'GA'],[ga.at(-1),'末层 GA']],
            'L'+i+' · '+N+' 个查询头 / '+l.g+' 个 KV 头 · '+(l.sw?'最近 128 个位置':'完整因果前缀')+(l.tap?' · DFlash 取样层':'')+'。');
        }
      },
      series:'MiMo',released:'2026-09-22',
      id:name.toLowerCase(),name,logo:'mimo',
      summary:`${params} · ${L} 层混合注意力 · 全模态`,
      about:`主干、视觉、音频和辅助预测均以小米首发 ${name}-RL（${rev.slice(0,7)}）为准。已核对同规格 MOPD 与 RL 的 config.json 一致。分片映射与张量形状来自小米官方 ModelScope 的 RL 版本，索引覆盖 ${files.length} 份 safetensors，另附的 mask_embedding.pt 不在其中。`,
      links:[['技术报告',report,'report'],['推理源码',refs.model,'code'],['vLLM',refs.vllm,'github'],['Hugging Face',repo,'hf']],
      resources:[card,cfg,['小米发布说明','https://mimo.mi.com/docs/news'],['官方集合','https://huggingface.co/collections/XiaomiMiMo/mimo-v26'],
        ['ModelScope · RL 版','https://www.modelscope.cn/models/XiaomiMiMo/'+name+'-RL/files'],
        ['MOPD 配置对照',hf+'-MOPD/blob/main/config.json'],['视觉处理器',hub+'preprocessor_config.json'],
        ['音频分词器配置',refs.audio],['DFlash 配置',refs.dcfg],['DFlash 实现',refs.draft],['vLLM 首层 MTP',refs.mtp],...weights.indexes],
      metrics:[
        ['总参数',params,`小米官方模型卡的近似参数量。图谱按首发 ${name}-RL 检查点整理，同规格 MOPD 的主配置一致，分片采用 RL 版本。`],
        ['激活参数',active,'按模型卡的逐 token 口径。L0 为稠密前馈，其余各层的路由器选择 8 位专家。'],
        ['上下文长度','1M','最大位置数为 1,048,576。全局层可以读取完整因果历史，滑窗层只读取最近 128 个位置。'],
        ['主干层数',String(L),`包括 L0 的稠密首层和后续 ${L-1} 层混合专家。视觉、音频与草稿网络单独计数。`],
        ['路由专家',`${E} <i>选</i> 8`,'不另设共享专家。单专家的中间宽度为 2,048，门控偏置只参与排序。'],
        ['滑窗 / 全局',`${L-ga.length} <i>/</i> ${ga.length}`,`全局层为 ${ga.map(k=>'L'+k).join('、')}，其余为 128 位置滑窗。`]
      ],
      facts:[['公开版本',name+'-RL · '+rev.slice(0,7)],['语言隐藏宽度',fmt(H)],['滑窗 Q / KV',N+' / 8'],['全局 Q / KV',N+' / '+G],
        ['主干 QK / V','192 / 128'],['主干值缩放',String(alpha)],['视觉','28 层 · MiMo ViT'],['音频','24 层分词 + 6 层组内编码'],
        ['独立 DFlash','5 层 · 7 个候选'],['辅助 MTP 权重','3 组'],['索引项',fmt(data.mainTensors)+' 主索引 + 63 草稿 + 828 音频']],
      config:{...c,preprocessor:data.preprocessor,generation:data.generation,dflash:d,audio_tokenizer:data.audio_tokenizer},
      configLinks:[cfg,['音频配置',refs.audio],['DFlash 配置',refs.dcfg]],
      configClass:k=>k.startsWith('dflash.')?'DFlash':k.startsWith('quantization_config.')?'量化':
        k.includes('audio')?'音频':/^(vision|image|video|preprocessor|processor_config)/.test(k)?'视觉':k.startsWith('generation.')?'生成':'语言',
      configSymbol:k=>aliases[k]||'—',symbols,weights,expertCount:E,visionCount:28,
      codeLabel:'伪代码',codeHeading:'计算过程 · 伪代码',codeAction:'源码定位',codeVersion:rev.slice(0,7),
      codeNote:'伪代码说明张量关系。源码链接指向小米 RL 版、配置或 vLLM '+vrev.slice(0,7)+' 的相关实现。主干与 MOPD 版的配置一致，实际推理细节由后端决定。',
      layers,views,startNode,layerViews,validLayer,defaultLayer:1,entry:'layer',catalog,makeGraph,
      parents:{input:['overview','fuse'],vision:['input','vision'],visualAtt:['vision','visionSelf'],audio:['input','audio'],codec:['audio','tokenizer'],
        layer:i=>['overview',i===0?'front':'decoder'],attention:['layer','attention'],project:['attention','packed'],scores:['attention','kernel'],
        moe:['layer','moe'],expert:['moe','expert'],dense:['layer','dense'],head:['overview','out'],draft:['overview','draft'],
        draftLayer:['draft','draftblock'],mtp:['overview','draft']},
      headerTitle:(v,i)=>v==='layer'?i===0?'稠密首层':'混合专家层':views[v],
      pad:{overview:10,input:14,vision:255,visualAtt:145,audio:300,codec:140,layer:150,attention:25,project:15,
        scores:15,moe:48,expert:60,dense:60,head:303,draft:26,draftLayer:25,mtp:70},
      nav:[
        {label:'多模态输入',ic:'input',tone:'mint',view:'input',expanded:true,children:[
          {label:'文本嵌入',view:'input',node:'text'},{label:'视觉编码器',view:'vision',badge:'×28'},
          {label:'音频分词器',view:'codec',badge:'×24'},{label:'音频编码器',view:'audio',badge:'×6'},{label:'占位融合',view:'input',node:'fuse'}]},
        {label:'主干网络',ic:'layers',tone:'purple',view:'layer',badge:'×'+L,expanded:true,children:[
          {label:'稠密首层',view:'layer',layer:0,badge:'L0',range:[0,0]},
          {label:'混合专家层',view:'layer',layer:1,badge:`L1 – ${L-1}`,range:[1,L-1]}]},
        {label:'输出头',ic:'output',tone:'gold',view:'head'},
        {label:'推测解码',ic:'bolt',tone:'pink',view:'draft',badge:'DFlash',children:[
          {label:'跨层特征',view:'draft',node:'tap'},{label:'草稿层',view:'draftLayer',badge:'×5'},
          {label:'主模型核验',view:'draft',node:'verify'},{label:'辅助预测层',view:'mtp',badge:'MTP'}]},
        {section:'通用模块'},
        {label:'混合注意力',ic:'graph',tone:'teal',view:'attention',children:[
          {label:'全局注意力',view:'attention',layer:ga[1],modes:['GA'],badge:'GA'},{label:'滑窗注意力',view:'attention',layer:1,modes:['SWA'],badge:'SWA'},
          {label:'融合投影',view:'project',badge:'FP8'},{label:'分组查询',view:'scores',badge:'GQA'}]},
        {label:'稠密前馈',ic:'chip',tone:'blue',view:'dense',badge:'FFN'},
        {label:'混合专家',ic:'graph',tone:'purple',view:'moe',badge:'MoE',children:[
          {label:'路由选择',view:'moe',node:'top',badge:'Top-8'},{label:'路由专家',view:'expert',badge:'MXFP4'}]}
      ],
      scheduleDescription:'从 L0 开始编号。GA 读取完整因果前缀，SWA 读取最近 128 个位置。上标 D 标记 DFlash 的五个目标特征层。',
      scheduleHead:'逐层配置',scheduleColumns:['Q / KV 头','可见范围','前馈网络','DFlash'],
      scheduleNote:`${name} 的 ${L} 层由 hybrid_layer_pattern 和 moe_layer_freq 逐项还原。点击层号进入该层，按方括号切换前后层。`,
      bands:[{name:'全局注意力 + 稠密前馈 · L0',from:0,to:0},{name:`混合注意力 + MoE · L1 – L${L-1}`,from:1,to:L-1}],
      legend:'DFlash 特征',searchLayers:[1,0,ga[1],L-1]
    });

  }
  build('Flash',mimo26Data.Flash);
  build('Pro',mimo26Data.Pro);
})();
