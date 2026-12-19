"use strict";
(() => {
  const { config, tensors } = minimax31Data;
  const tc = config.text_config, draft = config.dspark;
  const hf = 'https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash';
  const rev = 'ce7f4df87d2e05262f5775f373dac4772f134041';
  const hub = hf + '/blob/' + rev + '/';
  const commit = '5f7b3c4f6110c5c0153b35e9f37316767eb62861';
  const root = 'https://github.com/vllm-project/vllm/blob/' + commit + '/vllm/';
  const vbase = root + 'models/minimax_m3/';
  const paper = 'https://arxiv.org/html/2606.13392v1';
  const recipe = 'https://recipes.vllm.ai/MiniMaxAI/MiniMax-M3.1-Flash';
  const msa = ['MSA 论文', paper + '#S3.SS1'];
  const cfg = ['模型配置', hub + 'config.json'];
  const dcfg = ['草稿配置', hub + 'dspark/config.json'];
  const card = ['模型卡', hub + 'README_zh.md'];
  const source = {
    sample:root+'v1/worker/gpu/sample/sampler.py',
    chain:root+'v1/worker/gpu/spec_decode/dspark/speculator.py',
    verify:root+'v1/worker/gpu/spec_decode/rejection_sampler_utils.py',
    model:vbase+'nvidia/model.py', norm:vbase+'nvidia/ops/norm_mxfp8.py',
    qk:vbase+'nvidia/ops/qkv_index_fused_epilogue.py', vis:vbase+'common/vision_tower.py',
    ds:vbase+'common/dspark.py', idx:vbase+'common/ops/index_topk.py',
    att:vbase+'common/ops/sparse_attn.py', indexer:vbase+'common/indexer.py',
    act:root+'model_executor/layers/activation.py',
    router:root+'model_executor/layers/fused_moe/router/fused_topk_bias_router.py',
    common:root+'model_executor/models/interfaces.py', spec:root+'config/speculative.py',
    heads:root+'model_executor/models/qwen3_dspark.py', ctx:root+'model_executor/models/qwen3_dflash.py',
    image:hub+'image_processor.py', video:hub+'video_processor.py', proc:hub+'processing_minimax.py',
    gen:hub+'generation_config.json', draft:hub+'dspark/config.json', config:hub+'config.json'
  };
  const at=(f,a,b)=>source[f]+'#L'+a+'-L'+b;
  const code=(f,a,b,name,body)=>({n:name,label:source[f].split('/').at(-1)+' · L'+a+'–'+b,url:at(f,a,b),code:body});

  // All 89,729 keys can be reconstructed from 99 shape templates and per-layer shard maps.
  // Keep the expanded list out of memory until a weight search is requested.
  const schema = name => name.replace(/\.layers\.\d+\./,'.layers.#.').replace(/\.experts\.\d+\./,'.experts.#.');
  const disk = name => tensors[schema(name)];
  const meta = name => {
    const row = disk(name);
    if (!row) return null;
    const [dtype,shape]=row;
    return [dtype,shape,shape.reduce((x,y)=>x*y,1)*({BF16:2,F32:4}[dtype]||1)];
  };
  const shard = name => {
    const layer=+(name.match(/\.layers\.(\d+)\./)?.[1]||0);
    const id=disk(name)[2][layer];
    return id===0?'dspark/model-dspark-00001.safetensors':'model-'+String(id).padStart(5,'0')+'-of-00048.safetensors';
  };
  const weights = {
    indexes:[['主模型索引',hub+'model.safetensors.index.json'],['DSpark 索引',hub+'dspark/model.safetensors.index.json']],
    files:[...Array.from({length:48},(_,i)=>'model-'+String(i+1).padStart(5,'0')+'-of-00048.safetensors'),'dspark/model-dspark-00001.safetensors'],
    fileLabel:(_,i)=>i===48?'49 · DSpark 草稿头':'主模型 '+(i+1)+' / 48',
    note:'路由专家的 U8 打包权重每字节存两个 NVFP4 值。索引含 48 个主模型分片及第 49 项 DSpark 分片。',
    placeholder:'搜索权重，如 index_q_proj 或 dspark',
    keys(){
      const result=[];
      for(const [key,[,,ids]] of Object.entries(tensors)){
        ids.forEach((s,i)=>{
          if(s==null)return;
          const name=key.replace('.layers.#.','.layers.'+i+'.');
          if(!name.includes('.experts.#.')) result.push(name);
          else for(let j=0;j<tc.num_local_experts;j++)result.push(name.replace('#',j));
        });
      }
      return result;
    },
    meta,shard,url:name=>hub+shard(name),indexUrl:hub+'model.safetensors.index.json'
  };
  function weight(key) {
    const [type,dims]=meta(key);
    if(key.endsWith('.weight_packed'))return {key,shape:[dims[0],2*dims[1]],dtype:'NVFP4'};
    return {key,shape:dims,dtype:type==='F8_E4M3'?'MXFP8':type};
  }
  const layers = tc.moe_layer_freq.map((m,id)=>{
    const tap=draft.dspark_target_layer_ids.includes(id);
    const mode=m?'MoE':'Dense';
    return {id,mode,color:m?'purple':'blue',note:'MSA · '+(m?'128 选 4 + 1 共享':'稠密 FFN · 12,288')+(tap?' · DSpark 取样':'')};
  });
  const symbols = {
    B:['B','批大小'],S:['S','本次输入长度，包含展开的视觉位置'],T:['T','包含历史缓存的总长度'],
    H:[6144,'主干隐藏维度'],L:[60,'主干层数'],V:[200064,'语言词表大小'],N:[64,'主查询头数'],
    G:[4,'KV 头数，也是索引查询头数'],D:[128,'主头和索引头的宽度'],R:[64,'参与语言 RoPE 的维度'],
    C:[128,'每个 MSA 逻辑块的 token 数'],M:['⌈T/128⌉','历史及当前序列的逻辑块数'],
    J:['≤16','各位置、各组选中的有效块数'],A:['≤2048','各位置、各组可见的选中位置数'],
    E:[128,'每层路由专家数'],K:[4,'每个 token 激活的路由专家数'],F:[3072,'单个专家中间宽度'],
    U:[12288,'稠密 FFN 中间宽度'],'Nₑ':['Nₑ','分给当前专家的 token 数'],
    P:['P','时空补齐后的视觉块总数'],Z:['P/4','合并后的视觉位置数'],I:[1280,'视觉隐藏维度'],
    W:[4096,'草稿层窗口上限'],Q:[7,'配置的草稿块长度'],r:[256,'Markov 低秩维度'],
    ε:['10⁻⁶','语言 Gemma RMSNorm 的稳定项']
  };
  const tx=String.raw;
  const views = {
    overview:'架构总览',input:'输入与嵌入',vision:'视觉编码器',layer:'Transformer 层',
    attention:'稀疏注意力',project:'五路投影',indexer:'分组选块',scores:'注意力聚合',
    denseFF:'稠密前馈网络',moe:'混合专家',routedFF:'路由专家',sharedFF:'共享专家',
    head:'输出头',draft:'DSpark',draftLayer:'草稿层'
  };
  const startNode = {
    overview:'decoder',input:'fuse',vision:'vatt',layer:'attention',attention:'index',project:'mainproj',
    indexer:'imax',scores:'dot',moe:'gate',routedFF:'gateproj',sharedFF:'gateproj',denseFF:'gateproj',
    head:'lm',draft:'draftblock',draftLayer:'draftatt'
  };
  const layerViews=['layer','attention','project','indexer','scores','moe','denseFF','sharedFF','routedFF'];
  const validLayer=(v,i)=>v==='denseFF'?i<3:['moe','sharedFF','routedFF'].includes(v)?i>=3:true;

  function catalog(layer=3,expert=0,vision=0,view='overview'){
    const mods={};
    const pairs=s=>s?s.split('|').map(p=>p.split('~')):[];
    function def(id,title,en,tone,ic,desc,rows,ins,outs,eqs,snips,w=[],extra={}){
      mods[id]={id,title,en,tone,ic,desc,rows:pairs(rows),ins:pairs(ins),outs:pairs(outs),eqs,snips,w,links:[cfg],...extra};
    }
    const dense=!tc.moe_layer_freq[layer];
    const atLayer=(i,s)=>weight('language_model.model.layers.'+i+'.'+s);
    const w=s=>atLayer(layer,s);
    const a=s=>w('self_attn.'+s+'.weight');
    const m=s=>atLayer(Math.max(layer,3),'block_sparse_moe.'+s);
    const d=s=>weight('language_model.model.dspark.'+s);
    const v=s=>weight('vision_tower.vision_model.'+s);
    const ve=s=>v('encoder.layers.'+vision+'.'+s);
    const vb=s=>[ve(s+'.weight'),ve(s+'.bias')];
    const mlp=s=>['linear_1.weight','linear_1.bias','linear_2.weight','linear_2.bias'].map(t=>weight(s+'.'+t));
    const emb=weight('language_model.model.embed_tokens.weight');
    const head=weight('language_model.lm_head.weight');
    const final=weight('language_model.model.norm.weight');
    const gate=m('gate.weight'),bias=m('e_score_correction_bias');
    const normEq=[tx`\mathcal N_w(x)=\frac{x\odot(1+w)}{\sqrt{\frac{1}{d}\sum_{j=1}^d x_j^2+10^{-6}}}`,'Gemma 式 RMSNorm 按最后一维计算均方根，再乘以 1 + w。语言残差流的 d 为 6144，每个注意力头的 d 为 128。'];
    const normCode=code('norm',66,77,'Gemma RMSNorm','rms = sqrt(mean(x**2, axis=-1) + 1e-6)\ny = (x / rms) * (1 + weight)');
    const normAtt=w('input_layernorm.weight'),normFF=w('post_attention_layernorm.weight');
    const inH='输入~B S H',outH='输出~B S H';
    const msaLinks={links:[msa,cfg]},dsLinks={links:[dcfg,['部署示例',recipe]]};
    const topEq=[tx`\mathcal E_t=\operatorname{Top4}(s_t+b)`,'逐 token 选出 4 个专家。偏置 b 只修正排序。'];
    const mixEq=[tx`p_{t,e}=\frac{2s_{t,e}}{\sum_{j\in\mathcal E_t}s_{t,j}}`,'用入选专家的原始 sigmoid 分数归一化，然后乘以 2。'];
    const swigluEq=[tx`z=g\odot\sigma(1.702g)\odot(u+1)`,'SwiGLU-OAI 对截断后的门控值 g 使用带系数的 sigmoid，上投影值 u 先加 1。'];
    const swigluCode=code('act',237,243,'SiluAndMulWithClamp','g = minimum(gate, 7)\nu = clip(up, -7, 7)\nz = (g * sigmoid(1.702 * g)) * (1 + u)');
    const layerCode=code('model',1389,1412,'MiniMaxM3DecoderLayer','r = x + attention(norm_attn(x))\nf = dense_ffn if layer_id < 3 else moe\ny = r + f(norm_ffn(r))');
    const layerEq=[tx`r_\ell=x_\ell+\mathrm{MSA}_\ell(\mathcal N_a(x_\ell))`,'注意力前做归一化，输出加回输入残差。'];
    const normNote='图中按数学顺序拆开残差加法与归一化。vLLM 可以在下一次归一化时合并执行前一步加法。';
    const mxa='MXFP8 的权重按输入维每 32 项共享一个 E8M0 缩放值，索引中以 U8 保存 weight_scale_inv。';
    const nva='weight_packed 每个 U8 保存两个 NVFP4 值，磁盘末维减半。每 16 项共享一个 E4M3 缩放值，另有全局缩放张量。';


    // Multimodal input and overview
    def('text','文本输入','Token Embedding','blue','token',
      '把分词器输出的整数 ID 映射到 6144 维向量。模型保留独立的输入嵌入表和输出词表投影。',
      '词表~200,064|隐藏维度~6,144|输入精度~BF16|权重共享~与 LM Head 独立',
      'Token ID~B S','文本向量~B S H',
      [[tx`X_{b,t}=W_{\rm emb}[i_{b,t},:]`,'每个 ID 读取嵌入表的一行。图像与视频占位区随后填入视觉向量。']],
      [code('model',1441,1449,'VocabParallelEmbedding','text = embedding_table[input_ids]')],[emb],{open:'input',openNode:'text',links:[cfg,card]});
    def('vision','图像与视频','Vision Transformer','mint','vision',
      '图像和视频共用 32 层视觉编码器。三维卷积把时空块变成向量，编码器提取特征，投影与合并模块将它们压缩到语言序列。',
      '视觉主干~32 层 · 16 头|隐藏宽度~1,280 → 6,144|时空块~2 × 14 × 14|空间合并~2 × 2',
      '视觉块~P 3 2 14 14','视觉向量~Z H',
      [[tx`Y=\mathrm{Merge}(\mathrm{Proj}(\mathrm{ViT}(X)))`,'先投影到语言宽度，再将每四个空间相邻的位置合并。']],
      [code('vis',675,691,'MiniMaxVLVisionModel','x = visual_encoder(patches, grid_thw)\ny = merge_2x2(projector(x))')],
      [v('embeddings.patch_embedding.weight'),...mlp('multi_modal_projector'),...mlp('patch_merge_mlp')],
      {open:'vision',links:[cfg,['预处理配置',hub+'preprocessor_config.json']],note:'以单张 672 × 672 图像为例，切出 48 × 48 个块，合并后占 576 个位置。实际数量随动态分辨率变化。'});
    def('fuse','多模态融合','Embedding Fusion','mint','input',
      '处理器先把视觉占位符展开到对应长度，再按序把视觉特征写入这些位置。后续 60 层直接处理同一串 6144 维向量。',
      '图片 ID~200025|视频 ID~200026|合并比例~4 个块 / 位置|输出宽度~6,144',
      '文本向量~B S H|视觉位置掩码~B S|视觉向量~Z H','主干输入~B S H',
      [[tx`X_i=\begin{cases}Y_{\pi(i)}&i\in\mathcal V\\ W_{\rm emb}[t_i]&i\notin\mathcal V\end{cases}`,'𝒱 表示展开后的视觉位置，π 把每个占位位置映射到对应的视觉特征。']],
      [code('proc',189,232,'MiniMaxVLProcessor','for grid in visual_grids:\n    expand_placeholder(product(grid) // 4)'),
       code('common',536,571,'embed_input_ids','x = text_embedding(ids)\nx[visual_positions] = visual_embeddings')],[],{open:'input',links:[cfg,['处理器',source.proc]]});
    const denseLayer=Math.min(layer,2),expertLayer=Math.max(layer,3);
    const sampleAttention=i=>['input_layernorm.weight','self_attn.q_proj.weight','self_attn.index_q_proj.weight','post_attention_layernorm.weight'].map(k=>atLayer(i,k));
    def('encoder','稠密前馈层','MSA + Dense FFN','blue','layers',
      '前 3 层使用稀疏注意力和稠密前馈网络。每个 token 都经过同一套 12288 维前馈投影。M3.1 Flash 已把早期层也改成分组选块。',
      '层号~L0 – L2|注意力~MSA · 16 × 128|中间宽度~12,288|激活~SwiGLU-OAI',
      inH,'L3 输入~B S H',
      [layerEq,[tx`x_{\ell+1}=r_\ell+\mathrm{FFN}_\ell(\mathcal N_f(r_\ell))`,'ℓ = 0、1、2。三个层的前馈权重各自独立。']],
      [code('model',1268,1335,'MiniMaxM3DecoderLayer','attention = SparseAttention()\nffn = DenseMLP(width=12288)'),layerCode],
      [...sampleAttention(denseLayer),atLayer(denseLayer,'mlp.gate_proj.weight')],{open:'layer',openLayer:denseLayer,range:[0,2],links:[card,cfg],note:'展示 L'+denseLayer+' 的代表权重。展开后可分别查看各层的所有投影。'});
    def('decoder','混合专家层','MSA + MoE','purple','layers',
      '从 L3 开始，注意力仍按 4 个组各自选择历史块，前馈计算改为混合专家。每个 token 激活 4 个路由专家，同时经过 1 个共享专家。',
      '层号~L3 – L59|查询头 / KV 头~64 / 4|选块上限~每组 16 × 128|专家配置~128 选 4 + 1 共享|单专家宽度~3,072',
      inH,'输出残差~B S H',
      [layerEq,[tx`x_{\ell+1}=r_\ell+\mathrm{MoE}_\ell(\mathcal N_f(r_\ell))`,'57 层都采用相同的模块顺序，每层独立计算路由和注意力索引。']],
      [code('model',1268,1335,'MiniMaxM3DecoderLayer','attention = SparseAttention()\nffn = MoE(experts=128, top_k=4, shared=1)'),layerCode],
      [...sampleAttention(expertLayer),gate,bias],{open:'layer',openLayer:expertLayer,range:[3,59],links:[cfg,msa],note:'展示 L'+expertLayer+' 的代表权重。五处主干残差还会为可选的 DSpark 草稿模型提供上下文。'});
    def('out','输出头','Language Modeling Head','gold','output',
      '主干最后一次残差相加后执行 Gemma RMSNorm。独立的语言头将选定位置的隐藏向量转为词表分数，采样器据此产生后续 token。',
      '输入宽度~6,144|词表大小~200,064|精度~BF16|归一化~Gemma RMSNorm',
      '末层残差~B S H','下一位置分数~B V',
      [[tx`z=\mathcal N_f(x_{60,\,-1}) W_{\rm lm}^{\mathsf T}`,'这里只展示各序列最后一个有效位置。验证多枚草稿时，可以一次投影多个位置。']],
      [code('model',1633,1658,'MiniMaxM3Model','x = norm(residual + branch)'),
       code('model',1773,1777,'compute_logits','logits = selected_hidden @ lm_head.T')],[final,head],{open:'head'});
    def('draft','推测解码','DSpark','pink','bolt',
      '可选的 5 层草稿模型读取主干 5 处特征，一次预测一个长度为 7 的候选块。Markov 头利用前一枚 token 修正分数，最终由主模型验证。',
      '草稿层数~5|草稿长度~7|滑动窗口~4,096|Markov 秩~256|特征层~3 / 17 / 31 / 45 / 59',
      '主干特征~B S 5 H|种子 ID~B','候选 ID~B Q|置信度~B Q',
      [[tx`C=W_c[x_3;x_{17};x_{31};x_{45};x_{59}]`,'按配置给出的五个层号拼接特征，再投影回 6144 维。此处使用列向量记号。'],
       [tx`(\hat y,c)=\mathrm{DSpark}(C,y_0)`,'候选长度是配置上限。实际接受数取决于目标模型验证。']],
      [code('draft',237,273,'DSpark 配置','layer_ids = [3, 17, 31, 45, 59]\nblock_size = 7\nmask_id = 200058'),
       code('ds',308,326,'MiniMaxM3DSparkModel','hidden = run_draft_layers(context, queries)\nreturn draft_heads(hidden)')],
      [d('fc.weight'),d('hidden_norm.weight'),d('final_norm.weight')],{open:'draft',...dsLinks,note:'DSpark 单独保存在 dspark/ 下，复用主模型的词嵌入和 LM Head。'});

    // Visual tower
    const vlinks={links:[cfg,['视觉实现',source.vis]]};
    def('patch','时空块嵌入','3D Patch Embedding','mint','grid',
      '图像补齐时间轴至两帧。视频每两帧一组，奇数帧时重复末帧。将连续两帧同一空间位置的 14 × 14 色块投影到 1280 维，再做 LayerNorm。',
      '输入通道~RGB · 3|卷积核与步长~2 × 14 × 14|卷积权重~FP32|归一化 ε~10⁻⁵',
      '视觉块~P 3 2 14 14','视觉序列~P I',
      [[tx`x_p=\mathrm{LN}(W_{\rm patch}\operatorname{vec}(p))`,'每个卷积核覆盖 3 × 2 × 14 × 14 = 1176 个值，卷积不带偏置。']],
      [code('image',162,194,'ImageProcessor','frames = pad_last_frame(image, multiple=2)\npatches = tile(frames, (2,14,14))'),
       code('video',165,190,'VideoProcessor','frames = pad_last_frame(video, multiple=2)'),
       code('vis',57,78,'MiniMaxVLPatchEmbed','h = conv3d(patches.float(), stride=(2,14,14))')],
      [v('embeddings.patch_embedding.weight'),v('pre_layrnorm.weight'),v('pre_layrnorm.bias')],vlinks);
    def('vatt','视觉自注意力','3D RoPE Attention','mint','vision',
      '先做 LayerNorm。每头 80 维中的 78 维按时间、高、宽均分成三组旋转。视觉注意力在各分段内双向计算，随后做输出投影与残差连接。',
      '视觉层~V'+vision+' / V0 – V31|头数 × 头宽~16 × 80|旋转维度~26 + 26 + 26|RoPE 基数~10,000|时间网格上限~4 / 分段',
      '视觉序列~P I','残差输出~P I',
      [[tx`\tilde q=R_t^{26}\oplus R_h^{26}\oplus R_w^{26}\oplus I_2\;(q)`,'三组独立编码时空位置，最后 2 维保持不变。K 执行同样的旋转。'],
       [tx`A=\operatorname{softmax}\left(\frac{\tilde Q\tilde K^{\mathsf T}}{\sqrt{80}}\right)V`,'各头拼接并线性映射，再与原视觉序列相加。']],
      [code('vis',332,355,'VisionTransformer','axis_dim = 2 * (80 // 6)\nrotary_dims = [axis_dim] * 3'),
       code('vis',145,185,'MiniMaxVLAttention','q, k, v = qkv(layer_norm(x))\nq, k = rope_3d(q, k, grid_thw)\ny = x + project(attend(q, k, v))')],
      [...vb('layer_norm1'),...['q_proj','k_proj','v_proj','out_proj'].flatMap(p=>vb('self_attn.'+p))],{...vlinks,vision:true});
    def('vffn','视觉前馈网络','ViT MLP','mint','chip',
      '在第二个 LayerNorm 之后，把各视觉位置的特征独立拓宽四倍，用 GELU 激活并映射回 1280 维。',
      '视觉层~V'+vision+' / V0 – V31|维度~1,280 → 5,120 → 1,280|激活~GELU|残差~逐位置相加',
      '注意力残差~P I','视觉层输出~P I',
      [[tx`y=x+f_2(\operatorname{GELU}(f_1(\mathrm{LN}(x))))`,'两次线性变换 f 都包含偏置，位置数量保持不变。']],
      [code('vis',235,248,'MiniMaxVLEncoderLayer','z = gelu(fc1(layer_norm2(x)))\ny = x + fc2(z)')],
      [...vb('layer_norm2'),...vb('mlp.fc1'),...vb('mlp.fc2')],{...vlinks,vision:true});
    def('vproj','视觉投影','Multimodal Projector','mint','input',
      '视觉编码器末层的特征经过两层带偏置的线性映射，变成语言主干使用的宽度。此处仍然保留每个视觉块。',
      '输入宽度~1,280|中间宽度~6,144|输出宽度~6,144|激活~GELU',
      '视觉特征~P I','投影特征~P H',
      [[tx`z_p=f_2(\operatorname{GELU}(f_1(x_p)))`,'f₁ 增加通道宽度，f₂ 在语言宽度上混合信息。']],
      [code('vis',530,568,'MiniMaxVLMultiModalProjector','z = linear2(gelu(linear1(features)))')],mlp('multi_modal_projector'),vlinks);
    def('vmerge','空间合并','Patch Merger','mint','grid',
      '将 2 × 2 邻域的四个特征按预处理顺序拼接为 24576 维，再用两层线性映射压缩到单个语言位置。',
      '空间邻域~2 × 2|拼接宽度~24,576|输出宽度~6,144|位置数~P / 4',
      '投影特征~P H','视觉向量~Z H',
      [[tx`y_j=f_2(\operatorname{GELU}(f_1([z_{4j};\dots;z_{4j+3}])))`,'预处理已将同一邻域排在一起，因此可直接调整张量形状。']],
      [code('vis',605,611,'MiniMaxVLPatchMerger','groups = reshape(z, (-1, 4 * 6144))\ny = linear2(gelu(linear1(groups)))')],mlp('patch_merge_mlp'),vlinks);


    // Decoder residual flow
    def('anorm','注意力前归一化','Gemma RMSNorm','blue','wave',
      '在主分支上按隐藏维度归一化。输入残差另行保留，供注意力输出相加。',
      '宽度~6,144|数值稳定项 ε~10⁻⁶|乘数~1 + w',
      inH,'归一化结果~B S H',[normEq],[normCode],[normAtt],{note:normNote});
    def('addatt','注意力残差','Residual Add','blue','plus',
      '把注意力输出与本层输入逐元素相加。结果一路送入前馈前归一化，一路作为第二次残差的基底。',
      '运算~逐元素相加|宽度~6,144','本层输入~B S H|注意力输出~B S H','中间残差~B S H',
      [layerEq],[code('model',1391,1404,'post_attention_layernorm','r = residual + attention_output\nnormalized = ffn_norm(r)')],[],{note:normNote});
    def('ffnorm','前馈前归一化','Post-Attention Norm','blue','wave',
      '在相加后的残差上应用独立的 Gemma RMSNorm。归一化结果进入本层的'+(dense?'稠密前馈网络。':'路由器、路由专家与共享专家。'),
      '当前层~L'+layer+' · '+layers[layer].mode+'|归一化宽度~6,144|数值稳定项 ε~10⁻⁶',
      '中间残差~B S H','前馈输入~B S H',[normEq],[normCode],[normFF]);
    def('addff','前馈残差','FFN Residual','blue','plus',
      '前馈输出加回注意力后的残差，形成下一层输入。最后一层之后接最终归一化。',
      '当前层~L'+layer+'|去向~'+(layer===59?'最终归一化':'L'+(layer+1))+'|宽度~6,144',
      '中间残差~B S H|前馈输出~B S H','层输出~B S H',
      [[tx`x_{\ell+1}=r_\ell+f_\ell(\mathcal N_f(r_\ell))`,'f 表示当前层的前馈子层，输出与残差形状相同。']],
      [layerCode,code('model',1602,1614,'MiniMaxM3Model','for layer in layers:\n    h, r = layer.forward_input_norm(h, r)\n    h, r = layer.forward_after_input_norm(pos, h, r)')],[],{note:normNote});
    const mainWeights=['q_proj','k_proj','v_proj'].map(a);
    const indexWeights=['index_q_proj','index_k_proj'].map(a);
    const qkNorm=['q_norm','k_norm','index_q_norm','index_k_norm'].map(a);
    const fused=code('model',1155,1189,'MiniMaxM3SparseAttention','packed = project(x)\nq, k, v, iq, ik = split(packed,\n    [8192, 512, 512, 512, 128])');
    const maskEq=[tx`\mathcal B_t=\{0,\ldots,\lfloor t/128\rfloor\}`,'位置与块从 0 编号。当前块可以只填入一部分位置。'];
    const pickEq=[tx`\mathcal I_{tg}=\{b_t\}\cup\operatorname{Top15}_{b<b_t}s_{tgb}`,'当前块 bₜ = ⌊t/128⌋ 占用一个名额，余下至多选 15 个历史块。首块没有额外保留名额。'];
    const poolEq=[tx`s_{tgb}=\max_{\substack{\lfloor j/128\rfloor=b\\ j\le t}}\langle q^I_{tg},k^I_j\rangle`,'每个查询位置和每个 GQA 组单独取最大值。先排除未来位置，再做最大池化。'];
    const localCode=code('idx',248,268,'_topk_index_kernel','current = t // 128\nscores[current] = inf\nchosen = topk(scores[:current+1], k=min(current+1, 16))');
    const scoreCode=code('idx',155,176,'_index_block_score_kernel','for b in visible_blocks(t):\n    scores = iq[t,g] @ index_k[b].T\n    scores[positions[b] > t] = -inf\n    block_score[b] = max(scores)');
    const groupEq=[tx`g(h)=\lfloor h/16\rfloor`,'每组 16 个主查询头共用一套 K、V 和一份选块结果。不同查询头独立计算注意力概率。'];
    const attnEq=[tx`o_{th}=\sum_{j\in\mathcal A_{tg}}p_{thj}v_{jg}`,'𝒜 是该组所选块内所有因果可见的位置。主分支使用自己的 K、V 计算注意力。'];
    const gatherCode=code('att',148,165,'_gqa_sparse_fwd_kernel','for b in selected_blocks[t,g]:\n    page = block_table[b]\n    k, v = read_kv(page, g)');
    const aggregateCode=code('att',178,212,'_gqa_sparse_fwd_kernel','logits = q @ k.T / sqrt(128)\nlogits[future] = -inf\nout = softmax(logits) @ v');
    def('attention','稀疏注意力','MiniMax Sparse Attention','blue','graph',
      '60 层都用 MSA。轻量索引分支为每个查询和每个 GQA 组挑出相关块，主分支只在选中位置上计算精确的因果注意力。',
      '当前层~L'+layer+' · MSA|主分支~64 Q · 4 KV|索引分支~4 Q · 1 K|块大小~128 tokens|每组上限~16 块 · 2,048 个位置',
      '归一化输入~B S H|历史 K / V（各）~B T G D|索引 K~B T 1 D','注意力输出~B S H',
      [poolEq,pickEq,attnEq],[fused,scoreCode,aggregateCode],[...mainWeights,...indexWeights,a('o_proj')],
      {open:'attention',...msaLinks,note:'16 块是每个组的预算。不同组可以关注不同上下文。有效历史不足 16 块时，会选中全部可见块。'});
    def('packed','五路融合投影','Fused QKV + Index QK','blue','chip',
      '把 5 个独立的权重沿输出轴拼接，一个矩阵乘法同时得到主 Q、K、V 和索引 Q、K。图中列出合并并行分片后的全局维度。',
      '输入宽度~6,144|主分支~8,192 + 512 + 512|索引分支~512 + 128|总宽度~9,856|权重量化~MXFP8',
      inH,'主 Q~B S N D|主 K / V（各）~B S G D|索引 Q~B S G D|索引 K~B S 1 D',
      [[tx`[Q,K,V,Q^I,K^I]=XW_{\mathrm{fused}}^{\mathsf T}`,'五路结果只在投影时合并。后续的主分支和索引分支各有独立的 Q/K 归一化。']],
      [fused],[...mainWeights,...indexWeights],{open:'project',...msaLinks,note:mxa});
    def('mainproj','主分支投影','Grouped Query Projection','blue','input',
      '主分支直接从相同输入生成 64 个查询头，4 个键头和 4 个值头。每个头宽 128。',
      'Q 输出~8,192|K / V 输出~各 512|分组~16 个 Q / KV 组',
      inH,'Q~B S N D|K / V（各）~B S G D',
      [[tx`Q=XW_q^\top,\quad K=XW_k^\top,\quad V=XW_v^\top`,'对投影结果分头，K 与 V 使用不同权重。'],groupEq],[fused],mainWeights,{...msaLinks,note:mxa});
    def('iproj','索引分支投影','Indexer Projection','gold','input',
      '4 个索引查询头分别对应 4 个 GQA 组。它们共享同一个索引键头。这个分支只负责寻找位置，因此没有自己的 V 和输出投影。',
      '索引查询头~4 × 128|索引键头~1 × 128|索引值分支~关闭',
      inH,'索引 Q~B S G D|索引 K~B S 1 D',
      [[tx`Q^I=XW_{iq}^\top,\quad K^I=XW_{ik}^\top`,'索引 K 沿 4 个组广播，主分支仍保留独立的 4 组 K/V。']],
      [fused],indexWeights,{...msaLinks,note:mxa});
    for(const isIndex of [false,true]){
      const tone=isIndex?'gold':'blue',label=isIndex?'索引':'主分支';
      const dims=isIndex?'索引 Q~B S G D|索引 K~B S 1 D':'主 Q~B S N D|主 K~B S G D';
      def(isIndex?'inorm':'qnorm',label+' QK 归一化','Per-Head QK Norm',tone,'wave',
        '逐头归一化 Q 和 K，各自使用一套 128 维缩放参数。头与头之间不混合，归一化只沿最后一维进行。',
        '每头维度~128|缩放参数~Q、K 各 128|稳定项~10⁻⁶',dims,dims,
        [normEq],[code('qk',48,67,'_rms_norm','q = gemma_norm(q, q_scale, axis=-1)\nk = gemma_norm(k, k_scale, axis=-1)')],
        qkNorm.slice(isIndex?2:0,isIndex?4:2),msaLinks);
      def(isIndex?'irope':'qrope',label+'旋转编码','Partial NeoX RoPE',tone,'wave',
        '将每个头的前 64 维按 NeoX 方式配对旋转。余下 64 维保留原值。两路 Q、K 使用相同的位置角，V 不旋转。',
        '旋转维度~64 / 128|旋转对数~32|RoPE 基数~10,000,000',
        dims+'|位置 ID~B S',dims,
        [[tx`\theta_{t,j}=t\cdot (10^7)^{-2j/64}`,'j 取 0 至 31。'],
         [tx`\binom{x'_j}{x'_{j+32}}=\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}\binom{x_j}{x_{j+32}}`,'第 j 维与第 j + 32 维形成一个旋转平面。']],
        [code('qk',70,78,'_rope64','a, b = x[:32], x[32:64]\ny = concat(a*c - b*s, b*c + a*s, x[64:])')],[],msaLinks);
    }
    def('kv','主键值缓存','Main KV Cache','blue','cache',
      '各层写入旋转后的主 K 和未旋转的 V。缓存保留完整可见历史，选块仅减少本次主注意力需要访问的位置。',
      '每个位置~4 × 128 × 2|写入~K、V 各一份|缓存格式~由推理后端决定',
      '新 K / V（各）~B S G D','缓存 K / V（各）~B T G D',
      [[tx`K[p_t,g]\gets k_{tg},\quad V[p_t,g]\gets v_{tg}`,'pₜ 为逻辑位置 t 映射到的物理缓存槽位。']],
      [code('model',1177,1200,'QK Norm + RoPE + KV Insert','main_cache[slot] = (rotated_k, v)\nindex_cache[index_slot] = rotated_index_k')],[],msaLinks);
    def('ikv','索引键缓存','Index K Cache','gold','cache',
      '索引分支为每个位置保存一个旋转后的 128 维键。这个键供同层的 4 个索引查询头共同打分。',
      '每个位置~1 × 128|缓存内容~仅 Index K|访问范围~完整因果历史',
      '新索引 K~B S 1 D','索引 K 缓存~B T 1 D',
      [[tx`K^I[p_t]\gets R_t(\mathcal N(k_t^I))`,'只需要存键，打分和选块都不读取索引分支的值向量。']],
      [code('model',1177,1200,'QK Norm + RoPE + KV Insert','index_cache[index_slot] = rotated_index_k')],[],msaLinks);
    def('index','分组选块','MSA Indexer','gold','grid',
      '沿历史计算轻量查询与索引键的内积。在每个 128 位置块内保留最大可见分数，4 个组分别挑选最相关的块。',
      '索引头数~4|共享键头~1|聚合~块内最大值|固定保留~当前块|选块预算~16 / 组',
      '索引 Q~B S G D|索引 K 缓存~B T 1 D','选中块 ID~B S G J',
      [poolEq,pickEq],[scoreCode,localCode],[],{open:'indexer',...msaLinks});
    def('idot','索引点积','Index Scores','gold','wave',
      '查询头 g 与共享索引 K 相乘，产生当前查询对历史各位置的相似度。按块处理即可，无需保存完整的 S × T 矩阵。',
      '查询头~4|索引键头~1|每次扫描~128 个位置',
      '索引 Q~B S G D|索引 K 缓存~B T 1 D','概念上的分数~B S G T',
      [[tx`u_{tgj}=\left(q^I_{tg}\right)^\top k^I_j`,'只需比较大小。相同的正缩放因子不会影响排名，Triton 选块路径直接比较内积。']],
      [scoreCode],[],msaLinks);
    def('imask','选块前因果掩码','Index Causal Mask','gold','grid',
      '当前块可能同时包含已见和未来位置。寻找最大分数之前就要排除未来位置，避免选块时泄露后文。',
      '位置编号~从 0 开始|可见条件~j ≤ t|屏蔽值~−∞',
      '索引分数~B S G T','可见分数~B S G T',
      [[tx`u'_{tgj}=\begin{cases}u_{tgj}&j\le t\\-\infty&j>t\end{cases}`,'t 包含历史前缀的长度偏移。'],maskEq],[scoreCode],[],msaLinks);
    def('imax','块内最大池化','Block Max Pooling','gold','grid',
      '把连续的 128 个位置合并成一项块分数。即使只有一个位置高度相关，也能让整个块参与后续竞争。',
      '块长~128|聚合轴~块内位置|最大块数~8,192 / 组',
      '掩码后分数~B S G T','块分数~B S G M',[poolEq],[scoreCode],[],msaLinks);
    def('pick','保留当前块','Per-Group Top-16','gold','table',
      '每组独立选择最多 16 块，当前块强制占用其中一个名额。历史候选不足 15 块时保留全部。',
      '最大块数~16|本地保留~1|首块保留~0|补齐槽~−1',
      '块分数~B S G M','逻辑块 ID~B S G J',[pickEq],
      [localCode,code('idx',291,306,'Top-K 尾槽','ids[slots >= visible_block_count] = -1')],[],msaLinks);
    def('sparse','组内稀疏注意力','Grouped Sparse Attention','blue','graph',
      '每组 16 个主查询头读取相同的逻辑块，各自计算归一化概率并聚合 V。索引分数只选位置，主分支按原始 Q、K 重新计算权重。',
      '分组数~4|每组查询头~16|每头维度~128|每组候选~最多 2,048 个位置',
      '主 Q~B S N D|主 K / V 缓存（各）~B T G D|块 ID~B S G J','各头输出~B S N D',
      [groupEq,attnEq],[gatherCode,aggregateCode],[],{open:'scores',...msaLinks});
    def('gather','读取选中块','Paged KV Gather','blue','cache',
      '由块表找到逻辑块对应的物理页，再从页中读取当前组的 K 与 V。图中把读出结果单独画出，内核可以边读取边累计。',
      '页内位置~0 – 127|读取粒度~单个 KV 组|跳过~无效槽与越界位置',
      '块 ID~B S G J|主 K / V（各）~B T G D','选中 K / V（各）~B S G A D',
      [[tx`\mathcal A_{tg}=\{j\le t:\lfloor j/128\rfloor\in\mathcal I_{tg}\}`,'从块集合恢复有效位置，最多 16 × 128 项。']], [gatherCode],[],msaLinks);
    def('dot','分组缩放点积','Scaled Dot Product','blue','wave',
      '每个查询头分别与所在组的选中键计算点积，再除以头宽的平方根。',
      '缩放~1 / √128|查询头~64|KV 组~4',
      '主 Q~B S N D|选中 K~B S G A D','注意力分数~B S N A',
      [groupEq,[tx`z_{thj}=q_{th}^{\mathsf T} k_{j,g(h)}/\sqrt{128}`,'按 128 维的头内积缩放。']],[aggregateCode],[],msaLinks);
    def('mask','主注意力掩码','Causal Mask','blue','grid',
      '只保留被选块内因果可见的键。索引阶段已处理过因果关系，主注意力读取当前块时仍需要逐位置屏蔽未来。',
      '条件~有效且 j ≤ t|被屏蔽分数~−∞',
      '注意力分数~B S N A','掩码后分数~B S N A',
      [[tx`\tilde z_{thj}=\begin{cases}z_{thj}&j\in\mathcal A_{t,g(h)}\\-\infty&\text{otherwise}\end{cases}`,'被屏蔽位置在 softmax 中的贡献为零。']],[aggregateCode],[],msaLinks);
    def('prob','联合归一化','Online Softmax','blue','wave',
      '对同一查询头的所有已选可见位置统一做 softmax。内核按块更新最大值和归一化分母，等价于一次计算整行。',
      '归一化轴~选中的全部位置|概率和~1|分块策略~在线累积',
      '掩码后分数~B S N A','注意力概率~B S N A',
      [[tx`p_j=\frac{\exp(\tilde z_j-m)}{\sum_k\exp(\tilde z_k-m)},\quad m=\max_k \tilde z_k`,'减去行最大值有助于数值稳定，k 跨越全部选中块。']],[aggregateCode],[],msaLinks);
    def('value','聚合值向量','Weighted Value Sum','blue','chip',
      '按概率加权求和，每个头得到一个 128 维结果。随后将 64 个头展平。',
      '单头输出~128|头数~64|拼接后~8,192',
      '注意力概率~B S N A|选中 V~B S G A D','各头输出~B S N D',
      [attnEq],[aggregateCode],[],msaLinks);
    def('oproj','注意力输出投影','Output Projection','blue','output',
      '将所有查询头的输出拼接，再投影回残差宽度。该模型关闭了额外的注意力输出门控。',
      '输入宽度~64 × 128|输出宽度~6,144|输出门控~关闭',
      '各头输出~B S N D',outH,
      [[tx`Y=\operatorname{Concat}(O_0,\dots,O_{63})W_o^\top`,'投影后才能与本层的 6144 维残差相加。']],
      [code('model',1211,1216,'o_proj','y = reshape(heads, (-1,8192)) @ W_o.T')],[a('o_proj')],{note:mxa});


    // Dense and MoE feed-forward networks
    const denseW=['gate','up','down'].map(k=>atLayer(denseLayer,'mlp.'+k+'_proj.weight'));
    const sharedW=['gate','up','down'].map(k=>m('shared_experts.'+k+'_proj.weight'));
    const routedW=[1,3,2].map(k=>m('experts.'+expert+'.w'+k+'.weight_packed'));
    const expertCode=code('model',1660,1670,'get_expert_mapping','W_gate = expert.w1\nW_up = expert.w3\nW_down = expert.w2');
    const denseCode=code('model',425,453,'MiniMaxM3MLP','g, u = split(gate_up(x), 2)\nz = swiglu_oai(g, u)\nreturn down_proj(z)');
    const routeCode=code('router',380,425,'Top-K 路由','s = sigmoid(logits)\nids = topk(s + correction, k=4)\np = gather(s, ids)\np = 2 * p / sum(p, axis=-1, keepdims=True)');
    const moeCode=code('model',541,573,'MiniMaxM3MoE','ids, p = route(gate(x))\nr = sum(p[i] * expert(e, x) for i,e in enumerate(ids))\ny = r + shared_ffn(x)');
    const mergeEq=[tx`y_t=f_s(x_t)+\sum_{e\in\mathcal E_t}p_{t,e}f_e(x_t)`,'共享支路只加入一次，路由支路采用选中专家的加权和。'];
    const ffEq=[tx`f(x)=W_d\operatorname{SwiGLU}_{\rm OAI}(W_g x,W_u x)`,'这里按单个列向量表示。门控投影与上投影并行，下投影恢复原始宽度。'];
    def('dense','稠密前馈网络','Dense FFN','blue','chip',
      'L0 至 L2 的每个 token 经过同一套前馈网络。门控与上投影各产生 12288 维特征，相乘后投回 6144 维。',
      '中间宽度~12,288|激活~SwiGLU-OAI|权重~MXFP8|矩阵参数~226,492,416',
      inH,outH,[ffEq,swigluEq],[denseCode,swigluCode],denseW,{open:'denseFF',openLayer:denseLayer,note:mxa});
    def('moe','混合专家','Mixture of Experts','purple','graph',
      '把归一化输入同时送入共享网络和路由器。每个 token 选择 128 个路由专家中的 4 个，再将加权结果与共享支路相加。',
      '路由专家~128 选 4|共享专家~1|专家宽度~3,072|路由缩放~2.0|路由器~FP32 · sigmoid',
      inH,outH,[topEq,mixEq,mergeEq],[moeCode,routeCode],[gate,bias,...routedW,...sharedW],
      {open:'moe',openLayer:expertLayer,expert:true,note:'路由专家采用 NVFP4，共享专家采用 MXFP8。每个专家的三块矩阵合计有 56,623,104 个逻辑参数。'});
    def('gate','路由器','FP32 Router','purple','graph',
      '将每个 token 映射成 128 个路由 logits。逐项使用 sigmoid 获得基础分数，此时各项还未归一化。',
      '输入~6,144|输出~128|权重和 logits~FP32',
      inH,'专家基础分数~B S E',
      [[tx`s_t=\sigma(W_r x_t)`,'各专家独立打分。线性映射本身不带偏置。']],
      [code('model',519,534,'GateLinear','logits = x.float() @ W_route.T\nscores = sigmoid(logits)')],[gate]);
    def('top','专家选择','Biased Top-4','purple','table',
      '把每个专家的校正偏置加到基础分数上，仅用修正后的排序决定派给哪些专家。',
      '校正偏置~128 个 FP32 值|选出专家~4|下标范围~0 – 127',
      '专家基础分数~B S E','专家 ID~B S K|选中的原始分数~B S K',
      [topEq],[routeCode],[bias]);
    def('mix','混合权重','Routing Weights','purple','wave',
      '从未加偏置的分数中取出被选专家的 4 项分数。归一化后统一放大两倍，共享专家不参与该分母。',
      '权重和~2.0|归一化范围~4 个入选专家',
      '入选原始分数~B S K','混合权重~B S K',[mixEq],[routeCode]);
    def('expert','路由专家','Routed Experts','purple','chip',
      '按专家 ID 分发 token。每个专家在自己的 token 子集上独立执行门控前馈网络，最后按原位置和混合权重归并。',
      '每层~128 个|每个 token~激活 4 个|单专家宽度~3,072|权重~NVFP4',
      '输入~B S H|专家 ID~B S K|混合权重~B S K','加权路由结果~B S H',
      [ffEq,[tx`r_t=\sum_{e\in\mathcal E_t}p_{t,e}f_e(x_t)`,'图中将路由专家计算与权重归并视为一个整体。']],
      [expertCode,moeCode],routedW,{expert:true,open:'routedFF',note:nva});
    def('shared','共享专家','Shared Expert','mint','chip',
      '所有 token 都经过同一个共享专家，不占路由的四个名额。它与单个路由专家宽度相同，独立保存一套 MXFP8 权重。',
      '数量~1 / 层|中间宽度~3,072|权重~MXFP8',
      inH,'共享结果~B S H',[ffEq],[denseCode,swigluCode],sharedW,{open:'sharedFF',note:mxa});
    def('merge','专家输出合并','Expert Sum','purple','plus',
      '将已完成加权归并的路由结果与共享结果逐元素相加。外层残差会在前馈模块之外再加入。',
      '合并方式~逐位置相加|输出宽度~6,144','路由结果~B S H|共享结果~B S H',outH,
      [mergeEq],[moeCode]);

    const routed=view==='routedFF',shared=view==='sharedFF';
    const [wg,wu,wd]=routed?routedW:shared?sharedW:denseW;
    const fdim=routed||shared?'F':'U',fwidth=symbols[fdim][0];
    const prefix=routed?'Nₑ ':'B S ',tone=routed?'purple':shared?'mint':'blue';
    const fio=prefix+'H',mid=prefix+fdim;
    const fg=routed?[expertCode,swigluCode]:[denseCode,swigluCode];
    const fextra={expert:routed,note:routed?nva:mxa};
    for(const up of [false,true]){
      def(up?'upproj':'gateproj',up?'上投影':'门控投影',up?'Up Projection':'Gate Projection',tone,'chip',
        up?'从前馈输入得到待调制的特征值，和门控投影读取同一输入。':'从前馈输入生成门控信号，用于控制每个中间通道的输出。',
        '输入宽度~6,144|投影宽度~'+fwidth.toLocaleString('en-US')+'|偏置~无',
        '输入~'+fio,'投影值~'+mid,
        [[up?tx`u_0=xW_u^\top`:tx`g_0=xW_g^\top`,'并行实现中可将两个权重沿输出维拼接，分别保留两个逻辑结果。']],
        fg,[up?wu:wg],fextra);
    }
    def('silu','门控激活','Clamp + Gated SiLU',tone,'wave',
      '门控值只截断上界，再乘以自身经过缩放的 sigmoid 值。',
      '上界~7|系数 α~1.702','门控投影~'+mid,'门控激活~'+mid,
      [[tx`g=\min(g_0,7),\quad a=g\sigma(1.702g)`,'门控负值没有 −7 下界。']],[swigluCode]);
    def('clip','截断与平移','Clamp + Shift',tone,'sliders',
      '对上投影结果同时限制上下界，再平移一个单位。',
      '范围~[−7, 7]|平移 β~1','上投影~'+mid,'平移后特征~'+mid,
      [[tx`u=\operatorname{clip}(u_0,-7,7),\quad b=u+1`,'线性支路加 1 是 SwiGLU-OAI 的组成部分。']],[swigluCode]);
    def('product','逐元素乘积','SwiGLU-OAI',tone,'wave',
      '将门控激活与平移后的上投影逐通道相乘。底层可融合两条支路的截断、激活与乘法。',
      '中间宽度~'+fwidth+'|运算~Hadamard 积','门控激活~'+mid+'|平移后特征~'+mid,'中间结果~'+mid,
      [swigluEq],[swigluCode]);
    def('downproj','下投影','Down Projection',tone,'output',
      '将激活后的中间向量映射到残差流宽度。'+(routed?'路由权重在后续归并时生效。':'输出与输入维度相同。'),
      '输入宽度~'+fwidth+'|输出宽度~6,144|偏置~无','中间结果~'+mid,'前馈结果~'+fio,
      [[tx`y=zW_d^\top`,'W 的第一维为输出宽度。']],[...fg.slice(0,1)],[wd],fextra);

    // Final projection and draft heads
    def('finalnorm','最终归一化','Final Gemma RMSNorm','gold','wave',
      '汇合最后一次前馈残差后，使用单独的缩放向量对输出归一化。',
      '归一化维度~6,144|稳定项~10⁻⁶','最终残差~B S H','最终隐藏向量~B S H',
      [normEq],[code('model',1634,1647,'MiniMaxM3Model','hidden = final_norm(last_ffn + residual)'),normCode],[final]);
    def('lm','词表投影','LM Head','gold','output',
      '为每条序列取需要预测的位置，和独立的词表矩阵相乘。这里以每条序列预测一个位置为例。',
      '维度~6,144 → 200,064|权重~BF16|共享关系~供 DSpark 复用',
      '最终隐藏向量~B S H','词表分数~B V',
      [[tx`z_b=h_{b,t_b}W_{\rm lm}^\top`,'tᵦ 指对应序列中最后一个有效位置。']],
      [code('model',1716,1728,'ParallelLMHead','W_lm = load("language_model.lm_head.weight")'),
       code('model',1773,1777,'compute_logits','logits = lm_head(selected_hidden)')],[head]);
    def('sample','下一枚词元','Top-p Sampling','gold','spark',
      '官方生成配置将温度设为 1.0，使用核采样。按概率从高到低保留累计概率达到 0.95 的最小集合，再归一化抽样。',
      'temperature~1.0|top_p~0.95|终止 ID~200020','词表分数~B V','下一枚 token ID~B',
      [[tx`p=\operatorname{softmax}(z/\tau),\quad y\sim p(\cdot\mid\mathcal S_{0.95})`,'此处展示模型卡建议的采样设置，推理请求可以另行指定参数。']],
      [code('gen',1,7,'生成配置','temperature, top_p = 1.0, 0.95'),
       code('sample',273,290,'apply_sampling_params','scaled = logits / temperature\nsampled_id = sample(nucleus(scaled, top_p))')],[],{links:[['生成配置',source.gen],card]});
    const dt=(j,s)=>d('layers.'+j+'.decoder_layer.'+s+'.weight');
    const dl=s=>Array.from({length:5},(_,i)=>dt(i,s));
    const dsCode=code('ds',274,305,'MiniMaxM3DSparkDecoderLayer','for j in range(5):\n    x = x + draft_swa(norm1(x), context_kv[j])\n    x = x + dense_mlp(norm2(x))');
    const draftEq=[tx`X_{j+1}=R_j+\mathrm{FFN}_j(\mathcal N_f(R_j))`,'每个草稿层都使用 12288 维稠密前馈，R 是加入滑窗注意力输出后的残差。'];
    def('tap','主干特征提取','Target Feature Taps','pink','layers',
      '按草稿配置的五个层号取回主干特征，沿隐藏维度拼接，再压缩成一条草稿上下文序列。',
      '特征层~3 / 17 / 31 / 45 / 59|拼接宽度~30,720|输出宽度~6,144',
      '主干特征~B S 5 H','草稿上下文~B S H',
      [[tx`C=\mathcal N_c([X_3;X_{17};X_{31};X_{45};X_{59}]W_c^\top)`,'投影结果用于各草稿层预先计算上下文 K 与 V。']],
      [code('draft',244,250,'dspark_target_layer_ids','features = concat(taps, axis=-1)'),
       code('ctx',1141,1162,'combine_hidden_states','projected = features @ fc.T'),
       code('ds',349,355,'_normalize_context_states','ctx = hidden_norm(projected)')],[d('fc.weight'),d('hidden_norm.weight')],dsLinks);
    def('noise','草稿查询序列','Anchor + Masks','pink','token',
      '将已知的起点 token 与 6 个掩码一同输入，得到 7 个查询位置。每个位置负责预测它的下一枚 token。',
      '起点~1 枚|掩码~6 枚|掩码 ID~200058|共享嵌入~主模型',
      '起点 ID~B','草稿查询~B Q H',
      [[tx`X_0=W_{\rm emb}[[y_0,m,m,m,m,m,m]]`,'m 为配置中的噪声 token。总查询长度为 7。']],
      [code('chain',5,21,'DSparkSpeculator','queries = [anchor] + [200058] * 6\nx = target_embedding(queries)')],[emb],dsLinks);
    def('draftblock','草稿网络','DSpark Blocks','pink','layers',
      '5 层草稿网络并行处理 7 个查询位置。各层采用 4096 窗口的滑动注意力和稠密前馈，最终复用主模型词表投影。',
      '层数~5|窗口~4,096|草稿块~7|前馈宽度~12,288|输出头~复用主模型',
      '草稿上下文~B S H|草稿查询~B Q H','草稿隐藏向量~B Q H|基础分数~B Q V',
      [draftEq,[tx`Z=\mathcal N(X_5)W_{\rm lm}^\top`,'先得到所有位置的基础分数，再按位置加入 Markov 转移偏置。']],
      [dsCode,code('heads',278,285,'compute_draft_logits','base = shared_lm_head(hidden)')],
      [...dl('input_layernorm'),...dl('post_attention_layernorm'),d('final_norm.weight'),head],{...dsLinks,open:'draftLayer'});
    def('draftatt','草稿滑窗注意力','Draft SWA','pink','wave',
      '每个草稿层独立计算上下文 K/V，再让查询块读取滑动窗口。vLLM 对该草稿模型启用块内非因果查询，允许各个尚未采样的位置交换信息。',
      '滑动窗口~4,096|主查询头 / KV 头~64 / 4|每头宽度~128|索引分支~关闭',
      '草稿上下文~B S H|查询序列~B Q H','注意力残差~B Q H',
      [[tx`R=X+\operatorname{SWA}_{4096}(\mathcal N_a(X);K_C,V_C)`,'上下文键值按层独立预计算。这里仅显示可见窗口和查询块之间的关系。']],
      [code('spec',1298,1315,'MiniMax DSpark 配置','draft_attention.causal = False'),code('ds',194,235,'MiniMaxM3DSparkAttention','q, k, v = project(normalized)\nout = swa(rope(norm_q(q)), rope(norm_k(k)), v)')],
      ['q_proj','k_proj','v_proj','o_proj','q_norm','k_norm'].flatMap(p=>dl('self_attn.'+p)),dsLinks);
    def('draftff','草稿前馈网络','Draft Dense MLP','pink','chip',
      '草稿的每一层都使用稠密 SwiGLU-OAI 前馈网络，无需对专家路由。',
      '宽度~6,144 → 12,288 → 6,144|权重~MXFP8|草稿层~D0 – D4',
      '注意力残差~B Q H','草稿层输出~B Q H',[draftEq,swigluEq],
      [code('ds',237,272,'MiniMaxM3DSparkMLP','gate, up = gate_up(x)\ny = down(swiglu_oai(gate, up))'),swigluCode],
      ['gate_proj','up_proj','down_proj'].flatMap(p=>dl('mlp.'+p)),dsLinks);
    def('draftlm','草稿输出投影','Shared LM Head','pink','output',
      '最后一层草稿输出经 Gemma RMSNorm 后，用主模型的语言头计算 7 个位置各自的基础 logits。',
      '共享矩阵~200,064 × 6,144|输出位置~7',
      '草稿网络输出~B Q H','基础分数~B Q V|归一化隐藏向量~B Q H',
      [[tx`Z=\mathcal N_d(X_5)W_{\rm lm}^\top`,'草稿最终归一化权重独立。词表投影与目标模型共享。']],
      [code('ds',3,9,'MiniMax DSpark','base = target_lm_head(draft_final_norm(x))')],
      [d('final_norm.weight'),head],dsLinks);
    def('markov','低秩转移头','Markov Head','pink','graph',
      '按顺序处理草稿位置。查表得到前一个 token 的 256 维表示，再映射为词表偏置。加入并行得到的基础分数后采样。',
      '转移秩~256|词表~200,064|推理顺序~自左向右',
      '基础分数~B Q V|起点 ID~B','候选 ID~B Q|转移向量~B Q r|草稿分布~B Q V',
      [[tx`m_i=W_1[y_{i-1}],\quad z'_i=z_i+m_i W_2^\top`,'用两张 200064 × 256 的矩阵表示低秩转移偏置。']],
      [code('heads',84,94,'DSparkMarkovHead','m = markov_w1[prev]\nbias = m @ markov_w2.T'),
       code('chain',327,345,'_sample_markov_chain','for i in range(7):\n    prev = sample(base[:,i] + markov_bias(prev))')],
      [d('markov_head.markov_w1.weight'),d('markov_head.markov_w2.weight')],dsLinks);
    def('confidence','接受置信度','Confidence Head','pink','wave',
      '将每个位置的隐藏状态与对应 Markov 表示拼接，用线性层和 sigmoid 估计可接受概率。支持自适应验证的后端可以据此调整候选数。',
      '输入~6,144 + 256|输出~每个位置 1 个概率|偏置~有',
      '草稿隐藏向量~B Q H|转移向量~B Q r','置信度~B Q',
      [[tx`c_i=\sigma(w^\top[h_i;m_i]+b)`,'置信度提供验证预算的参考，实际接受与否由目标模型决定。']],
      [code('heads',186,191,'DSparkConfidenceHead','z = linear(concat(hidden, markov_embed))'),
       code('heads',314,319,'compute_confidence','confidence = sigmoid(z)')],
      [d('confidence_head.proj.weight'),d('confidence_head.proj.bias')],dsLinks);
    def('verify','主模型验证','Target Verification','gold','output',
      '主模型对候选序列计算目标分布。以逐 token 的概率拒绝采样为例，按顺序验证，首次拒绝时从校正分布重新采样。',
      '候选上限~7|验证模型~60 层主干|接受数量~依候选与策略而定',
      '候选 ID~B Q|草稿分布~B Q V|目标分布~B Q V','接受前缀长度~B',
      [[tx`\alpha_i=\min(1,p_i(\hat y_i)/q_i(\hat y_i))`,'p 是目标分布，q 是草稿分布。此处展示标准逐位置验证策略，部分后端也支持整块验证。']],
      [code('verify',695,733,'概率验证','accepted = log_p > log(uniform()) + log_q')],[],dsLinks);
    mods.encoder.ticks=[0,1,2];
    mods.decoder.ticks=[3,17,31,45,59];
    mods.decoder.rangeTitle='层分布 · 标示 DSpark 取样层';
    mods.tap.sources=draft.dspark_target_layer_ids.map(i=>['L'+i,'layer','attention',i]);
    mods.draft.sources=mods.tap.sources;
    if(draft.dspark_target_layer_ids.includes(layer)){
      mods.attention.sources=[['DSpark 取样','draft','tap',layer]];
    }
    return mods;
  }


  function makeGraph(view,l,mobile=false) {
    const {nodes,edges,labels,groups,node,n,tensor,mark,path,line,arc,branch,chain,finish}=graphKit();
    const dense=!tc.moe_layer_freq[l];
    let W=680,H;
    const main=(id,x,y,w,h,title,sub,badge='')=>node(id,x,y,w,h,title,sub,'main',badge);
    if(view==='overview'){
      W=660;H=600;
      main('text',187,48,218,74,'文本输入','Text Tokens');
      main('vision',473,48,218,74,'图像与视频','Vision Tower');
      main('fuse',330,167,282,72,'多模态融合','Embedding Fusion');
      main('encoder',330,289,332,90,'稠密前馈层','MSA + Dense FFN','×3');
      main('decoder',330,424,332,90,'混合专家层','MSA + MoE','×57');
      main('out',187,557,230,76,'输出头','LM Head');
      main('draft',473,557,230,76,'推测解码','DSpark','×5');
      arc(187,85,308,131);arc(473,85,352,131);
      line(330,203,244);line(330,334,379);
      mark(403,224,'[B, S, 6144]');mark(403,356,'[B, S, 6144]');
      arc(300,469,187,519);
      mark(247,494,'[B, S, H]');
      path('M496 424H542Q554 424 554 436V519','shared');
      mark(554,472,'5 层特征','blue');
      path('M302 557H358','draft');
      mark(330,541,'种子','pink');
      if(mobile){
        for(const node of nodes){node.y*=1.29;node.h*=1.29}
        for(const label of labels)label.y*=1.29;
        for(const edge of edges)edge.t='scale(1 1.29)';
        H*=1.29;
      }
    }else if(view==='input'){
      H=510;
      tensor(176,58,'Token IDs','[B, S]');tensor(504,58,'Image / Video','[P, 3, 2, 14, 14]');
      n('text',176,166,'Token Embedding','[B, S, 6144]');
      n('vision',504,166,'Vision Transformer','[P / 4, 6144]',246);
      line(176,81,137);line(504,81,137);
      arc(176,195,305,288);arc(504,195,375,288);
      mark(173,218,'文本');mark(505,218,'视觉特征');
      n('fuse',340,317,'Embedding Fusion','图 200025 · 视频 200026',292);
      line(340,346,416);
      tensor(340,439,'主干输入','[B, S, 6144]');
    }else if(view==='vision'){
      chain([[null,'Image / Video Patches','[P, 3, 2, 14, 14]'],
        ['patch','3D Patch Embedding','1176 → 1280 · LayerNorm'],
        ['vatt','3D RoPE Attention','16 heads · 80 dim'],
        ['vffn','ViT MLP','1280 → 5120 → 1280'],
        ['vproj','Visual Projector','1280 → 6144 → 6144'],
        ['vmerge','2 × 2 Patch Merge','24576 → 6144 → 6144'],
        [null,'Vision Embeddings','[P / 4, 6144]']],340,34,268);
      groups.push([180,190,320,184,'ViT  ×32']);
    }else if(view==='layer'){
      chain([[null,'输入残差 Xₗ','[B, S, 6144]'],
        ['anorm','Gemma RMSNorm','input_layernorm'],
        ['attention','MSA 稀疏注意力','4 组 · Top-16 × 128'],
        ['addatt','Residual Add','Attention'],
        ['ffnorm','Gemma RMSNorm','post_attention_layernorm'],
        dense?['dense','Dense FFN','12288 · SwiGLU-OAI']:['moe','Mixture of Experts','Top-4 + 1 shared'],
        ['addff','Residual Add','FFN'],
        [null,'输出残差 Xₗ₊₁','[B, S, 6144]']],340,24,278);
      const y1=nodes[0].y,y2=nodes[3].y,y3=nodes[6].y;
      path('M211 '+y1+'H100Q88 '+y1+' 88 '+(y1+12)+'V'+(y2-12)+'Q88 '+y2+' 100 '+y2+'H201','skip');
      branch(479,y2,618,y3);mark(88,(y1+y2)/2,'残差');mark(618,(y2+y3)/2,'残差');
      const y=nodes[2].y;tensor(593,y,'历史缓存','K / V · Index K',148,true);path('M519 '+y+'H479','shared');
      mark(540,nodes[5].y,'[B, S, H]');
    }else if(view==='attention'){
      H=613;
      tensor(340,47,'Norm Output','[B, S, 6144]');line(340,70,107);
      n('packed',340,136,'Fused Projection','Q · K · V · Index Q / K',266);
      arc(302,165,176,220);arc(378,165,504,220);
      n('kv',176,249,'Main KV Cache','4 × 128');
      n('ikv',504,249,'Index K Cache','1 × 128');
      line(504,278,323);
      n('index',504,352,'MSA Indexer','4 groups · Top-16');
      path('M473 136H626Q638 136 638 148V340Q638 352 626 352H617','shared');
      mark(632,197,'索引 Q','blue');
      path('M207 136H54Q42 136 42 148V447Q42 459 54 459H207','shared');
      mark(44,194,'主 Q','blue');
      arc(176,278,301,430);arc(504,381,379,430);
      n('sparse',340,459,'Sparse Attention','64 Q · 4 KV · 128 dim',266);
      mark(239,354,'K / V');mark(441,405,'块 ID');
      line(340,488,527);
      n('oproj',340,556,'Output Projection','8192 → 6144',266);
    }else if(view==='project'){
      H=567;
      tensor(340,46,'MXFP8 融合投影','6144 → 9856');
      arc(304,69,177,128);arc(376,69,503,128);
      n('mainproj',177,157,'Main QKV','8192 + 512 + 512');
      n('iproj',503,157,'Index QK','512 + 128');
      for(const [x,first,second,sub] of [[177,'qnorm','qrope','64 Q · 4 K'],[503,'inorm','irope','4 Q · 1 K']]){
        line(x,186,247);n(first,x,276,'QK Norm',sub);
        line(x,305,357);n(second,x,386,'Partial RoPE','64 / 128 dim');
        line(x,415,467);
      }
      tensor(177,490,'主分支 Q / K / V','64 · 4 · 4 heads',236);
      tensor(503,490,'索引 Q / K','4 · 1 heads',236);
      path('M64 157H40Q28 157 28 169V478Q28 490 40 490H59','skip');
      mark(29,330,'V');
    }else if(view==='indexer'){
      H=593;
      tensor(176,44,'Index Q','[B, S, 4, 128]');
      tensor(504,44,'Index K Cache','[B, T, 1, 128]',216,true);
      arc(176,67,305,124);arc(504,67,375,124);
      n('idot',340,153,'索引 Q · K 打分','4 组共享 1 个索引键头',304);
      line(340,182,223);n('imask',340,252,'先屏蔽未来位置','j ≤ t',304);
      line(340,281,322);n('imax',340,351,'块内取最大值','128 tokens / block',304);
      line(340,380,421);n('pick',340,450,'每组 Top-16 块','当前块 + 最多 15 个历史块',304);
      line(340,479,518);tensor(340,541,'逻辑块编号','[B, S, 4, ≤16]');
      mark(464,202,'[B, S, G, T]');mark(464,400,'[B, S, G, M]');
      tensor(102,450,'本地块','⌊t / 128⌋',132,true);path('M168 450H188','shared');
    }else if(view==='scores'){
      H=604;
      tensor(171,56,'主 Q','[B, S, 64, 128]');
      tensor(486,56,'主 KV + 块 ID','每组最多 16 块',220,true);
      line(486,79,118);n('gather',486,147,'Paged KV Gather','J × 128',220);
      arc(171,79,293,222);arc(486,176,387,222);
      n('dot',340,251,'Scaled Dot Product','scale = 1 / √128',250);
      line(340,280,322);n('mask',340,351,'Causal Mask','j ≤ t',250);
      line(340,380,422);n('prob',340,451,'Online Softmax','跨块联合归一化',250);
      line(340,480,522);n('value',340,551,'Weighted Sum','[B, S, 64, 128]',250);
      path('M596 147H618Q630 147 630 159V539Q630 551 618 551H465','skip');
      mark(630,348,'V');mark(464,301,'[B, S, N, A]');mark(444,501,'P');
    }else if(view==='moe'){
      H=630;
      tensor(340,46,'Norm Output','[B, S, H]');
      arc(306,69,181,119);arc(374,69,500,377);
      n('gate',181,148,'FP32 Router','128 · sigmoid');
      line(181,177,205);n('top',181,234,'Top-4 Experts','score + bias');
      line(181,263,291);n('mix',181,320,'Renormalize','× 2.0');
      line(181,349,377);n('expert',181,406,'Routed Experts','4 / 128 · NVFP4');
      n('shared',500,406,'Shared Expert','1 × SwiGLU · MXFP8');
      arc(181,435,305,481);arc(500,435,375,481);
      n('merge',340,510,'Expert Sum','routed + shared');
      line(340,539,568);tensor(340,591,'MoE Output','[B, S, H]');
      path('M232 46H48Q36 46 36 58V394Q36 406 48 406H68','skip');
      mark(36,234,'X');mark(550,266,'[B, S, H]');
      path('M294 234H310Q322 234 322 246V394Q322 406 310 406H294','shared');mark(322,306,'ID','blue');
    }else if(['denseFF','sharedFF','routedFF'].includes(view)){
      const routed=view==='routedFF',size=view==='denseFF'?12288:3072;
      H=602;
      const input=routed?'[Nₑ, 6144]':'[B, S, 6144]';
      tensor(340,48,'FFN Input',input);
      arc(307,71,172,126);arc(373,71,508,126);
      n('gateproj',172,155,routed?'Gate · W₁':'Gate Projection','6144 → '+size);
      n('upproj',508,155,routed?'Up · W₃':'Up Projection','6144 → '+size);
      line(172,184,232);line(508,184,232);
      n('silu',172,261,'Clamp + SiLU','max 7 · α = 1.702');n('clip',508,261,'Clamp + Shift','[−7, 7] · β = 1');
      arc(172,290,310,335);arc(508,290,370,335);
      n('product',340,364,'SwiGLU-OAI','gate ⊙ (up + 1)');
      line(340,393,437);n('downproj',340,466,routed?'Down · W₂':'Down Projection',size+' → 6144');
      line(340,495,537);tensor(340,560,'FFN Output',input);
    }else if(view==='head'){
      chain([[null,'L59 Output','[B, S, 6144]'],['finalnorm','Gemma RMSNorm','final norm'],
        ['lm','LM Head','6144 → 200064'],['sample','Top-p Sampling','τ = 1 · p = 0.95'],[null,'Next Token ID','[B]']],340,52);
    }else if(view==='draft'){
      H=613;
      n('tap',179,63,'主干取样 · 5 层',draft.dspark_target_layer_ids.map(j=>'L'+j).join(' '),282);
      n('noise',501,63,'Draft Queries','1 seed + 6 masks',238);
      arc(179,92,303,155);arc(501,92,377,155);
      n('draftblock',340,184,'DSpark × 5','SWA 4096 · 稠密前馈',252);
      line(340,213,271);n('markov',340,300,'Markov Head','rank 256',252);
      line(340,329,387);n('confidence',340,416,'Confidence Head','6400 → 1',252);
      line(340,445,503);n('verify',340,532,'Target Verification','最多 7 枚候选',252);
      path('M214 184H98Q86 184 86 196V404Q86 416 98 416H214','skip');
      mark(86,300,'隐藏向量');
      path('M466 300H582Q594 300 594 312V520Q594 532 582 532H466','draft');
      mark(594,416,'草稿分布','pink');
      mark(416,242,'[B, 7, V]');mark(414,474,'置信度');
    }else if(view==='draftLayer'){
      chain([[null,'Draft Queries','[B, 7, 6144]'],['draftatt','滑窗注意力','窗口 4096 · 残差写回'],
        ['draftff','Dense SwiGLU-OAI','12288 · + residual'],['draftlm','Norm + LM Head','6144 → 200064'],
        [null,'Base Logits','[B, 7, 200064]']],340,55,264);
      groups.push([183,111,314,228,'DSpark  ×5']);
      tensor(90,nodes[1].y,'Context KV','[B, T, 4, 128]',142,true);
      path('M161 '+nodes[1].y+'H208','shared');
    }
    return finish(W,H);
  }


  for(const l of layers){
    const tap=draft.dspark_target_layer_ids.includes(l.id);
    if(tap)l.flag='D';
    l.detail=['MSA · 16 × 128',l.id<3?'12,288':'3,072 × (4 + 1)',tap?'取样':'—'];
  }
  const aliases={hidden_size:'H',num_hidden_layers:'L',num_key_value_heads:'G',num_attention_heads:'N',
    head_dim:'D',rotary_dim:'R',intermediate_size:'F',dense_intermediate_size:'U',num_local_experts:'E',
    num_experts_per_tok:'K',rms_norm_eps:'ε',vocab_size:'V',sparse_block_size:'C',sparse_topk_blocks:'J',
    sparse_num_index_heads:'G',sparse_index_dim:'D'};
  registerModel({
    highlights:[['MSA 选块','indexer','pick',3],['前馈切换','layer','attention',3],['DSpark','draft','tap',3]],
    guide(view,i){
      if(view==='layer')return layerGuide(view,[[2,'稠密'],[3,'MoE'],[17,'取样'],[59,'末层']],
        '每层都用 MSA。'+(i<3?'此层运行稠密前馈。':'此层选 4 个路由专家，另有 1 个共享专家。')+(layers[i].flag?'此处还会取样给 DSpark。':''));
    },
    examples:{indexer:{
      label:'位置 t',min:0,max:tc.max_position_embeddings-1,initial:8194,
      presets:[[2,'首块'],[2047,'满预算'],[8194,'跨块']],
      run(t){
        const b=Math.floor(t/128),keep=Math.min(b,15),tail=t%128+1,count=keep*128+tail;
        return {mask:{label:'当前块',count:128,used:tail},note:'从 0 编号。当前块占用 1 个名额，每组读取 '+keep+' × 128 + '+tail+' = '+fmt(count)+' 个位置。',
          sub:{imask:'本块 '+tail+' / 128 位',imax:fmt(b)+' 历史块 + 本块',pick:'历史 '+keep+' 块 + 本块'},
          rows:[['查询位置 t',fmt(t)],['当前块编号',fmt(b)],['每组可见位置',fmt(count)]]};
      }
    }},
    series:'MiniMax',released:'2026-10-19',
    id:'minimax-m3.1-flash', name:'MiniMax-M3.1-Flash', logo:'minimax',
    summary:'428B · 全层 MSA · 多模态',
    about:'采用 MiniMaxAI 正式公开权重 '+rev.slice(0,7)+'，含独立 DSpark 目录。参数规模来自官方模型卡，张量形状和精度来自 49 个分片文件头。MSA 论文提供算法背景，算子对照 vLLM '+commit.slice(0,7)+'。',
    links:[['MSA 论文',paper,'report'],['模型配置',source.config,'code'],['vLLM',source.model,'github'],['Hugging Face',hf,'hf']],
    resources:[card,['模型发布说明','https://minimax.cn/blog/minimax-m31f'],['视觉处理器',source.proc],['视觉实现',source.vis],
      ['主模型权重索引',weights.indexUrl],dcfg,['DSpark 权重索引',hub+'dspark/model.safetensors.index.json'],
      ['DSpark 推理实现',source.ds],['vLLM 部署示例',recipe]],
    configLinks:[cfg,dcfg],
    metrics:[
      ['总参数','428B','官方模型卡给出的近似总参数量。量化后的存储元素数与模型参数量口径不同。'],
      ['激活参数','23B','官方标注的每 token 近似激活参数。每个专家层都运行 4 个路由专家与 1 个共享专家。'],
      ['上下文长度','1M','主干最大位置数为 1,048,576。主注意力只读取选中块，轻量索引仍可扫描整个因果历史。'],
      ['主干层数','60','L0 – L2 采用稠密前馈，L3 – L59 采用 MoE。所有层都使用 MiniMax Sparse Attention。'],
      ['路由专家','128 <i>选</i> 4','每个 MoE 层另设一个始终激活的共享专家，所有专家的中间宽度都是 3072。'],
      ['稀疏选块','16 <i>×</i> 128','每个查询位置的每个 GQA 组选择至多 16 个 128 长度的块。当前块占用一个名额。']
    ],
    facts:[['注意力','60 层 MSA'],['隐藏维度','6,144'],['主 Q / KV 头','64 / 4'],['索引 Q / K 头','4 / 1'],
      ['混合量化','MXFP8 · NVFP4'],['视觉编码器','32 层 · 1,280 维'],['DSpark','5 层 · 7 枚候选'],['索引项','89,632 主模型 + 97 草稿']],
    config,symbols,weights,expertCount:tc.num_local_experts,visionCount:config.vision_config.num_hidden_layers,
    configClass:k=>k.startsWith('dspark.')?'DSpark':/^vision_|^img_|^image_|^video_|^preprocessor\./.test(k)?'视觉':
        k.startsWith('quantization_')?'量化':k.includes('sparse_attention_config')?'MSA':k.startsWith('text_')?'语言':'其他',
    configSymbol:k=>k.startsWith('text_config.')?aliases[k.split('.').at(-1)]||'—':
      ({'vision_config.hidden_size':'I','dspark.dspark_block_size':'Q','dspark.dspark_markov_rank':'r','dspark.text_config.sliding_window':'W'}[k]||'—'),
    codeHeading:'计算过程 · 伪代码',codeVersion:commit.slice(0,7),codeAction:'源码定位',
    codeNote:'伪代码按计算语义整理。链接指向 MiniMax 官方配置、处理器或 vLLM 对应实现的固定版本。融合内核可以合并多个图中步骤。',
    layers,views,startNode,catalog,makeGraph,defaultLayer:3,layerViews,validLayer,
    parents:{
      input:['overview','fuse'],vision:['input','vision'],layer:i=>['overview',i<3?'encoder':'decoder'],
      attention:['layer','attention'],project:['attention','packed'],indexer:['attention','index'],scores:['attention','sparse'],
      denseFF:['layer','dense'],moe:['layer','moe'],routedFF:['moe','expert'],sharedFF:['moe','shared'],
      head:['overview','out'],draft:['overview','draft'],draftLayer:['draft','draftblock']
    },
    headerTitle:(view,i)=>view==='layer'?(i<3?'稠密前馈层':'混合专家层'):views[view],
    pad:{overview:104,input:65,layer:10,vision:230,head:332,draft:85,attention:30,indexer:82,project:14,scores:50,
      denseFF:65,sharedFF:65,routedFF:65,moe:40,draftLayer:20},
    nav:[
      {label:'输入与嵌入',ic:'input',tone:'mint',view:'input',children:[
        {label:'文本嵌入',view:'input',node:'text'},{label:'视觉编码器',badge:'×32',view:'vision'},{label:'多模态融合',view:'input',node:'fuse'}]},
      {label:'主干网络',ic:'layers',tone:'blue',view:'layer',badge:'×60',expanded:true,children:[
        {label:'稠密前馈层',view:'layer',layer:0,badge:'L0 – 2',range:[0,2]},{label:'混合专家层',view:'layer',layer:3,badge:'L3 – 59',range:[3,59]}]},
      {label:'输出头',ic:'output',tone:'gold',view:'head'},
      {label:'推测解码',ic:'bolt',tone:'pink',view:'draft',badge:'DSpark',children:[
        {label:'草稿层',view:'draftLayer',badge:'×5'},{label:'Markov 头',view:'draft',node:'markov'},{label:'主模型验证',view:'draft',node:'verify'}]},
      {section:'通用模块'},
      {label:'稀疏注意力',ic:'graph',tone:'blue',view:'attention',badge:'MSA',expanded:true,children:[
        {label:'五路投影',view:'project'},{label:'分组选块',view:'indexer',badge:'Top-16'},{label:'注意力聚合',view:'scores'}]},
      {label:'稠密前馈网络',ic:'chip',tone:'blue',view:'denseFF',badge:'FFN'},
      {label:'混合专家',ic:'graph',tone:'purple',view:'moe',badge:'MoE',children:[
        {label:'路由专家',view:'routedFF',badge:'NVFP4'},{label:'共享专家',view:'sharedFF',badge:'MXFP8'}]}
    ],
    scheduleDescription:'点选层号进入对应主干层。Dense 和 MoE 表示前馈类型，所有层均为稀疏注意力。上标 D 表示 DSpark 的目标特征层。',
    scheduleHead:'逐层配置',
    scheduleNote:'每个查询和每个 KV 组独立选块。L3 起增加 128 选 4 的专家路由及一个共享专家。',
    scheduleColumns:['注意力','前馈宽度','DSpark'],
    bands:[{name:'稠密前馈 · L0 – L2',from:0,to:2},{name:'混合专家 · L3 – L59',from:3,to:59}],
    legend:'DSpark 特征',searchLayers:[3,0,59]
  });
})();
