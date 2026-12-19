"use strict";
(() => {
  const team='https://github.com/QwenLM/Qwen4';
  const familyDoc=team+'/blob/a2d8b7b6ebc9500b13725877f2cefacae5e72e25/README.md';
  const report=team+'/blob/a2d8b7b6ebc9500b13725877f2cefacae5e72e25/tech_report.pdf';
  const tfRoot='https://github.com/huggingface/transformers/blob/856d21961cfdfa54bdd26678ad3e2b32a6680adf/src/transformers/models/';
  const vlRoot='https://github.com/vllm-project/vllm/blob/c0baa60a1d83834f78f48697d86de013640f66d3/vllm/';
  const draftFile=vlRoot+'models/qwen4_exp/nvidia/mtp.py';
  const [small,preview]=qwenAtlasData;
  const hf=d=>'https://huggingface.co/Qwen/'+d.name;
  const file=(d,path)=>hf(d)+'/blob/'+d.rev+'/'+path;
  const modelCode=d=>tfRoot+d.config.model_type+'/modeling_'+d.config.model_type+'.py';
  const label=d=>d===preview?'Flash-Next':'35B-A3B';
  const cfg=d=>[label(d)+' 配置',file(d,'config.json')];
  const card=d=>[label(d)+' 模型卡',file(d,'README.md')];
  const diagram=['预览版架构图','https://qianwen-res.oss-accelerate.aliyuncs.com/Qwen3.8-Flash-Next/architecture.png'];
  const docs=['Qwen 官方仓库',familyDoc];
  const paper=['预览版技术报告',report];
  const tex=String.raw;
  const billion=n=>(n/1e9).toFixed(3)+'B';

  // Preserve actual file names, including all 128 n-gram table parts. Expert
  // weights use a leading expert axis rather than one key per expert.
  function buildIndex(data){
    const pad=n=>String(n).padStart(5,'0');
    const files=Array.from({length:data.count},(_,i)=>'model-'+pad(i+1)+'-of-'+pad(data.count)+'.safetensors');
    const tensors=new Map();
    for(const [template,[dtype,shape,fileIds]] of Object.entries(data.tensors)){
      const size=shape.reduce((x,n)=>x*n,dtype==='I64'?8:2);
      fileIds.forEach((id,i)=>{
        if(id)tensors.set(template.replace('#',i),[[dtype,shape,size],files[id-1]]);
      });
    }
    const shard=k=>tensors.get(k)?.[1];
    return {
      files,shard,keys:()=>Array.from(tensors.keys()).sort(),meta:k=>tensors.get(k)?.[0],
      url:k=>file(data,shard(k)),indexUrl:file(data,'model.safetensors.index.json'),
      placeholder:'搜索键名，如 ngram_embedding、indexer 或 mtp.',
      note:'含视觉、主干、N-gram 表与 MTP。专家按首维堆叠，I64 项用于哈希。'
    };
  }

  // Each pair of ranges refers to Qwen4Moe first and Qwen4Exp second.
  const lineMap={
    norm:[75,97,151,173], gdn:[460,644,536,720], delta:[384,448,460,524],
    expert:[647,700,1112,1165], router:[703,721,1168,1186], moe:[724,743,1189,1208],
    ngram:[792,904,1288,1400], hash:[877,904,1373,1400], ple:[908,988,1404,1484],
    rope:[1038,1099,87,148], select:[1181,1244,802,865], block:[1114,1178,735,799],
    index:[1292,1359,913,980], qsa:[1399,1488,1020,1109], residual:[1491,1519,1211,1239],
    layer:[1522,1572,1487,1537], model:[1576,1679,1588,1691], patch:[1774,1791,1953,1970],
    merger:[1794,1807,1973,1986], vit:[1824,1935,2003,2114], vision:[1938,2023,2117,2202],
    input:[2344,2406,2511,2573], head:[2673,2693,2697,2717]
  };

  function install(data){
    const exp=data===preview;
    const name=data.name;
    const tc=data.config.text_config;
    const H=tc.hidden_size,N=tc.num_attention_heads,D=tc.linear_num_value_heads;
    const E=tc.num_experts,K=tc.num_experts_per_tok,F=tc.moe_intermediate_size;
    const R=tc.hc_lowrank,L=tc.num_hidden_layers;
    const width=4*H, inner=128*D, qwidth=256*N;
    const hashWidth=H/16;
    const hashBase=fmt(tc.ngram_vocab_size_base);
    const main=exp?'125B':'35B',active=exp?'6B':'3B',extra=exp?'51B':'20B';
    const weights=buildIndex(data);
    const linksForModule=[card(data),cfg(data)];
    const symbols={
      B:['B','批大小'],S:['S','当前处理的序列长度'],T:['T','含历史的可见 token 数，略去填充'],
      V:[248320,'补齐后的词表大小'],H:[H,'语言主干宽度'],L:[L,'主干层数，排除 MTP'],
      R:[R,'残差读门的低秩宽度'],C:[4,'残差分支数'],U:[width,'展平的四路残差宽度'],
      D:[D,'GDN 值头数'],N:[N,'QSA 查询头数'],Q:[16,'GDN 的查询头数与键头数'],
      E:[E,'路由专家数'],K:[K,'选中的路由专家数'],F:[F,'每个专家的中间宽度'],
      W:[hashWidth,'单个 N-gram 哈希头输出宽度'],J:['⌊T/4⌋','当前可见完整微块数'],
      A:['≤2051','选中的原始位置数，计入未满 4 个 token 的尾块'],P:['P','展平的时空 patch 数'],
      Z:['P/4','空间合并后的视觉位置数'],I:[1152,'视觉主干宽度'],M:['M','送往某个专家的 token 数']
    };
    const views={
      overview:'架构总览',input:'输入与嵌入',vision:'视觉编码器',group:'四层混合组',
      layer:'主干层',ple:'N-gram 嵌入',residual:'门控残差',gdn:'线性注意力',delta:'状态递推',
      qsa:'稀疏注意力',index:'微块索引',scores:'选块与聚合',moe:'混合专家',expert:'专家前馈',
      head:'输出头',draft:'多词预测',draftLayer:'草稿层'
    };
    const startNode={
      overview:'stack',input:'fusion',vision:'vatt',group:'slot3',layer:'attn',ple:'lookup',
      residual:'read',gdn:'recurrent',delta:'update',qsa:'indexer',index:'rank',scores:'gather',
      moe:'route',expert:'gateUp',head:'lm',draft:'predict',draftLayer:'draftAttn'
    };
    const parents={
      input:['overview','fusion'],vision:['input','visual'],group:['overview','stack'],
      layer:i=>['group','slot'+(i%4)],ple:['layer','ngram'],
      residual:['layer','attRead'],gdn:['layer','attn'],delta:['gdn','recurrent'],
      qsa:['layer','attn'],index:['qsa','indexer'],scores:['qsa','score'],
      moe:['layer','ffn'],expert:['moe','experts'],head:['overview','out'],
      draft:['overview','draft'],draftLayer:['draft','predict']
    };
    const gdnViews=['gdn','delta'], qsaViews=['qsa','index','scores'];
    const layerViews=['layer','residual',...gdnViews,...qsaViews,'moe','expert','ple'];
    const layers=tc.layer_types.map((type,id)=>{
      const qsa=type==='full_attention',ple=tc.ple_layer_ids.includes(id+1);
      const mode=qsa?'QSA':ple?'GDN+':'GDN';
      return {id,mode,qsa,ple,color:qsa?'purple':ple?'gold':'blue',
        note:(ple?'N-gram · ':'')+(qsa?'QSA · 微块索引':'GDN · 状态递推')+' + MoE',
        detail:[Math.floor(id/4)+1,ple?'二元 / 三元':'—',qsa?'原始 KV + 微块键':'递推矩阵 + 短卷积',K+' + 1 共享']};
    });
    const validLayer=(view,i)=>view==='ple'?i===1:gdnViews.includes(view)?!layers[i].qsa:qsaViews.includes(view)?layers[i].qsa:true;
    const source=key=>{
      if(key==='draft'||key==='draftLayer'||key==='draftOut'){
        const r=key==='draft'?[334,424]:key==='draftOut'?[509,515]:[210,296];
        return [draftFile+'#L'+r[0]+'-L'+r[1],'vLLM · MTP'];
      }
      if(key==='sample')return [vlRoot+'v1/worker/gpu/sample/sampler.py#L226-L363','vLLM · 采样'];
      if(key==='verify')return [vlRoot+'v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L601-L779','vLLM · 验证'];
      if(key==='cfg')return [file(data,'config.json'),label(data)+' 配置'];
      if(key==='card')return [file(data,'README.md'),label(data)+' 模型卡'];
      const offset=data===preview?2:0,range=lineMap[key];
      return [modelCode(data)+'#L'+range[offset]+'-L'+range[offset+1],label(data)+' · L'+range[offset]+'–'+range[offset+1]];
    };

    function catalog(i=0,expert=0,vision=0){
      const mods={};
      const pair=s=>s.split('|').map(v=>v.split('~'));
      const isSparse=layers[i].qsa;
      const root='model.language_model.';
      const physical=s=>root+'layers.'+s+'.';
      const ln=physical(i),g=physical(i%4===3?i-1:i)+'linear_attn.',a=physical(4*Math.floor(i/4)+3)+'self_attn.';
      const mlp=ln+'mlp.',p=physical(1)+'ple.',vis='model.visual.',vb=vis+'blocks.'+vision+'.';
      const mt='mtp.layers.0.',rd=ln+'attn_hyper_connection.',ff=ln+'mlp_hyper_connection.';
      const suffix=(prefix,list)=>list.split(' ').map(s=>prefix+s);
      const mix=k=>suffix(k,'hc_norm.weight input_mix_weight_down.weight input_mix_weight_up.weight');
      const hcs=k=>[...mix(k),k+'block_inject_weight.weight'];
      const weight=k=>{const [dtype,shape]=weights.meta(k);return {key:k,dtype,shape}};
      const h='输入~B S H',o='输出~B S H',b='残差流~B S C H',z='更新后~B S C H';
      function add(id,title,en,tone,ic,desc,rows,ins,outs,eq,note,src,code,keys=[],props={}){
        const [url,link]=source(src);
        mods[id]={id,title,en,tone,ic,desc,rows:pair(rows),ins:pair(ins),outs:pair(outs),
          eqs:[[eq,note]],snips:[{n:en,code,url,label:link}],links:linksForModule,w:keys.map(weight),...props};
      }
      const norm=[tex`\mathcal N(x)=\frac{(1+w)\odot x}{\sqrt{\operatorname{mean}(x^2)+10^{-6}}}`,'语言侧按组使用偏移式 RMSNorm。GDN 的输出归一化另有独立缩放值。'];
      const routerWeights=suffix(mlp,'gate.weight experts.gate_up_proj experts.down_proj');
      const sharedWeights=suffix(mlp,'shared_expert.gate_proj.weight shared_expert.up_proj.weight shared_expert.down_proj.weight shared_expert_gate.weight');
      const idxWeights=suffix(a+'indexer.','index_qk_proj.weight q_layernorm.weight k_layernorm.weight');
      const attWeights=suffix(a,'q_proj.weight k_proj.weight v_proj.weight q_norm.weight k_norm.weight o_proj.weight');
      const gdWeights=suffix(g,'in_proj_qkv.weight in_proj_z.weight in_proj_a.weight in_proj_b.weight conv1d.weight A_log dt_bias norm.weight out_proj.weight');
      const vitWeights=suffix(vb,'norm1.weight norm1.bias attn.qkv.weight attn.qkv.bias attn.proj.weight attn.proj.bias');
      const mlpWeights=suffix(vb,'norm2.weight norm2.bias mlp.linear_fc1.weight mlp.linear_fc1.bias mlp.linear_fc2.weight mlp.linear_fc2.bias');
      const mergerWeights=suffix(vis+'merger.','norm.weight norm.bias linear_fc1.weight linear_fc1.bias linear_fc2.weight linear_fc2.bias');
      const embedding=root+'embed_tokens.weight',lm='lm_head.weight';
      const firstGram=p+'ple_embedding.ngram_embedding.shard_0.weight';
      const attentionName=isSparse?'QSA':'Gated DeltaNet';
      const v='视觉输入~P 3 2 16 16',vt='视觉特征~P I',pooled='合并特征~Z H';
      const base=4*Math.floor(i/4);
      const direct=(label,to,node,layer)=>[label,to,node,layer];
      const groupSources=[direct('N-gram','ple','lookup',1),direct('GDN','gdn','recurrent',base),direct('QSA','qsa','indexer',base+3)];

      // Inputs, vision encoder and the four-layer pattern.
      add('text','文本输入','Token Embedding','mint','token','查表得到词嵌入，同时保留原 token ID。视觉特征后续替换占位向量，原 ID 仍可参与短语哈希。','词表~248,320|嵌入宽度~'+H+'|输出权重绑定~否','Token IDs~B S','词向量~B S H|保留 ID~B S',
        tex`x_t=E_{\rm tok}[u_t]`,'嵌入表与输出投影分别存储。','input','x = embed(ids)\nple_ids = ids',[embedding],{art:'text',open:'input',openNode:'text'});
      add('visual','图像与视频','Vision Transformer','teal','vision','图像和视频共用视觉塔。时空分块后经过 27 个 Transformer 块，相邻四个空间块合为一个视觉位置。','层数~27|宽度~1,152|空间合并~2 × 2',v,pooled,
        tex`Z=P/4,\quad V=\operatorname{Merge}(\operatorname{ViT}(X))`,'P 为按网格切分后展平的视觉块数。','vision','u = patchify(pixels) + grid_position(grid)\nfor block in visual_blocks:\n    u = block(u, grid)\nreturn merge(u)',[vis+'patch_embed.proj.weight',...mergerWeights],{art:'vision',open:'vision'});
      add('fusion','多模态融合','Embedding Fusion','mint','grid','在图像、视频占位符处写入视觉特征。融合结果复制为四路残差，供后续门控读写。','图像 ID~248056|视频 ID~248057|展平宽度~'+width,'词向量~B S H|'+pooled,'融合结果~B S H',
        tex`x_t=\begin{cases}v_j&t\in\mathcal P_{\rm vis}\\E_{\rm tok}[u_t]&\text{otherwise}\end{cases}`,'占位符和合并后的视觉特征一一对应。','input','x = scatter(x, image_mask, images)\nx = scatter(x, video_mask, videos)',[],{art:'fuse',open:'input'});
      add('expandHC','四路展开','Residual Expansion','blue','layers','将同一份嵌入复制四次。各分支起点相同，经逐层的读写门分别更新。','分支数~4|每支宽度~'+H+'|拼接宽度~'+width,'融合结果~B S H',b,
        tex`X^{(0)}=[x,x,x,x]`,'图中将连续的 4H 维拆成 C × H 两个逻辑维度。','model','streams = repeat(x, branches=4)',[],{open:'residual',art:'loop'});
      add('patch','时空分块','3D Patch Embedding','teal','vision','RGB 时空块经三维卷积投影。时间核覆盖两帧，空间核覆盖 16 × 16 像素，步长等于核大小。','输入通道~3|每块元素~1,536|投影宽度~1,152',v,vt,
        tex`h_p=W_{\rm patch}\operatorname{vec}(X_p)+b`,'每个局部块对应一个视觉向量。','patch','u = conv3d(pixels, kernel=(2,16,16), stride=(2,16,16))',suffix(vis,'patch_embed.proj.weight patch_embed.proj.bias'));
      add('vpos','位置插值','Grid Positions','teal','grid','把学习到的 48 × 48 网格插值到输入分辨率，作为加性位置嵌入。注意力还单独使用视觉旋转位置编码。','网格大小~48 × 48|位置数~2,304|宽度~1,152',vt,vt,
        tex`h'_p=h_p+\sum_j w_{pj}P_j`,'相邻网格点按插值系数加权。','vision','u = u + interpolate(pos_table, grid)',[vis+'pos_embed.weight']);
      add('vatt','视觉注意力','ViT Attention','teal','vision','预归一化后生成视觉 Q、K、V，旋转 Q、K 后按图像网格分段计算注意力并回加残差。','视觉层~'+vision+'|头数~16|头维~72',vt,vt,
        tex`Y=X+W_o\operatorname{Attn}\big(Q,K,V\big)`,'每个头有 1152 ÷ 16 = 72 个通道，视觉注意力与语言侧 QSA 独立。','vit','q,k,v = qkv(layer_norm(x))\nq,k = visual_rope(q,k,grid)\ny = x + project(attend(q,k,v))',vitWeights,{vision:true});
      add('vffn','视觉前馈','ViT MLP','teal','chip','每个视觉块的后半段在各位置独立计算 GELU 前馈网络。视觉塔不使用语言侧的专家路由。','视觉层~'+vision+'|中间宽度~4,304|激活~GELU · tanh 近似',vt,vt,
        tex`Z=Y+W_2\operatorname{GELU}(W_1\operatorname{LN}(Y)+b_1)+b_2`,'宽度依次为 1,152、4,304、1,152。','vit','u = layer_norm(y)\nz = y + fc2(gelu(fc1(u)))',mlpWeights,{vision:true});
      add('merge','视觉块合并','Patch Merger','mint','grid','最后一个视觉层后，先逐块归一化，再拼接同一 2 × 2 空间网格中的四块，用两次线性变换对齐语言宽度。','合并因子~4|拼接宽度~4,608|输出宽度~'+H,vt,pooled,
        tex`v_j=W_2\operatorname{GELU}\!\left(W_1\left[\operatorname{LN}(h_p)\right]_{p\in j}+b_1\right)+b_2`,'视觉位置数缩到四分之一。','merger','u = reshape(layer_norm(h), (-1,4608))\nv = fc2(gelu(fc1(u)))',mergerWeights);

      const patternDesc=`主干共有 ${L} 层，按四层一组重复 ${L/4} 次。前三层用 GDN 更新状态，第四层通过 QSA 检索原始 KV。每个子层均通过门控残差与主干交换信息。`;
      add('stack','混合主干','GDN · QSA · MoE','blue','layers',patternDesc,
        `主干宽度~${H}|GDN 层数~${L*3/4}|QSA 层数~${L/4}|专家路由~${E} 选 ${K}|N-gram~L1 · 第 2 层`,b,z,
        tex`X_{4j+4}=\mathcal S_{4j+3}\circ\mathcal G_{4j+2}\circ\mathcal G_{4j+1}\circ\mathcal G_{4j}(X_{4j})`,
        'G、S 分别表示带 GDN 和 QSA 的完整层。相同的层类型使用不同的权重。','model','x = repeat(fused, branches=4)\nfor i in range(L):\n    x = decoder[i](x, ids, cache)\nreturn final_mixer(x)',[],{
          art:'decoder',open:'group',range:[0,L-1],sources:groupSources});
      for(let slot=0;slot<4;slot++){
        const l=base+slot,sparse=layers[l].qsa,ple=layers[l].ple;
        const mode=sparse?'QSA':'GDN';
        add('slot'+slot,'L'+l+' · '+mode,mode+' + MoE',sparse?'purple':ple?'gold':'blue',sparse?'search':'wave',
          (ple?'仅在首组的第二层注入 N-gram 特征。':'')+(sparse?'本组最后一层对完整微块打分，再用选中位置的原始键值执行注意力。':'用本层独立的递推矩阵更新历史摘要。')+'注意力写回后，再读出一条 H 维向量供 MoE 计算。',
          '组内顺序~'+(slot+1)+' / 4|注意力~'+mode+'|前馈~MoE|短语注入~'+(ple?'仅首组':'无'),b,z,
          tex`\ell=4j+${slot},\quad X_{\ell+1}=\mathrm{GR}_{\rm MoE}(\mathrm{GR}_{\rm ${mode}}(X'_\ell))`,'j 为从零开始的组号。仅在首组第 2 层，输入 X′ 额外叠加 PLE。','layer',
          (ple?'if group == 0: x += ple(x,ids)\n':'')+'x = residual(x, '+mode.toLowerCase()+')\nx = residual(x, moe)',[],{
            open:'layer',openLayer:l,
            tag:('第 '+(base/4+1)+' / '+L/4+' 组'),
            sources:[direct(mode,sparse?'qsa':'gdn',sparse?'indexer':'recurrent',l),direct('MoE','moe','route',l),
              ...(ple?[direct('N-gram','ple','lookup',1)]:[]),
              ...(base>0?[direct('上一组','group','slot'+slot,l-4)]:[]),
              ...(base+4<L?[direct('下一组','group','slot'+slot,l+4)]:[])]});
      }

      // Per-layer n-gram embedding. The one-based setting [2] maps to layers.1.
      add('ngram','N-gram 注入','Per-Layer Embedding','gold','book','只在第 2 层的注意力之前注入一次。利用当前和先前的 token ID 查询二元、三元短语表，再由当前残差决定每个分支接收多少信息。','配置 ple_layer_ids~[2] · 从 1 开始|检查点层号~L1 · 从 0 开始|每阶哈希头~8|表容量基数~'+hashBase,b+'|Token IDs~B S',z,
        tex`X'_1=X_1+\operatorname{PLE}(X_1,u_{\le t})`,'插入位置可交叉核对配置、层构造函数和 layers.1.ple 命名空间。','layer','if layer_id + 1 in ple_layer_ids:\n    streams += ple(streams, ids)',[firstGram,p+'key_proj.weight',p+'value_proj.weight'],{art:'encoder',open:'ple',openLayer:1,tag:'L1'});
      add('hash','短语哈希','N-gram Hash','gold','token','当前词与前一词构成二元组，再加入前两词形成三元组。每个阶数共享一次整数混合，按八个质数分别取余。跨越 EOS 时使用边界符补位。','阶数~2 与 3|历史 ID~2 个|头数~8 + 8|EOS~248044','Token IDs~B S|近期历史~B 2','查表行号~B S 16',
        tex`I_{n,h}=o_{n,h}+\left(\bigoplus_{r=0}^{n-1}a_r u_{t-r}\right)\bmod p_{n,h}`,'⊕ 为按位异或。每头有独立模数 p 与偏移 o。','ngram','for n in (2,3):\n    mix = xor_reduce(ids[t-r] * a[r] for r in range(n))\n    index[n] = offset[n] + mix % primes[n]',suffix(p+'ple_embedding.','layer_multipliers ngram_heads_offsets ngram_heads_vocab_sizes'));
      add('lookup','短语查表','N-gram Lookup','gold','table','每个位置从 16 个哈希头各取一行并拼接，结果宽度正好等于 H。表按行拆成 128 个存储张量。','基准词数~'+hashBase+'|每头宽度~'+hashWidth+'|N-gram 表~'+billion(data.breakdown.ngram)+'|分表数~128','查表行号~B S 16','短语向量~B S H',
        tex`e_t=\operatorname{Concat}_{n,h}\,E[I_{n,h}]\in\mathbb R^H`,'表的实际行数取决于各头质数和对齐要求。每个 token 只读取 16 行。','hash','e = concatenate([table[idx] for idx in indices], axis=-1)',[firstGram,p+'ple_embedding.ngram_embedding.shard_127.weight'],{note:'下方列出首尾两张表。搜索 ngram_embedding.shard_ 可查看全部 128 项。'});
      add('match','分支匹配','Stream Matching','gold','sliders','短语向量给出四个独立键和一份共享值。每个归一化残差分支与自己的键计算点积，再以保符号平方根和 Sigmoid 产生写入强度。','键数~4|值数~1|点积缩放~1 / √H','短语向量~B S H|'+b,'门控值~B S C H',
        tex`s_c=\frac{\langle\mathcal N(X_c),\mathcal N(W_{k,c}e)\rangle}{\sqrt H}`,'先在 H 维上匹配，再把得到的标量广播到整条分支。','ple','s = dot(norm(x), norm(key(e))) / sqrt(H)\nu = sigmoid(sign(s) * sqrt(max(abs(s),1e-6))) * value(e)',suffix(p,'key_proj.weight value_proj.weight norm_key.weight norm_query.weight'));
      mods.match.eqs.push([tex`u_c=\sigma(\operatorname{sgn}(s_c)\sqrt{\max(|s_c|,10^{-6})})W_ve`,'共享值在四条分支上分别加权。']);
      add('local','空洞短卷积','Dilated Convolution','mint','wave','在归一化门控值上沿时间做逐通道因果卷积。先把激活结果与短语值相加，再写回原残差。','核宽~4|膨胀率~3|额外历史~9 个位置','门控值~B S C H|'+b,z,
        tex`X'_t=X_t+u_t+\operatorname{SiLU}\left(\sum_{j=0}^{3}w_j\odot\mathcal N(u_{t-3j})\right)`,'卷积访问当前及向前第 3、6、9 个位置。','ple','z = causal_dwconv(norm(u), kernel=4, dilation=3)\nx = x + u + silu(z)',suffix(p,'conv1d.weight norm_conv.weight'));

      // Residual gates are computed twice per decoder layer with separate weights.
      const residualRead=tex`r=\tfrac{1}{4}\sum_{c=1}^4 g_c\odot\mathcal N(X_c)`;
      const residualWrite=tex`X'_c=X_c+b_c\,f(r)`;
      for(const part of ['att','ff']){
        const isAtt=part==='att',moduleName=isAtt?'注意力':'专家',block=isAtt?attentionName:'MoE',prefix=isAtt?rd:ff;
        add(part+'Read',moduleName+'读门','Gated Read · '+(isAtt?'Attention':'MoE'),'mint','sliders','沿每条残差分支分别归一化，用跨分支低秩投影控制逐元素读取。并行算出四个写门，稍后用于'+moduleName+'结果回写。','读入宽度~'+width+'|瓶颈秩~'+R+'|送入子层~'+H,b,'子层输入~B S H|写入系数~B S C',
          residualRead,'四份残差汇成一路，子层只计算一次。','residual','r, b = gated_read('+part+'_params, streams)\ny = '+(isAtt?(isSparse?'qsa':'gdn'):'moe')+'(r)',hcs(prefix),{open:'residual'});
        add(part+'Write',moduleName+'写回','Gated Write · '+(isAtt?'Attention':'MoE'),'mint','layers',block+' 输出经每条分支的标量写门加权，加回这次读取前的残差。下一次读取使用已更新的分支。','子层~'+block+'|分支~4|门范围~0 到 2',b+'|子层结果~B S H|写入系数~B S C',z,
          residualWrite,'每个分支同一位置的所有通道共享一个系数。','layer','streams += b[...,None] * y[...,None,:]',[prefix+'block_inject_weight.weight'],{open:'residual',openNode:'inject'});
      }
      add('attn',isSparse?'稀疏注意力':'线性注意力',attentionName,isSparse?'purple':'blue',isSparse?'search':'wave',
        isSparse?'每组第 4 层用微块索引筛选因果位置。索引按块近似打分，正式注意力仍读取原始 token 的 K 和 V。':'每组前三层各自维护固定大小的状态矩阵，当前键值只修正尚未记住的部分。查询从更新后的状态读出。',
        isSparse?`查询头~${N}|KV 头~2|每头宽度~256|索引预算~512 个微块`:`Q / K 头~16|V 头~${D}|每头宽度~128|短卷积~4`,h,o,
        isSparse?tex`y=W_o\!\left(\sigma(g)\odot\operatorname{Attn}(Q,K_I,V_I)\right)`:tex`y_t=W_o(\operatorname{GN}(q_t^\top S_t,z_t))`,
        isSparse?'I 是从微块选择得到的原始位置集合。':'S 为递推状态，GN 表示归一化与输出门控。',isSparse?'qsa':'gdn',isSparse?'pos = indexer(x)\ny = sparse_attention(x, pos)':'q,k,v = project_and_convolve(x)\ny,state = gated_delta(q,k,v,state)',isSparse?[...attWeights,...idxWeights]:gdWeights,{open:isSparse?'qsa':'gdn'});
      add('ffn','混合专家','Sparse MoE','purple','graph','每层都包含一个共享专家和一组路由专家。每个 token 独立选择路由集合，共享专家则始终计算并单独门控。',`路由数~${E} 选 ${K}|共享专家~1|单专家宽度~${F}`,h,o,
        tex`y=\sum_{e\in I}p_e F_e(x)+\sigma(w_s^\top x) F_s(x)`,'共享专家的门不占用路由名额。','moe','y = weighted_experts(x) + sigmoid(shared_gate(x)) * shared(x)',[...routerWeights,...sharedWeights],{open:'moe'});

      add('normalize','逐分支归一化','Group RMSNorm','mint','grid','四路分支分别计算均方根，各有独立的可学习偏移。读门和写门从同一个归一化结果生成。','分组~4|组宽度~'+H+'|ε~10⁻⁶',b,'归一化分支~B S C H',
        norm[0],norm[1],'norm','u = rms_norm_each(x, weight=1 + scale, eps=1e-6)',[rd+'hc_norm.weight',ff+'hc_norm.weight']);
      add('read','低秩读门','Elementwise Read','mint','sliders','把四路特征展平，先降维并除以 4，经过 SiLU 后再升维。每条分支的每个通道独立使用 Sigmoid 门。','读门宽度~'+width+'|瓶颈秩~'+R+'|每层门组~注意力与 MoE 各 1 组','归一化分支~B S C H','子层输入~B S H',
        tex`g=\sigma(W_u\operatorname{SiLU}(W_d\,\operatorname{vec}(U)/4))`,'U 表示分支归一化结果，g 还原为四路门。','residual','g = sigmoid(up(silu(down(flatten(u))/4)))\nr = mean(reshape(g,4,H) * u, axis=branches)',[...mix(rd).slice(1),...mix(ff).slice(1)]);
      mods.read.eqs.push([residualRead,'门控后对分支取均值，输出 H 维。']);
      add('coeff','标量写门','Branch Coefficients','gold','sliders','写门直接将归一化的四路特征投影到四个标量。读和写共用输入，投影权重各自独立。','输入宽度~'+width+'|输出~每位置 4 个标量|范围~(0, 2)','归一化分支~B S C H','写入系数~B S C',
        tex`b=2\sigma(W_b\,\operatorname{vec}(U)/4)`,'零对数值对应系数 1。','residual','b = 2 * sigmoid(linear(flatten(u))/4)',[rd+'block_inject_weight.weight',ff+'block_inject_weight.weight']);
      add('sub','子层计算','Sublayer','blue','chip','先在一次读写之间完成注意力，再在另一套读写门之间计算前馈。两次计算都使用 H 维输入。','子层接口~H → H|注意力~GDN 或 QSA|前馈~MoE',h,o,
        tex`f\in\{\operatorname{GDN},\operatorname{QSA},\operatorname{MoE}\}`,'四个流只承担残差存储和门控，计算主体保持单流。','layer','value = sublayer(r)',[],{sources:[direct('GDN','gdn','recurrent',base),direct('QSA','qsa','indexer',base+3),direct('MoE','moe','route',i)]});
      add('inject','按分支写回','Gated Injection','mint','layers','将子层单流输出扩成四条分支，乘以读入时生成的系数，最后回加未归一化的原始分支。','分支数~4|系数粒度~分支级|写回宽度~'+width,b+'|子层结果~B S H|写入系数~B S C',z,
        residualWrite,'读门逐元素变化，写门在同一分支内广播。','layer','for c in range(4):\n    x[c] += b[c] * value');

      // Gated DeltaNet with grouped value heads. Matrix convention [key, value].
      add('proj','线性投影','GDN Projections','blue','grid','从同一输入分别投影查询、键、值和三路门控信号。QKV 走因果卷积，门信号单独保留。',`Q / K 宽度~2,048|V 宽度~${inner}|QKV 合计~${4096+D*128}`,h,'Q、K 各~B S Q 128|V 与输出门各~B S D 128|衰减与更新各~B S D',
        tex`[Q,K,V]=W_{\rm qkv}x,\quad (z,a,b)=(W_zx,W_ax,W_bx)`,'每个值头各有两个标量门与一个 128 维输出门。','gdn','qkv = linear_qkv(x)\nz, a, b = out_gate(x), decay_input(x), update_input(x)',gdWeights.slice(0,4));
      add('conv','因果短卷积','Depthwise Conv1D','blue','wave','QKV 的每个通道独立混合当前和最近三个位置，再经过 SiLU。解码时保留卷积历史。','核宽~4|分组~逐通道|激活~SiLU','Q、K 各~B S Q 128|V~B S D 128','局部 Q、K 各~B S Q 128|局部 V~B S D 128',
        tex`u_t=\operatorname{SiLU}\!\left(\sum_{r=0}^{3}w_r\odot x_{t-r}\right)`,'这里 x 是合并后的 QKV 投影。','gdn','q,k,v = split(silu(causal_dwconv(qkv, kernel=4)))',[g+'conv1d.weight']);
      add('controls','衰减与更新','Decay · Update','gold','sliders','每个值头的衰减门控制旧状态保留量。更新门控制当前预测误差写入量。衰减参数在浮点计算中先转为速率。','门数量~每值头 2 个|衰减~指数|更新~Sigmoid','a 与 b 各~B S D','α 与 β 各~B S D',
        tex`\alpha_t=\exp[-e^{A_{\log}}\operatorname{softplus}(a_t+\tau)],\quad \beta_t=\sigma(b_t)`,'τ 对应 dt_bias。α 和 β 分别影响旧状态和写入分量。','gdn','log_decay = -exp(A_log) * softplus(a + dt_bias)\nalpha, beta = exp(log_decay), sigmoid(b)',suffix(g,'in_proj_a.weight in_proj_b.weight dt_bias A_log'));
      add('recurrent','门控增量递推','Gated Delta Rule','blue','wave','每个值头维护一张 128 × 128 矩阵。先衰减，再按键预测已有的值，仅写入误差信号。历史越长，矩阵尺寸保持不变。',`矩阵数量~${D} / 请求·层|元素类型~FP32|矩阵容量~${D/16+' MiB'} / 请求·层`,'Q、K 各~B S Q 128|V~B S D 128|原状态~B D 128 128|α 与 β 各~B S D','头输出~B S D 128|新状态~B D 128 128',
        tex`S_t=\alpha_t S_{t-1}+\beta_t k_t(v_t-\alpha_t S_{t-1}^{\top}k_t)^\top`,'以键为行、值为列。容量按 FP32 计算，不含卷积缓存。','delta','memory *= alpha\nmemory += outer(k, beta * (v - k @ memory))\ny = q @ memory',[],{open:'delta'});
      add('gout','归一化与输出门','GDN Output Gate','mint','output','逐头做均方根归一化，乘以输出门，再拼接并映射回 H。两个检查点均显式指定 Sigmoid 输出门。','每头宽度~128|门函数~Sigmoid|投影~'+inner+' → '+H,'递推读出~B S D 128|门向量~B S D 128',o,
        tex`y=W_o\operatorname{Concat}_d\big(\operatorname{RMS}_\gamma(r_d)\odot\sigma(z_d)\big)`,'此处归一化乘以 γ，和残差分支的 1 + w 有别。','gdn','r = rms_norm(y, scale=gamma)\nreturn out_proj(merge_heads(r * sigmoid(z)))',suffix(g,'norm.weight in_proj_z.weight out_proj.weight'));
      add('unit','查询与键归一化','Q/K Normalization','blue','grid','查询和键做 L2 归一化，查询额外按头维缩放。共享 QK 的多个值头仍分别保留状态。',`QK 头~16|V 头~${D}|每组值头~${D/16}`,'Q、K 各~B S Q 128','展开后的 Q、K 各~B S D 128',
        tex`q=\frac{\operatorname{L2}(q_0)}{\sqrt{128}},\quad k=\operatorname{L2}(k_0)`,'归一化沿头内维度进行。','delta','q = repeat_heads(l2(q), D//16) / sqrt(128)\nk = repeat_heads(l2(k), D//16)');
      add('decay','历史衰减','State Decay','gold','sliders','每个值头用自己的衰减率缩放旧矩阵。新序列没有历史时从零矩阵开始。','初值~零矩阵|每头形状~128 × 128','原状态~B D 128 128|衰减率~B D','临时状态~B D 128 128',
        tex`\bar S_t=\alpha_t S_{t-1}`,'单个系数广播到整张矩阵。','delta','old = state * alpha[...,None,None]',[],{open:'gdn',openNode:'controls'});
      add('error','增量误差','Prediction Error','blue','wave','用当前键读取衰减后的矩阵，以目标值减去已有值，再乘以更新率。','向量宽度~128|更新率~每值头独立','临时状态~B D 128 128|键、值各~B D 128|更新率~B D','增量~B D 128',
        tex`\delta_t=\beta_t(v_t-\bar S_t^\top k_t)`,'若已有状态准确预测目标值，本次增量为零。','delta','diff = beta * (v - k @ old)');
      add('update','秩一更新','Rank-One Update','blue','layers','以键和误差向量做外积，将增量写回临时状态。解码的下一步从这里继续。','更新方式~外积|矩阵变化秩~至多 1','临时状态~B D 128 128|键、增量各~B D 128','新状态~B D 128 128',
        tex`S_t=\bar S_t+k_t\delta_t^\top`,'预填充可分块实现等价计算。这里按一个 token 展开。','delta','state = old + outer(k, diff)');
      add('stateRead','新状态读出','State Readout','mint','output','查询读取已经包含当前位置的状态，得到 128 维输出。','顺序~先更新后读取|值头数~'+D,'新状态~B D 128 128|查询~B D 128','头输出~B D 128',
        tex`r_t=S_t^\top q_t`,'同一状态也传给下一解码步。','delta','r = q @ state\nreturn r, state');

      // QSA uses compressed keys only for position selection.
      add('qproj','查询与门控','Query · Gate','purple','grid','主查询投影同时给出内容向量和输出门，每个头单独拆成两半。查询做归一化与部分旋转，门留待聚合后使用。',`查询头~${N}|每头投影~256 + 256|内容宽度~${qwidth}`,h,'Q 与门各~B S N 256',
        tex`(q_h,g_h)=\operatorname{split}_2(W_{q,h}x)`,'两个输出各占 256 维。','qsa','q,gate = split_last(reshape(q_proj(x), N,512),2)\nq = rope(norm(q))',suffix(a,'q_proj.weight q_norm.weight'));
      add('kvcache','原始键值缓存','Token KV Cache','teal','cache','逐位置生成两组 K、V，归一化并旋转键，再把键值加入本层缓存。多个查询头共享一组 KV。',`KV 头~2|每头维度~256|每组查询头~${N/2}|BF16 键值~2,048 字节 / token·层`,h,'K 与 V 各~B T 2 256',
        tex`2_{\text{K,V}}\times2_{\text{heads}}\times256\times2\ \text{bytes}=2048\ \text{bytes}`,'仅统计 BF16 原始键值，另有索引键和尾块状态。','qsa','k = rope(norm(k_proj(x)))\nv = v_proj(x)\ncache.append(k,v)',suffix(a,'k_proj.weight v_proj.weight k_norm.weight'));
      add('position','多模态旋转','Interleaved M-RoPE','teal','grid','语言侧将时间、高、宽三条位置轴的相位交错排列。主注意力与索引器均对前 64 维施加旋转，余下维度直接通过。','分区~11 / 11 / 10 对|旋转维度~64|基数~10,000,000','Q~B S N 256|K~B S 2 256|位置~3 B S','旋转后 Q~B S N 256|旋转后 K~B S 2 256',
        tex`q'_t=[R_{\theta(t,h,w)}q_{t,1:64},\,q_{t,65:256}]`,'主头宽度 256，partial_rotary_factor 为 0.25。','rope','angle = interleave(time, height, width, sections=(11,11,10))\nrotated = concat(rotate(x[:64], angle), x[64:])');
      add('indexer','微块索引','QSA Indexer','purple','search','以四个有效 token 为一组，先压缩索引键，再用四个查询头为每组打分。索引只提供位置，值向量仍来自主缓存。','索引 Q / K~4 / 1|索引头宽度~128|块长~4|完整块上限~512',h,'可见位置~B S A',
        tex`I_t=\operatorname{Expand}(\operatorname{Top}_{512}(s_t))\cup\operatorname{Tail}_t`,'完整块至多提供 2,048 个位置。参考实现额外保留未满块中的有效尾部。','index','q,k = index_projection(x)\nsummary = pool_complete_keys(k,4)\nreturn select_positions(q, summary, tail)',idxWeights,{open:'index'});
      add('indexProj','索引投影','Index QK','purple','grid','额外的轻量索引投影生成四个查询和一个共享键。查询立即执行 RMSNorm 和旋转，键在分块池化后处理。','每头宽度~128|总输出宽度~640|索引 V~无',h,'索引 Q~B S 4 128|索引 K~B S 128',
        tex`[Q^I,K^I]=W_Ix,\quad W_I\in\mathbb R^{640\times H}`,'索引器没有独立的值分支。','index','iq, ik = split(index_qk(x), [512,128])\niq = rope(norm(iq))',idxWeights.slice(0,2));
      add('pack','微块分组','Compression Groups','teal','layers','按有效 token 顺序每四个组成一个不重叠微块。解码时复用上轮的未满尾块，补齐后才进入候选池。','块长~4|尾部有效数~0–3|填充~不参与分组','本次索引 K~B S 128|历史尾部~B ≤3 128','完整块~B J 4 128|新尾部~B ≤3 128',
        tex`J=\lfloor T/4\rfloor,\qquad r=T\bmod 4`,'T 为同一序列当前可见的有效位置数。完整块上限按每个查询位置计算。','block','buffer = concat(tail, valid_keys)\nblocks, tail = groups_of_four(buffer)');
      add('pool','索引键池化','Mean · Norm · RoPE','teal','cache','先将每块的四个索引键求均值，再做 RMSNorm，并使用组首位置的多模态相位旋转。缓存每个完整块的一条索引键。','池化~均值|旋转基准~组首位置|压缩后宽度~128','完整块~B J 4 128','块键~B J 128',
        tex`\bar k_j=R_{4j}\,\mathcal N\!\left(\tfrac14\sum_{r=0}^3 k^I_{4j+r}\right)`,'只压缩用于筛选的表示，原始 K、V 保持逐位置存储。','index','pooled = norm(mean(blocks, axis=token))\nblock_key = rope(pooled, pos=block_start)',[idxWeights[2]]);
      add('rank','微块评分','ReLU Head Sum','purple','search','每个查询头与共享块键做点积，逐头截断负值后求和并缩放，得到一个块分数。只保留当前因果范围内的完整块。','查询头~4|分数合并~ReLU 后求和|缩放~1 / √128','索引 Q~B S 4 128|块键~B J 128','块分数~B S J',
        tex`s_{t,j}=\frac{\sum_{h=1}^{4}\max(0,\langle q^I_{t,h},\bar k_j\rangle)}{\sqrt{128}}`,'分数控制选块。正式注意力会重新使用主查询、键计算权重。','index','scores = relu(dot(iq, block_key)).sum(heads) / sqrt(128)\nscores = mask_incomplete_or_future(scores)');
      add('top','选块与尾部','Block Top-K','purple','search','最多选出 512 个完整微块，展开后追加当前未满 4 个的有效尾部。','配置预算~2,048 token|完整块~至多 512|额外尾部~0–3 token','块分数~B S J','选中位置~B S A',
        tex`A_t=4\min(512,\lfloor T/4\rfloor)+(T\bmod4)`,'按 Transformers 的 include_tail=True 描述单条无填充序列。缺少的选位不计数。','select','chosen = topk(valid_scores, min(512, J))\nids = flatten(4*chosen[:,None] + arange(4))\nids = concat(ids, valid_tail)',[],{open:'scores'});
      add('score','稀疏注意力聚合','Sparse GQA','purple','graph','按索引取出 token 级 K、V，查询头与其对应的 KV 组计算缩放点积注意力。索引分数只指定可见集合。',`查询头~${N}|KV 头~2|每头维度~256`,'Q~B S N 256|K、V 各~B T 2 256|选中位置~B S A','头输出~B S N 256',
        tex`O_h=\operatorname{softmax}\!\left(\frac{Q_h K_{I,g(h)}^\top}{16}\right)V_{I,g(h)}`,'g(h) 给出查询头对应的 KV 组，16 为 256 的平方根。','qsa','selected_k, selected_v = kv[ids]\ny = grouped_attention(q, selected_k, selected_v)',[],{open:'scores'});
      add('gather','按位置取值','Token Gather','teal','cache','把选中微块展开成原序列位置，加入尾块后取回原始键值。在分批填充的实现中，有效顺序还需要映射到物理缓存位置。','KV 头~2|有效上限~2,051 个位置','选中位置~B S A|K、V 各~B T 2 256','选中 K、V 各~B S A 2 256',
        tex`K'_t=K[I_t],\quad V'_t=V[I_t]`,'这是逻辑选取。具体后端也可根据掩码实现同等可见性。','select','physical = valid_ranks_to_offsets(ids, mask)\nks,vs = gather(cache,physical)');
      add('softmax','分组注意力','Masked Softmax','purple','wave','在有效位置集合内归一化。多个查询头可读取相同的 KV 头，但每个查询头各自产生一组注意力权重。','分组数~2|点积缩放~1 / 16','查询~B S N 256|选中 K~B S A 2 256','权重~B S N A',
        tex`p_{h,j}=\frac{\exp(q_h^\top k'_{g(h),j}/16)}{\sum_{r\in I}\exp(q_h^\top k'_{g(h),r}/16)}`,'求和只覆盖选中的有效位置。','qsa','p = softmax(dot(q, repeat_kv(ks)) / 16, axis=positions)');
      add('aggregate','值向量聚合','Weighted Sum','purple','layers','逐头对选中的原始值向量加权求和。每头得到 256 个通道。','头数~'+N+'|聚合宽度~'+qwidth,'权重~B S N A|选中 V~B S A 2 256','头输出~B S N 256',
        tex`o_h=\sum_{j\in I}p_{h,j}v'_{g(h),j}`,'不对块内四个主值取均值。','qsa','o = sum(p[...,None] * repeat_kv(vs), axis=positions)');
      add('qout','门控输出','QSA Output Gate','mint','output','将头输出展平，与主查询旁路生成的逐通道门相乘。最后回投到语言主干宽度。','激活~Sigmoid|回投~'+qwidth+' → '+H,'头输出与门各~B S N 256',o,
        tex`y=W_o\operatorname{vec}(O\odot\sigma(g))`,'门控在输出投影之前执行。','qsa','return out_proj(flatten(o * sigmoid(gate)))',suffix(a,'q_proj.weight o_proj.weight'));

      // Sparse experts. The checkpoint stacks both gate and up on axis one.
      const expertData={expert:true,note:`当前显示第 ${expert} 号专家的计算。分片把所有专家叠在首维，读取张量 [${expert}, :, :] 即可定位。`};
      add('route','路由选择','Top-K Router','purple','graph','将当前 token 投影到全部路由专家，经过 Softmax 后选出概率最高的专家，再把入选概率重新归一化。',`专家池~${E}|每 token~${K}|共享专家~独立门控`,h,'路由 ID~B S K|归一化分数~B S K',
        tex`p=\operatorname{softmax}(W_rx),\quad I=\operatorname{Top}_K(p),\quad w_i=p_i/\sum_{j\in I}p_j`,'归一化遵循参考实现的默认 norm_topk_prob 配置。','router','values, ids = topk(softmax(router(x)), K)\nw = values / sum(values)',[mlp+'gate.weight']);
      add('experts','路由专家','Routed Experts','purple','chip','每个入选专家只处理分配给自己的位置。使用专家 ID 选取聚合张量首维，计算 SwiGLU 后乘以对应的路由系数。',`专家池~${E}|每次选中~${K}|中间宽度~${F}`,'分配的向量~M H|专家系数~M','加权结果~M H',
        tex`y_i=w_i W_{d,i}\left[\operatorname{SiLU}(W_{g,i}x)\odot W_{u,i}x\right]`,'M 表示当前专家实际接收的 token 数。','expert',`tokens = dispatch(x, expert=${expert})\ny = swiglu(tokens, expert=${expert}) * weights`,routerWeights.slice(1),{...expertData,open:'expert'});
      add('shared','共享专家','Shared Expert','teal','chip','所有 token 都经过这一路独立的 SwiGLU。每位置再由标量 Sigmoid 控制贡献大小，不参与 Top-K 排名。','专家数~1|中间宽度~'+F+'|独立门控~是',h,o,
        tex`y_s=\sigma(w_s^\top x)W_{d,s}(\operatorname{SiLU}(W_{g,s}x)\odot W_{u,s}x)`,'共享通路和路由通路输入相同，两者可独立计算。','moe','shared = sigmoid(shared_logit(x)) * shared_ffn(x)',sharedWeights);
      add('combine','专家合并','Expert Combine','mint','layers','将各个专家的结果按 token ID 加回原位置，再加上共享专家的输出。合并结果交给 MoE 写门。','路由分支~'+K+'|共享分支~1|恢复宽度~'+H,'路由结果~B S K H|共享输出~B S H',o,
        tex`y=y_s+\sum_{i\in I}y_i`,'此处 yᵢ 已含路由权重。','moe','y = scatter_sum(routed, token_ids) + shared');
      add('gateUp','双路线性投影','Gate · Up','purple','chip','检查点把所有专家的 gate 与 up 矩阵合并存储。先按首维选择当前专家，再把投影结果沿末维均分。',`专家 ID~${expert}|输出宽度~${F*2}`,'分配的向量~M H','门与上投影各~M F',
        tex`[g,u]=[W_{g,e};W_{u,e}]x`,'两份投影各有 F 个通道。','expert',`g,u = split(linear(x, gate_up[${expert}]),2)`,[routerWeights[1]],expertData);
      add('swiglu','门控乘法','SwiGLU','purple','wave','以 SiLU 处理门向量，再与上投影逐元素相乘，形成专家内部激活。','非线性~SiLU|中间宽度~'+F,'门与上投影各~M F','中间激活~M F',
        tex`h=(g\odot \sigma(g))\odot u`,'这里的门作用于单专家内部通道。','expert','h = silu(g) * u');
      add('down','下投影','Expert Down','mint','output','取出该专家的下投影矩阵，将中间激活还原至主干宽度，再按当前 token 的路由系数加权。',`专家 ID~${expert}|宽度~${F} → ${H}`,'中间激活~M F|权重~M','专家结果~M H',
        tex`y_e=w_eW_{d,e}h`,'之后按照路由对应的原位置汇总。','expert',`y = linear(h, down[${expert}]) * routing_weight`,[routerWeights[2]],expertData);

      // Head and optional multi-token predictor.
      const logits='词表分数~B S V',nextToken='候选 token~B 1',finalMix=mix(root+'hyper_connection_mixer.');
      add('out','输出头','LM Head','gold','output','主干末尾用单独的门控混合器读出 H 维表示，再投影到词表。最后一步保留四路状态，可交给 MTP 生成草稿。','输入宽度~'+width+'|输出词表~248,320|与嵌入共享~否',b,logits,
        tex`\ell=W_{\rm lm}\operatorname{Read}(X_L)`,'输出层只读取多流，不执行写回。','head','h = final_mixer(streams)\nreturn lm_head(h)',[...finalMix,lm],{art:'out',open:'head'});
      add('finalMix','最终读出','Final Mixer','mint','sliders','与普通层的残差读门采用同一类低秩结构。此处没有后续子层需要回写，所以不生成注入系数。','残差分支~4|瓶颈秩~'+R+'|输出宽度~'+H,b,'读出结果~B S H',
        residualRead,'使用独立的 hyper_connection_mixer 参数。','model','h = gated_read_only(streams)',finalMix,{open:'residual',openNode:'read'});
      add('lm','词表投影','Language Modeling Head','gold','output','把融合后的表示投影到补齐词表。逐 token 解码通常只需最新位置的分数。','词表大小~248,320|隐藏维度~'+H+'|权重绑定~独立投影',h,logits,
        tex`\ell_{t,j}=W_j^\top h_t`,'每个词表条目有一条投影向量。','head','logits = lm_head(hidden)',[lm]);
      add('sample','下一个词','Token Sampling','gold','token','运行时根据温度、Top-K、Top-P 等设置选择下一个 token。此处展示未施加额外掩码的温度采样。','词表维度~248,320|解码选择~由调用配置决定',logits,nextToken,
        tex`p_t=\operatorname{softmax}(\ell_t/\tau),\quad u_{t+1}\sim p_t`,'温度为正时使用该式。贪心解码直接取最大分数。','sample','p = softmax(last_logits / temperature)\ntoken = sample(p)');
      const mtpNote=`模型卡另列 ${exp?'4B':'2B'} MTP。仅统计此检查点 mtp.* 键为 ${billion(data.breakdown.mtp)} 个 BF16 元素，不含复用的输入、输出矩阵。`;
      add('draft','多词预测','MTP','pink','bolt','草稿模块融合主干末层的四路状态与新 token 嵌入。用同一个草稿层反复提出候选，由主模型验证。','独立层数~1|注意力~QSA|多步预测~复用同一层',b+'|'+nextToken,'草稿分数~B S V|草稿状态~B S C H',
        tex`(X',q)=\operatorname{MTP}(X,e_{t+1})`,'q 为草稿分布，X′ 供下一草稿步使用。','draft','x = fuse(streams, token_embedding)\ndraft = predict(x)\nreturn readout(draft), draft',suffix('mtp.','fc_embedding.weight fc_hidden.weight'),{art:'draft',open:'draft',note:mtpNote});
      add('draftToken','新词投影','MTP Token Input','pink','token','使用主干词嵌入表查出新 token，经过草稿侧预归一化和独立线性投影。四个分支共用这一份向量。','权重来源~主干嵌入|宽度~'+H,'新词 ID~B S','投影结果~B S H',
        tex`u=W_e\mathcal N(E_{\rm tok}[t])`,'MTP 没有单独的词嵌入表。','draft','u = fc_embedding(pre_norm(embed(ids)))',[embedding,'mtp.pre_fc_norm_embedding.weight','mtp.fc_embedding.weight']);
      add('draftHidden','多流投影','MTP Hidden Input','pink','layers','首步取主干最终读出前的多流表示。后续取上次草稿层的多流输出。四个分支共用同一隐藏投影矩阵。','分支数~4|共享投影~H × H',b,'多流投影~B S C H',
        tex`v_c=W_h\mathcal N_h(X)_c`,'主干 LM Head 使用的单流表示和这里的多流输入用途不同。','draft','v = fc_hidden(reshape(pre_norm(x), C,H))',suffix('mtp.','pre_fc_norm_hidden.weight fc_hidden.weight'));
      add('draftFuse','草稿输入融合','Residual Fusion','pink','layers','将 token 投影分别加到四路隐藏投影，作为独立草稿层的输入。','方式~分支广播相加|结果~4 × '+H,'投影结果~B S H|多流投影~B S C H','草稿层输入~B S C H',
        tex`Y_c=v_c+u`,'vLLM 参考实现将这次加法融合到草稿层的残差路径。','draft','x = v + u[...,None,:]');
      add('predict','草稿预测层','MTP Block','pink','bolt','一个完整的 QSA 与 MoE 解码层，独立保存其注意力、门控与专家权重。每步输出用于候选采样的读出结果和用于后续草稿的多流状态。','权重前缀~mtp.layers.0|层类型~full_attention → QSA|N-gram~无','草稿层输入~B S C H','读出~B S H|更新状态~B S C H',
        tex`X'=\mathcal F_{\rm MTP}(Y),\quad h'=\operatorname{Read}_{\rm MTP}(X')`,'一层可以运行多轮，迭代次数由推理设置决定。','draft','x = mtp_layer(x)\nreturn mtp_mixer(x),x',[mt+'self_attn.q_proj.weight',mt+'mlp.gate.weight'],{open:'draftLayer',note:mtpNote});
      add('draftAttn','草稿稀疏注意力','MTP · QSA','purple','search','草稿层用自己的残差读写门、QSA 索引和主投影。细节可对照主干 QSA 的同类计算。',`查询头~${N}|KV 头~2|索引头~4 / 1`,b,z,
        tex`Y'=\mathrm{GR}_{\rm QSA}^{\rm mtp}(Y)`,'下方的对照入口指向主干首次出现 QSA 的层。','draftLayer','y = residual(x, draft_qsa)',[...hcs(mt+'attn_hyper_connection.'),...[...idxWeights,...attWeights].map(k=>mt+'self_attn.'+k.slice(a.length))],{sources:[direct('主干 QSA','qsa','indexer',3)]});
      add('draftMoe','草稿专家层','MTP · MoE','purple','graph','草稿层独立计算 Top-K 路由与共享专家。专家矩阵存储在草稿层的 mlp 命名空间内。',`路由~${E} 选 ${K}|共享专家~1`,b,z,
        tex`X'=\mathrm{GR}_{\rm MoE}^{\rm mtp}(Y')`,'前馈宽度和专家数量与该版本语言主干一致。','draftLayer','draft_state = residual(y, draft_moe)',[...hcs(mt+'mlp_hyper_connection.'),...[...routerWeights,...sharedWeights].map(k=>mt+'mlp.'+k.slice(mlp.length))],{sources:[direct('主干 MoE','moe','route',3)]});
      add('draftRead','草稿读出','MTP Mixer','mint','sliders','独立读门把草稿状态变成单流采样输入。同时保留多流输出，供下一次草稿迭代。','采样表示~'+H+'|迭代状态~'+width,b,'采样表示~B S H|多流输出~B S C H',
        tex`(h',X')=(\operatorname{Read}_{\rm MTP}(X'),X')`,'这两个输出的通道数相差四倍。','draft','return mtp_mixer(state), state',mix('mtp.hyper_connection_mixer.'));
      add('proposal','候选词表分数','Shared LM Head','gold','output','草稿侧使用主干 LM Head 投影。候选 token 经验证前不能直接当作最终结果。','词表~248,320|复用~lm_head.weight',h,'草稿分数~B S V',
        tex`q=\operatorname{softmax}(W_{\rm lm}h')`,'展示未做采样修正的归一化分布。','draftOut','draft_logits = shared_lm_head(h)',[lm]);
      add('verify','主模型验证','Draft Verification','pink','bolt','验证阶段由主模型检查候选。普通贪心验证逐位对照最大分数。按分布验证时可按概率比接受。','主分布~p|草稿分布~q|执行方~推理引擎','主、草稿分布各~B S V|候选 ID~B S','接受前缀~B ≤S',
        tex`a(u)=\min(1,p(u)/q(u))`,'这里以逐 token 随机验证为例，q(u) 为正。','verify','accept = uniform() < min(1, p[token] / q[token])');

      return mods;
    }

    function makeGraph(view,i=0,mobile=false){
      const {nodes,edges,labels,groups,node,n,tensor,mark,path,line,arc,branch,chain,finish}=graphKit();
      const Hlabel='[B, S, '+H+']',wide='[B, S, 4, '+H+']';
      const sparse=layers[i].qsa;
      const base=4*Math.floor(i/4);
      const simple=(rows,w=390,gap=34,box=282)=>{chain(rows,w/2,gap,box);return finish(w)};
      const bridge=(y,top)=>{arc(150,y,257,top);arc(410,y,303,top)};
      const fork=(bottom,y)=>{arc(257,bottom,150,y);arc(303,bottom,410,y)};
      const input=[null,'子层输入',Hlabel],output=[null,'子层输出',Hlabel];
      if(view==='overview'){
        const tile=(id,x,y,w,h,title,sub,badge='')=>node(id,x,y,w,h,title,sub,'main',badge);
        tile('text',150,49,232,74,'文本输入','Token IDs');
        tile('visual',444,49,232,74,'图像与视频','ViT · 27 layers');
        tile('fusion',297,163,270,72,'多模态融合','Embedding Fusion');
        tile('ngram',150,282,250,78,'N-gram 嵌入','Bigram · Trigram');
        tile('expandHC',444,282,246,78,'四路展开','Gated Residual');
        tile('stack',297,411,346,90,'混合主干','GDN ×3 · QSA ×1','×'+(L/4)+' 组');
        tile('out',150,550,238,74,'输出头','LM Head');
        tile('draft',444,550,246,74,'多词预测','MTP','×1');
        arc(164,86,264,127);arc(444,86,330,127);
        line(95,86,243,'shared');mark(95,170,'ID','blue');
        arc(343,199,444,243);mark(444,216,Hlabel);
        arc(150,321,242,366,'shared');arc(444,321,352,366);
        mark(164,350,'仅 L1','blue');mark(436,350,'4 × H');
        arc(244,456,150,513);arc(348,456,444,513);
        mark(184,478,'读出');mark(416,478,'四路状态');
        path('M269 550H321','draft');mark(295,533,'新词','pink');
        const stretch=mobile?1.28:1;
        if(mobile){
          for(const nd of nodes){nd.y*=stretch;nd.h*=stretch}
          for(const t of labels)t.y*=stretch;
          for(const e of edges)e.t='scale(1 '+stretch+')';
        }
        return finish(594,603*stretch);
      }
      if(view==='input'){
        tensor(150,52,'文本与占位符','[B, S]');tensor(410,52,'图像与视频','[P, 3, 2, 16, 16]');
        line(150,75,133);line(410,75,133);
        n('text',150,162,'文本嵌入',Hlabel,216);
        n('visual',410,162,'视觉编码器','[P/4, '+H+']',220);
        bridge(191,254);
        n('fusion',280,283,'替换视觉占位','248056 · 248057',270);
        line(280,312,359);
        n('expandHC',280,388,'展开残差流','H → 4H',270);
        line(280,417,464);tensor(280,487,'主干输入',wide,256);
        return finish(560,540);
      }
      if(view==='vision'){
        chain([[null,'时空块','[P, 3, 2, 16, 16]'],['patch','3D Patch Embedding','1,536 → 1,152'],
          ['vpos','视觉位置插值','48 × 48 grid'],['vatt','视觉注意力','16 heads · 72 dim'],
          ['vffn','视觉前馈','1,152 → 4,304 → 1,152'],['merge','2 × 2 Patch Merge','4,608 → '+H],[null,'视觉位置','[P/4, '+H+']']],215,38,282);
        groups.push([47,nodes[3].y-49,336,194,'×27']);
        return finish(430);
      }
      if(view==='group'){
        const rows=[[null,'四路残差输入',wide]];
        for(let j=0;j<4;j++){
          const prefix='L'+(base+j);
          const plus=layers[base+j].ple;
          rows.push(['slot'+j,prefix+' · '+(j===3?'QSA':'GDN')+' + MoE',plus?'首组额外注入 N-gram':j===3?'微块选位 · 分组查询':'状态递推 · 门控写回']);
        }
        rows.push([null,'四路残差输出',wide]);
        chain(rows,217,40,282);
        groups.push([48,nodes[1].y-49,338,392,'G'+(base/4+1)]);
        return finish(434);
      }
      if(view==='layer'){
        const ple=layers[i].ple;
        const rows=[[null,'四路残差',wide]];
        if(ple)rows.push(['ngram','N-gram 注入','L1 · 2-gram + 3-gram']);
        rows.push(['attRead','注意力读门','4H → H'],['attn',sparse?'Qwen Sparse Attention':'Gated DeltaNet',sparse?'512 个完整块 + 尾部':'16 QK · '+D+' V'],
          ['attWrite','注意力写回','4 × scalar'],['ffRead','专家读门','4H → H'],['ffn','混合专家',E+' 选 '+K+' + 1 共享'],['ffWrite','专家写回','4 × scalar'],[null,'下一层输入',wide]);
        chain(rows,242,28,280);
        const y=k=>nodes.find(m=>m.id===k).y;
        branch(102,y('attRead'),42,y('attWrite'));mark(43,y('attn'),'残差');
        branch(382,y('ffRead'),442,y('ffWrite'));mark(442,y('ffn'),'残差');
        return finish(484);
      }
      if(view==='ple'){
        tensor(150,51,'原始 Token IDs','[B, S]');
        tensor(410,51,'L1 输入',wide,220,true);
        line(150,74,122);n('hash',150,151,'短语哈希','2 阶 + 3 阶 · 16 头');
        line(150,180,226);n('lookup',150,255,'分头查表','16 × '+hashWidth);
        line(410,74,342,'shared');mark(410,195,'逐支归一化','blue');
        arc(150,284,360,342);n('match',390,371,'分支匹配','4 keys · 1 value',246);
        arc(390,400,280,463);n('local',280,492,'空洞短卷积','kernel 4 · dilation 3',270);
        path('M520 51H531Q543 51 543 63V480Q543 492 531 492H415','skip');
        line(280,521,567);tensor(280,590,'注意力前的残差流',wide,248);
        return finish(574,643);
      }
      if(view==='residual'){
        tensor(280,42,'原始四路残差',wide,236);
        line(280,65,108);n('normalize',280,137,'逐支 RMSNorm','4 groups · '+H,256);
        fork(166,226);n('read',150,255,'逐元素读门','4H → '+R+' → 4H');
        n('coeff',410,255,'标量写门','4H → 4');
        line(150,284,341);n('sub',150,370,'子层计算','Attention / MoE');
        arc(150,399,250,461);arc(410,284,310,461);
        mark(410,343,'写入系数');
        n('inject',280,490,'按分支写回','X + b ⊗ output',256);
        path('M398 42H525Q537 42 537 54V478Q537 490 525 490H408','skip');
        line(280,519,560);tensor(280,583,'更新后残差',wide,236);
        return finish(566,630);
      }
      if(view==='gdn'){
        tensor(280,43,'子层输入',Hlabel);line(280,66,106);
        n('proj',280,135,'线性投影','QKV · z · a · b',262);fork(164,228);
        n('conv',150,257,'因果短卷积','Kernel 4 + SiLU');n('controls',410,257,'衰减与更新','α · β');
        bridge(286,357);n('recurrent',280,386,'门控增量递推',D+' × 128 × 128',270);
        line(280,415,459);n('gout',280,488,'归一化与输出门',inner+' → '+H,270);
        path('M411 135H530Q542 135 542 147V476Q542 488 530 488H415','shared');mark(540,327,'z','blue');
        line(280,517,560);tensor(280,583,'子层输出',Hlabel);
        return finish(574,634);
      }
      if(view==='delta'){
        tensor(150,45,'Q / K','16 × 128');tensor(410,45,'上一位置的状态',D+' × 128 × 128',220,true);
        line(150,68,121);line(410,68,121,'shared');
        n('unit',150,150,'归一化与展开','Q, K → '+D+' heads');
        n('decay',410,150,'衰减历史','α × State');bridge(179,253);
        n('error',280,282,'增量误差','β × (V − Prediction)',268);
        line(280,311,357);n('update',280,386,'秩一写入','State + K ⊗ Δ',268);
        line(280,415,461);n('stateRead',280,490,'新状态读出','Q × State',268);
        path('M37 150H27Q15 150 15 162V478Q15 490 27 490H146','shared');
        path('M523 150H533Q545 150 545 162V374Q545 386 533 386H414','skip');
        mark(48,322,'Q');mark(519,307,'状态');
        line(280,519,565);tensor(280,588,'单步读出','[B, '+D+', 128]');
        return finish(570,640);
      }
      if(view==='qsa'){
        tensor(300,43,'子层输入',Hlabel);
        arc(276,66,165,128);arc(324,66,435,128);
        n('qproj',165,157,'查询与门控',N+' × (256 + 256)');
        n('kvcache',435,157,'原始键值','2 KV × 256');
        arc(165,186,140,264);arc(435,186,190,264);
        n('position',165,293,'M-RoPE','64 / 256 dim');
        n('indexer',435,293,'微块索引','4 Q · 1 K · 128',250);
        path('M408 43H568Q580 43 580 55V281Q580 293 568 293H560','shared');
        mark(565,225,'H','blue');
        arc(165,322,272,398);arc(435,322,328,398);
        mark(159,353,'Q · KV');mark(435,353,'位置集合');
        n('score',300,427,'稀疏注意力聚合',N+' Q · 2 KV',260);
        line(300,456,524);n('qout',300,553,'门控与输出投影',qwidth+' → '+H,260);
        path('M52 157H32Q20 157 20 169V541Q20 553 32 553H170','shared');
        mark(48,453,'门向量','blue');
        return finish(600,618);
      }
      if(view==='index'){
        chain([input,['indexProj','索引 Q / K 投影','4 Q + 1 K · 128 dim'],
          ['pack','微块分组','4 tokens / block'],['pool','索引键池化','Mean → Norm → RoPE'],
          ['rank','微块评分','4 heads · ReLU · Sum'],['top','选块与尾部','512 blocks + tail'],[null,'原始 KV 位置','A ≤ 2,051']],235,34,278);
        branch(96,nodes[1].y,38,nodes[4].y,'shared');mark(40,nodes[2].y+40,'Q','blue');
        branch(374,nodes[2].y,432,nodes[5].y,'shared');mark(432,nodes[3].y+42,'尾部','blue');
        return finish(470);
      }
      if(view==='scores'){
        tensor(150,50,'主键值缓存','[B, T, 2, 256]',224,true);
        tensor(410,50,'微块索引结果','[B, S, A]',224,true);bridge(73,139);
        n('gather',280,168,'按位置取值','原始 token 级 KV',266);
        line(280,197,264);n('softmax',280,293,'分组注意力','缩放 · Softmax',266);
        line(280,322,389);n('aggregate',280,418,'值向量聚合','V · '+N+' heads',266);
        branch(413,168,499,418,'shared');mark(499,293,'V','blue');
        line(280,447,514);tensor(280,537,'头输出','[B, S, '+N+', 256]');
        return finish(560,597);
      }
      if(view==='moe'){
        tensor(280,48,'子层输入',Hlabel);fork(71,134);
        n('route',150,163,'路由选择',E+' 选 '+K);
        n('shared',410,163,'共享专家','SwiGLU · '+F);
        line(150,192,253);n('experts',150,282,'路由专家','SwiGLU · '+F);
        arc(150,311,257,386);arc(410,192,303,386);mark(410,282,'独立门控');
        n('combine',280,415,'专家合并','Scatter · Sum',264);line(280,444,500);
        tensor(280,523,'MoE 输出',Hlabel);
        return finish(560,576);
      }
      if(view==='expert')return simple([[null,'分配到该专家的输入','[M, '+H+']'],['gateUp','双路线性投影','Gate + Up'],
        ['swiglu','SwiGLU','SiLU(g) × u'],['down','下投影与加权',F+' → '+H],[null,'专家输出','[M, '+H+']']]);
      if(view==='head')return simple([[null,'最终四路残差',wide],['finalMix','最终读出','4H → H'],['lm','词表投影',H+' → 248,320'],
        ['sample','选择下一个词','Token Sampling'],[null,'Token ID','[B, 1]']]);
      if(view==='draft'){
        tensor(150,47,'新 token','[B, S]');tensor(410,47,'主干或上轮多流状态',wide,224,true);
        line(150,70,123);line(410,70,123,'shared');
        n('draftToken',150,152,'新词投影','H → H');n('draftHidden',410,152,'多流投影','4H → 4H');
        bridge(181,244);n('draftFuse',280,273,'残差融合','广播到 4 路',274);
        line(280,302,348);n('predict',280,377,'草稿层','QSA + MoE · ×1',274);
        line(280,406,452);n('proposal',280,481,'候选词表分数','共享 LM Head',274);
        line(280,510,556);n('verify',280,585,'主模型验证','逐位接受 / 拒绝',274);
        path('M417 377H532Q544 377 544 365V59Q544 47 532 47H522','draft');mark(503,260,'下一步','pink');
        return finish(572,650);
      }
      if(view==='draftLayer')return simple([[null,'草稿层输入',wide],['draftAttn','草稿 QSA','Gated Residual'],
        ['draftMoe','草稿 MoE',E+' 选 '+K+' + 1 共享'],['draftRead','草稿读出','Final Mixer'],[null,'采样 / 下一轮','H · 4H']]);
      throw Error('未知视图 '+view);
    }

    const groupsCount=L/4;
    const metrics=[
      ['主干参数',main,`官方语言主干口径。模型卡另列约 ${extra} N-gram 表。检查点汇总含视觉、草稿和短语表，共 ${billion(Object.values(data.breakdown).reduce((a,b)=>a+b,0))} 个 BF16 元素。`],
      ['激活参数',active,'官方模型卡的每 token 激活量级。短语查表容量与主干计算量分别列出。'],
      ['原生上下文',exp?'256K':'1M',exp?'原生 262,144 token，模型卡说明可扩展到 1,000,000 token。':'配置原生上限为 1,048,576 token。'],
      ['主干层数',String(L),`${groupsCount} 个四层组。每组先 3 层 GDN，再 1 层 QSA。MTP 草稿层单独计数。`],
      ['路由专家',E+' <i>选</i> '+K,`另有 1 个共享专家，专家中间层宽度为 ${F}。`],
      ['N-gram 表',extra,'模型卡标称容量。实际索引中 128 份哈希表的 BF16 元素总量为 '+billion(data.breakdown.ngram)+'。']
    ];
    const facts=[
      ['语言宽度',fmt(H)],['残差流','4 路 · 读门秩 '+R],['视觉塔','27 层 · 1,152 维'],
      ['GDN 查询 / 值头','16 / '+D],['QSA 查询 / KV 头',N+' / 2'],['索引预算','512 块 × 4 token，另加尾部'],
      ['MTP · 模型卡',exp?'4B':'2B'],['仅 mtp.* 张量',billion(data.breakdown.mtp)],['视觉张量',billion(data.breakdown.vision)],
      ['索引条目',fmt(data.keys)+' 项 · '+data.count+' 个分片'],['数据字节数',fmt(data.bytes)],['版本',data.rev.slice(0,7)]
    ];
    const config=data.config;
    const aliases={hidden_size:'H',num_hidden_layers:'L',hc_count:'C',hc_lowrank:'R',num_attention_heads:'N',
      linear_num_value_heads:'D',linear_num_key_heads:'Q',num_experts:'E',num_experts_per_tok:'K',moe_intermediate_size:'F',
      shared_expert_intermediate_size:'F',vocab_size:'V',ple_embed_dim:'H'};
    const nav=[
      {label:'输入与嵌入',ic:'input',tone:'mint',view:'input',children:[
        {label:'文本嵌入',view:'input',node:'text'},{label:'视觉编码器',view:'vision',badge:'×27'},
        {label:'多模态融合',view:'input',node:'fusion'}]},
      {label:'四层混合组',ic:'layers',tone:'blue',view:'group',badge:'×'+groupsCount,expanded:true,children:[
        {label:'首组 GDN',view:'layer',layer:0,range:[0,2],badge:'L0 – 2'},
        {label:'首组 QSA',view:'layer',layer:3,range:[3,3],badge:'L3'},
        {label:'后续混合层',view:'layer',layer:4,range:[4,L-1],badge:'L4 – '+(L-1)},
        {label:'N-gram 嵌入',view:'ple',layer:1,badge:'L1'}
      ]},
      {label:'输出头',ic:'output',tone:'gold',view:'head'},
      {label:'多词预测',view:'draft',badge:'MTP',tone:'pink',ic:'bolt',children:[
        {label:'草稿层',view:'draftLayer',badge:'×1'},{label:'主模型验证',view:'draft',node:'verify'}]},
      {section:'通用模块'},
      {label:'门控残差',view:'residual',ic:'sliders',tone:'mint',badge:'GR'},
      {label:'线性注意力',view:'gdn',ic:'wave',tone:'blue',badge:'GDN',children:[
        {label:'状态递推',view:'delta'},{label:'输出门',view:'gdn',node:'gout'}]},
      {label:'稀疏注意力',view:'qsa',ic:'graph',tone:'purple',badge:'QSA',expanded:true,children:[
        {label:'微块索引',view:'index',badge:'Top-512'},{label:'选块与聚合',view:'scores'}]},
      {label:'混合专家',ic:'chip',tone:'purple',view:'moe',badge:'MoE',children:[
        {label:'专家前馈',view:'expert'},{label:'共享专家',view:'moe',node:'shared'}]}
    ];
    const links=[
      ['模型配置',file(data,'config.json'),'settings'],['实现',modelCode(data),'code'],['vLLM',vlRoot+'models/qwen4_exp/nvidia/model.py#L265-L437','github'],['Hugging Face',hf(data),'hf']
    ];
    registerModel({
      highlights:[['四层分组','group','slot1',0],['N-gram','ple','lookup',1],['QSA 选块','index','top',3]],
      guide(view,i){
        if(view==='group'){
          const base=i-i%4;
          return layerGuide(view,[0,4,L-4].map(j=>[j+i%4,'L'+j+' – '+(j+3),view,null,'第 '+(j/4+1)+' 组']),
            '第 '+(base/4+1)+' / '+L/4+' 组 · 前三层更新状态，第四层检索 KV。'+(!base?'仅 L1 注入短语嵌入。':'本组无短语注入。'),'代表组');
        }
        if(view==='layer'){
          const b=i-i%4;
          return layerGuide(view,layers.slice(b,b+4).map(l=>[l.id,l.mode]),
            (layers[i].ple?'先注入 N-gram。':'')+(layers[i].qsa?'按微块检索，回读原始 KV。':'GDN 递推更新状态。')+'前馈从 '+E+' 个专家选 '+K+' 个，另有 1 个共享专家。');
        }
      },
      examples:{index:{
        label:'可见长度 T',min:1,max:tc.max_position_embeddings,initial:4099,
        presets:[[7,'短序列'],[2048,'满预算'],[4099,'有尾段']],
        run(T){
          const complete=Math.floor(T/4),keep=Math.min(512,complete),tail=T%4,total=keep*4+tail;
          return {mask:{label:'未满微块',count:4,used:tail},note:'T = '+fmt(T)+' · 均值池化只用于选块，展开后回读 '+fmt(total)+' 个原始 KV 位置。',
            sub:{pack:fmt(complete)+' 个整块 + '+tail+' 位',rank:'评分 '+fmt(complete)+' 个微块',top:keep+' × 4 + '+tail+' = '+fmt(total)},
            rows:[['可见长度 T',fmt(T)],['选中整块 / 尾部',keep+' / '+tail+' 位']],last:{sub:'A = '+fmt(total)}};
        }
      }},
      series:'Qwen',released:exp?'2026-08-26':'2026-12-04',
      id:name.toLowerCase(),name,logo:'qwen',links,
      summary:`${main} · 激活 ${active} · ${L} 层 · ${exp?'架构预览':'1M'}`,
      about:`按 Qwen 官方 ${name} 检查点 ${data.rev.slice(0,7)} 的配置、索引和全部 ${data.count} 个分片的文件头整理。层号从零开始。${exp?'这是 Qwen4 的架构预览，区别于托管的 Qwen3.8-Flash 服务。':'包含更新后的 MTP 权重。'}`,
      resources:[docs,paper,diagram,card(data),['权重索引',weights.indexUrl],
        ['vLLM · 多词预测',draftFile],['vLLM · 两种架构映射',vlRoot+'model_executor/models/registry.py#L651-L658']],
      metrics,facts,config,symbols,weights,
      configSymbol:k=>/^(vision_config|视觉)\./.test(k)?(k.endsWith('hidden_size')?'I':'—'):
        k.includes('.mtp.')?'—':aliases[k.split('.').at(-1)]||'—',
      configClass:k=>/^(vision|video|image)_/.test(k)?'视觉':/\.mtp/.test(k)?'MTP':/ngram|ple_/.test(k)?'N-gram':
        /indexer_|rope_|attention|key_value|head_dim/.test(k)?'QSA / GDN':/experts?|router|moe/.test(k)?'MoE':'主干',
      expertCount:tc.num_experts,visionCount:data.config.vision_config.depth,
      codeVersion:data.rev.slice(0,7),codeAction:'查看伪代码',
      codeNote:'按计算语义编写的教学伪代码。主干链接定位 Transformers 参考实现，多词预测与采样参考 vLLM。具体后端可融合多个步骤。',
      views,startNode,parents,nav,catalog,makeGraph,layers,layerViews,validLayer,entry:'layer',defaultLayer:0,
      headerTitle:(view,i)=>view==='layer'?(layers[i].qsa?'QSA 主干层':'GDN 主干层'):views[view],
      scheduleDescription:`按检查点顺序列出 ${L} 个主干层。GDN+ 表示首组第 2 层额外注入短语表，QSA 对应配置中的 full_attention。`,
      scheduleColumns:['组号','短语表','注意力状态','激活专家'],
      scheduleHead:'逐层配置',scheduleNote:'第 2 层的配置值为 2，权重键为 layers.1。MTP 独立于主干。',
      bands:[{name:'首组 · 含 N-gram',from:0,to:3},{name:'其余 '+(groupsCount-1)+' 组',from:4,to:L-1}],
      legend:'短语索引与注入',searchLayers:[0,1,3,L-1]
    });
  }
  install(small);
  install(preview);
})();
