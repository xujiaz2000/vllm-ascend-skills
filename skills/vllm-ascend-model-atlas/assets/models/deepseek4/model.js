"use strict";
// Use the checkpoint's actual compress_ratios, including the separate final MTP entry.
(()=>{
const tx=String.raw;
const report='https://arxiv.org/abs/2606.19348';
const backend='https://github.com/vllm-project/vllm/blob/5f7b3c4f6110c5c0153b35e9f37316767eb62861/vllm/models/deepseek_v4/';
const implementations={
  main:['nvidia/model',848,'DeepseekV4Model'],att:['attention',137,'DeepseekV4Attention'],
  idx:['attention',896,'DeepseekV4Indexer'],comp:['compressor',262,'DeepseekCompressor'],
  moe:['nvidia/model',211,'DeepseekV4MoE'],ff:['nvidia/model',132,'DeepseekV4MLP'],
  hc:['nvidia/model',593,'DeepseekV4DecoderLayer'],mtp:['nvidia/mtp',76,'DeepSeekV4MultiTokenPredictorLayer']
};
const views={overview:'架构总览',input:'输入与嵌入',layer:'解码层',attention:'混合注意力',query:'查询投影',compress:'KV 压缩器',indexer:'稀疏选位',sparse:'稀疏注意力核',proj:'分组输出',moe:'DeepSeekMoE',router:'专家路由',routed:'路由专家',shared:'共享专家',hc:'四流 mHC',head:'输出头',mtp:'多 Token 预测'};
const startNode={overview:'decoder',input:'embedding',layer:'attention',attention:'kv',query:'lowQ',compress:'pool',indexer:'rank',sparse:'sink',proj:'group',moe:'gate',router:'select',routed:'act',shared:'act',hc:'sinkhorn',head:'collapse',mtp:'mergeDraft'};
const parents={input:['overview','input'],layer:['overview','decoder'],attention:['layer','attention'],query:['attention','query'],compress:['attention','compress'],indexer:['attention','indexer'],sparse:['attention','sparse'],proj:['attention','projection'],moe:['layer','moe'],router:['moe','gate'],routed:['moe','routed'],shared:['moe','shared'],hc:['layer','pre'],head:['overview','head'],mtp:['overview','draft']};
const names={0:'SWA',4:'CSA',128:'HCA'};
const split=s=>s.split('|').map(pair=>pair.split('~'));
for(const size of ['Flash','Pro']){
  const cp=v4Data[size],cfg=cp.config,flash=size==='Flash',name='DeepSeek-V4-'+size;
  const {num_hidden_layers:L,num_hash_layers:hashEnd,hidden_size:H,num_attention_heads:N,n_routed_experts:E,moe_intermediate_size:F,index_topk:K,q_lora_rank:R,o_groups:G,routed_scaling_factor:A,compress_ratios:ratios}=cfg;
  const total=flash?'284B':'1.6T',active=flash?'13B':'49B';
  const home='https://huggingface.co/deepseek-ai/'+name;
  const hub=home+'/blob/'+cp.rev+'/',version=cp.rev.slice(0,7);
  const idxURL=hub+'model.safetensors.index.json',confURL=hub+'config.json';
  const normalize=k=>k.replace(/\.experts\.\d+\./,'.experts.#.');
  const weights={
    files:cp.files,dtypes:[...new Set(cp.shapes.map(row=>row[0]))],indexUrl:idxURL,
    note:'路由专家以 I8 打包，每字节含两个 FP4 元素。缩放因子独立存储。',
    keys(){
      const arr=[];
      for(const key of Object.keys(cp.groups)){
        if(key.includes('#'))for(let j=0;j<E;j++)arr.push(key.replace('#',j));
        else arr.push(key);
      }
      return arr;
    },
    shard(k){
      const g=cp.groups[normalize(k)]?.[1];
      return cp.files[Array.isArray(g)?g[+k.split('.experts.')[1].split('.')[0]]:g];
    },
    meta:k=>cp.shapes[cp.groups[normalize(k)][0]],url(k){return hub+this.shard(k)}
  };
  const bind=key=>{
    const [type,dims]=weights.meta(key);
    const dtype=({I8:'FP4',F8_E4M3:'FP8',F8_E8M0:'E8M0',F32:'FP32'})[type]||type;
    return {key,shape:type==='I8'?[dims[0],2*dims[1]]:dims,dtype};
  };
  const layers=ratios.slice(0,L).map((ratio,id)=>{
    const mode=names[ratio],hash=id<hashEnd;
    const routing=hash?'Token ID 查表':'偏置 Top-6';
    const scope=ratio===4?'Top-'+K:ratio?'所有完整块':'仅窗口';
    return {id,ratio,mode,hash,color:ratio===4?'blue':ratio?'purple':'teal',note:mode+' · '+routing,flag:hash?'H':'',detail:['128',ratio?'×'+ratio:'—',scope,routing]};
  });
  const count=r=>layers.filter(l=>l.ratio===r).length;
  const arch=(flash?'2 层 SWA，':'')+count(4)+' 层 CSA，'+count(128)+' 层 HCA';
  const symbols={B:['B','批大小'],S:['S','本次处理的序列长度'],T:['T','含当前词元的可见长度'],Pkv:['Pkv','KV 表槽位数，预填充为 S 加已完成块数，解码时按窗口与压缩区分配'],H:[H,'主干隐藏宽度'],V:[cfg.vocab_size,'词表大小'],C:[4,'mHC 残差流数'],N:[N,'查询头数'],D:[512,'每头维度与共享 KV 宽度'],R:[R,'查询低秩维度'],G:[G,'输出分组数'],J:[1024,'每组输出秩'],E:[E,'路由专家总数'],F:[F,'专家中间宽度'],K:[K,'CSA 检索上限'],I:[64,'索引头数'],P:[128,'索引维度'],W:[128,'局部窗口长度'],M:['M','已完成的压缩块数'],U:['U','本次参与注意力的槽位数'],Z:['Z','单条压缩路径的投影宽度'],A:[A,'路由缩放系数']};
  const code=([a,b,f='model'])=>({n:f+'.py · L'+a+'–'+b,code:v4Data[f].slice(a-1,b).join('\n'),a,b,f,url:hub+'inference/'+f+'.py#L'+a+'-L'+b,label:'官方实现 ↗'});
  function catalog(i,expert=0,_vision=0,view='overview'){
    const {ratio:r,hash,mode}=layers[i],isCSA=r===4;
    const p='layers.'+i+'.',a=p+'attn.',f=p+'ffn.',comp=a+'compressor.',idx=a+'indexer.',u='mtp.0.';
    const spec={};
    const impl=(type)=>{
      const [file,line,klass]=implementations[type];
      return {name:klass,version:'5f7b3c4',label:file+'.py · L'+line,url:backend+file+'.py#L'+line};
    };
    function add(id,title,en,tone,ic,desc,rows,ins,outs,eqs,snips,keys=[],options={}){
      const {ref='main',...rest}=options;
      spec[id]={id,title,en,tone,ic,desc,rows:split(rows),ins:split(ins),outs:split(outs),eqs,snips:snips.map(code),w:keys.map(bind),implementation:impl(ref),links:[['技术报告',report],['配置',confURL]],...rest};
    }
    const norm=[tx`\mathrm{RMSNorm}(x)=\frac{g\odot x}{\sqrt{\mathrm{mean}(x^2)+10^{-6}}}`,'按最后一维归一化，再乘可学习的缩放向量。'];
    const hcEq=[tx`X'_{j}=b_j f\!\left(\sum_{k=1}^4 a_k X_k\right)+\sum_{k=1}^4 C_{kj}X_k`,'读出向量 a 将四路残差汇为一路。分支输出经 b 写回，原残差通过混合矩阵 C 传递。'];
    const mixEq=[tx`\mathcal I_t=\mathcal W_t\cup\mathcal C_t,\quad|\mathcal W_t|\le128`,'滑窗覆盖原始词元，另一组地址指向当前层已生成的压缩条目。两部分的地址空间互不重叠。'];
    const poolEq=[tx`c_{j,d}=\sum_{k\in B_j}\mathrm{softmax}_{k}(s_{k,d})\,v_{k,d}`,'在块内沿时间轴做 softmax。每个通道有自己的池化权重。'];
    const sinkEq=[tx`o_h=\frac{\sum_{j\in\mathcal I_t}e^{q_h^\top k_j/\sqrt{512}}k_j}{e^{s_h}+\sum_{j\in\mathcal I_t}e^{q_h^\top k_j/\sqrt{512}}}`,'每头的可学习 sink 只计入分母。共享 KV 向量既参与打分也作为值读出。'];
    const ffEq=[tx`y=E_s(x)+\sum_{e\in\mathcal E_t}w_eE_e(x)`,'共享专家始终执行，另外六个专家按路由权重加和。'];
    const actEq=[tx`u=\mathrm{SiLU}(\min(W_1x,10))\odot\mathrm{clip}(W_3x,-10,10)`,'门分支只限制上界，上投影同时限制上下界。路由专家在下投影前乘路由权重。'];
    const routeEq=[tx`s_e=\sqrt{\mathrm{softplus}((W_gx)_e)},\qquad w_e=`+A+tx`\frac{s_e}{\sum_{j\in\mathcal E_t}s_j}`,'直接使用原始分数归一化。偏置只用于需要动态选专家的层。'];
    const rankEq=[tx`z_{t,j}=\sum_{h=1}^{64}\frac{(W_s x_t)_h}{\sqrt{64\cdot128}}\,[q_{t,h}^{\top}k_j]_+`,'64 个打分头共享压缩索引键。先取内积的正部，再按头加权并求和。'];
    const headEq=[tx`\ell=W_{\mathrm{vocab}}\,\mathrm{RMSNorm}(h_{\mathrm{last}})`,'官方参考实现取当前片段最后一个位置生成完整词表的 logits。'];
    const hcWeights=side=>['fn','base','scale'].map(k=>p+'hc_'+side+'_'+k);
    const attDesc=!r?'当前层只访问最近 128 个位置，使用基础 RoPE。':isCSA?'局部窗口保留最近 128 个词元。长程路径每 4 个位置写入一个压缩向量，由独立索引器挑选最多 '+K+' 个。':'局部窗口之外，每 128 个词元生成一个全局条目。该层读取所有已完成的压缩块，无需训练索引器。';
    const routeDesc=hash?'根据输入词元 ID 查表得到六个专家的编号，路由分数仍由当前隐藏状态计算。':'对路由分数加负载均衡偏置来选六个专家，再从未加偏置的分数中取值。';
    const routerKeys=[f+'gate.weight',f+'gate.'+(hash?'tid2eid':'bias')];
    const txt='隐藏状态~B S H',hc='四流残差~B S C H',logits='词表分数~B V';
    const ctxRow='主干宽度~'+fmt(H)+'|残差流~4|词表~129,280';
    add('input','文本输入','Text Tokens','mint','token','输入是分词后的词元编号。前 3 个解码层还会把原始编号作为哈希路由的查表键。','词表大小~129,280|BOS / EOS~0 / 1|输入模态~文本','词元编号~B S','嵌入向量~B S H|路由 ID~B S',[[tx`x_t=E[\mathrm{id}_t]`,'同一个词元编号用于嵌入查表和早期的专家指派。']],[[802,807],[576,580]],['embed.weight'],{art:'text',open:'input'});
    add('embed','嵌入与扩流','Embedding & Expansion','teal','input','每个词元先映射到一个宽度为 '+fmt(H)+' 的向量，再复制为四路初始状态。流间差异由每层的动态混合逐渐形成。',ctxRow,'词元编号~B S',hc,[[tx`X^{(0)}_t=\mathbf 1_4\otimes E[\mathrm{id}_t]`,'四条流的初始值相同。']],[[802,805]],['embed.weight'],{art:'fuse',open:'input',openNode:'expand'});
    add('decoder','解码器','Transformer Blocks','blue','layers',name+' 有 '+L+' 个因果解码层。'+arch+'。每层包含注意力、混合专家和两组独立的 mHC。点击色条可查看相应层。','主干层~L0 – L'+(L-1)+'|CSA / HCA~'+count(4)+' / '+count(128)+'|仅滑窗~'+count(0)+'|哈希路由~L0 – L2|路由专家~'+E+' 选 6|隐藏宽度~'+fmt(H),hc+'|词元编号~B S',hc,[hcEq,ffEq],[[802,809],[688,700]],[],{art:'decoder',open:'layer',range:[0,L-1],sources:[['L0 · '+names[ratios[0]],'layer','attention',0],['L2 · CSA','attention','indexer',2],['L3 · HCA','attention','compress',3]]});
    add('head','输出头','Language Model Head','gold','output','主干末端以单独的门控读出四流特征，经过 RMSNorm、独立词表投影，得到下一词元的分数。','权重绑定~输入与输出独立|输出类别~129,280|检查点精度~BF16',hc,logits,[headEq],[[718,735]],['hc_head_fn','norm.weight','head.weight'],{art:'out',open:'head'});
    add('draft','多 Token 预测','Multi-Token Prediction','pink','bolt','独立 MTP 块接收主干隐藏状态和后续词元嵌入。它共享输入嵌入与输出投影，拥有自己的注意力、MoE 和 mHC 参数。','附加块~1|压缩率尾项~0 · 仅滑窗|共享~embed / head|计入主干层数~否',hc+'|候选词元~B S',logits,[[tx`X_{\rm mtp}=W_e\,\mathrm{Norm}(e)+W_h\,\mathrm{Norm}(X)`,'词元嵌入投影沿四流维广播相加。']],[[789,793],[756,766]],[u+'e_proj.weight',u+'h_proj.weight'],{art:'draft',open:'mtp',ref:'mtp'});
    add('embedding','词表查找','Parallel Embedding','mint','token','参考实现在词表维切分。各并行进程计算本地命中的行，再把结果相加。','词表行数~129,280|向量宽度~'+fmt(H)+'|权重精度~BF16','词元编号~B S',txt,[[tx`e_t=\sum_p\mathbf 1\{i_t\in V_p\}\,E_p[i_t-o_p]`,'只有词元所在的词表分片提供非零的嵌入向量。']],[[83,105]],['embed.weight']);
    add('expand','初始化四流','HC Expansion','teal','layers','在序列与隐藏轴之间插入残差流轴。后续子层按词元动态读写这四条流。',ctxRow,txt,hc,spec.embed.eqs,[[802,807]],[],{open:'hc',ref:'hc'});
    add('pre','注意力前混合','Attention HC Pre','blue','wave','四流计算动态读出权重并合并为一条输入。另存写回门和残差混合矩阵，送往注意力后混合。','读出通道~4|动态系数~4 + 4 + 16|归一化~RMSNorm',hc,txt+'|写回门~B S C|混合矩阵~B S C C',[hcEq,norm],[[673,681],[688,692]],[...hcWeights('attn'),p+'attn_norm.weight'],{open:'hc',ref:'hc'});
    add('attention',mode+' 注意力',({SWA:'Sliding Window Attention',CSA:'Compressed Sparse Attention',HCA:'Heavily Compressed Attention'})[mode],r===128?'purple':'blue','graph',attDesc,'当前层~L'+i+'|窗口~128|压缩比~'+(r||'不压缩')+'|查询头~'+N+'|共享 KV 头~1|全局候选~'+(isCSA?'Top-'+K:r?'全部完整块':'无'),txt,txt,[r?mixEq:[tx`\mathcal I_t=\{\max(0,t-127),\ldots,t\}`,'只读当前词元及其前面至多 127 个词元。'],sinkEq],[[495,515],[517,543]],[a+'attn_sink',a+'wkv.weight'],{open:'attention',ref:'att'});
    for(const [id,att] of [['post',true],['write',false]]){
      add(id,(att?'注意力':'前馈')+'后混合',att?'Attention HC Post':'FFN HC Post','teal','wave','把子层输出按写回门分发到四路，同时把旧残差按近似双随机矩阵重新混合。两项相加构成下一状态。','写回门~4|组合矩阵~4 × 4|分支~'+(att?'Attention':'MoE'),hc+'|分支输出~B S H|写回门~B S C|混合矩阵~B S C C',hc,[hcEq],[[683,686],att?[688,693]:[695,700]],hcWeights(att?'attn':'ffn'),{open:'hc',openNode:'scatter',ref:'hc'});
    }
    add('preFF','前馈前混合','FFN HC Pre','purple','wave','在注意力写回后的四条流上重新计算动态系数，使用独立于注意力的投影参数进行读出与归一化。','系数组数~3|残差流~4|输入宽度~'+fmt(4*H),hc,txt+'|写回门~B S C|混合矩阵~B S C C',[hcEq,norm],[[695,699],[673,681]],[...hcWeights('ffn'),p+'ffn_norm.weight'],{open:'hc',ref:'hc'});
    add('moe','混合专家','DeepSeekMoE','purple','cube',routeDesc+' 同时计算一条共享专家路径。','路由~'+(hash?'Hash':'Top-K')+'|专家~'+E+' 选 6 + 1 共享|中间维度~'+F+'|缩放~'+A,txt+'|词元编号~B S',txt,[ffEq,routeEq],[[629,644]],routerKeys,{open:'moe',ref:'moe'});

    const qr='查询低秩向量~B S R',q='每头查询~B S N D',kv='共享 KV~B S D',result='各头输出~B S N D';
    const rot='旋转维度~64|非旋转维度~448|RoPE 基数~'+(r?'160,000':'10,000')+'|YaRN~'+(r?'16 倍':'关闭');
    const rotateEq=[tx`q_{t,h}=[q_{t,h}^{:448};\ \mathcal R(t)q_{t,h}^{448:}]`,'只对末 64 维应用旋转位置编码。压缩层以块起点编码压缩键。'];
    add('query','低秩查询','Query Path','blue','layers','先把主干输入映射到低秩空间，归一化后扩展为 '+N+' 个头。'+(isCSA?'索引器复用这个低秩查询，采用单独的升维矩阵。':''),'低秩宽度~'+R+'|查询头~'+N+'|每头维度~512',txt,q+'|'+qr,[[tx`q_r=\mathrm{Norm}(W_{qa}x),\quad q=\mathrm{reshape}(W_{qb}q_r)`,'先压缩隐藏宽度，再分头。'],rotateEq],[[495,499]],[a+'wq_a.weight',a+'q_norm.weight',a+'wq_b.weight'],{open:'query',ref:'att'});
    add('lowQ','压缩与归一化','Low-Rank Query','blue','input','把每个词元投影到秩 '+R+'，以可学习的 RMSNorm 稳定各维度的量级。','输入宽度~'+H+'|投影秩~'+R,txt,qr,[spec.query.eqs[0],norm],[[457,459],[495,496]],[a+'wq_a.weight',a+'wq_a.scale',a+'q_norm.weight'],{ref:'att'});
    add('heads','升维与分头','Per-Head RMS','teal','grid','把低秩表示投影到全部查询头，按头进行无增益的 RMS 归一化。','头数~'+N+'|总宽度~'+fmt(N*512)+'|单头~512',qr,q,[[tx`\widehat q_h=q_h/\sqrt{\lVert q_h\rVert^2/512+10^{-6}}`,'每个头独立计算均方值，先归一化再旋转。']],[[496,499]],[a+'wq_b.weight',a+'wq_b.scale'],{ref:'att'});
    add('rope','部分位置旋转','Partial RoPE','gold','wave',r?'压缩注意力使用更长周期的频率基数，并对不同频段做 YaRN 插值。':'纯滑动窗口只覆盖短距离，参考实现关闭 YaRN 插值并使用基础频率。',rot,q,q,[rotateEq],[[475,482],[220,229],[232,244]],[],{ref:'att'});
    add('kv','窗口 KV','Shared Local KV','teal','cache','每个词元仅产生一个 512 维向量，所有查询头共享。非旋转通道通过 FP8 量化模拟，位置部分保持较高精度。',rot,txt,kv,[[tx`k_t=v_t=\mathcal R_{\rm part}(t)\,\mathrm{RMSNorm}(W_{kv}x_t)`,'局部注意力的键和值使用同一个向量。'],norm],[[502,507],[518,524],[529,533]],[a+'wkv.weight',a+'wkv.scale',a+'kv_norm.weight'],{ref:'att'});
    add('window','滑动窗口','Sliding Window','teal','cache','预填充时按因果次序选取最近 128 个词元，解码时采用环形缓存。无效地址用 −1 标记。','窗口长度~128|KV 头数~1|更新粒度~1 个词元','当前位置~B S','本地地址~B S W',[[tx`\mathcal W_t=\{j:\max(0,t-127)\le j\le t\}`,'以零为起点计数，包含当前位置。'],[tx`\mathrm{slot}(t)=t\bmod128`,'解码覆盖窗口中最早的槽位。']],[[255,265],[518,533]],[],{ref:'att'});
    if(r){
      const z=isCSA?1024:512;
      const poolRow='压缩比~'+r+' : 1|投影宽度~'+z+'|最大覆盖~'+(isCSA?8:128)+' 个词元|缓存维度~512';
      const ck=['wkv.weight','wgate.weight','ape','norm.weight'].map(x=>comp+x);
      const first='块内表示~B M '+r+' '+z,pooled='压缩 KV~B M D';
      const step=[tx`M_t=\left\lfloor\frac{t+1}{`+r+tx`}\right\rfloor`,'只写入已经完成的块。最后不满一个块的状态留到下一次解码。'];
      add('compress',mode+' 压缩器','KV Compressor','purple','cache',isCSA?'每 4 个词元生成一个全局向量。相邻块通过双通道投影重叠，最多用到连续 8 个词元。':'每 128 个词元做一次通道级门控池化。全局历史由不重叠的完整块表示。',poolRow,txt,pooled,[step,poolEq],[[290,299],[337,342],[362,377]],ck,{open:'compress',ref:'comp'});
      add('keyProject','块向量投影','Content Projection','purple','input','在局部 KV 之外为全局路径单独投影内容向量。'+(isCSA?'双倍宽度将当前块和留给下一块的内容分开。':''),poolRow,txt,first,[[tx`v_u=W_{c}x_u`,'内容投影与打分投影不共享权重。']],[[294,299],[321,324]],[ck[0]],{ref:'comp'});
      add('gating','门分数与位置偏置','Gated Pooling Weights','gold','wave','由输入计算原始门分数，再加上块内位置对应的可学习向量。每个通道可以偏好不同的词元。','位置偏置行数~'+r+'|每行宽度~'+z,txt,'门分数~B M '+r+' '+z,[[tx`s_{u}=W_g x_u+A_{u\bmod r}`,'r 是块大小，A 按块内的相对位置查表。']],[[323,324],[337,338],[344,345]],ck.slice(1,3),{ref:'comp'});
      if(isCSA)add('overlap','相邻块重叠','Overlap Transform','pink','layers','取前一块的前半通道和当前块的后半通道，在时间轴拼接。首块缺失的历史通道分数置为负无穷。','跨度~4|覆盖长度~最多 8|投影宽度~1,024',first+'|门分数~B M 4 1024','重排内容与分数~B M 8 D',[[tx`B_j=[V_{j-1}^{:,:512};\,V_j^{:,512:}]`,'值张量和对应的分数张量做同样的时序重排。']],[[307,314],[339,342],[346,354]],[],{ref:'comp'});
      add('pool','按通道池化','Channel-Wise Pooling','purple','grid','对每个通道单独归一化块内分数，按此加权并沿时间维求和。解码阶段累积状态，只有走到块边界才输出。',poolRow,'候选向量~B M '+(isCSA?8:128)+' D|候选分数~B M '+(isCSA?8:128)+' D',pooled,[poolEq,step],[[337,344],isCSA?[346,354]:[355,361]],[],{ref:'comp'});
      add('store','归一化与写入','Compressed KV Cache','teal','cache','块向量经过 RMSNorm，按本块首个词元的位置旋转。压缩缓存在局部窗口之后顺序增长。','写入周期~每 '+r+' 个词元|最大条目~'+fmt(1048576/r)+'|头维度~512',pooled,pooled,[[tx`k_j=\mathcal R_{\rm part}(jr)\,\mathrm{Norm}(c_j)`,'压缩块的逻辑坐标为 j，位置编码使用原始序列坐标 jr。']],[[362,377],[490,494]],[ck[3]],{ref:'comp'});
      if(!isCSA)add('global','读取完整块','Full Compressed History','purple','layers','HCA 直接枚举已经完成的块。满 1M 上下文时有 8,192 个全局位置，另外还有 128 个局部位置。','压缩率~128 : 1|最大全局长度~8,192|索引器~无','历史长度~T','压缩槽位~B S M',[step,[tx`\mathcal C_t=\{o+j\mid 0\le j<M_t\}`,'o 为全局区起始偏移，预填充用 S，解码用 128。']],[[269,276],[508,515]],[],{ref:'att'});
    }

    if(isCSA){
      const topEq=[tx`\mathcal C_t=o+\operatorname{TopK}_{\min(M_t,`+K+tx`)}(z_{t,:M_t})`,'因果掩码在选择前生效，返回有效候选的位置索引。'];
      const indexRow='索引头~64|头维度~128|检索上限~'+fmt(K)+'|压缩方式~4 倍重叠';
      const indexOut='入选地址~B S K', qi='索引查询~B S I P', ki='压缩索引键~B M P',scores='分数~B S M';
      add('indexer','压缩块选位','CSA Indexer','pink','search','稀疏索引器有独立的 128 维压缩缓存。它为当前查询选择全局块，再用这些地址读取 512 维主缓存。',indexRow,txt+'|'+qr,indexOut,[rankEq,topEq],[[411,433]],[idx+'wq_b.weight',idx+'weights_proj.weight'],{open:'indexer',ref:'idx'});
      add('iquery','索引查询','Index Query','blue','wave','复用主查询的低秩中间量。经独立投影、部分 RoPE 和 Hadamard 旋转后进行 FP4 量化模拟。',indexRow,qr,qi,[[tx`q^I=\mathrm{QuantSim}_4\bigl(\mathcal H\,\mathcal R_{\rm part}(t)W^I_q q_r\bigr)`,'Hadamard 变换分散极端值，减少低比特表示对单个通道的依赖。']],[[411,416],[247,251]],[idx+'wq_b.weight',idx+'wq_b.scale'],{ref:'idx'});
      add('ikey','索引键压缩','Index Key Cache','teal','cache','索引键独立压缩，采用相邻块重叠、通道级池化与 Hadamard 旋转。它只用于打分。',indexRow,txt,ki,[poolEq],[[398,400],[417,419],[367,371]],['wkv.weight','wgate.weight','ape','norm.weight'].map(x=>idx+'compressor.'+x),{ref:'idx'});
      add('rank','计算相关性','ReLU Head Scoring','pink','grid','索引键与 64 个查询头分别做内积，截断负值后按头权重求和。张量并行下跨设备累加各头贡献。',indexRow,qi+'|'+ki+'|'+txt,scores,[rankEq],[[418,423]],[idx+'weights_proj.weight'],{ref:'idx'});
      add('pick','因果筛选','Causal Top-K','gold','search','屏蔽尚未完成的块。预填充时将无效候选写为 −1，解码时用窗口长度作为全局地址偏移。','Top-K~'+K+'|块数上限~262,144|无效地址~−1',scores,indexOut,[topEq],[[424,433]],[],{ref:'idx'});
    }
    const chosen='访问地址~B S U',caches='KV 表~B Pkv D';
    add('union','合并访问地址','Index Assembly','gold','layers','将窗口位置与全局压缩位置拼接成一组索引。稀疏内核在同一次归一化中处理两路历史。','局部上限~128|全局上限~'+(isCSA?K:r?'8,192':'0'),'窗口地址~B S W|全局选位~B S '+(isCSA?'K':'M'),chosen,[mixEq],[[507,515]],[],{ref:'att'});
    add('sparse','稀疏注意力','Sparse Attention','blue','graph','按索引从 KV 表收集有效向量，计算各头带 sink 的在线 softmax。所有头共享同一份位置列表。','当前模式~'+mode+'|注意力头~'+N+'|维度~512|每头 sink~1',q+'|'+caches+'|'+chosen,result,[sinkEq],[[518,534],[343,349,'kernel']],[a+'attn_sink'],{open:'sparse',ref:'att'});
    add('gather','收集有效 KV','Sparse Gather','teal','cache','按索引分块读取局部和全局 KV。索引为 −1 的位置用零向量填充，同时将打分设为负无穷。','共享 KV 头~1|无效地址~−1',caches+'|'+chosen,'有效 KV~B S U D',[[tx`\widetilde K_{t,j}=K_{\mathcal I_{t,j}}`,'只对有效的地址执行读取。']],[[320,327,'kernel']],[],{ref:'att'});
    add('dots','缩放点积','Scaled Dot Product','blue','grid','索引器选择位置后，主注意力用完整的 512 维向量重新计算打分。纯滑窗层也用相同的内核。','查询头~'+N+'|缩放~1 / √512',q+'|有效 KV~B S U D','分数~B S N U',[[tx`z_{h,j}=\frac{\langle q_h,k_j\rangle}{\sqrt{512}}`,'只有已选择的位置参与归一化。']],[[323,333,'kernel']],[],{ref:'att'});
    add('sink','带 sink 的归一化','Attention Sink','gold','wave','按块维护分数最大值、指数和与加权向量。每头再向分母加入一个可学习项，允许头把部分注意力质量留空。','每头参数~1|总量~'+N+'|累积精度~FP32','分数~B S N U|有效 KV~B S U D',result,[sinkEq],[[328,350,'kernel']],[a+'attn_sink'],{ref:'att'});
    add('derotate','反向旋转','Inverse RoPE','teal','wave','对每头输出的末 64 维使用当前查询位置的逆旋转，再送往分组输出投影。',rot,result,result,[[tx`u_{t,h}=\mathcal R_{\rm part}(t)^{\top}o_{t,h}`,'复数旋转取共轭得到逆变换。']],[[529,538],[232,244]],[],{ref:'att'});
    const groupEq=[tx`y=W_{ob}\,[W_{oa}^{(1)}u_1;\ldots;W_{oa}^{(G)}u_G]`,'每组 8 个注意力头，先独立降到 1,024 维，再用一次全局投影混合各组。'];
    const groupRow='分组数~'+G+'|每组头数~8|每组输入~4,096|每组输出~1,024';
    add('projection','分组输出','Grouped Output','purple','output','先按组压缩头输出，再把所有组的结果映射回隐藏宽度。两阶段设计降低输出投影的参数量。',groupRow,result,txt,[groupEq],[[536,543]],[a+'wo_a.weight',a+'wo_b.weight'],{open:'proj',ref:'att'});
    add('group','按头分组','Head Grouping','blue','grid','每 8 个头组成一组，在组内拼接最后一维。此处只调整形状。',groupRow,result,'分组特征~B S G 4096',[[tx`N\cdot512=G\cdot4096`,'Flash 使用 8 组，Pro 使用 16 组。']],[[536,538]],[],{ref:'att'});
    add('lowO','组内压缩','Group-Local Projection','purple','layers','每个组使用自己的权重矩阵。参考实现把权重转换为 BF16 计算，原始检查点以 FP8 存储。',groupRow,'分组特征~B S G 4096','组内结果~B S G J',[groupEq],[[537,541]],[a+'wo_a.weight',a+'wo_a.scale'],{ref:'att'});
    add('outO','跨组混合','Output Projection','teal','output','拼接所有低秩组向量，通过输出投影恢复主干宽度，供 mHC 写回。','输入宽度~'+fmt(G*1024)+'|输出宽度~'+fmt(H),'组内结果~B S G J',txt,[groupEq],[[537,543]],[a+'wo_b.weight',a+'wo_b.scale'],{ref:'att'});

    const expertRow='中间维度~'+fmt(F)+'|路由专家~'+E+' 选 6|共享专家~1|门限~10';
    const routeRow='选择方式~'+(hash?'ID 查表':'偏置打分')+'|路由数~6|缩放系数~'+A;
    const selected='专家编号~B S 6',coeff='路由权重~B S 6',raw='全体分数~B S E';
    const selectEq=[hash?tx`\mathcal E_t=\mathrm{Table}[\mathrm{id}_t,:]`:tx`\mathcal E_t=\operatorname{Top6}_e(s_e+b_e)`,routeDesc];
    add('gate','专家路由','Expert Gate','gold','graph',routeDesc,routeRow,txt+(hash?'|词元编号~B S':''),selected+'|'+coeff,[selectEq,routeEq],[[564,584]],routerKeys,{open:'router',ref:'moe'});
    add('score','专家亲和度','Sqrt Softplus','gold','wave','先用线性层为每个词元计算所有路由专家的打分，再做 softplus 并取平方根。哈希层也计算这组分数。','专家数~'+E+'|打分精度~FP32',txt,raw,[[tx`s=\sqrt{\log(1+\exp(W_g x))}`,'分数非负，用于计算入选专家的实际系数。']],[[564,572]],[routerKeys[0]],{ref:'moe'});
    add('select',hash?'按词元查表':'加偏置选位',hash?'Hash Routing':'Bias-Corrected Top-K','purple','search',routeDesc,routeRow,hash?'词元编号~B S':raw,selected,[selectEq],[[556,562],[573,580]],[routerKeys[1]],{ref:'moe',sources:hash?[['对照 L3 动态路由','router','select',3]]:[['对照 L2 哈希路由','router','select',2]]});
    add('normRoute','归一化与缩放','Route Weights','teal','grid','从原始分数取出入选的六项，归一化后乘路由缩放。共享专家独立于这六项。',routeRow,selected+'|'+raw,coeff,[routeEq],[[580,584]],[],{ref:'moe'});
    for(const shared of [false,true]){
      const id=shared?'shared':'routed',pref=f+(shared?'shared_experts.':'experts.'+expert+'.');
      const refs=[1,3,2].map(n=>pref+'w'+n+'.weight'),opts={ref:'ff',expert:!shared};
      const row='当前路径~'+(shared?'共享专家':'路由专家 '+expert)+'|权重格式~'+(shared?'FP8':'FP4')+'|中间维度~'+fmt(F);
      add(id,shared?'共享专家':'路由专家',shared?'Shared Expert':'Routed Experts',shared?'teal':'purple','cube',shared?'所有词元都经过这条共享前馈路径，独立于路由选择。':'每个词元只派给选中的 6 个专家。切换到 I/O 与权重可按专家编号核对投影和缩放因子。',expertRow,txt+(shared?'':'|'+selected+'|'+coeff),txt,[actEq,ffEq],[[596,606],shared?[641,644]:[629,642]],refs,{...opts,open:id});
      if((view==='shared')!==shared)continue;
      const wide='中间向量~B S F';
      for(const [gate,id,k] of [[true,'gateProj',0],[false,'upProj',1]]){
        add(id,gate?'门投影':'上投影',gate?'Gate Projection':'Up Projection',gate?'gold':'blue','input',gate?'先计算门控向量，高于 10 的元素截到 10，再用 SiLU 得到门值。':'将隐藏状态投影到专家内部宽度，将值限制在 [−10, 10]，与门分支相乘。',row,txt,wide,[actEq],[[596,603]],[refs[k],refs[k].replace('.weight','.scale')],opts);
      }
      add('act','截断 SwiGLU','Clipped SwiGLU','purple','wave','按通道融合门向量和上投影向量。'+(shared?'共享路径直接传给下投影。':'将每个词元对应的路由系数乘在中间激活上。'),row,'门向量~B S F|值向量~B S F'+(shared?'':'|专家系数~B S'),wide,[actEq],[[598,606]],[],{ref:'ff'});
      add('downProj','下投影','Down Projection','teal','output','将中间向量映射回隐藏空间。'+(shared?'结果直接加到路由专家的汇总输出上。':'当前参数对应单个路由专家，最终按词元聚合多个专家的输出。'),row,wide,txt,[[shared?tx`y_s=W_{2,s}u_s`:tx`y_e=W_{2,e}(w_e u_e)`,'下投影恢复隐藏维度。']],[[603,606]],[refs[2],refs[2].replace('.weight','.scale')],opts);
    }
    add('combine','汇合专家输出','Expert Reduction','mint','output','先按词元累加各路由专家输出。多卡参考实现跨进程归约后再加上共享专家结果。','路由路径~6|共享路径~1|累积类型~FP32','路由输出~B S H|共享输出~B S H',txt,[ffEq],[[629,644]],[],{ref:'moe'});
    const hcRow='残差流~4|动态参数~24|Sinkhorn~20 次|稳定项~10⁻⁶';
    const gateIO='读出与写回门~B S 2 C',mat='混合矩阵~B S C C',mixes='动态系数~B S 24';
    add('mix','计算混合系数','Dynamic Mixes','blue','layers','展平四条流，投影到 24 维并乘输入的均方根倒数。注意力与前馈分支各自拥有全套系数。',hcRow,hc,mixes,[[tx`m=\frac{W_{\rm hc}\,{\rm vec}(X)}{\sqrt{\mathrm{mean}(X^2)+10^{-6}}}`,'输出依次包含 4 个读出值、4 个写回值和 16 个残差混合值。']],[[663,679]],['attn','ffn'].flatMap(hcWeights),{ref:'hc'});
    add('gates','生成读写门','Pre & Post Gates','teal','wave','前四项通过 sigmoid 后加稳定项。接下来的四项通过 sigmoid 后乘 2，控制每条流接收的分支输出。',hcRow,mixes,gateIO,[[tx`a=\sigma(\alpha_0m_{:4}+\beta_a)+\varepsilon`,'读出门对四路特征进行加权。'],[tx`b=2\sigma(\alpha_1m_{4:8}+\beta_b)`,'每路写回系数介于 0 与 2 之间。']],[[388,396,'kernel']],[],{ref:'hc'});
    add('sinkhorn','残差混合矩阵','Sinkhorn–Knopp','purple','grid','对 4 × 4 残差矩阵做行 softmax 和列归一化，再重复交替归一化，使每行、每列的和都接近 1。',hcRow,mixes,mat,[[tx`C^{(j+1)}=\mathrm{ColNorm}(\mathrm{RowNorm}(C^{(j)}))`,'参考内核首轮使用行 softmax，随后进行 19 轮行列归一化。'],[tx`C\mathbf 1\approx\mathbf 1,\qquad C^\top\mathbf 1\approx\mathbf 1`,'有限迭代和数值稳定项使约束近似成立。']],[[395,425,'kernel']],[],{ref:'hc'});
    add('read','单流计算','HC Readout','blue','layers','读出门沿流轴汇合特征，恢复单流宽度。每一次子层计算前均按此流程读出并归一化。',hcRow,hc+'|读出门~B S C',txt,[hcEq,norm],[[673,681],[688,700]],[],{ref:'hc'});
    add('scatter','写回四流','HC Writeback','teal','output','将子层结果广播到四条残差流。写回门和混合矩阵由本次子层开始时的输入决定。',hcRow,hc+'|子层输出~B S H|'+mat+'|写回门~B S C',hc,[hcEq],[[683,686]],[],{ref:'hc'});
    add('collapse','输出门读出','HC Head','blue','layers','主干结束时仅需读取四条流。输出头单独学习四个读出权重，后面没有残差写回。',ctxRow,hc,txt,[[tx`h=\sum_{c=1}^4(\sigma(\alpha m_c+\beta_c)+\varepsilon)X_c`,'先用展平的残差状态计算门值，再沿流轴相加。']],[[728,735]],['hc_head_fn','hc_head_scale','hc_head_base']);
    add('finalNorm','最终归一化','Final RMSNorm','teal','wave','沿隐藏维消除量级差异，使用输出头之前独立的 RMSNorm 权重。','维度~'+fmt(H)+'|稳定项~10⁻⁶',txt,txt,[norm],[[191,196],[718,721]],['norm.weight']);
    add('predict','词表投影','Vocabulary Projection','gold','output','使用独立的词表权重得到每个词元的分数，词表并行时再汇合各分片的结果。','类别数~129,280|计算类型~FP32|权重精度~BF16',txt,logits,[headEq],[[712,726]],['head.weight']);
    add('nextE','候选词元嵌入','Token Projection','mint','input','使用主干的嵌入表，再经草稿块独立的归一化和投影，为额外一步预测准备词元特征。',ctxRow,'候选编号~B S',txt,[[tx`e'=W_e\,\mathrm{Norm}_e(E[i])`,'嵌入表共享，投影和归一化独立。']],[[756,763]],['embed.weight',u+'enorm.weight',u+'e_proj.weight'],{ref:'mtp'});
    add('draftH','主干特征投影','Hidden Projection','blue','layers','从主干输出门之前取四条残差流，在最后一维应用独立的归一化和投影。',ctxRow,hc,hc,[[tx`H'=W_h\,\mathrm{Norm}_h(X)`,'每条流使用相同的隐藏投影。']],[[760,763]],[u+'hnorm.weight',u+'h_proj.weight'],{ref:'mtp'});
    add('mergeDraft','融合草稿输入','MTP Fusion','pink','grid','候选词元特征在流维扩展，广播后与四路主干特征逐元素相加。',ctxRow,txt+'|'+hc,hc,spec.draft.eqs,[[760,764]],[],{ref:'mtp'});
    add('draftBlock','草稿解码层','MTP Block','purple','layers','配置表中主干后的最后一个压缩比为 0，因此额外预测块只做局部注意力。专家采用动态路由。','窗口~128|额外块~1|全局压缩~无|路由~'+E+' 选 6',hc,hc,[hcEq,ffEq],[[738,746],[760,766],[688,700]],[u+'attn.wkv.weight',u+'ffn.gate.weight'],{ref:'mtp'});
    add('draftOut','草稿输出','MTP Logits','gold','output','使用本块的四流读出门和末端 RMSNorm，再调用共享词表投影获得草稿分数。','共享权重~head.weight|输出类别~129,280',hc,logits,[headEq],[[749,766],[789,793]],[u+'hc_head_fn',u+'norm.weight','head.weight'],{ref:'mtp'});
    return spec;
  }


  function makeGraph(view,i,mobile=false){
    const kit=graphKit(),{node,n,tensor,arc,line,branch,mark,path,finish}=kit;
    const {mode,ratio:r,hash}=layers[i];
    if(view==='overview'){
      const w=mobile?514:586,x=w/2,side=mobile?139:154,width=mobile?222:254;
      const main=(id,x,y,label,sub,w=318,tag='')=>node(id,x,y,w,80,label,sub,'main',tag);
      main('input',x,53,'文本输入','Text Tokens');
      line(x,93,136);mark(x+53,115,'[B, S]');
      main('embed',x,176,'嵌入与扩流','Embedding · 4 streams');
      line(x,216,268);mark(x+67,242,'[B, S, 4, H]');
      main('decoder',x,308,'解码器',(flash?'2 SWA · ':'')+count(4)+' CSA · '+count(128)+' HCA',400,'×'+L);
      arc(x-28,348,x-side,414);arc(x+28,348,x+side,414,'draft');
      mark(x,378,'四路残差','blue');
      main('head',x-side,454,'输出头','LM Head',width);
      main('draft',x+side,454,'多词元预测','MTP × 1',width);
      path('M'+(x-side+width/2)+' 454H'+(x+side-width/2),'draft');
      mark(x,435,'词元','pink');
      line(x-side,494,536);line(x+side,494,536,'draft');
      tensor(x-side,559,'主模型分数','[B, V]',186);
      tensor(x+side,559,'草稿分数','[B, V]',186,true);
      return finish(w,600);
    }
    // Rows encode parallel producers. Additional bypass edges keep residual streams distinct.
    const rows=[],skips=[];
    const row=(...items)=>rows.push(items.map(t=>t.split('|')));
    const addTensor=(label,shape)=>row('|'+label+'|'+shape);
    const x='[B, S, H]',streams='[B, S, C, H]',out='[B, V]';
    switch(view){
      case 'input':
        addTensor('词元编号','[B, S]');row('embedding|词表查找|129280 × '+H);row('expand|复制为四流|1 → 4');addTensor('初始残差',streams);break;
      case 'layer':
        addTensor('残差输入',streams);
        row('pre|mHC 读出|RMSNorm');row('attention|'+mode+' 注意力|'+(r?'128 + '+(r===4?'Top-'+K:'all blocks'):'Window · 128'));
        row('post|注意力写回|HC Post');row('preFF|mHC 读出|FFN Norm');row('moe|混合专家|'+(hash?'Hash':'Top-6')+' + Shared');row('write|前馈写回|HC Post');
        addTensor('层输出',streams);skips.push([0,3],[3,6]);break;
      case 'attention':{
        const w=mobile?507:605,mid=w/2,gap=mobile?123:144,first=mid-gap,last=mid+gap,bw=mobile?218:248;
        tensor(mid,36,'归一化输入',x,224);
        const put=(key,c,y,label,sub)=>n(key,c,y,label,sub,bw);
        put('query',first,121,'低秩查询',R+' → '+N+' heads');
        put('kv',last,121,'窗口 KV','1 × 512');
        arc(mid-20,59,first,92);arc(mid+20,59,last,92);
        const stage=r?323:216;
        if(r){
          put('compress',last,220,'全局压缩',r+' 位 → 1 条 KV');
          put(r===4?'indexer':'global',first,220,r===4?'稀疏选位':'完整块地址',r===4?'Top-'+K+' 块':'全部完整块');
          if(r===4)line(first,150,191,'shared');
          else path('M'+(mid-65)+' 59H11V220H'+(first-bw/2),'shared');
          path('M'+(mid+65)+' 59H'+(w-11)+'V220H'+(last+bw/2),'shared');
          put('union',first,stage,'合并地址','Window + '+mode);
          line(first,249,stage-29);
        }
        put('window',last,stage,'滑窗位置','≤ 128');
        if(!r)line(last,150,stage-29);
        else {
          path('M'+(last-33)+' 150V166H'+(mid+3)+'V'+stage+'H'+(last-bw/2),'skip');
          path('M'+(last-20)+' '+(stage+29)+'V'+(stage+43)+'H'+mid+'V'+stage+'H'+(first+bw/2));
        }
        const y=stage+115;
        n('sparse',mid,y,'稀疏注意力','Softmax + Sink',250);
        arc(r?first:last,stage+29,mid+(r?-35:35),y-29);
        path('M'+(first-55)+' 150H5V'+y+'H'+(mid-125),'shared');
        if(r)path('M'+(last+44)+' 249H'+(w-6)+'V'+y+'H'+(mid+125),'shared');
        path('M'+(last+64)+' 150H'+(w-16)+'V'+(y-14)+'H'+(mid+125),'skip');
        n('projection',mid,y+96,'分组输出',G+' × 1024 → '+H,250);line(mid,y+29,y+67);
        return finish(w,y+147);
      }
      case 'query':
        addTensor('归一化输入',x);row('lowQ|低秩投影|H → '+R);row('heads|分头与归一化|'+N+' × 512');row('rope|部分旋转|RoPE · 64');addTensor('查询张量','[B, S, N, D]');break;
      case 'compress':
        addTensor('归一化输入',x);row('keyProject|内容投影|Wkv','gating|位置门控|Wgate + APE');
        if(r===4)row('overlap|相邻块重叠|4 + 4 positions');
        row('pool|按通道池化|Softmax · time');row('store|归一化与写入|RoPE · stride '+r);addTensor('压缩缓存','[B, M, D]');break;
      case 'indexer':
        row('|低秩查询|[B, S, R]','|归一化输入|[B, S, H]');row('iquery|索引查询|64 × 128','ikey|索引键|4 : 1');
        row('rank|相关性打分|ReLU · 64 heads');row('pick|因果筛选|Top-'+K);addTensor('全局访问位置','[B, S, K]');break;
      case 'sparse':
        row('gather|收集有效 KV|[B, S, U, D]','|每头查询|[B, S, N, D]');row('dots|缩放点积|Q × Kᵀ / √512');row('sink|在线归一化|Attention Sink');row('derotate|反向旋转|Inverse RoPE');addTensor('每头输出','[B, S, N, D]');break;
      case 'proj':
        addTensor('每头输出','[B, S, N, D]');row('group|按头分组|'+G+' × 4096');row('lowO|组内压缩|4096 → 1024');row('outO|跨组混合|'+G*1024+' → '+H);addTensor('注意力输出',x);break;
      case 'moe':
        addTensor('前馈输入',x);row('gate|路由器|'+(hash?'Hash lookup':'Top-6'),'shared|共享专家|1 × FP8');
        row('routed|路由专家|6 / '+E+' · FP4','|共享结果|[B, S, H]');row('combine|聚合与相加|Reduce + Shared');addTensor('前馈输出',x);break;
      case 'router':
        if(hash){row('|隐藏状态|[B, S, H]','|词元编号|[B, S]');row('score|亲和度|√softplus','select|查表|Token → 6');}
        else{addTensor('前馈输入',x);row('score|亲和度|√softplus');row('select|加偏置选位|Top-6');skips.push([1,3]);}
        row('normRoute|归一化与缩放|Scale · '+A);addTensor('专家编号与系数','[B, S, 6] × 2');break;
      case 'routed':case 'shared':
        addTensor(view==='routed'?'路由到专家的词元':'全部词元',x);row('gateProj|门投影|W1','upProj|上投影|W3');row('act|截断 SwiGLU|Limit · 10');row('downProj|下投影|'+F+' → '+H);addTensor('专家输出',x);break;
      case 'hc':
        addTensor('四流残差',streams);row('mix|动态系数|4 + 4 + 16');row('gates|读写门|Sigmoid','sinkhorn|残差矩阵|Sinkhorn × 20');
        row('read|读出与子层|4 → 1','|保留混合矩阵|[B, S, 4, 4]');row('scatter|写回与混合|1 → 4');addTensor('更新的残差',streams);skips.push([0,4]);break;
      case 'head':
        addTensor('末层残差',streams);row('collapse|输出门读出|4 → 1');row('finalNorm|最终归一化|RMSNorm');row('predict|词表投影|'+H+' → 129280');addTensor('下一词元分数',out);break;
      case 'mtp':
        row('|候选词元|[B, S]','|主干残差|[B, S, 4, H]');row('nextE|嵌入投影|E Project','draftH|特征投影|H Project');row('mergeDraft|广播相加|Embedding + Hidden');row('draftBlock|草稿解码层|SWA + MoE');row('draftOut|共享词表投影|LM Head');addTensor('草稿词元分数',out);break;
    }
    const pair=rows.some(row=>row.length===2),w=pair?(mobile?470:550):414,mid=w/2;
    const delta=mobile?112:127,height=rows.length>6?84:96,positions=[];
    rows.forEach((row,j)=>{
      const rowNodes=[];
      row.forEach(([key,title,sub],index)=>{
        const x=mid+(row.length===1?0:index?delta:-delta),y=45+j*height;
        const width=row.length===2?(mobile?202:228):key?258:220;
        const half=key?29:23;
        if(key)n(key,x,y,title,sub,width);
        else tensor(x,y,title,sub,width);
        rowNodes.push({x,y,half,width});
        if(j)for(const [k,prev] of positions[j-1].entries()){
          if(row.length===2&&positions[j-1].length===2&&k!==index)continue;
          arc(prev.x,prev.y+prev.half,x,y-half);
        }
      });
      positions.push(rowNodes);
    });
    for(const [from,to] of skips){
      const s=positions[from][0],t=positions[to][0];
      path('M'+(s.x+s.width/2)+' '+s.y+'H'+(w-9)+'V'+t.y+'H'+(t.x+t.width/2),'skip');
    }
    return finish(w,90+(rows.length-1)*height);
  }


  registerModel({
    highlights:[['混合注意力','attention','kv',2],['专家路由','router','',3],['四流 mHC','hc','',2]],
    guide(view,i){
      const {ratio,hash}=layers[i];
      if(view==='router'||view==='moe')return layerGuide(view,[[hashEnd-1,'查表'],[hashEnd,'动态路由']],
        hash?'用词元 ID 直接查表选专家，仍按分数计算权重。':'路由偏置只用于选取专家，合并权重来自原始分数。');
      if(view==='layer'||view==='attention'||view==='compress'){
        const rows=[...(flash&&view!=='compress'?[[0,'SWA']]:[]),[2,'CSA · 4:1'],[3,'HCA · 128:1']];
        const global=ratio===4?'从 2,048 个全局条目中选 '+fmt(K)+' 个':ratio?'读取全部 64 个全局条目':'没有全局分支';
        return layerGuide(view,rows,'可见 8,192 个位置时，局部读 128 个，'+global+'。');
      }
    },
    series:'DeepSeek',released:flash?'2026-07-31':'2026-08-13',
    id:name.toLowerCase(),name,logo:'deepseek',summary:total+' · '+L+' 层 · CSA / HCA · mHC',
    about:'采用 '+name+' 的原始混合精度检查点 '+version+'。主干和 MTP 分开统计。核对了 '+fmt(cp.count)+' 个张量以及 '+cp.files.length+' 个文件头。参数量级来自模型卡，字节数按分片中的实际存储计算。',
    links:[['技术报告',report,'report'],['推理源码',hub+'inference/model.py','code'],['vLLM',backend+'nvidia/model.py','github'],['模型卡',home,'hf']],
    resources:[['模型配置',confURL],['推理配置',hub+'inference/config.json'],['权重索引',idxURL],['TileLang 内核',hub+'inference/kernel.py'],['开源许可',hub+'LICENSE']],
    configLinks:[['config.json · '+version,confURL],['权重索引',idxURL]],
    metrics:[['总参数',total,'官方模型卡给出的近似规模。存储字节数另计量化缩放因子和专家打包。'],['激活参数',active,'每个词元只激活部分路由专家，同时执行共享专家路径。'],['上下文长度','1M','最大位置数为 1,048,576。压缩层启用 YaRN，原始长度为 65,536。'],['主干层数',String(L),arch+'。另有一个 MTP 块。'],['路由专家',E+' <i>选</i> 6','前 3 层通过词元 ID 选专家，其余层通过分数和偏置选专家。每层另有 1 个共享专家。'],['索引上限',fmt(K),'每个 CSA 查询最多取这么多个压缩块。HCA 使用全部已完成块。']],
    facts:[['主干宽度',fmt(H)],['注意力头',N+' × 512'],['全局压缩',arch],['低秩查询',fmt(R)],['分组输出',G+' × 1024'],['路由系数',String(A)],['MTP','1 层 · SWA'],['权重索引',fmt(cp.count)+' 项'],['张量总字节',fmt(cp.bytes)]],
    weights,symbols,expertCount:E,config:cfg,aliases:{num_attention_heads:'N',hidden_size:'H',head_dim:'D',hc_mult:'C',vocab_size:'V',o_groups:'G',o_lora_rank:'J',q_lora_rank:'R',sliding_window:'W',n_routed_experts:'E',moe_intermediate_size:'F',index_topk:'K',index_head_dim:'P',index_n_heads:'I',routed_scaling_factor:'A'},
    configClass:k=>/^(quant|expert_dtype|torch_dtype)/.test(k)?'量化':/hash|expert|moe|scoring|swiglu|routed|topk_method/.test(k)?'专家':/^hc_/.test(k)?'mHC':/head|compress|rope|window|index|lora|groups|attent/.test(k)?'注意力':'主干',
    codeLabel:'代码',codeHeading:'DeepSeek · 官方推理实现',codeVersion:version,codeAction:'源码定位',codeNote:'代码为官方参考实现，行号对应固定检查点。vLLM 链接指向独立的后端实现，分组、量化和并行执行方式可能不同。',
    layers,views,startNode,parents,makeGraph,catalog,defaultLayer:2,legend:'草稿分支',
    layerViews:['layer','attention','query','compress','indexer','sparse','proj','moe','router','routed','shared','hc'],
    validLayer:(v,i)=>v==='compress'?!!layers[i].ratio:v==='indexer'?layers[i].ratio===4:true,
    headerTitle:(v,i)=>v==='attention'?layers[i].mode+' 注意力':views[v],
    nav:[
      {label:'输入与嵌入',view:'input',tone:'mint',ic:'input'},
      {label:'解码器',view:'layer',tone:'blue',ic:'layers',expanded:true,badge:'×'+L,children:[
        ...(flash?[{label:'滑动窗口',view:'attention',layer:0,badge:'SWA',range:[0,1]}]:[]),
        {label:'稀疏压缩',view:'attention',layer:2,badge:'CSA',modes:['CSA']},
        {label:'高倍率压缩',view:'attention',layer:3,badge:'HCA',modes:['HCA']},
        {label:'查询投影',view:'query',badge:'RoPE'},
        {label:'KV 压缩器',view:'compress'},
        {label:'压缩块选位',view:'indexer',badge:'Top-'+K},
        {label:'稀疏计算核',view:'sparse'},
        {label:'分组输出',view:'proj',badge:'×'+G}
      ]},
      {label:'输出头',view:'head',tone:'gold',ic:'output'},
      {label:'多 Token 预测',view:'mtp',tone:'pink',ic:'bolt',badge:'MTP'},
      {section:'通用模块'},
      {label:'四流 mHC',view:'hc',tone:'teal',ic:'wave'},
      {label:'DeepSeekMoE',view:'moe',tone:'purple',ic:'cube',expanded:true,children:[
        {label:'哈希路由',view:'router',layer:0,badge:'L0 – 2',range:[0,2]},
        {label:'动态路由',view:'router',layer:3,badge:'L3 – '+(L-1),range:[3,L-1]},
        {label:'路由专家',view:'routed',badge:'FP4'},{label:'共享专家',view:'shared',badge:'FP8'}
      ]}
    ],
    bands:[{name:'哈希路由',from:0,to:2},{name:'分数路由',from:3,to:L-1}],
    scheduleColumns:['窗口','压缩率','全局选位','专家路由'],
    scheduleDescription:arch+'。上标 H 表示按词元 ID 查表确定专家。点选任意一层，可查看它的注意力和专家路径。',
    scheduleHead:'主干与额外预测块',
    scheduleNote:'compress_ratios 的前 '+L+' 项对应主干，最后一项 0 指向独立 MTP 块。CSA 每 4 个词元生成一个全局条目，HCA 每 128 个生成一个。',
    searchLayers:[2,3,0,4]
  });
}
})();
