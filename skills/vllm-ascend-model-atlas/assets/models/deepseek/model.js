"use strict";
(() => {
const checkpoint = deepseekCheckpoint;
const {config,groups,files,refs}=checkpoint;
const tc=config.text_config;
const hf='https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash';
const rev='314113f8a7dadb388215396ba5fbee2c610a04d6';
const hub=hf+'/blob/'+rev+'/';
const vs='5f7b3c4f6110c5c0153b35e9f37316767eb62861';
const vbase='https://github.com/vllm-project/vllm/blob/'+vs+'/vllm/models/deepseek_v41/';
const sourceLinks={
  '技术报告':hub+'DeepSeek_V41_Tech_Report.pdf',
  '推理源码':hub+'inference/model.py',
  'vLLM':vbase+'nvidia/model.py',
  'Hugging Face':hf
};
const tx=String.raw;

const layerInfo=i=>{
  const kv=tc.kv_source_layer_ids.filter(x=>x<=i).at(-1);
  const idx=tc.index_source_layer_ids.filter(x=>x<=i).at(-1);
  const ratio=tc.compress_ratios[i];
  const mode=!ratio?'SWA':kv===i?'Full':idx===i?'Reindex':'Reuse';
  return {id:i,mode,kv,idx,ratio,mem:tc.engram_layer_ids.includes(i),color:{SWA:'mint',Full:'blue',Reindex:'gold',Reuse:'purple'}[mode]};
};
const layers=Array.from({length:40},(_,i)=>layerInfo(i));
const symbols={
  'Sᵣ':['Sᵣ','本次参与解码器前向的查询位置数'],
  B:['B','批大小'],S:['S','当前输入长度'],T:['T','累计可见长度'],H:[5120,'隐藏维度'],V:[129280,'词表大小'],
  D:[512,'单头宽度'],N:[64,'查询头数'],C:[4,'残差流数'],R:[1280,'查询低秩维度'],O:[1024,'分组输出秩'],G:[8,'输出组数'],
  E:[384,'路由专家数'],K:[6,'激活的路由专家数'],F:[2304,'专家中间维度'],W:[128,'局部窗口上限'],
  J:[32,'索引头数'],I:[128,'索引头维度'],'Nₑ':['Nₑ','送入该专家的 token 数'],'Jₜ':['Jₜ','窗口与全局选位合并后的条目数'],P:['P','图像块数量'],U:['U','合并后的图像块数量'],
  M:['⌊T/m⌋','累计全局 KV 条目数'],A:['≤512','已选全局位置数'],Z:['≤128','本地可见位置数'],L:[40,'主干层数'],
  'm':['1 或 2','每个全局 KV 对应的 token 数'],'ε':['10⁻²⁰','RMSNorm 稳定项']
};
// A single prompt, with no prefix hits. S counts input positions, Sᵣ counts decoder queries.
const cedPhases={
  ced:{label:'有界预填充',total:'2,048',active:'128',keywords:'预填充 Prefill 有界重放 SWA Bounded Replay',
    detail:'L20 先为全部位置写入全局 KV 和索引键。接着，末尾 128 个位置继续经过解码器，逐层重建局部窗口。更早的内容仍可通过全局 KV 访问。',
    equation:tx`S_r=\min(S,128)=128`,
    explain:'支持有界重放的长提示词预填充。按层计，20S + 20Sᵣ 仅粗略表示主干处理的位置数，另需全长 KV 投影。它不能直接换算为加速比。'},
  cedDecode:{label:'单步解码',total:'1',active:'1',keywords:'生成 增量 Decode Decoding',
    detail:'新位置经过所有 40 层。L20 在已有全局缓存末尾追加一条 KV 和索引键。各层独立更新局部窗口，历史位置无需重新前向。',
    equation:tx`S_r=S=1,\quad T=2048+1=2049`,
    explain:'单步生成时只计算新增位置的查询。总长度 T 包含历史和新增位置。'},
  cedFull:{label:'全量预填充',total:'2,048',active:'2,048',keywords:'参考实现 PyTorch Prefill 全长 全量',
    detail:'官方 PyTorch 参考前向中，编码器和解码器都计算全部位置。全局 KV 仍只在 L20 创建。局部窗口的 128 限制每个查询可见的范围。',
    equation:tx`S_r=S=2048`,
    explain:'提示词的每个位置都有查询。窗口限制局部注意力的可见范围，不会减少参考实现中的查询数量。'}
};
const viewControls=[
  {label:'执行路径',options:Object.entries(cedPhases).map(([view,p])=>({view,label:p.label}))},
  {label:'代表层',options:[0,2,20,24,25].map(layer=>({view:'csa2',layer,label:'L'+layer,caption:layers[layer].mode}))}
];
const vlinks={
  write:['nvidia/model.py',786,819,'write_kv · L20 全局缓存'],
  trim:['nvidia/model.py',1080,1119,'Decoder SWA Replay · 裁剪前向范围'],
  layer:['nvidia/model.py',599,784,'DeepseekV4DecoderLayer.forward'], replay:['nvidia/model.py',1502,1551,'Decoder SWA Replay'],
  model:['nvidia/model.py',1210,1420,'DeepseekV4Model.forward'], att:['attention.py',940,1041,'_prepare_and_attn'],
  index:['attention.py',1435,1745,'DeepseekV4Indexer'],kv:['compressor.py',358,442,'DeepseekCompressor.forward'],
  moe:['nvidia/model.py',147,225,'DeepseekV4MoE'], draft:['nvidia/dspark.py',210,315,'DSparkDeepseekV4Model'],
  markov:['nvidia/dspark.py',523,554,'Markov & confidence'],head:['nvidia/model.py',1963,1975,'compute_logits'],
  mem:['nvidia/model.py',1552,1583,'Engram column gathers']
};
const code=(a,b,n,f='model')=>({a,b,n,f});
const weight=(key,shape,dtype)=>({key,shape,dtype});
function shard(key){
  const match=key.match(/\.experts\.(\d+)\./);
  const group=groups[match?key.replace(match[0],'.experts.#.'):key];
  return files[Array.isArray(group)?group[+match[1]]:group];
}
function catalog(layer=2,expert=0,vision=0,sharedPath=false,view='overview'){
  const {mode,kv,idx,ratio,mem}=layers[layer];
  const enc=layer<20,full=mode==='Full',reindex=mode==='Reindex',reuse=mode==='Reuse';
  const mods={};
  const def=(id,title,en,tone,ic,desc,rows,ins,outs,eqs,snips,w=[],v='model',open='',page=7,note='')=>{
    const pairs=s=>s?s.split('|').map(a=>a.split('~')):[];
    mods[id]={id,title,en,tone,ic,desc,rows:pairs(rows),ins:pairs(ins),outs:pairs(outs),eqs,snips,w,v,open,page,note};
  };
  const wt=(key,shape,type='FP8',l=layer)=>weight('layers.'+l+'.'+key,shape,type);
  const att=(key,shape,type,l)=>wt('attn.'+key,shape,type,l);
  const vis=(key,shape)=>weight('vision.blocks.'+vision+'.'+key,shape,'BF16');
  const emb=weight('embed.weight',[129280,5120],'BF16'),head=weight('head.weight',[129280,5120],'BF16');
  const img=['image_start','image_newline','image_end'].map(n=>weight(n,[5120],'BF16'));
  const X='残差流 X~B S C H',Y='更新后的残差流~B S C H',x='隐藏状态 x~B S H',y='输出 y~B S H';
  const normtex=tx`\mathrm{RMS}(x)=\frac{x\odot\gamma}{\sqrt{\frac1H\sum_i x_i^2+\epsilon}}`;
  const hcEq=[tx`X_{j+1}=B_j X_j+C_j\mathcal F_j(A_{j-1}X_j)`,'j 表示一个注意力或前馈子层。当前输入混合使用上一子层生成的 A，B 混合残差，C 写回新结果。'];
  const total=[code(1252,1275,'Transformer.forward')];
  const hcw=(kind,l=layer)=>['fn','base','scale'].map((f,i)=>wt('hc_'+kind+'_'+f,[[24,20480],[24],[3]][i],'FP32',l));
  const attnW=[att('wq_a.weight',[1280,5120]),att('q_norm.weight',[1280],'BF16'),att('wq_b.weight',[32768,1280])];
  const wkv=[att('wkv.weight',[512,5120]),att('kv_norm.weight',[512],'BF16')];
  const outW=[att('wo_a.weight',[8192,4096]),att('wo_b.weight',[5120,8192])];
  const mainW=[att('compressor.wkv.weight',[512,5120],'BF16',kv),...(ratio===2?[att('compressor.wgate.weight',[512,5120],'BF16',kv)]:[]),att('compressor.norm.weight',[512],'BF16',kv)];
  const idxW=[att('indexer.wq_b.weight',[4096,1280],'FP8',idx),att('indexer.weights_proj.weight',[32,5120],'BF16',idx),att('indexer.wk.weight',[128,512],'BF16',kv),att('indexer.k_norm.weight',[128],'BF16',kv)];
  const sink=att('attn_sink',[64],'FP32');
  const routeW=[wt('ffn.gate.weight',[384,5120],'BF16'),wt('ffn.gate.bias',[384],'FP32'),wt('ffn.gate.bias_vl',[384],'FP32')];
  const eW=(shared=false)=>['w1','w3','w2'].map((a,i)=>wt('ffn.'+(shared?'shared_experts':'experts.'+expert)+'.'+a+'.weight',i<2?[2304,5120]:[5120,2304],shared?'FP8':'FP4'));
  const ffCode=[code(891,906,'MoE.forward')],aCode=[code(766,791,'Attention.forward')],block=[code(982,996,'Block.forward')];
  const projEq=[tx`z=\mathrm{RMS}(xW_a^\top),\quad Q=zW_b^\top`,'查询先降至 1,280 维，再展开成 64 个 512 维的头。'];
  const csaEq=[tx`\mathcal J_t=\mathcal W_t\,\Vert\,\mathcal I_t`,'将局部窗口与选中的全局 KV 拼接，两部分的权重共同归一化。'];
  const scoreEq=[tx`s_{thj}=\frac{q_{th}^{\top}c_j}{\sqrt{512}}`,'每个查询头和同一个 KV 潜向量计算点积。未填满的槽位会被掩蔽。'];
  const softEq=[tx`o_{th}=\frac{\sum_{j\in\mathcal J_t}e^{s_{thj}}c_j}{e^{b_h}+\sum_{j\in\mathcal J_t}e^{s_{thj}}}`,'每个头有独立的 sink 参数 b，参与分母归一化，对分子贡献为零。'];
  const actEq=[tx`z=\mathrm{SiLU}(\min(g,10))\odot\mathrm{clip}(u,-10,10)`,'门分支只有上限，升维分支同时限制正负极值。'];
  const moeEq=[tx`y=f_s(x)+\sum_{i\in\mathcal E}w_i f_i(x)`,'每个 token 都运行共享专家，并累加 6 个被选中的路由专家。'];
  const gateEq=[tx`s_i=\sqrt{\mathrm{softplus}((W_gx)_i)}`,'用 FP32 计算路由分数，参考实现的温度默认为 1。'];
  const pickEq=[tx`\mathcal E=\mathrm{Top6}(s+b_{\rm modality})`,'文本、图像各有一组负载均衡偏置，偏置只参与选择。'];
  const weighEq=[tx`w_i=\frac{1.5\,s_i}{\sum_{j\in\mathcal E}s_j+10^{-20}}`,'从未加偏置的分数取值并归一化，最后乘路由缩放系数。'];
  const poolEq=[tx`|\mathcal P_t|\le 2048\times8=16384`,'L20 从块级分数构建候选池。后续重索引层仅从因果可见的候选项中选位。'];
  const cedEq=[tx`x_{20,t}=\mathrm{RMSNorm}(A_{19,t}^{\rm ffn}X_{20,t})`,'X₂₀ 是 L19 输出的四路残差。L20 用 L19 的 FFN 产生的混合系数加权合并 4 路，再用 attn_norm 归一化。'];
  const cedProjectEq=[tx`c_t=\mathrm{RMSNorm}(W_{20}^{KV} x_{20,t})`,'每个位置分别投影到 512 维并归一化。用旋转前的 c 生成索引键，再对主 KV 施加部分 RoPE 和 FP4 量化。'];
  const compressionEq=ratio===1?[tx`c_t=\mathrm{RMS}(W_{KV}x_t)`,'m = 1 时每个位置单独投影，省去门控池化。']:[tx`c_j=\mathrm{RMS}\left(\sum_{i\in G_j}\alpha_i\odot W_{KV}x_i\right)`,'Gⱼ 是不重叠的两个位置，α 是门控投影在组内按通道做 softmax 得到的权重。'];
  const indexEq=[tx`r_{tj}=\sum_{h=1}^{32}w_{th}\,[q_{th}^{I\top} k_j^I]_+`,'索引头分数先经 ReLU，投影权重包含 1/√(32×128) 缩放。位置 j 必须在因果边界内。'];
  const rotaryEq=[tx`R_t(a+ib)=(a+ib)e^{it\theta_j}`,'每两个旋转通道组成一个复数。仅旋转末尾 64 维，其余通道不变。'];
  const feed='B S H',stage='B S C H';
  def('text','文本输入','Text Tokens','mint','token','分词器将文本编码为整数 ID。查表得到每个位置的 5,120 维向量，同时为 Engram 准备文本哈希。','词表大小 V~129,280|隐藏维度 H~5,120|起始 / 结束 ID~0 / 1|填充 ID~2','input_ids~B S','词嵌入~B S H',[[tx`x_t=E[\mathrm{id}_t],\quad E\in\mathbb R^{V\times H}`,'嵌入矩阵按词表切分。各设备只返回自己负责的 ID，最后相加。']],[code(168,178,'ParallelEmbedding.forward'),code(1252,1259,'Transformer.forward')],[emb],'model','input',8);
  def('vision','视觉编码器','DeepSeek-ViT','teal','vision','将图片切成 14 × 14 像素的图像块。32 层 ViT 用二维旋转位置编码建模图像，再将相邻 3 × 3 个位置合并，投影到语言空间。','ViT 层数~32|注意力头~16|视觉维度~1,024|下采样~3 × 3|图像 token 上限~1,024','图像块~P 3 14 14','视觉嵌入~U H',[[tx`P=h_pw_p,\quad U=\lceil h_p/3\rceil\lceil w_p/3\rceil`,'hₚ、wₚ 是图像块网格高和宽。边缘补零后，每九个图像块合并到通道维。']],[code(98,104,'ViT.forward','vision'),code(114,119,'Aligner.forward','vision')],[weight('vision.patch_embed.proj.weight',[1024,588],'BF16'),weight('vision.norm.weight',[1024],'BF16')],'model','vision',8);
  def('fuse','嵌入融合','Embedding Fusion','teal','layers','在图像占位处写入视觉向量，保留文本嵌入。合并后的序列复制成四路残差流，作为主干网络的起点。','图像占位 ID~129,264|隐藏维度 H~5,120|残差流数 C~4|初始混合系数~[1, 0, 0, 0]','文本嵌入~B S H|图像向量（可选）~U H','融合后~B S H|主干输入~B S C H',[[tx`x_t=\begin{cases}v_j&t\in\text{image}\\E[t]&\text{otherwise}\end{cases}`,'图像起点、换行和终点使用专门的可学习向量。'],[tx`X_0=\mathrm{repeat}_4(x)`,'融合后增加残差流维度。初始的 pre 系数只读取第一路。']],[code(1231,1242,'merge_image_embeddings'),code(1255,1264,'展开残差流')],[emb,...img],'model','input',8);
  def('encoder','因果编码器','Causal Encoder','blue','layers','前 20 层按因果顺序处理输入。前两层只看局部窗口，其余 18 层每 6 层一组，组内共享压缩后的 KV 和稀疏索引。','层数~20|隐藏维度 H~5,120|注意力头~64|KV 压缩比~2 : 1|Engram 注入~L1、L14|前馈网络~DeepSeekMoE',X,'编码器输出~B S C H|L19 FFN 混合系数~B S C',[[tx`X_{20}=f_{19}\circ\cdots\circ f_0(X_0)`,'用零基层号标记 20 次主干变换，每次都包含注意力和专家层。'],cedEq,cedProjectEq],total,[wt('attn_norm.weight',[5120],'BF16',2),wt('ffn_norm.weight',[5120],'BF16',2)],'model','layer',9,'权重列举首个 Full 层 L2 的归一化参数。选择具体层可逐个查看投影与专家。');
  def('decoder','解码器','Decoder','purple','layers','后 20 层共享 L20 产生的全局 KV。L20 首次选位，L24、28、32、36 在候选池内重选，其余层沿用最近一次选位。每层仍独立计算查询和局部窗口。','层数~20|全局 KV 来源~L20|压缩比~1 : 1|重索引层~L24 / 28 / 32 / 36|候选位置上限~16,384|局部窗口~128','编码器输出~B S C H|L19 FFN 混合系数~B S C','解码器输出~B Sᵣ C H|草稿分支特征~B Sᵣ 15360',[cedEq,cedProjectEq,csaEq,poolEq],[code(1169,1180,'SharedAttentionRuntime'),...total],[att('compressor.wkv.weight',[512,5120],'BF16',20)],'replay','layer',9,'官方 PyTorch 参考代码展示完整前向。只重放最近 128 个位置的优化属于部署路径，见技术报告及 vLLM。');
  def('out','输出头','LM Head','gold','output','合并最后的四路残差流，经 RMSNorm 和独立的词表矩阵生成 logits。自回归推理默认只投影末位置。','词表大小 V~129,280|隐藏维度 H~5,120|嵌入权重共享~否|输出精度~FP32',X,'生成 logits~B V|完整 logits（可选）~B S V',[[tx`\ell=W_{\mathrm{head}}\,\mathrm{RMS}(A X)`,'输出投影和输入嵌入形状相同，但使用两套独立权重。']],[code(1268,1275,'Transformer.forward'),code(1010,1019,'ParallelHead.forward')],[weight('norm.weight',[5120],'BF16'),head],'head','head',7);
  def('draft','推测解码','DSpark','pink','bolt','读取 L37 到 L39 的输入特征。三层草稿网络并行给出五个位置的基础 logits，再由 Markov 头补充相邻 token 的依赖，置信度用于安排验证长度。','草稿层数~3|草稿块大小~5|路由专家~128 选 3|Markov 秩~256|局部窗口~128','主干特征~B S 15360|种子 ID~B','草稿 logits~B 5 V|置信分数~B 5',[[tx`\ell_i=\ell_i^{\rm base}+W_M E_M[t_{i-1}]`,'同一块内并行生成基础分数，轻量级 Markov 修正按次序采样。'],[tx`p_{\rm prefix}(k)=\prod_{i=1}^{k}p_i`,'利用各位置的条件接受概率估计前缀存活概率。最终仍需主模型验证。']],[code(1278,1286,'Transformer.forward_spec'),code(1146,1159,'DSparkBlock.forward_head')],[weight('mtp.0.main_proj.weight',[5120,15360],'FP8'),weight('mtp.2.markov_head.embed.weight',[129280,256],'BF16'),weight('mtp.2.confidence_head.proj.weight',[1,5376],'BF16')],'draft','draft',14,'三层草稿网络独立于 40 层主干。草稿输出附加首个种子 ID，参考实现的 output_ids 共有 6 个位置。');
  def('patch','图像分块','Patch Embedding','teal','vision','将每个 RGB 图像块展平成 588 个值，再用带偏置的线性层投影。','图像块~14 × 14|输入通道~3|输出维度~1,024','图像块~P 3 14 14','视觉序列~P 1024',[[tx`x_i=W_p\mathrm{vec}(p_i)+b_p`,'单个图像块的宽度是 3 × 14 × 14。']],[code(37,43,'PatchEmbed','vision')],[weight('vision.patch_embed.proj.weight',[1024,588],'BF16'),weight('vision.patch_embed.proj.bias',[1024],'BF16')],'model','',8);
  def('vatt','二维旋转注意力','2D-RoPE Attention','teal','grid','在一张图片内做双向全注意力。将网格行、列的频率分别编码到 Q 和 K 中。','视觉层数~32|头数~16|每头维度~64|RoPE 基数~10,000','视觉特征~P 1024','视觉注意力~P 1024',[[tx`Q'=R_{u,v}Q,\quad K'=R_{u,v}K`,'位置 (u, v) 由图像块的行列给出。'],[tx`Y=\mathrm{softmax}(Q'K'^\top/8)V`,'每个头宽度 64，对应缩放因子 1/8。']],[code(9,21,'get_vision_cos_sin','vision'),code(53,59,'Attention.forward','vision')],[vis('norm1.weight',[1024]),vis('attn.wqkv.weight',[3072,1024]),vis('attn.wqkv.bias',[3072]),vis('attn.wo.weight',[1024,1024]),vis('attn.wo.bias',[1024])],'model','',8);
  def('vffn','视觉前馈网络','ViT SwiGLU','teal','wave','视觉块在注意力与前馈前分别归一化并保留残差。最后一层之后再做一次 RMSNorm。','中间维度~2,816|视觉维度~1,024|激活~SwiGLU','视觉特征~P 1024','视觉特征~P 1024',[[tx`[g,u]=W_1x,\quad y=W_2(\mathrm{SiLU}(g)\odot u)`,'一个投影同时产生两条分支。']],[code(62,84,'MLP 和 Block','vision')],[vis('norm2.weight',[1024]),vis('mlp.w1.weight',[5632,1024]),vis('mlp.w2.weight',[1024,2816]),weight('vision.norm.weight',[1024],'BF16')],'model','',8);
  def('align','空间合并与投影','Pixel Unshuffle + MLP','teal','grid','将 3 × 3 的邻域移动到通道维，维度变为 9,216。两层带偏置的 MLP 再映射到语言模型的 5,120 维。','步长~3|投影输入~9,216|激活函数~GELU','视觉特征~P 1024','图像嵌入~U H',[mods.vision.eqs[0],[tx`v=W_2\,\mathrm{GELU}(W_1x+b_1)+b_2`,'无需裁掉不能整除 3 的边缘，先补齐再重排。']],[code(106,119,'Aligner','vision')],['w1.weight','w1.bias','w2.weight','w2.bias'].map((a,i)=>weight('aligner.'+a,[[5120,9216],[5120],[5120,5120],[5120]][i],'BF16')),'model','',8);
  const engramLayer=mem?layer:1;
  const eRows=tc.engram_num_embeddings[tc.engram_layer_ids.indexOf(engramLayer)];
  const ew=(k,shape,d='FP8')=>wt('engram.'+k,shape,d,engramLayer);
  const lookup=ew('embed.weight',[eRows,256]);
  const memoryW=[ew('wkv.weight',[25600,6144]),ew('q_weight',[4,5120],'BF16'),ew('k_weight',[4,5120],'BF16')];
  const hashCode=[code(160,185,'NgramHashState.forward','engram')],egCode=[code(350,366,'Engram.forward')];
  const hashEq=[tx`a_{n,h}=o_{n,h}+\left(\bigoplus_{i=0}^{n-1}r_i t_{s-i}\right)\bmod p_{n,h}`,'将相邻压缩 token ID 乘以乘子、逐项异或，再对各头的质数取模并加上偏移。'];
  const engEq=[tx`X'_c=X_c+\sigma(\mathrm{ssqrt}(s_c))v`,'分数由各路状态和记忆键的归一化点积给出。ssqrt 保留符号并对绝对值开平方，图像位置的门置零。'];
  def('memory','条件记忆','Engram','gold','cache','仅在 L1、L14 的注意力前注入记忆。每个文本位置按连续 2、3、4 个 token 查表，再用上下文控制信息写入量。','两张表合计~约 196B|当前层~L'+engramLayer+'|每个阶数的头数~8|单头维度~256|单次读取~24 行',X+'|文本哈希~B S 24',Y,[hashEq,engEq],[code(1264,1269,'前置注入'),...egCode],[lookup,...memoryW],'mem','memory',13);
  def('hash','多头哈希','N-gram Hash','gold','grid','将词表压缩到 99,092 项，按三个不同的 n-gram 长度分别生成 8 个地址。图像位置会阻断跨图 n-gram。','最大阶数~4|每层哈希列数~24|目标层~L1 / L14','token ID~B S|文本掩码~B S','两层的地址~B S 2 24',[hashEq],hashCode,[],'mem','',13);
  def('lookup','稀疏查表','Engram Lookup','gold','cache','根据当前层地址读取 FP8 表，并按 32 个元素一组的缩放系数反量化。','表行数~'+fmt(eRows)+'|单行宽度~256|拼接宽度~6,144','地址~B S 24','拼接向量~B S 6144',[[tx`u=\Vert_{n=2}^{4}\Vert_{h=1}^{8}E[a_{n,h}]`,'三种阶数、每种八个头，拼接成 24 × 256 维。']],[code(312,326,'ParallelEngramEmbedding.forward')],[lookup,ew('embed.scale',[eRows,8],'E8M0')],'mem','',13);
  def('inject','门控写入','Context Gate','gold','wave','把记忆向量投影为四个键和一个共享值。每路单独归一化并计算门控，再把值写入该路残差。','残差流~4|键和值总维度~25,600|最小绝对值~10⁻⁶',X+'|记忆向量~B S 6144',Y,[[tx`s_c=\frac{\langle\mathrm{RMS}_q(X_c),\mathrm{RMS}_k(k_c)\rangle}{\sqrt H}`,'每路的归一化只沿隐藏维度执行。'],engEq],egCode,memoryW,'mem','',13);
  for(const kind of ['attn','ffn']){
    const a=kind==='attn',which=a?'注意力':'前馈',tone=a?'blue':'purple';
    const applied=a?(layer===0?'初始 one-hot':'上一层 FFN'):'本层注意力';
    const nw=wt(kind+'_norm.weight',[5120],'BF16');
    def(a?'pre':'preff','输入混合','mHC Pre · '+(a?'Attention':'FFN'),tone,'layers','用'+applied+' 给出的 pre 系数，将四路残差加权收缩为一个子层输入。并行计算下一次混合需要的系数。','输入流数~4|系数来源~'+applied+'|投影系数数~24',X+'|混合系数~B S C',y,[[tx`\hat x_j=A_{j-1}X_j`,'沿四路残差做加权求和。'],hcEq],[code(950,962,'hc_mixes / hc_pre'),...block],hcw(kind),'layer','hc',13);
    def(a?'norm':'ffnorm',which+'归一化','RMSNorm · '+(a?'Attention':'FFN'),'mint','wave','按每个 token 的均方根缩放，再乘可学习的通道权重。方差部分以 FP32 计算。','归一化维度~5,120|稳定项 ε~10⁻²⁰|偏置~无',x,y,[[normtex,'γ 是长度为 H 的可学习向量。每个子层使用独立权重。']],[code(281,293,'RMSNorm.forward'),...block],[nw],'layer','',13);
    def(a?'post':'postff','残差写回','mHC Post · '+(a?'Attention':'FFN'),tone,'layers','把'+which+'结果写回四路残差。Sinkhorn 混合矩阵负责重新分配旧状态，post 系数控制各路接收的新信息。','残差矩阵~4 × 4|写回系数~4|Sinkhorn 迭代~20',X+'|子层输出~B S H|混合矩阵~B S C C',Y,[hcEq],[code(964,968,'hc_post'),...block],hcw(kind),'layer','hc',13);
  }
  def('hc','单遍超连接','Single-Pass mHC','blue','layers','用四路并行残差替代单一路径。输入混合系数提前一个子层生成，让当前输入混合与系数预测可以同时进行。','流数 C~4|展平维度~20,480|系数数量~4 + 4 + 16|Sinkhorn 迭代~20',X+'|上次 pre~B S C',Y+'|下次 pre~B S C',[hcEq,[tx`(A_j,B_j,C_j)=\mathcal H_j(X_j)`,'注意力和前馈子层各持有一套独立的预测矩阵。']],[...block,code(950,968,'混合与写回')],[...hcw('attn'),...hcw('ffn')],'layer','hc',13);
  def('mix','系数预测','Mix Projection','blue','sliders','展平四路状态并做统一的 RMS 缩放。一次线性变换得到 24 个数，拆成输入、输出和残差混合三部分。','投影宽度~24|输入宽度~20,480|计算精度~FP32',X,'未激活系数~B S 24',[[tx`u=\frac{W\,\mathrm{vec}(X)}{\sqrt{\mathrm{mean}(X^2)+\epsilon}}`,'下游分别对 4、4、16 个值做缩放和偏移。']],[code(950,957,'hc_mixes')],hcw('attn'),'layer','',13);
  def('sinkhorn','双随机归一化','Sinkhorn','teal','grid','用交替的行和列归一化，使残差混合矩阵的各行、各列之和接近 1。另两组系数使用 sigmoid。','矩阵~4 × 4|迭代次数~20|稳定项~10⁻⁶','未激活系数~B S 24','残差矩阵~B S C C|pre 与 post 各~B S C',[[tx`B=\mathrm{Sinkhorn}_{20}(U_B)`,'矩阵先沿行做 softmax，再交替按列、按行归一化。'],[tx`A=\sigma(U_A)+\epsilon,\quad C=2\sigma(U_C)`,'U 表示各段预测值经过对应仿射变换的结果。']],[code(426,460,'hc_split_sinkhorn','kernel')],hcw('attn'),'layer','',13);
  const how= !ratio?'仅计算局部滑窗注意力。没有全局压缩分支，也无需构建稀疏索引。':full?'本层创建全局 KV 和索引键，计算新的 Top-512 位置。'+(enc?'随后五层复用这两份结果。':'同时为后续重索引层建立候选池。'):reindex?'沿用 L20 的全局 KV 和索引键。用本层的索引查询在候选池内重新选择 512 个位置。':'沿用 L'+kv+' 的全局 KV 与 L'+idx+' 的 Top-512 位置。当前查询和局部 KV 仍由本层计算。';
  const jLabel=!ratio?'局部窗口':('CSA2 · '+mode);
  const ioKV='全局 KV~B M D',ioIdx='Top-K 位置~B S A',ioQ='查询~B S N D',ioLocal='窗口 KV~B Z D';
  def('attention',!ratio?'滑动窗口注意力':'压缩稀疏注意力',!ratio?'Sliding Window Attention':jLabel,'blue','grid',how,'查询头 / KV 头~64 / 1|单头维度~512|局部窗口~128'+(ratio?'|压缩比~'+ratio+' : 1|KV 来源~L'+kv+'|索引来源~L'+idx:''),x+(ratio&&!full?'|'+ioKV:'')+(reuse?'|'+ioIdx:'')+(reindex?'|索引键~B M I|候选掩码~B S M':''),y,[projEq,...(ratio?[csaEq]:[]),scoreEq,softEq],aCode,[...attnW,...wkv,...outW,sink,...(full?mainW:[]),...(ratio&&!reuse?idxW:[])],'att','attention',ratio?10:9);
  def('query','低秩查询投影','Q Projection','blue','layers','查询分两步投影。中间的 1,280 维归一化结果也可用来计算索引查询。','查询秩 R~1,280|查询头 N~64|头宽 D~512',x,'低秩向量~B S R|展开的查询~B S N D',[projEq,[normtex,'在低秩维度上归一化，此处把 H 换成 R。']],[code(766,773,'Attention.forward')],attnW,'att','',10);
  def('rope','旋转位置编码','Partial RoPE','blue','wave','每个查询头的末尾 64 维注入位置。'+(ratio?'CSA2 使用压缩路径的 RoPE 基数及 YaRN 频率缩放。':'纯 SWA 层关闭 YaRN，使用基础频率。'),'旋转维度~64|非旋转维度~448|频率基数~'+(ratio?'160,000':'10,000')+'|YaRN~'+(ratio?'×16':'关闭'),ioQ+'|位置~S','旋转后 Q~B S N D',[rotaryEq],[code(392,407,'apply_rotary_emb'),code(675,696,'频率初始化')],[],'att','',10);
  def('window','滑动窗口','SWA KV','mint','layers','所有主干层都有独立的局部 KV。投影、归一化和旋转后使用 FP8 表示，解码时由环形缓冲区保留最近 128 个位置。','窗口上限~128|单个 KV 维度~512|缓存格式~FP8',x+'|位置~S',ioLocal+'|局部索引~B S Z',[[tx`\mathcal W_t=\{j:\max(0,t-127)\le j\le t\}`,'包括当前 token。图中的 Z 是单次查询实际可见的局部位置数。'],[tx`k_t=R_t\,\mathrm{RMS}(W_{KV}x_t)`,'与全局 KV 分开投影，键和值共用同一条向量。']],[code(701,721,'_window_kv'),code(410,425,'get_window_topk_idxs')],wkv,'att','',9,'I/O 按解码窗口表示。预填充时可以保留整段临时张量，利用索引限定每个查询的可见范围。');
  def('compress',enc?'门控压缩':'全局 KV 投影',enc?'KV Compressor':'Global KV Projection','teal','cache',enc?'把不重叠的两个位置按通道加权池化。未满一组时只保存中间状态，等待下一个位置。':'使用 L20 混合并归一化后的注意力输入，逐位置投影出全局 KV。压缩比为 1，无需对相邻位置池化。','来源层~L'+kv+'|压缩比~'+ratio+' : 1|潜向量宽度~512',x,'累计潜向量~B M D',[...(enc?[]:[cedEq]),compressionEq],[code(458,485,'Compressor.forward')],mainW,'kv','',10);
  def('kv','全局 KV 缓存','FP4 Main KV','teal','cache',full?'先从未旋转的潜向量产生索引键，再旋转主 KV，量化后写入共享缓存。':'直接读取 L'+kv+' 生成的全局 KV。共享范围内无需为每层持有另一份全局缓存。','来源层~L'+kv+'|主 KV 格式~FP4 · E2M1|每 16 通道~1 个 E4M3 缩放|每个主 KV~288 B',full?'潜向量~B M D':'共享缓存~B M D',ioKV,[[tx`512/2+512/16=288\ \mathrm{bytes}`,'512 个四位数，加上 32 个单字节缩放因子。'],[tx`(288+68)\,(3/2+1)=890`,'索引键为 128 个四位数加 4 个缩放字节。三个 m=2 源层加一个 m=1 源层，得到长序列每 token 的全局缓存字节数。']],[code(740,764,'_compress_kv')],mainW,'kv','',14,'890 B 是全局 KV 与索引键的理论平均值，不含局部窗口、分页与运行时开销。');
  def('index','稀疏索引器','Sparse Indexer','purple','search',reindex?'读取 L20 的索引键，用本层查询重新评分。仅候选池内位置有资格进入 Top-K。':'先从未旋转的主 KV 投影索引键。32 个轻量查询头计算匹配度，并按每个位置的权重聚合。','索引头 J~32|索引维度 I~128|索引 Q / K~FP4|Top-K 上限~512','低秩查询~B S R|'+(reindex?'索引键~B M I|候选掩码~B S M':'潜向量~B M D')+'|'+x,'候选分数（逻辑）~B S M',[indexEq,[tx`M_t=\lfloor(t+1)/m\rfloor`,'零基位置 t 只可见已完成的分组。']],[code(536,566,'Indexer.forward')],idxW,'index','',11,reindex?'官方 PyTorch 代码先计分再应用候选掩码。部署时可限制计算范围，见报告的分层索引器。':'');
  def('pool','分层候选池','Candidate Pool','gold','grid','L20 额外执行块级筛选。每 8 个位置取最大分，保留得分最高的 2,048 块，确保含有最新位置的块被选中。','构建位置~L20|每块位置数~8|候选块上限~2,048|重索引位置上限~16,384','L20 索引分数~B S M','候选掩码~B S M',[[tx`b_j=\max_{i\in\mathrm{block}_j} r_i`,'最后一个可见块被优先保留，未填满的位置仍受因果边界约束。'],poolEq],[code(584,611,'select_candidate_blocks')],[],'index','',11);
  def('pick',reuse?'复用稀疏位置':'选择稀疏位置',reuse?'Reuse Indices':'Top-512','purple','grid',reuse?'跳过索引打分，直接读取 L'+idx+' 已经选好的稀疏位置。':'按分数取前 512 个位置，再按原位置升序排列。越过因果边界的无效槽标记为 −1。','索引来源~L'+idx+'|最多选取~512|输出类型~INT32',reuse?'跨层索引~B S A':'索引分数~B S M',ioIdx,[[reuse?tx`\mathcal I_t^{(l)}=\mathcal I_t^{(s)},\quad s=${idx}`:tx`\mathcal I_t=\mathrm{Top}_{\min(512,M_t)}(r_t)`,reuse?'s 为最近的 Full 或 Reindex 层。':'在可见条目不足 512 时，只取有效条目。']],[reuse?code(723,728,'_compress_topk_idxs'):code(562,581,'Indexer.forward')],[],'index','',11);
  def('sparse','注意力聚合',ratio?'Sparse Attention':'Window Attention','blue','grid',ratio?'用同一个查询同时访问局部窗口和全局 Top-K。权重在合并后的所有可见位置间竞争。':'查询只访问滑动窗口内的位置，未来 token 和无效位置被屏蔽。','每头维度~512|查询头~64|可见条目上限~'+(ratio?'128 + 512':'128')+'|Attention Sink~每头 1 个',ioQ+'|'+ioLocal+(ratio?'|'+ioKV+'|'+ioIdx:''),'聚合结果~B S N D',[...(ratio?[csaEq]:[]),scoreEq,softEq],[...aCode,code(362,387,'sparse_attn_kernel','kernel')],[sink],'att','scores',10);
  def('oproj','分组输出投影','Grouped O Projection','blue','layers','先对注意力输出做逆向 RoPE，把 64 个头分成 8 组。每组压到 1,024 维后拼接，一次线性映射恢复隐藏维度。','分组 G~8|每组头数~8|每组输出秩~1,024|输出维度~5,120','头输出~B S N D',y,[[tx`z_g=W_{a,g}\,\mathrm{vec}(R_t^{-1}o_g)`,'各组只混合自己的八个头。'],[tx`y=W_b[z_1;\ldots;z_8]`,'拼接后的输入宽度为 8,192。']],[code(780,791,'Attention.forward · Output')],outW,'att','',10,'wo_a 以 [8192, 4096] 表示，计算时重排为 [8, 1024, 4096]。');
  def('moe','混合专家','DeepSeekMoE','purple','graph','每个主干层有 384 个路由专家和 1 个共享专家。每个 token 选出 6 个路由专家，同时经过共享分支。','专家总数~384 + 1|激活专家~6 + 1|单专家中间维度~2,304|路由缩放~1.5|路由专家权重~FP4',x,y,[moeEq,gateEq,pickEq,weighEq],[...ffCode,code(811,829,'Gate.forward')],[...routeW,...eW(),...eW(true)],'moe','moe',8);
  def('gate','路由打分','Router','purple','sliders','用 384 个线性打分器同时评估每个 token。softplus 后开平方得到非负分数。','路由矩阵~384 × 5,120|计算精度~FP32|打分~sqrtsoftplus',x,'原始分数~B S E',[gateEq],[code(811,819,'Gate.forward')],[routeW[0]],'moe','',8);
  def('top','选择专家','Top-6 Routing','purple','grid','选择时加上对应模态的偏置，再从原始分数中提取权重。选中专家的权重之和为 1.5。','路由专家~384|激活数~6|路由偏置~文本 / 视觉','分数~B S E|图像掩码~B S','专家编号~B S K|权重~B S K',[pickEq,weighEq],[code(819,829,'Gate.forward')],routeW.slice(1),'moe','',8);
  for(const shared of [false,true]){
    def(shared?'shared':'expert',shared?'共享专家':'路由专家',shared?'Shared Expert':'Routed Experts',shared?'teal':'purple','cube',shared?'每个位置都经过共享专家。该分支与路由专家使用相同的 SwiGLU 结构，输出无需乘路由分数。':'按 token 的专家编号分发计算。每个命中的专家执行三个线性投影，并把对应路由权重乘到门控结果上。','专家数~'+(shared?'1':'384 选 6')+'|激活函数~SwiGLU|中间维度 F~2,304|权重格式~'+(shared?'FP8':'FP4'),x+(shared?'':'|专家编号及权重各~B S K'),y,[[tx`g=W_1x,\quad u=W_3x`,'两条分支都从 5,120 维投影到 2,304 维的专家空间。'],actEq,[shared?tx`y_s=W_2z`:tx`y_r=\sum_{i\in\mathcal E}W_{2,i}(w_i z_i)`,shared?'共享专家覆盖全部位置。':'线性降维前按权重缩放，依次合并到原 token 位置。']],[code(843,853,'Expert.forward'),...ffCode],eW(shared),'moe',shared?'sharedFF':'routedFF',8);
  }
  def('merge','专家合并','Expert Sum','blue','graph','汇总路由专家分支，再加上共享专家输出。多设备运行时先跨设备求和，避免重复加入共享结果。','输入分支~2|输出维度~5,120','路由结果~B S H|共享结果~B S H',y,[moeEq],ffCode,[],'moe','',8);
  def('last','最终混合','Final mHC','blue','layers','用 L39 前馈子层给出的 pre 系数把四路残差合成一路。','输入路数~4|输出维度~5,120',X+'|最终系数~B S C',y,[[tx`x=A_{\rm last}X_{40}`,'最后一组系数用于主干收尾。']],[code(1270,1274,'Transformer.forward'),code(959,962,'hc_pre')],hcw('ffn',39),'model','',13);
  def('finalnorm','最终归一化','Final RMSNorm','mint','wave','在词表投影前归一化最后一个隐藏向量。','隐藏维度~5,120|稳定项~10⁻²⁰',x,y,[[normtex,'使用独立的 norm.weight。']],[code(281,293,'RMSNorm')],[weight('norm.weight',[5120],'BF16')],'head','',7);
  def('lm','词表投影','Vocabulary Projection','gold','output','对归一化后的状态做一次无偏置线性投影，给出所有词表位置的 logits。','词表~129,280|生成精度~FP32',x,'末位 logits~B V',[[tx`\ell=W_{\rm head}x_{\rm last}`,'不同设备的词表切片按顺序拼接。']],[code(1010,1019,'ParallelHead.forward')],[head],'head','',7);
  def('sample','下一词元','Token Sampling','gold','token','按温度缩放 logits 后采样。温度为 0 时直接选择分数最高的位置。','输出~Token ID|候选数量~129,280','logits~B V','下一个 ID~B',[[tx`p_i=\mathrm{softmax}(\ell/\tau)_i,\quad \tau>0`,'参考实现使用指数随机变量做等价采样。']],[code(1288,1295,'sample')],[],'head','',7);
  def('tap','主干特征提取','Feature Taps','purple','layers','提取 L37、L38、L39 的输入残差流，先对四路求均值，再沿通道轴拼接、投影并归一化。','主干层~L37 / 38 / 39|拼接维度~15,360','三组主干输入各~B S C H','主干条件~B S H',[[tx`h=W_p[\bar X_{37};\bar X_{38};\bar X_{39}]`,'这里的横线表示对残差流求均值，取值发生在进入对应层之前。']],[code(1265,1275,'主干特征收集'),code(1131,1138,'forward_embed')],[weight('mtp.0.main_proj.weight',[5120,15360],'FP8'),weight('mtp.0.main_norm.weight',[5120],'BF16')],'draft','',14);
  def('noise','草稿输入','Draft Tokens','pink','token','把种子 token 放在首位，其余四个位置用噪声 ID 填充，复用主模型的嵌入表。','块大小~5|噪声 ID~128,799','种子 ID~B','草稿嵌入~B 5 C H',[[tx`u=[t_0,\nu,\nu,\nu,\nu]`,'ν 是固定的噪声 ID，五个位置一起进入三层草稿网络。']],[code(1131,1138,'forward_embed')],[emb],'draft','',14);
  def('draftblock','草稿网络','Draft Blocks ×3','pink','layers','三层网络只用滑动窗口，接收主干条件与草稿输入。每层激活 3 个路由专家，末端复用主模型的词表投影。','层数~3|路由专家数~128|每个位置激活~3 + 1|窗口~128','草稿嵌入~B 5 C H|主干条件~B S H','基础 logits~B 5 V',[[tx`\ell^{\rm base}_{1:5}=W_{\rm head}\mathrm{RMS}(A X^{\rm draft})`,'三个草稿块并行计算五个位置的状态，基础分数不含 Markov 修正。']],[code(1056,1077,'DSparkAttention'),code(1278,1285,'forward_spec')],[0,1,2].map(i=>weight('mtp.'+i+'.ffn.gate.weight',[128,5120],'BF16')).concat(head),'draft','',14);
  def('markov','相邻词元修正','Markov Head','pink','wave','根据刚采样出的 ID 读取一个 256 维表示，再投影成对下一位置的词表偏置。','秩~256|修正位置~5','基础 logits~B 5 V|种子 ID~B','草稿 ID（含种子）~B 6|Markov 向量~B 5 256',[mods.draft.eqs[0]],[code(1080,1089,'DSparkMarkovHead'),code(1146,1158,'forward_head')],['embed','head'].map(n=>weight('mtp.2.markov_head.'+n+'.weight',[129280,256],'BF16')),'markov','',14);
  def('confidence','置信度预测','Confidence Head','gold','sliders','拼接草稿隐藏状态和 Markov 向量，给每个位置输出一个置信分数。部署调度器可结合吞吐曲线确定本次验证长度。','输入维度~5,376|输出分数~5','草稿状态~B 5 H|Markov 向量~B 5 256','置信分数~B 5',[[tx`a_i=w^\top [x_i;e_i]`,'这里返回的是未激活的分数。调度策略详见技术报告。'],mods.draft.eqs[1]],[code(1092,1100,'DSparkConfidenceHead')],[weight('mtp.2.confidence_head.proj.weight',[1,5376],'BF16')],'markov','',14);
  const scoreDims='B S N Jₜ',kvDims='B S Jₜ D';
  const scoreNote='图示为单次查询的逻辑张量。实际内核分块计算并在线归一化，无需将整个概率矩阵写回显存。';
  def('gather','稀疏取数','KV Gather','teal','cache',ratio?'拼接本层的滑动窗口索引和全局 Top-K 索引，再按位置从两段 KV 中取数。':'纯滑动窗口层只取局部位置。无效下标对应的向量补零，分数在后续步骤被屏蔽。','最大可见条目数~'+(ratio?640:128)+'|共享 KV 头数~1',ioLocal+(ratio?'|'+ioKV+'|'+ioIdx:''),'选中 KV~'+kvDims,[ratio?csaEq:mods.window.eqs[0],[tx`K_j=V_j=c_j,\quad j\in\mathcal J_t`,'每个位置的 512 维潜向量同时用作键和值。']],[code(774,780,'Attention.forward'),code(358,364,'按索引取 KV','kernel')],[],'att','',10,scoreNote);
  def('dot','缩放点积','Scaled Dot Product','blue','grid','每个查询头与选中的 KV 做点积，按头维度的平方根缩放。查询有 64 个头，键和值在各头间共享。','头数~64|头维度~512|缩放~1 / √512',ioQ+'|选中键~'+kvDims,'分数~'+scoreDims,[scoreEq],[code(362,367,'点积与缩放','kernel')],[],'att','',10,scoreNote);
  def('mask','因果掩码','Causal Mask','gold','grid','窗口只保留当前和过去位置。全局索引只允许已完成的组。将无效下标转成负无穷，确保这些位置的权重为零。','无效下标~−1|掩码值~−∞','分数~'+scoreDims+'|索引~B S Jₜ','掩码后分数~'+scoreDims,[[tx`\tilde s_j=\begin{cases}s_j& j\ \mathrm{valid}\\-\infty&\mathrm{otherwise}\end{cases}`,'内核在 GEMM 前就把无效位置的累加初值设为负无穷，与点积后掩码等价。']],[code(358,367,'融合掩码','kernel'),...(ratio?[code(562,581,'因果边界')]:[code(410,425,'窗口边界')])],[],'att','',10);
  def('prob','含 Sink 的归一化','Softmax + Sink','purple','wave','把一个可学习的 sink 分数加入每个头的分母。所有真实位置的概率之和可小于 1。','Sink 参数~64|累加精度~FP32','掩码后分数~'+scoreDims+'|Sink~N','注意力权重~'+scoreDims,[[tx`p_{thj}=\frac{e^{\tilde s_{thj}}}{e^{b_h}+\sum_{k\in\mathcal J_t}e^{\tilde s_{thk}}}`,'bₕ 对应每个查询头的 attn_sink。']],[code(368,386,'在线归一化与 Sink','kernel')],[sink],'att','',10,scoreNote);
  def('value','值向量聚合','Weighted Sum','blue','layers','复用先前取出的 KV 向量作为 V。加权求和后，各头再通过逆向 RoPE 和分组输出投影。','头数~64|单头输出~512','概率~'+scoreDims+'|选中值~'+kvDims,'头输出~B S N D',[softEq],[code(376,387,'加权累加','kernel')],[],'att','',10,scoreNote);
  const pathW=eW(sharedPath),pathName=sharedPath?'共享专家':'路由专家',dtype=sharedPath?'FP8':'FP4';
  const ffSnip=[code(843,853,'Expert.forward')],fIn='送入专家的 token~Nₑ H',fMid='中间结果~Nₑ F';
  const common='分支~'+pathName+'|权重精度~'+dtype;
  def('gateproj','门控投影','Gate Projection','purple','layers','门分支和升维分支读取同一批输入。W₁ 为每个中间通道生成门控信号。',common,fIn,'门控值~Nₑ F',[[tx`g=x W_1^\top`,'每行对应一个已分发到该专家的 token。']],ffSnip,[pathW[0]],'moe','',8);
  def('upproj','升维投影','Up Projection','teal','layers','W₃ 生成与门分支同宽的内容向量。Up 是专家支路的惯用名称，本模型中间宽度小于主干宽度。',common,fIn,'内容向量~Nₑ F',[[tx`u=x W_3^\top`,'输入宽度 5,120，中间宽度 2,304。']],ffSnip,[pathW[1]],'moe','',8);
  def('silu','门控激活','Clamp + SiLU','purple','wave','先把正方向的极端值截断到 10，再施加 SiLU。负方向保留原值。','截断上界~10|截断下界~无','门控值~Nₑ F',fMid,[[tx`a=g'\sigma(g'),\quad g'=\min(g,10)`,'σ 表示 sigmoid。']],ffSnip,[],'moe','',8);
  def('clip','双边截断','Clamp','teal','sliders','将内容分支约束在对称区间内，限制低精度计算的激活范围。','截断上界~10|截断下界~−10','内容向量~Nₑ F',fMid,[[tx`u'=\max(-10,\min(u,10))`,'两侧的极值都会被截断。']],ffSnip,[],'moe','',8);
  def('product','逐元素门控','SwiGLU','purple','wave','将两个分支逐元素相乘。'+(sharedPath?'共享专家直接输出门控乘积。':'路由专家再乘上各 token 对该专家的路由权重。'),'分支~'+pathName+'|中间维度~2,304','激活门~Nₑ F|截断内容~Nₑ F'+(sharedPath?'':'|路由权重~Nₑ 1'),fMid,[actEq],ffSnip,[],'moe','',8);
  def('downproj','输出投影','Down Projection','blue','layers','W₂ 把中间向量投回 5,120 维主干空间。路由专家结果按 token 位置累加，最后加上共享分支。',common,fMid,'专家输出~Nₑ H',[[tx`y=z W_2^\top`,'路由分支中的 z 已乘过路由系数。'],moeEq],[...ffSnip,...ffCode],[pathW[2]],'moe','',8);

  // Keep the architecture boundary distinct from layer-local attention and cross-layer reuse.
  const phase=cedPhases[view];
  const boundaryOut='L19 输出 X₂₀~B S C H|L19 FFN 混合系数~B S C';
  const boundaryCode=[code(959,962,'Block.hc_pre'),code(978,996,'Block.forward')];
  const globalCode=[code(458,485,'Compressor.forward'),code(740,764,'Attention._compress_kv')];
  const boundaryW=[...hcw('ffn',19),wt('attn_norm.weight',[5120],'BF16',20)];
  const globalW=[att('compressor.wkv.weight',[512,5120],'BF16',20),att('compressor.norm.weight',[512],'BF16',20),att('indexer.wk.weight',[128,512],'BF16',20),att('indexer.k_norm.weight',[128],'BF16',20)];
  const traceDest=['追踪 L25 来源','csa2','trace',25];
  const cedDest=['CED 执行路径','ced','cedBoundary',20];
  mods.encoder.sources=[cedDest,['追踪 L19 来源','csa2','trace',19]];
  mods.decoder.sources=[cedDest,traceDest];
  def('ced','CED 架构','Causal Encoder-Decoder','teal','cache',
    'CED 把主干分成因果编码器与解码器。L19 输出四路残差，L20 混合、归一化后新建全局 KV，供后 20 层共享。各层仍独立计算查询和局部 KV。展开可对照预填充和单步解码。',
    '编码器~L0 – L19|解码器~L20 – L39|全局 KV 投影~L20 · 每位置 1 条|局部窗口~每层至多 128 个位置',
    boundaryOut,'L20 注意力输入~B S H|新增全局 KV~B S D|新增索引键~B S I',[cedEq,cedProjectEq],
    [...boundaryCode,...globalCode],[...boundaryW,...globalW],'write','ced',9);
  Object.assign(mods.ced,{openLayer:20,openLabel:'查看 CED 执行路径',sources:[['L20 投影','attention','compress',20],traceDest]});
  if(phase){
    const decode=view==='cedDecode',bounded=view==='ced';
    const {label,total:count,active,detail,equation,explain}=phase;
    const stageEq=[equation,explain];
    const stageRows='场景~'+label+'|编码位置 S~'+count+'|解码器前向 Sᵣ~'+active+'|全局 KV 总长度 T~'+(decode?'2,049':'2,048');
    const shortcut=['L20 全局投影','attention','compress',20];
    const runtime=bounded?'trim':'model';
    const example=decode?'示例从已缓存 2,048 个位置开始。':'示例输入 2,048 个 token，无前缀命中。';
    const labelScope=bounded?'有界重放':decode?'单步解码':'全量前向';
    const execCode=bounded?[...boundaryCode,...globalCode]:total;
    const decoderIn='参与前向的残差~B Sᵣ C H|混合系数~B Sᵣ C|全局 KV~B T D|索引键~B T I';
    const windowEq=bounded?[tx`\mathcal W_t=\{j:\max(S-S_r,t-127)\le j\le t\}`,
      '按原提示词从 0 编号。本例只重放位置 1920–2047，解码器局部窗口不能越过 1920 向前取值。全局分支仍可从更早的位置选取 KV。']:mods.window.eqs[0];
    mods.out.ins=[['解码器输出','B Sᵣ C H']];
    mods.out.outs=[['末位 logits','B V']];
    const modeNote=bounded?'这是部署时的近似优化。重放起点左侧的局部历史被截断，结果可能与全量前向有差异。参考代码页展示算子，裁剪逻辑见 vLLM。':decode?'每步新增一条全局 KV。旧条目继续可见，局部窗口随当前位置向前滚动。':'这是官方 PyTorch 参考实现的计算范围。完整前向同样遵守因果掩码和局部窗口限制。';
    def('cedInput','因果编码器','CED · '+label,'blue','layers',
      example+'本次输入的 '+count+' 个位置都经过 L0–19。L0 和 L1 只用局部窗口。L2、L8、L14 各建立一组 2:1 的全局缓存，供本层及后五层使用。',
      stageRows+'|Engram~L1、L14',X,boundaryOut,[mods.encoder.eqs[0],stageEq],total,mods.encoder.w,'model','layer',9);
    Object.assign(mods.cedInput,{openLayer:19,openLabel:'查看 L19 层结构',sources:[['L19 缓存来源','csa2','trace',19]]});
    def('cedBoundary','CED · '+labelScope,'Causal Encoder-Decoder','teal','layers',
      example+detail,stageRows,boundaryOut,'投影输入 x₂₀~B S H|进入解码器的残差~B Sᵣ C H|对应混合系数~B Sᵣ C',
      [stageEq,cedEq,cedProjectEq],execCode,boundaryW,runtime,'',9,modeNote);
    Object.assign(mods.cedBoundary,{keywords:phase.keywords,sources:[shortcut,traceDest]});
    def('cedGlobal','L20 全局 KV 投影','Global KV · m = 1','teal','cache',
      'L20 先用 L19 前馈子层给出的混合系数合并四路残差，再做注意力输入归一化。每个位置单独投影。先从未旋转的潜向量提取索引键，再旋转并量化主 KV。'+(decode?'保留历史，追加当前位置。':'此步骤覆盖全部 2,048 个位置。'),
      '新增位置~'+count+'|共享范围~L20 – L39|主 KV / 索引键宽度~512 / 128|压缩比~1 : 1',
      boundaryOut+(decode?'|已有主 KV~B 2048 D|已有索引键~B 2048 I':''),'共享主 KV~B T D|共享索引键~B T I',
      [cedEq,cedProjectEq,...mods.kv.eqs],mods.ced.snips,globalW,'write','attention',10,
      '这里新建解码器缓存。编码器三组 m = 2 的缓存留在各自的组内。');
    Object.assign(mods.cedGlobal,{openLayer:20,openNode:'compress',openLabel:'查看 L20 投影细节',sources:[['L20 候选池','attention','pool',20],traceDest]});
    def('cedLocal',bounded?'末尾 128 个位置':decode?'新增 1 个位置':'全部 2,048 个位置',bounded?'SWA Bounded Replay':decode?'Incremental Decode':'Full Prefill','purple','layers',
      bounded?'先写完全长 KV，再取末尾 128 个位置的残差和混合系数，继续执行 L20 的其余计算以及 L21–39。每层都运行注意力与 MoE，逐层恢复局部状态。每格表示 128 个位置。':
        decode?'新增位置在全部 40 层逐层前向。每个解码层计算自己的查询，写入本层的局部 KV，并读取窗口内的历史。':
        'L20–39 的每一层都处理 2,048 个位置。每个查询在局部分支最多看见最近 128 个位置，同时可以通过全局分支访问更早的内容。',
      stageRows+'|每层局部窗口~≤128',boundaryOut,'保留残差~B Sᵣ C H|保留混合系数~B Sᵣ C',[stageEq,windowEq],
      [...total,code(701,721,'Attention · SWA')],[],runtime,'attention',bounded?20:9,modeNote);
    Object.assign(mods.cedLocal,{openLayer:25,openNode:'window',openLabel:'查看 L25 局部窗口',sources:[['逐层计算','layer','attention',25],traceDest]});
    def('cedDecoder','解码器前向','L20 – L39 · CSA2','purple','layers',
      '每层处理 '+active+' 个查询位置，使用本层的 Q 和局部 KV。L20 从因果可见的全局位置中选出至多 512 个，并另建候选池。L24、28、32、36 在池内重选，其余层复用最近一次选位。',
      stageRows+'|共享主 KV~L20|选位示例~L25 沿用 L24',decoderIn,'解码器输出~B Sᵣ C H',
      [stageEq,csaEq,poolEq],mods.decoder.snips,[wt('attn_norm.weight',[5120],'BF16',20),att('wkv.weight',[512,5120],'FP8',20)],runtime,'csa2',11,
      '本例可见位置数低于候选上限 16,384。长序列中，候选池可缩小后续层的选位范围。');
    Object.assign(mods.cedDecoder,{openLayer:25,openLabel:'追踪 L25 的 KV 与 Top-K',sources:[['L20 首次选位','attention','pick',20],['L24 重选','attention','index',24]]});
  }

  if(view==='csa2'){
    const fromPool=idx>20;
    const origin=ratio?[['主 KV · L'+kv,'attention','compress',kv],['Top-K · L'+idx,'attention','pick',idx]]:[];
    const topk=ratio?'L'+idx+' · '+layers[idx].mode:'无';
    const originText=!ratio?'L'+layer+' 仅使用本层的查询与局部窗口。':
      full?'L'+layer+' 新建主 KV 和索引键，在因果可见的全局条目中首次选位。'+(layer===20?'同一组分数还用于构建候选池，供后续层重选。':'后续五层沿用这份主 KV 和选位结果。')+'局部窗口仍由各层独立维护。':
      reindex?'L'+layer+' 保留 L20 的主 KV，用本层的索引查询在 L20 候选池内重新评分。新的 Top-512 供本层和随后三层使用。':
      'L'+layer+' 使用 L'+kv+' 的主 KV 和 L'+idx+' 选出的位置。'+(fromPool?'L'+idx+' 以自己的索引查询，在 L20 候选池内重新评分。':'L'+idx+' 直接从因果可见的全局条目中选位。')+'L'+layer+' 跳过索引打分，仍独立计算查询和局部 KV。';
    const at=(id,op,target,props)=>Object.assign({},mods[op],{id,open:'attention',openNode:op,openLayer:target,openLabel:'查看 L'+target+' 注意力'},props);
    mods.trace=at('trace','sparse',layer,{title:'L'+layer+' · '+mode,en:ratio?'CSA2 · 跨层复用':'SWA · 局部窗口',desc:originText,
      rows:[['局部 Q 与 KV','L'+layer],['主 KV',ratio?'L'+kv+' · m = '+ratio:'无'],['Top-K 来源',topk],['候选池',fromPool?'L20 · 用于重选':layer===20?'供后续重选':'本层无需']],
      sources:[...origin,cedDest],keywords:'跨层依赖 来源 KV 复用 选位'});
    mods.traceLocal=at('traceLocal','window',layer,{title:'L'+layer+' 局部路径',en:'Q + SWA KV',desc:'当前层独立生成主查询和窗口 KV。局部窗口最多包含当前位置及之前 127 个位置。'+(ratio?'局部和全局位置共同参与注意力归一化。':'本层没有全局分支。'),
      rows:[['查询头','64'],['头维度','512'],['局部窗口','≤128']],outs:[...mods.query.outs.slice(1),...mods.window.outs],
      eqs:[projEq,...mods.window.eqs],snips:[...aCode,...mods.window.snips],w:[...attnW,...wkv],
      sources:[['查询 · L'+layer,'attention','query',layer],['窗口 · L'+layer,'attention','window',layer]]});
    if(ratio){
      const src=layers[idx],isDecoder=kv===20;
      mods.traceKV=at('traceKV','compress',kv,{title:'L'+kv+' 主 KV 与索引键',en:'Full · m = '+ratio,
        desc:(isDecoder?'L20 从编码器末端的四路残差混合出投影输入，为每个位置生成一条主 KV，供 L20–39 共享。':'L'+kv+' 将每两个连续位置按通道加权压成一条全局 KV，供 L'+kv+'–'+(kv+5)+' 共享。')+'索引键从旋转前的潜向量生成。',
        outs:[['主 KV','B M D'],['索引键','B M I']],w:[...mainW,...idxW.slice(2)],snips:globalCode,
        sources:[['缓存 · L'+kv,'attention','kv',kv],...(isDecoder?[cedDest]:[])]});
      def('traceIndex','L'+idx+' '+(fromPool?'重选':'首次选位'),src.mode+' · Top-512',src.color,'search',
        fromPool?'L'+idx+' 使用自己的索引查询、L20 的索引键和候选掩码。仅从池内因果可见的位置重选至多 512 个。主 KV 保持不变。':
          'L'+idx+' 使用本层的索引查询和索引键，从因果可见的全局条目中选出至多 512 个。'+(isDecoder?'块级候选池由同一份分数另行生成，不限制首次选位。':'本组没有候选池。'),
        '索引查询~L'+idx+'|索引键~L'+kv+'|Top-K 上限~512','低秩查询~B S R|隐藏状态~B S H|索引键~B M I'+(fromPool?'|候选掩码~B S M':''),ioIdx,
        [indexEq,[fromPool?tx`\mathcal I_t=\mathrm{Top}_{\le512}(r_t|_{\mathcal P_t})`:tx`\mathcal I_t=\mathrm{Top}_{\le512}(r_t)`,'仅在满足因果约束的有效位置中选择。']],
        [code(536,581,'Indexer.forward')],idxW.slice(0,2),'index','attention',11);
      Object.assign(mods.traceIndex,{openLayer:idx,openNode:'index',openLabel:'查看 L'+idx+' 索引器',sources:[origin[1],...(isDecoder?[['候选池 · L20','attention','pool',20]]:[])]});
      if(isDecoder){
        mods.tracePool=at('tracePool','pool',20,{sources:[['池内重选 · L24','csa2','traceIndex',24]],openLabel:'查看 L20 候选池'});
      }
    }
  }
  return mods;
}

// Geometry stays in graph coordinates. One common transform drives the HTML nodes and SVG connectors.
const views={overview:'架构总览',ced:'CED · 有界预填充',cedDecode:'CED · 单步解码',cedFull:'CED · 全量预填充',csa2:'CSA2 · 跨层复用',input:'输入与嵌入',vision:'视觉编码器',layer:'Transformer 层',attention:'注意力',moe:'混合专家',memory:'Engram',hc:'单遍超连接',head:'输出头',draft:'DSpark',scores:'注意力聚合',routedFF:'路由专家',sharedFF:'共享专家'};
const startNode={overview:'ced',ced:'cedBoundary',cedDecode:'cedBoundary',cedFull:'cedBoundary',csa2:'trace',input:'fuse',vision:'vatt',layer:'attention',attention:'query',moe:'gate',memory:'lookup',hc:'mix',head:'lm',draft:'draftblock',scores:'dot',routedFF:'gateproj',sharedFF:'gateproj'};
function makeGraph(view,l,mobile=false){
  const {mode,kv,idx,ratio,mem}=layers[l],sparse=!!ratio,own=mode==='Full',re=mode==='Reindex';
  let W=680,H=610;
  const {nodes,edges,labels,groups,node,n,tensor,mark,path,line,arc,branch,chain}=graphKit();
  if(view==='overview'){
    W=660;H=628;
    node('text',187,48,218,74,'文本输入','Text Tokens','main');
    node('vision',473,48,218,74,'图像输入','DeepSeek-ViT','main');
    node('fuse',330,150,282,70,'嵌入融合','Embedding Fusion','main');
    node('encoder',330,272,332,84,'因果编码器','L0 – L19','main','×20');
    n('ced',167,368,'CED · L20 投影','L19 输出 → 全局 KV',250,68);
    node('decoder',330,464,332,84,'解码器','L20 – L39','main','×20');
    node('out',187,578,230,76,'输出头','LM Head','main');
    node('draft',473,578,230,76,'推测解码','DSpark','main','×3');
    arc(187,85,308,115);arc(473,85,352,115);
    line(330,185,230);mark(414,207,'[B, S, 4, H]');
    line(330,314,422);mark(414,368,'[B, S, 4, H]');
    path('M164 272H111Q99 272 99 284V334','shared');
    path('M99 402V452Q99 464 111 464H164','shared');
    arc(300,506,187,540);arc(360,506,473,540,'draft');
    mark(241,523,'[B, S, 4, H]');mark(418,523,'L37 – L39','pink');
  }else if(cedPhases[view]){
    W=620;H=590;
    const {total,active}=cedPhases[view],decode=view==='cedDecode',bounded=view==='ced';
    const strip=(id,x,y,title,sub,tokens)=>{
      node(id,x,y,284,100,title,sub,'scope');
      // Each prefill cell represents 128 positions. Decode has just one new position.
      nodes.at(-1).segments={count:decode?1:16,active:tokens};
    };
    n('cedInput',310,46,'L0 – 19 · 因果编码器',decode?'新增 1 个位置':'提示词 · 2,048 个位置',310,72);
    line(310,82,118);
    n('cedBoundary',310,155,'L19 输出 · 四路残差',decode?'[B, 1, 4, 5120]':'[B, 2048, 4, 5120]',310,74);
    arc(268,192,158,246,'shared');arc(352,192,462,246);
    strip('cedGlobal',158,296,'L20 · 全局 KV 投影',decode?'追加 1 条 · 共 2,049 条':'写入全部 '+total+' 条',decode?1:16);
    strip('cedLocal',462,296,bounded?'有界重放':decode?'增量前向':'全量前向',(bounded?'末尾 ':decode?'新增 ':'全部 ')+active+' 个位置',bounded||decode?1:16);
    arc(158,346,242,415,'shared');arc(462,346,378,415);
    mark(158,373,'共享 KV + 索引键','blue');mark(462,373,'逐层计算 Q + SWA');
    n('cedDecoder',310,456,'L20 – 39 · 解码器',active+' 个位置 × 20 层',322,82);
    line(310,497,522);
    n('out',310,551,'输出头 · 下一 token','合并四路 → logits',264,58);
  }else if(view==='csa2'){
    W=620;H=492;
    if(!sparse){
      H=352;
      tensor(310,42,'L'+l+' · 当前层输入','[B, S, 5120]',268);
      line(310,65,124);
      n('traceLocal',310,163,'L'+l+' · Q + 局部 KV','窗口上限 128',290,78);
      line(310,202,262);
      n('trace',310,300,'L'+l+' · SWA','仅访问局部窗口',290,76);
    }else{
      const repick=idx>20;
      n('traceKV',158,57,'L'+kv+' · 全局 KV','Full · m = '+ratio+' · 索引键',276,82);
      if(repick){
        n('tracePool',462,57,'L20 · 候选池','≤ 2,048 块 × 8',276,82);
        arc(462,98,365,184,'shared');mark(464,134,'候选掩码','blue');
        tensor(535,225,'L'+idx+' 索引 Q','32 × 128',142,true);
        path('M464 225H428');
      }else{
        tensor(462,57,'L'+idx+' · 索引查询','32 × 128',240,true);
        arc(462,80,375,184);mark(464,134,'因果可见');
      }
      arc(221,98,267,184,kv===idx?'':'shared');mark(223,134,'索引键',kv===idx?'':'blue');
      n('traceIndex',repick?292:330,225,'L'+idx+' · '+layers[idx].mode,repick?'池内重选 Top-512':'全局评分与选位',272,82);
      if(kv===20&&!repick){
        n('tracePool',506,316,'L20 候选池','供 L24 等重选',194,66);
        path('M466 225H494Q506 225 506 237V283','shared');
      }
      n('traceLocal',461,405,'L'+l+' · 局部路径','本层 Q + SWA KV',260,84);
      n('trace',154,405,'L'+l+' · '+mode,'注意力聚合',252,84);
      line(78,98,363,own?'':'shared');mark(78,225,'主 KV',own?'':'blue');
      arc(270,266,222,363,idx===l?'':'shared');mark(245,311,'L'+idx+' · Top-512',idx===l?'':'blue');
      path('M331 405H280');
      mark(310,473,own?'L'+l+' 新建主 KV 并首次选位':re?'沿用 L20 主 KV，在 L'+l+' 重新选位':'L'+l+' 读取 L'+kv+' 主 KV 和 L'+idx+' 选位');
    }
  }else if(view==='input'){
    H=512;
    tensor(176,62,'Token IDs','[B, S]');tensor(504,62,'Image Patches','[P, 3, 14, 14]');
    n('text',176,174,'Token Embedding','[B, S, 5120]');n('vision',504,174,'DeepSeek-ViT','[U, 5120]');
    line(176,85,145);line(504,85,145);
    arc(176,203,309,291);arc(504,203,371,291);mark(175,231,'文本');mark(504,231,'视觉投影');
    n('fuse',340,320,'Embedding Fusion','token_types · image_mask',284);
    line(340,349,418);mark(422,383,'repeat ×4');
    tensor(340,441,'主干残差流','[B, S, 4, 5120]');
  }else if(view==='vision'){
    H=chain([[null,'RGB Patches','[P, 3, 14, 14]'],['patch','Patch Embedding','588 → 1024'],['vatt','2D-RoPE Attention','16 heads · 64 dim'],['vffn','ViT SwiGLU','1024 → 2816 → 1024'],['align','Pixel Unshuffle + MLP','3 × 3 · 9216 → 5120'],[null,'Image Embeddings','[U, 5120]']]);
    groups.push([183,187,314,188,'DeepSeek-ViT  ×32']);
  }else if(view==='layer'){
    let list=[[null,'输入残差流 Xₗ','[B, S, 4, 5120]']];
    if(mem)list.push(['memory','Engram','2 / 3 / 4-gram · L'+l]);
    list.push(['pre','mHC Pre','4 → 1'],['norm','RMSNorm','attn_norm.weight'],['attention',sparse?'CSA2 · '+mode:'Window Attention',sparse?'m = '+ratio+' · Top-512 + SWA':'window = 128'],['post','mHC Post','Attention · 1 → 4'],['preff','mHC Pre','4 → 1'],['ffnorm','RMSNorm','ffn_norm.weight'],['moe','DeepSeekMoE','Top-6 + 1 shared'],['postff','mHC Post','FFN · 1 → 4'],[null,'输出残差流 Xₗ₊₁','[B, S, 4, 5120]']);
    H=chain(list,340,28,278);
    const h=nodes.find(a=>a.id==='pre').y;
    for (const offset of [0,344]){
      branch(201,h+offset,94,h+offset+258);
      mark(94,h+offset+128,'残差 ×4');
    }
    if(sparse){
      const z=own?'新建 KV':('KV · L'+kv);
      tensor(586,h+172,z,own?'m = '+ratio:re?'候选池 · L20':'Top-K · L'+idx,156,true);
      path(own?'M479 '+(h+172)+'H508':'M508 '+(h+172)+'H479','shared');
    }
    mark(554,h+86,'[B, S, H]');mark(554,h+430,'[B, S, H]');
  }else if(view==='attention'){
    W=740; H=sparse?788:628;
    tensor(370,45,'Norm Output','[B, S, H]');
    const q=sparse?133:205,k=sparse?370:535;
    arc(338,68,q,133);arc(sparse?370:402,68,k,133);
    if(own)arc(420,68,607,133);
    n('query',q,162,'Q Projection','H → 1280 → 64 × 512',214);
    n('window',k,162,'SWA KV','FP8 · window 128',208);
    n('rope',q,273,'Partial RoPE','64 / 512 dim',214);line(q,191,244);
    let ry=sparse?558:400;
    if(sparse){
      if(own){
        n('compress',607,162,ratio===2?'KV Compressor':'KV Projection','m = '+ratio+' · D = 512',214);
        arc(585,191,508,244);arc(630,191,656,244);
        n('index',494,273,'Indexer','32 × 128',152);n('kv',656,273,'FP4 KV','288 B',142);
        path('M240 162H247 Q256 162 256 171V213 Q256 224 267 224H448 Q459 224 459 235V244','shared');
        if(! (l===20)){
          n('pick',494,407,'Top-512','causal mask',166);line(494,302,378);
          arc(494,436,418,ry-29);
        }else{
          n('pick',480,383,'Top-512','causal mask',164); arc(480,302,480,354);
          n('pool',581,466,'Candidate Pool','2048 × 8 · 后续层',178);
          path('M540 302V312Q540 322 550 322H586Q596 322 596 332V437','shared');
          path('M480 412V418Q480 428 470 428H428Q418 428 418 438V529');
        }
        path(l===20?'M690 302V505Q690 518 677 518H458Q446 518 446 526V529':'M656 302V505Q656 518 643 518H458Q446 518 446 526V529','shared');
      }else{
        n('kv',607,162,'KV · L'+kv,re?'共享主 KV + Index K':'复用全局 KV',208);
        if(re){
          n('index',607,273,'Reindex','L20 · 候选池内',208);line(607,191,244);
          n('pool',420,361,'Candidate Pool','L20 · 2048 × 8',194);
          path('M517 361H530Q543 361 543 348V302','shared');
          path('M240 162H247 Q256 162 256 171V213 Q256 224 267 224H552 Q562 224 562 235V244','shared');
          n('pick',607,442,'Top-512','重新选位',208);line(607,302,413);
          arc(607,471,436,ry-29);
        }else{
          n('pick',607,323,'Top-512 · L'+idx,'复用稀疏索引',208);
          arc(607,352,436,ry-29,'shared');
        }
        path('M711 162H714Q728 162 728 176V506Q728 520 714 520H470Q462 520 462 529','shared');
      }
    }
    arc(q,302,299,ry-29);
    if(re)path('M370 191V279Q370 290 359 290H323Q312 290 312 301V460Q312 471 323 471H359Q370 471 370 482V529');
    else arc(k,191,370,ry-29);
    n('sparse',370,ry,sparse?'Sparse Attention':'Window Attention',sparse?'128 + Top-512 · Sink':'window 128 · Sink',254);
    n('oproj',370,ry+100,'Grouped O Projection','8 × 1024 → 5120',254);
    tensor(370,ry+189,'Attention Output','[B, S, H]');
    line(370,ry+29,ry+71);line(370,ry+129,ry+166);
  }else if(view==='scores'){
    H=638;
    tensor(172,50,'Q · RoPE','[B, S, 64, 512]',218);
    tensor(480,50,'KV + Indices',sparse?'Window + Top-512':'Window',220,true);
    line(480,73,122);n('gather',480,151,'KV Gather',sparse?'J ≤ 640':'J ≤ 128',220);
    arc(172,73,282,228);arc(470,180,358,228);
    n('dot',320,257,'Q × Kᵀ','scale · 1 / √512',236);
    line(320,286,332);n('mask',320,361,'Causal Mask','invalid index = −1',236);
    line(320,390,430);n('prob',320,459,'Softmax + Sink','joint normalization',236);
    tensor(101,459,'attn_sink','[64]',132,true); path('M167 459H202','shared');
    path('M590 151H617Q630 151 630 164V542Q630 555 617 555H438','skip');
    mark(630,348,'V = K');
    line(320,488,526);n('value',320,555,'P × V','[B, S, 64, 512]',236);
    mark(440,309,'[B, S, N, Jₜ]');
    mark(412,505,'P');
    H=612;
  }else if(view==='routedFF'||view==='sharedFF'){
    const routed=view==='routedFF';
    H=600;
    tensor(340,48,'Expert Input','[Nₑ, 5120]',210);
    arc(307,71,172,126);arc(373,71,508,126);
    n('gateproj',172,155,'Gate · W₁','5120 → 2304');n('upproj',508,155,'Up · W₃','5120 → 2304');
    line(172,184,232);line(508,184,232);
    n('silu',172,261,'Clamp + SiLU','max = 10');n('clip',508,261,'Clamp','[−10, 10]');
    arc(172,290,310,335);arc(508,290,370,335);
    n('product',340,364,'SwiGLU',routed?'gate ⊙ up × w':'gate ⊙ up');
    if(routed){
      tensor(560,364,'路由权重','[Nₑ, 1]',144,true);
      path('M488 364H453','shared');
    }
    line(340,393,437);
    n('downproj',340,466,'Down · W₂','2304 → 5120');
    line(340,495,537);tensor(340,560,'Expert Output','[Nₑ, 5120]');
  }else if(view==='moe'){
    H=615;
    tensor(340,54,'Norm Output','[B, S, 5120]');
    arc(315,77,181,133);arc(365,77,518,357);
    n('gate',181,162,'Router','384 · √softplus');line(181,191,245);
    mark(237,218,'[B, S, E]');
    n('top',181,274,'Top-6 Routing','文本 / 图像偏置');line(181,303,357);
    n('expert',181,386,'Routed Experts','6 / 384 · FP4');
    n('shared',518,386,'Shared Expert','1 × SwiGLU · FP8');
    arc(181,415,313,471);arc(518,415,367,471);
    n('merge',340,500,'Expert Sum','routed + shared');line(340,529,563);
    tensor(340,586,'MoE Output','[B, S, 5120]');
    path('M68 162H48Q36 162 36 174V374Q36 386 48 386H68','skip');
    mark(522,287,'[B, S, H]');
  }else if(view==='memory'){
    H=chain([[null,'Token IDs','[B, S]'],['hash','N-gram Hash','2 / 3 / 4 · 8 heads'],['lookup','Engram Lookup','24 × 256 → 6144'],['inject','Context Gate','4 keys + 1 value'],[null,'残差流 X′','[B, S, 4, 5120]']],315,46);
    const p=nodes[3].y;tensor(570,p,'Residual','[B, S, 4, H]',162,true);path('M489 '+p+'H444','shared');
  }else if(view==='hc'){
    H=578;
    n('hc',340,53,'Single-Pass mHC','X · [B, S, 4, H]',216,46);
    arc(305,76,182,149);arc(375,76,492,149);
    n('pre',182,178,'mHC Pre','上一子层的 A');n('mix',492,178,'Mix Projection','4H → 24');
    line(182,207,277);line(492,207,277);
    tensor(182,300,'子层运算','Norm + Attention / FFN',238,true);n('sinkhorn',492,306,'Sinkhorn','20 iterations');
    arc(182,323,310,409);arc(492,335,370,409);
    n('post',340,438,'mHC Post','B · X + C · y');
    tensor(340,542,'新残差与下次 pre','[B, S, 4, H] + [B, S, 4]');
    line(340,467,519);mark(516,368,'B, C');
    path('M605 306H628Q640 306 640 318V530Q640 542 628 542H448','shared');mark(640,435,'A');
    path('M232 53H45Q33 53 33 65V426Q33 438 45 438H227','skip');mark(33,254,'残差');
  }else if(view==='head'){
    H=chain([[null,'Decoder Output','[B, S, 4, H]'],['last','Final mHC','4 → 1'],['finalnorm','RMSNorm','norm.weight'],['lm','LM Head','5120 → 129280'],['sample','Token Sampling','temperature τ'],[null,'Next Token ID','[B]']]);
  }else if(view==='draft'){
    H=570;
    n('tap',188,64,'Feature Taps','L37 / L38 / L39');n('noise',492,64,'Draft Tokens','Seed + 4 Noise');
    arc(188,93,307,167);arc(492,93,373,167);
    n('draftblock',340,196,'Draft Blocks ×3','SWA · 128 选 3',250);
    line(340,225,287);mark(421,256,'[B, 5, V]');
    n('markov',340,316,'Markov Head','rank 256',250);
    line(340,345,407);n('confidence',340,436,'Confidence Head','5376 → 1',250);
    tensor(340,533,'草稿与置信分数','5 tokens · 5 scores',234);
    line(340,465,510);
    path('M215 196H117Q105 196 105 208V424Q105 436 117 436H215','skip');
    mark(105,316,'草稿状态');
    path('M465 316H552Q564 316 564 328V521Q564 533 552 533H457','draft');mark(564,435,'草稿 ID');
  }
  // Compress vertical whitespace separately from the text so tall graphs stay legible.
  if(view==='layer'||view==='attention'){
    const factor=mobile?(view==='layer'?1.13:1.31):(view==='layer'?.78:.82);
    const offset=view==='layer'?14:5;
    const yy=v=>v*factor-offset;
    for(const n of nodes){n.y=yy(n.y);n.h*=factor}
    for(const t of labels)t.y=yy(t.y);
    for(const e of edges)e.t=`matrix(1 0 0 ${factor} 0 ${-offset})`;
    H=H*factor-2*offset;
  }
  if(mobile && view==='overview'){
    // Let the narrow layout use the additional vertical space for its labels.
    for(const n of nodes){n.y*=1.29;n.h*=1.29}
    for(const t of labels)t.y*=1.29;
    for(const e of edges)e.t='scale(1 1.29)';
    H*=1.29;
  }
  return {W,H,nodes,edges,labels,groups};
}

  const facts=[['主干参数','552B'],['Engram 条件记忆','约 196B'],['预填充激活 / token','8B'],['解码激活 / token','16B'],['最大上下文','1,048,576 tokens'],['主干结构','20 层编码 + 20 层解码'],['主干 MoE','384 选 6 + 1 共享'],['全局 KV / token','890 B'],['权重分片',files.length+' 个'],['权重总字节数',fmt(checkpoint.bytes)+' B']];
  const metricNotes=['参数规模按技术报告的主干口径标注。Engram 的两张稀疏查找表另计，视觉模块与草稿网络也各有独立参数。','因果编码器承担大部分预填充计算。有界预填充先为全长投影 KV，再把解码器其余计算限制到末尾至多 128 个位置。单步生成逐层运行完整主干。激活参数口径来自技术报告，不代表实测速比。','从 65,536 个位置通过 YaRN 扩展 16 倍。各层局部窗口为 128，全局访问使用稀疏选择。','主干编号 L0 至 L39。DSpark 额外的三个草稿块和视觉编码器的 32 层独立计算。','各主干层都包含一个常驻的共享专家。路由器另选六个专家，使用独立的文本与视觉偏置。','主 KV 每条 288 B，索引键每条 68 B。三个二合一的源层与一个逐 token 的源层合计 (288 + 68) × (3/2 + 1) = 890 B/token，不含局部滑窗和分配器开销。'];
const aliases={vocab_size:'V',hidden_size:'H',num_hidden_layers:'L',moe_intermediate_size:'F',num_attention_heads:'N',head_dim:'D',q_lora_rank:'R',o_lora_rank:'O',o_groups:'G',n_routed_experts:'E',num_experts_per_tok:'K',sliding_window:'W',index_n_heads:'J',index_head_dim:'I',hc_mult:'C',compress_ratios:'m',rms_norm_eps:'ε',index_topk:'A',max_position_embeddings:'Sₘₐₓ'};

const weights={
  indexUrl:hub+'model.safetensors.index.json',
  shard, url:key=>hub+shard(key),
  meta:key=>checkpoint.tensorInfo[key.replace(/\.experts\.\d+\./,'.experts.#.')],
  keys(){
    return Object.keys(groups).flatMap(k=>k.includes('.#.')?
      Array.from({length:k.startsWith('mtp.')?128:384},(_,i)=>k.replace('#',i)):[k]);
  },
  files,
  note:'I8 存放打包的 FP4 专家权重，每字节包含两个值。索引同时列出量化缩放项。',
  placeholder:'搜索键名，例如 layers.24.attn 或 experts.383'
};
function modulesAt(layer,expert,vision,view){
  const mods=catalog(layer,expert,vision,view==='sharedFF',view);
  Object.assign(mods.encoder,{openLayer:2,range:[0,19],ticks:[0,2,8,14,19]});
  Object.assign(mods.decoder,{openLayer:20,range:[20,39],ticks:[20,24,28,32,36,39]});
  mods.text.openNode='text';
  for(const m of Object.values(mods)){
    m.expert=m.w.some(w=>w.key.includes('.experts.'));
    m.vision=m.w.some(w=>w.key.includes('vision.blocks.'));
    m.links=[['技术报告 · 第 '+m.page+' 页',sourceLinks['技术报告']+'#page='+m.page]];
    if(cedPhases[view]&&m.id.startsWith('ced')&&view==='ced'){
      if(m.page!==20)m.links.push(['有界重放 · 第 20 页',sourceLinks['技术报告']+'#page=20']);
      m.links.push(['vLLM · 执行条件',vbase+'nvidia/model.py#L1585-L1618'],['vLLM · 重放范围',vbase+'decoder_replay_layers.py#L75-L146']);
    }
    const [p,a,b,n]=vlinks[m.v];
    m.implementation={name:n,version:vs.slice(0,7),label:p+' · L'+a+'–'+b,url:vbase+p+'#L'+a+'-L'+b};
    m.snips=m.snips.map(s=>({...s,get code(){return refs[s.f].slice(s.a-1,s.b).join('\n')},
      label:s.f+'.py · L'+s.a+'–'+s.b,url:hub+'inference/'+s.f+'.py#L'+s.a+'-L'+s.b}));
    if(['attention','kv','index','pick','compress','sparse','query','window','pool'].includes(m.id)&&layers[layer].ratio){
      const {kv,idx}=layers[layer];
      m.sources=[['主 KV　L'+kv,'attention','compress',kv],['Top-K　L'+idx,'attention','pick',idx]];
    }
    if(['attention','kv','index','pick','compress','window','pool'].includes(m.id)){
      (m.sources??=[]).push(['追踪来源','csa2','trace',layer]);
    }
  }
  return mods;
}
for(const l of layers){
  l.note=(l.id<20?'编码':'解码')+' · '+l.mode+(l.mem?' + Engram':'');
  l.detail=[l.kv==null?'—':'L'+l.kv,l.idx==null?'—':'L'+l.idx,l.mem?'Engram':l.id===20?'建立候选池':l.mode==='Reindex'?'候选池内重选':l.id>=37?'DSpark 取输入':'—'];
  if(l.mem)l.flag='E';
}
registerModel({
  highlights:[['CED 路径','ced','cedBoundary',20],['CSA2 复用','csa2','trace',25],['Engram','memory','lookup',14]],
  guide(view,i){
    const l=layers[i];
    if(view==='layer'){
      const detail=!l.ratio?'仅滑窗':l.mode==='Full'?'新建全局 KV 与选位':'主 KV 取自 L'+l.kv+'，选位'+(l.idx===i?'由本层重算':'取自 L'+l.idx);
      return layerGuide(view,[[1,'记忆'],[2,'压缩'],[20,'投影'],[24,'重选'],[25,'复用']],
        (i<20?'编码器':'解码器')+' · L'+i+(l.mem?' 先注入 Engram，再进入注意力。':' · ')+detail);
    }
    if(view==='memory')return layerGuide(view,tc.engram_layer_ids.map(j=>[j,'记忆注入']),
      '仅在 L1 和 L14 入口融合短语记忆，图像位置的注入门置零。');
  },
  series:'DeepSeek',released:'2026-09-10',
  id:'deepseek-v4.1-flash', name:'DeepSeek-V4.1-Flash',logo:'deepseek',
  summary:'552B · CED 因果编码器与解码器 · CSA2',
  about:'采用未带日期后缀的 DeepSeek-V4.1-Flash。配置与官方代码版本为 '+rev.slice(0,7)+'，vLLM 对照版本为 '+vs.slice(0,7)+'。',
  links:Object.entries(sourceLinks).map(([n,url],i)=>[n,url,['report','code','github','hf'][i]]),
  resources:[['完整配置',hub+'config.json'],['权重映射索引',weights.indexUrl],['推理配置',hub+'inference/config.json']],
  configLinks:[['config.json · '+rev.slice(0,7),hub+'config.json'],['inference/config.json',hub+'inference/config.json']],
  metrics:[['主干参数','552B'],['激活参数','8B <i>/</i> 16B'],['上下文长度','1M'],['主干层数','40'],['路由专家','384 <i>选</i> 6'],['全局 KV','890 <small>B/token</small>']].map(([a,b],i)=>[a,b,metricNotes[i]]),
  facts,config,symbols,weights,expertCount:384,visionCount:32,
  codeLabel:'代码',codeHeading:'DeepSeek · 官方推理实现',codeVersion:rev.slice(0,7),codeAction:'源码定位',codeNote:'代码来自固定版本。vLLM 的融合、并行和缓存路径与 PyTorch 参考实现可能不同。',
  aliases, configSymbol:k=>k.startsWith('text_config.')?(aliases[k.slice(12)]||'—'):'—',
  layers,views,startNode,catalog:modulesAt,makeGraph,defaultLayer:2,
  viewControls,viewDefaults:{csa2:25,ced:20,cedDecode:20,cedFull:20},
  layerViews:['layer','csa2','attention','moe','memory','hc','sharedFF','routedFF','scores'],
  validLayer:(view,i)=>view!=='memory'||!!layers[i].mem,
  parents:{ced:['overview','ced'],cedFull:['overview','ced'],cedDecode:['overview','ced'],csa2:['overview','ced'],layer:i=>['overview',i<20?'encoder':'decoder'],vision:['input','vision'],scores:['attention','sparse'],attention:['layer','attention'],
    sharedFF:['moe','shared'],routedFF:['moe','expert'],hc:['layer','pre'],memory:['layer','memory'],moe:['layer','moe'],input:['overview','fuse'],head:['overview','out'],draft:['overview','draft']},
  headerTitle:(view,i)=>cedPhases[view]?'CED':view==='csa2'?'CSA2':view==='layer'?(i<20?'因果编码器':'解码器'):view==='attention'?(layers[i].mode==='SWA'?'SWA':'CSA2'):views[view],
  pad:{overview:54,layer:16,head:365,vision:196,memory:40,moe:45,input:65,draft:118,hc:8},
  nav:[
    {label:'CED 执行路径',ic:'graph',tone:'teal',view:'ced',layer:20,also:['cedDecode','cedFull']},
    {label:'CSA2 跨层复用',ic:'cache',tone:'purple',view:'csa2',layer:25},
    {label:'输入与嵌入',ic:'input',tone:'mint',view:'input',children:[
      {label:'文本嵌入',view:'input',node:'text'},{label:'视觉编码器',badge:'ViT',view:'vision'},{label:'嵌入融合',view:'input',node:'fuse'}]},
    {label:'因果编码器',ic:'layers',tone:'blue',view:'layer',badge:'×20',layer:2,expanded:true,range:[0,19],also:['attention','scores'],children:[
      {label:'SWA',view:'layer',badge:'L0 – 1',layer:0,range:[0,1],also:['attention','scores']},
      {label:'CSA2',view:'layer',badge:'L2 – 19',layer:2,range:[2,19],also:['attention','scores']},
      {label:'Engram',view:'memory',badge:'L1, 14'}]},
    {label:'解码器',ic:'layers',tone:'purple',view:'layer',badge:'×20',layer:20,expanded:true,range:[20,39],also:['attention','scores'],children:[
      {label:'CSA2',view:'layer',badge:'L20 – 39',layer:20,range:[20,39],also:['attention','scores']},
      {label:'分层索引',view:'attention',node:'pool',layer:20,badge:'L20'}]},
    {label:'输出头',ic:'output',tone:'gold',view:'head'},{label:'推测解码',ic:'bolt',tone:'pink',view:'draft',badge:'DSpark'},
    {section:'通用模块'},{label:'Single-Pass mHC',ic:'wave',tone:'blue',view:'hc'},
    {label:'DeepSeekMoE',ic:'graph',tone:'purple',view:'moe',also:['routedFF','sharedFF']}
  ],
  scheduleDescription:'点选层号查看内部结构。上标 E 表示在该层入口注入 Engram。层号从 0 开始。',
  bands:[{name:'因果编码器 · L2 起 m = 2',from:0,to:19},{name:'解码器 · m = 1',from:20,to:39}],
  scheduleHead:'每层都独立计算主 Q 和窗口 KV',
  scheduleNote:'SWA 仅使用局部窗口。Full 新建全局 KV 和索引键，并计算 Top-K。Reindex 复用键值、重新选位。Reuse 直接沿用最近一组 Top-K。',
  scheduleColumns:['主 KV','Top-K','额外路径'],
  searchLayers:[2,1,20,24,25,0]
});
})();
