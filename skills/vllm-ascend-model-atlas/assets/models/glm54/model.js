"use strict";
// GLM-5.4. Number layers as in Z.ai's diagram. A step id indexes the unrolled execution.
(() => {
  const source={
    doc:'https://docs.bigmodel.cn/cn/guide/models/glm-5.4',
    paper:'https://z.ai/blog/glm-5.4?lang=en',
    fig:'https://cdn.bigmodel.cn/markdown/feishu-fbd39b457f-2.jpg',
    api:'https://docs.bigmodel.cn/api-reference/%E6%A8%A1%E5%9E%8B-api/%E5%AF%B9%E8%AF%9D%E8%A1%A5%E5%85%A8',
    en:'https://docs.z.ai/guides/llm/glm-5.4',
    hub:'https://huggingface.co/zai-org/models'
  };
  const architecture=['官方架构图',source.fig], blog=['Loop 技术博客',source.paper], docs=['模型文档',source.doc], api=['对话补全 API',source.api];
  const bands=[
    {name:'前段 · L1–26',from:0,to:25},
    {name:'首轮 · L27–54',from:26,to:53},
    {name:'次轮 · L27–54',from:54,to:81},
    {name:'后段 · L55–78',from:82,to:105}
  ];
  function step(id){
    const p=id<26?0:id<54?1:id<82?2:3;
    const l=id+1-(id>=54?28:0), first=l<3?l:l-(l-3)%4;
    const name=['前段','首轮','次轮','后段'][p], label='L'+l+(p===1||p===2?' · '+name:'');
    const own=p!==2&&l===first;
    const mode=p===2?'双库':own?'建索引':'复用';
    const color=p===2?'purple':own?'blue':'mint';
    const note=p===2?`读取首轮 L${l} 的 KV 和 L${first} 的索引，加上本轮 128 位置滑窗`:
      (own?'本层运行索引器':`复用 L${first} 的索引`)+(p===1?'，保留本层 KV 供次轮读取':'，使用本层 KV');
    const detail=[id+1,(p===2?'首轮 ':'')+'L'+first,p===2?'首轮 L'+l+' + 本轮滑窗':'本层 L'+l];
    return {id,l,first,p,name,label,own,mode,color,note,detail};
  }
  const layers=Array.from({length:106},(_,id)=>step(id));
  const config={
    '模型':{'API 标识':'glm-5.4','组织':'智谱 Z.ai','架构':'Loop Transformer','参数量级':'约 750B','上下文长度':'1M','最大输出':'128K','输入':'文本、图像、视频、文件','输出':'文本','视觉编码器':'24 层 ViT'},
    '主干':{'物理层数':78,'每次前向的层执行数':106,'前段':'L1–26','共享循环区':'L27–54','循环次数':2,'后段':'L55–78','最终归一化':'RMSNorm','输出头':'LM Head'},
    '循环':{'共享层数':28,'逐轮独立门控':2,'门函数':'RMSNorm → Linear → Sigmoid','写回':'x + β ⊙ (h − x)','跨轮缓存':'逐层 KV 潜向量与稀疏位置','次轮索引器调用':0},
    '稀疏注意力':{'机制':'DSA / MLA','独立索引':'L1、L2','分组起点':'L3','共享索引组大小':4,'索引器执行层数':21,'前缀 Top-k':2048,'次轮局部窗口':128,'两库候选数上限':2176,'次轮归一化':'单次 Softmax'},
    '资料范围':{'架构图':'Z.ai · GLM-5.4','版本核验':'2026-12-15','推理源码与权重':'未见公开版本','宽度、词表、专家配置':'未披露'}
  };
  const symbols={
    B:['B','批大小'],S:['S','当前输入的序列长度'],T:['T','当前位置可见的前缀长度'],
    H:['H','主干隐藏宽度'],V:['V','词表大小'],N:['N','查询头数'],D:['D','每个注意力头的键与查询维度'],
    C:['C','每位置 KV 潜表示宽度'],F:['F','每个头的值向量维度'],G:['G','逐 token 门的输出宽度，可广播到 H'],
    U:['U','文本 token 数'],P:['P','视觉特征位置数'],A:['A','投影后的视觉位置数'],E:['E','视觉隐藏宽度'],
    K:['K','每个查询选出的前缀位置数，循环区最多 2,048'],W:['≤128','次轮局部窗口中可见的位置数'],J:['≤2176','两路合并的条目数 K + W'],
    L:[78,'物理主干层数'],R:[2,'共享块执行轮数'],'ℓ':['ℓ','官方图中的物理层编号，从 1 开始']
  };
  const views={overview:'架构总览',input:'输入与嵌入',vision:'视觉编码器',loop:'两轮循环',layer:'DSA 主干层',index:'稀疏索引',attention:'稀疏注意力',cache:'跨轮缓存',scores:'双库聚合',gate:'阻尼门控',head:'输出头'};
  const startNode={overview:'loop',input:'fuse',vision:'vit',loop:'pass1',layer:'attention',index:'indices',attention:'attend',cache:'prefix',scores:'joint',gate:'write',head:'lm'};
  const parents={
    input:['overview','fuse'],vision:['input','vision'],loop:['overview','loop'],
    layer:i=>[['overview','prelude'],['loop','pass1'],['loop','pass2'],['overview','coda']][layers[i].p],
    index:['layer','idx'],attention:['layer','attention'],cache:['loop','cache'],scores:['cache','merge'],
    gate:i=>['loop',layers[i].p===2?'gate2':'gate1'],head:['overview','out']
  };
  const nav=[
    {label:'输入与嵌入',ic:'input',tone:'mint',view:'input',children:[
      {label:'文本嵌入',view:'input',node:'text'},{label:'视觉编码器',badge:'×24',view:'vision'},{label:'特征融合',view:'input',node:'fuse'}
    ]},
    {label:'主干网络',ic:'layers',tone:'blue',view:'layer',badge:'×78',expanded:true,children:[
      {label:'前段',badge:'L1 – 26',view:'layer',layer:0,range:[0,25]},
      {label:'首轮循环',badge:'L27 – 54',view:'layer',layer:26,range:[26,53]},
      {label:'次轮循环',badge:'L27 – 54',view:'layer',layer:54,range:[54,81]},
      {label:'后段',badge:'L55 – 78',view:'layer',layer:82,range:[82,105]}
    ]},
    {label:'输出头',ic:'output',tone:'gold',view:'head'},
    {section:'循环与注意力'},
    {label:'两轮循环',ic:'graph',tone:'purple',view:'loop',badge:'Loop'},
    {label:'阻尼门控',ic:'wave',tone:'gold',view:'gate'},
    {label:'稀疏索引',ic:'search',tone:'mint',view:'index',badge:'Top-k'},
    {label:'稀疏注意力',ic:'grid',tone:'blue',view:'attention',badge:'DSA'},
    {label:'跨轮缓存',ic:'cache',tone:'mint',view:'cache',layer:54},
    {label:'双库聚合',ic:'sliders',tone:'purple',view:'scores',layer:54}
  ];

  const tex=String.raw;
  const pairs=value=>value.split('|').map(item=>item.split('~'));
  const normalEq=tex`\operatorname{RMSNorm}(x)=\gamma\odot\frac{x}{\sqrt{H^{-1}\sum_j x_j^2+\epsilon}}`;
  const gateEq=tex`\beta_r=\sigma\!\left(\operatorname{Linear}_r(\operatorname{RMSNorm}(x_{r-1}))\right)`;
  const writeEq=tex`x_r=x_{r-1}+\beta_r\odot(h_r-x_{r-1})`;
  const loopEq=tex`26+2\cdot28+24=106`;
  const indexEq=tex`a(\ell)=\begin{cases}\ell&\ell<3\\3+4\lfloor(\ell-3)/4\rfloor&\ell\ge3\end{cases}`;
  const mixedEq=tex`p=\operatorname{softmax}\big([s^{(1)}\,;\,s^{(2)}]\big)`;
  const loopCode=`x0 = prelude(embedded)
h1, cache = pass1(shared, x0)
x1 = damp(1, x0, h1)
h2 = pass2(shared, x1, cache)
x2 = damp(2, x1, h2)
return lm_head(rms_norm(coda(x2)))`;
  const gateCode=`def damp(r, x, h):
    beta = sigmoid(linear[r](rms_norm(x)))
    return x + beta * (h - x)`;
  const firstCode=`def pass1(shared, x):
    cache = {}
    for layer in range(27, 55):
        block = shared[layer]
        if (layer - 27) % 4 == 0:
            ids = block.index(x, k=2048)
        x, latent = block.sparse(x, ids)
        cache[layer] = (latent, ids)
    return x, cache`;
  const secondCode=`def pass2(shared, x, cache):
    for layer in range(27, 55):
        block = shared[layer]
        latent, ids = cache[layer]
        prefix = gather(latent, ids)
        local = block.window(x, size=128)
        x = block.two_bank(x, prefix, local)
    return x`;
  const scoresCode=`s1 = score(q, prefix.keys)
s2 = score(q, local.keys)
p = softmax(concat(s1, s2), dim=-1)
p1, p2 = split(p, [s1.shape[-1], s2.shape[-1]], dim=-1)
return p1 @ prefix.values + p2 @ local.values`;
  function catalog(layer=0,expert=0,vision=0,view='overview'){
    const mods={};
    function def(id,title,en,tone,ic,desc,rows,ins,outs,eqs,code,extra={}){
      const links=extra.links||[architecture,blog];
      const snips=[{n:'伪代码 · '+en,url:links[0][1],code}];
      mods[id]={id,title,en,tone,ic,desc,rows:pairs(rows),ins:pairs(ins),outs:pairs(outs),eqs,snips,w:[],links,...extra};
    }
    const s=layers[layer]||layers[0], {l,p,first,own,label}=s, second=p===2;
    const prefixSource=second?'首轮 L'+l:'本层 L'+l;
    const idxSource=(second?'首轮 ':'')+'L'+first;
    const pickStep=second?l-1:layer;
    const peerStep=26+(l>=27&&l<=54?l-27:0);
    const peer=layers[peerStep];
    const headStep=first-1+(p===3?28:0);
    const current='当前层~'+label+'|执行步~'+(s.id+1)+' / 106|索引来源~'+idxSource;
    const hidden='隐状态~B S H';
    const shapeNote='形状按逻辑张量书写。字母代表未披露或随请求变化的维度。';

    // Embeddings and the four segments of the backbone.
    def('text','文本嵌入','Token Embedding','mint','token',
      '文本经分词后得到一串 token ID。嵌入表为每个 ID 取出一行向量，保留输入次序。纯文本请求可直接使用这一路。',
      '输入~文本 token|输出宽度~H|词表大小~未披露','Token ID~B U','文本嵌入~B U H',
      [[tex`e_{b,u}=E_{\mathrm{text}}[t_{b,u}]`,'在词表上查找 token 对应的向量。']],
      'text = embed_tokens(token_ids)',{open:'input',note:shapeNote,links:[architecture,docs]});
    def('vision','视觉编码器','Vision Transformer','teal','vision',
      '图像或视频中的视觉内容经过 24 层 ViT，所得特征还要投影到语言模型的表示空间。官方架构图标明了层数和投影关系。',
      '视觉主干~ViT|深度~24 层|输出~视觉特征','视觉序列~B P E','视觉编码~B P E',
      [[tex`Z_{24}=(V_{24}\circ\cdots\circ V_1)(Z_0)`,'Vᵢ 表示一个视觉编码块。这里用 P 表示视觉序列长度，省略预处理细节。']],
      `z = prepare_visual(images_or_frames)
for block in vit_blocks:  # 24 层
    z = block(z)`,{open:'vision',note:'视觉切块、帧采样、通道数和位置编码方式未在架构图中展开。',links:[architecture,docs]});
    def('fuse','输入嵌入','Input Embedding','mint','input',
      '将文本嵌入与已投影的视觉特征按输入内容组织成同宽的序列，交给前段 L1。模型接口支持文本、图像、视频及文件。',
      '视觉来源~24 层 ViT|主干入口~L1|上下文~1M','文本嵌入~B U H|投影视觉特征~B A H','主干输入~B S H',
      [[tex`X=\operatorname{Assemble}(E_{\mathrm{text}},P_{\mathrm{vis}})`,'Assemble 表示按输入结构组织向量。官方未给出占位符替换和特殊 token 的细节。']],
      `text = embed_tokens(token_ids)
visual = project(vit(inputs)) if has_vision else None
return assemble(text, visual)`,{open:'input',links:[architecture,docs]});
    def('prepare','视觉序列','Visual Input','teal','vision',
      '将图像或视频中的视觉内容转为编码器可处理的特征序列。这里从送入 ViT 的逻辑序列开始记录形状。',
      '视觉来源~图像、视频|处理目标~ViT 输入|位置数~P','视觉输入~B …','初始视觉序列~B P E',
      [[tex`Z_0=\operatorname{Prepare}(\mathrm{visual})`,'省略未公开的像素处理过程。P 和 E 分别代表位置数与视觉特征宽度。']],
      'z0 = prepare_visual(visual_input)',{links:[docs,architecture]});
    def('vit','24 层视觉主干','ViT Blocks','teal','layers',
      '视觉编码块依次处理特征。编号 1 到 24 只属于视觉主干，语言主干的 78 层另行计数。',
      '层数~24|入口~视觉序列|出口~视觉投影','初始特征~B P E','ViT 特征~B P E',
      [[tex`Z_i=V_i(Z_{i-1}),\quad i=1,\ldots,24`,'每一步传递视觉特征。这里没有假定各层共享权重。']],
      `for block in vit_blocks:
    z = block(z)
return z`,{links:[architecture,docs]});
    def('project','视觉投影','Visual Projection','mint','grid',
      '投影模块把视觉特征映射到与文本嵌入相同的隐藏宽度 H。用 A 单独表示投影后的视觉位置数。',
      '输入宽度~E|输出宽度~H|输出位置数~A','视觉特征~B P E','投影向量~B A H',
      [[tex`P_{\mathrm{vis}}=\Pi_{\mathrm{vis}}(Z_{24})`,'Π 表示从视觉空间到主干表示的映射，投影内部的具体运算未披露。']],
      'visual = project(z24)',{links:[architecture,docs]});
    def('prelude','前段','Prelude','blue','layers',
      'L1 和 L2 各自选择稀疏位置。从 L3 开始，每组首层运行索引器，其余三层沿用选出的位置。L26 的输出 x₀ 将送入首轮循环，同时作为第一道门的基准。',
      '范围~L1 – 26|层数~2 + 6 × 4|索引器执行层数~8|输出~x₀','输入嵌入~B S H','前段状态 x₀~B S H',
      [[tex`x_0=(B_{26}\circ\cdots\circ B_1)(X)`,'前段仅执行一次。每个 B 表示一个 DSA Block。'],[tex`2+6\times4=26`,'前两层独立建索引，后面有六个四层组。']],
      `x = embedded
for l in range(1, 27):
    if l < 3 or (l - 3) % 4 == 0:
        ids = indexer[l](x)
    x = dsa_block[l](x, ids)
x0 = x`,{art:'encoder',open:'layer',openLayer:0,range:[0,25]});
    def('loop','共享循环块','Loop Transformer','purple','graph',
      'L27–54 依次执行两轮。首轮保留各层的 KV 和稀疏索引，门控写回后得到 x₁。次轮使用同一组层权重，在 x₁ 上继续计算，再经独立的门得到 x₂。',
      '共享范围~L27 – 54|循环深度~28 层 × 2 轮|全网物理层数~78|主干执行步数~106','前段状态 x₀~B S H','循环结果 x₂~B S H',
      [[tex`h_1=F_\theta(x_0),\quad h_2=F_\theta(x_1;\mathcal C_1)`,'两轮共享 θ。第二轮额外读取首轮缓存，并跳过索引器。'],[writeEq,'r 取 1 或 2。每一轮都有自己的门控，hᵣ 是这一轮 28 层产生的候选状态。'],[loopEq,'统计每次前向的主干执行步数。视觉编码器和两道门单独计。']],
      loopCode,{art:'loop',open:'loop',note:'两轮都发生在同一次前向传播中，模型在后段结束后再预测下一个 token。'});
    def('coda','后段','Coda','blue','layers',
      'L55 接收第二道门写回的状态 x₂。后段执行六组 DSA 层，每组首层重新选位，另三层共享位置。最后一层把隐状态送入输出头。',
      '范围~L55 – 78|层数~6 × 4|索引器执行层数~6|执行步~83 – 106','循环结果 x₂~B S H','后段输出~B S H',
      [[tex`Y=(B_{78}\circ\cdots\circ B_{55})(x_2)`,'L55 会重新运行索引器。循环中保存的候选位置到此结束。']],
      `x = x2
for l in range(55, 79):
    if (l - 55) % 4 == 0:
        ids = indexer[l](x)
    x = dsa_block[l](x, ids)
return x`,{art:'decoder',open:'layer',openLayer:82,range:[82,105]});
    def('out','文本输出','Language Model Head','gold','output',
      'L78 输出经过最终 RMSNorm，再由语言模型头产生词表分数。生成时根据末位置的分数选出新 token。',
      '末层~L78|归一化~RMSNorm|最大输出~128K|输出模态~文本','后段输出~B S H','词表分数~B S V',
      [[tex`Z=\operatorname{LMHead}(\operatorname{RMSNorm}(Y))`,'Z 的末维对应词表。图中保留所有位置的逻辑形状，解码时可以只取最后一个位置。']],
      'logits = lm_head(rms_norm(y))',{open:'head',links:[architecture,docs]});

    // Unroll the loop to expose the shared state, cache and both residual gates.
    def('pass1','首轮循环','Loop Pass 1','blue','layers',
      '从 x₀ 出发依次执行 L27–54。七个四层组分别选择稀疏位置，每层保留自己的 KV 潜向量。最后一个块产生候选结果 h₁。',
      '物理层~L27 – 54|执行步~27 – 54|索引器执行层数~7|保存~KV 潜向量与位置',
      '前段状态 x₀~B S H','候选结果 h₁~B S H|每层 KV 潜向量~B T C|每层引用的稀疏位置~B S K',
      [[tex`(h_1,\mathcal C_1)=F_\theta^{(1)}(x_0)`,'缓存按物理层查找。组内共用位置，各层的 KV 内容独立。'],[tex`\ell_{\rm index}=27+4j,\quad 0\le j<7`,'首轮运行索引器的层为 L27、31、35、39、43、47、51。']],
      firstCode,{open:'layer',openLayer:26,range:[26,53]});
    def('pass2','次轮循环','Loop Pass 2','purple','layers',
      '第二轮从 x₁ 重新进入 L27。每层读首轮对应层的稀疏前缀，补入本轮最近 128 个位置的 KV，并用当前查询做联合注意力。',
      '物理层~L27 – 54|执行步~55 – 82|索引器执行层数~0|附加窗口~128',
      '首轮状态 x₁~B S H|首轮各层潜向量~B T C|首轮稀疏位置~B S K','候选结果 h₂~B S H',
      [[tex`h_2=F_\theta^{(2)}(x_1;\mathcal C_1)`,'F 的层权重与第一轮相同，缓存读取策略不同。'],[tex`I_\ell^{(2)}=I_\ell^{(1)}`,'次轮不再计算索引，查询仍由当前隐状态产生。']],
      secondCode,{open:'layer',openLayer:54,range:[54,81]});
    for(const r of [1,2]){
      const prev=r===1?'x₀':'x₁',next=r===1?'x₁':'x₂',cand=r===1?'h₁':'h₂',beta=r===1?'β₁':'β₂';
      def('gate'+r,'阻尼门 '+r,'Damp Gate '+r,'gold','wave',
        r===1?'第一道门用 x₀ 算出逐 token 写入比例，让 h₁ 和 x₀ 的差值有控制地进入残差流。官方观察到多数位置在这一轮写入较少，较难预测的位置往往写得更多。':'第二道门使用自己的参数，以 x₁ 为基准写入 h₂ 的变化量。官方观察到这一轮通常写入更多，结果 x₂ 离开循环并进入 L55。',
        '基准状态~'+prev+'|候选状态~'+cand+'|逐位置门值~'+beta+'|写回结果~'+next,
        prev+'~B S H|'+cand+'~B S H',next+'~B S H',
        [[tex`\beta_${r}=\sigma(\operatorname{Linear}_${r}(\operatorname{RMSNorm}(x_${r-1})))`,'门值由本轮入口状态产生。'],[tex`x_${r}=x_${r-1}+\beta_${r}\odot(h_${r}-x_${r-1})`,'候选结果先减去基准，再由门控决定写回量。']],
        gateCode+`\n\nx${r} = damp(${r}, x${r-1}, h${r})`,{open:'gate'});
    }
    def('cache','跨轮缓存','Per-Layer Cache','mint','cache',
      '首轮每层保留 KV 潜表示和对应的 Top-k 位置。次轮按物理层读出这两项，只额外维护一个局部窗口。首轮的远处信息和次轮的新近信息可同时参与注意力。',
      '作用范围~L27 – 54|索引上限~2,048|局部窗口~128|复用方式~同一物理层',
      '首轮潜表示~B T C|选中位置~B S K','每个查询的前缀潜表示~B S K C',
      [[tex`\mathcal C_1[\ell]=(C^{(1)}_\ell,I^{(1)}_\ell)`,'C 表示潜向量序列，I 表示查询可读的稀疏位置。'],[tex`C^{(1)}_\ell[I^{(1)}_\ell]`,'选出的前缀和次轮局部窗口会合并到一次 Softmax 中。']],
      `latent, ids = cache[layer]
prefix = gather(latent, ids)
local = window_cache[layer].tail(128)`,{open:'cache',openLayer:54,note:'Top-k 限制一次查询读出的条目数。无法据此推断完整前缀缓存的字节数。'});

    // Index selection and sparse MLA. K=2048 is explicitly labeled for L27–54.
    const inLoop=p===1||second;
    const budget=inLoop?'2,048':'k';
    const selection=tex`I_t=\operatorname{TopK}_{j\le t}\big(s_t(j),k\big)`;
    const indexCode=`def owner(l):
    return l if l < 3 else l - (l - 3) % 4

owner_id = owner(${l})  # L${first}
${second?`ids = cache[${l}].indices`:own?`ids = indexer[owner_id](x, k=${inLoop?'2048':'k'})`:'ids = group_indices[owner_id]'}`;
    const indexed=own?'本层计算位置':second?'跨轮复用位置':'从组首取位置';
    const indexIntro=own?(l<3?'前两层各自运行索引器，结果只供本层使用。':`L${l} 是四层组的首层。索引器选出的历史位置会传给 L${l+1} 至 L${l+3}。`):
      (second?`次轮 L${l} 读取首轮相同物理层保留的位置。最初选出这些位置的是首轮 L${first}。`:`L${l} 直接读取组首 L${first} 的 Top-k 结果，再用自己的 KV 潜向量取出对应内容。`);
    def('idx',indexed,own?'Indexer':second?'Cross-Pass Reuse':'Index Sharing',own?'blue':'mint','search',
      indexIntro,current+'|当前索引器~'+(own?'执行':'跳过'),own?hidden:'已有位置~B S K','选中的位置~B S K',
      [[indexEq,'a(ℓ) 给出负责选位的物理层。L1、L2 单独计算，L3 起每四层一组。'],[tex`a(${l})=${first}`,second?'次轮从第一轮的缓存取回该结果。':'共享索引只涉及位置数组。']],
      indexCode,{open:'index'});
    def('indices','稀疏位置','Top-k Indices','mint','search',
      `${indexIntro} 每个查询只能访问因果可见的位置。`,current+'|选择上限~'+budget,
      '可见位置得分~B S T','稀疏位置~B S K',
      [[selection,'sₜ(j) 表示候选位置 j 对当前查询 t 的索引得分。公式表达选位规则。'],[tex`K\le\min(k,T)`,inLoop?'循环块缓存标注 k 为 2,048。可见历史较短时，候选数随之减少。':'本视图用 k 表达选位预算。官方图将 2,048 标在循环缓存上。']],
      `scores = index_scores(x, history)
ids = topk_visible(scores, k=${inLoop?'2048':'k'})`,{note:own?'显示索引器的逻辑输入与输出。':'这里展示索引来源的逻辑运算，本层复用该结果。'});
    def('owner','索引来源层','Index Owner','blue','layers',
      `${idxSource} 负责这批位置的筛选。${l<3?'该层有自己的索引器。':`位置由 L${first} 至 L${first+3} 的四个块使用。`}${second?' 次轮直接访问首轮结果。':''}`,
      '索引来源~'+idxSource+'|覆盖范围~'+(l<3?'L'+l:`L${first} – ${first+3}`)+'|全主干索引器执行层数~21',
      '来源层隐状态~B S H','位置得分~B S T',
      [[indexEq,'组首编号始于 L3、L7、L11 等，每次加 4。'],[tex`2+(78-2)/4=21`,'按一次前向计算。次轮的 28 个块全部复用首轮结果。']],
      indexCode,{open:'layer',openLayer:headStep});
    def('share','索引传递','Index Routing','mint','graph',
      `${s.note}。${l>=3?'组内每个查询对相同的位置编号读取各层内容，后续注意力分数仍由当前层计算。':'该索引不延续至下一层。'}`,
      current+'|共享范围~'+(l<3?'独立':'每组 4 层'),
      '源位置~B S K','本层位置~B S K',
      [[tex`I^{${second?'(2)':'\\mathrm{use}'}}_{${l}}=I^{${inLoop?'(1)':'\\mathrm{src}'}}_{${first}}`,indexIntro]],
      indexCode);
    def('fetch','按位读取','Sparse Gather','teal','cache',
      `用选中的位置从${prefixSource} 取出相应的潜向量。${second?'本轮的局部表示将单独加入。':'相邻层可共享索引，各自读取自己的特征。'}`,
      current+'|KV 来源~'+prefixSource,'KV 潜向量~B T C|位置列表~B S K','选中潜表示~B S K C',
      [[tex`U_{\ell,t}=C_\ell[I_{\ell,t}]`,'逻辑上每个查询读取 K 行。实现可以直接按索引访存，图中形状不代表需要额外分配同等大小的张量。']],
      `latent = ${second?`cache[${l}].latent`:`kv_latent[${l}]`}
selected = gather(latent, indices)`,{open:'attention'});
    def('latent',second?'本轮局部 KV':'KV 潜向量',second?'Local KV':'KV Latent',second?'purple':'teal','cache',
      second?'由次轮当前层的输入生成新的键值表示，只保留最近 128 个可见位置。这部分保留了第二轮更新后的信息。':
        `L${l} 将上下文编码为紧凑的 KV 表示，供稀疏注意力按位置访问。${p===1?'首轮还要保留这份潜表示，次轮会再次读取。':'层间沿用的部分是位置索引。'}`,
      current+'|位置范围~'+(second?'本轮滑窗':'可见前缀'),hidden,second?'局部潜向量~B W C':'KV 潜向量~B T C',
      [[second?tex`C^{(2)}_{\ell,t}[\max(1,t-127):t]`:tex`C_{\ell,t}=f_{\mathrm{KV},\ell}(X_{\ell,t})`,second?'两端均计入，最多 128 行。':'这里抽象出 KV 编码接口。潜向量宽度和存储精度未披露。']],
      second?'local = update_window(kv_project(x), size=128)':'latent = append_history(kv_project(x))',{note:shapeNote});
    def('attention',second?'双库稀疏注意力':'稀疏注意力',second?'Two-Bank Sparse MLA':'Sparse MLA',second?'purple':'blue','grid',
      second?`次轮 L${l} 的查询同时读取首轮 L${l} 的稀疏前缀和次轮的局部窗口。两路候选一起归一化。`:
        `${label} 用本层查询与稀疏位置上的键进行匹配，再按注意力权重汇总值向量。${own?'本层执行索引器。':`索引由 L${first} 提供。`}`,
      current+'|读取~'+(second?'前缀与窗口':'稀疏前缀'),
      '当前状态~B S H|位置~B S K|前缀潜表示~B T C'+(second?'|本轮局部潜表示~B W C':''),'注意力结果~B S H',
      [[second?mixedEq:tex`p_t=\operatorname{softmax}\big(s_t[I_t]\big)`,second?'前缀与局部窗口竞争同一份概率质量。':'先按稀疏索引确定位置，再计算这些条目的注意力权重。'],[tex`o_t=\sum_j p_{t,j}v_j`,'按单个注意力头展示，输出投影回到 H 维。']],
      second?scoresCode:`q = query(x)
selected = gather(latent, ids)
out = sparse_mla(q, selected)`,{open:'attention'});
    def('block','主干层输出','DSA Block','blue','layers',
      `${label} 将注意力结果整合回隐状态。${l===54?'这一轮的最后一层把候选状态送入阻尼门。':l===26?'前段结束，x₀ 将进入首轮。':l===78?'主干结束，结果进入最终 RMSNorm。':'隐状态继续传给下一层。'}`,
      current+'|下一步~'+(l===54?'阻尼门 '+p:l===78?'最终归一化':'L'+(l+1)),
      '当前隐状态~B S H|注意力结果~B S H','更新后隐状态~B S H',
      [[tex`Y_\ell=\operatorname{BlockUpdate}_\ell(X_\ell,O_\ell)`,'BlockUpdate 代表 DSA 块内余下的更新过程，内部细节未在 5.4 架构图中展开。']],
      'return block_update(hidden, attention_output)',{note:'官方资料没有注明 GLM-5.4 的前馈网络宽度、专家数与路由配置。'});
    def('query','查询投影','Query','blue','grid',
      `本层从当前隐状态生成 Q。${second?'第二轮会重新计算查询，用它比较两路缓存中的内容。':'即使稀疏位置由其他层选出，查询仍按当前层输入计算。'}`,
      '当前层~'+label+'|头数~N|单头宽度~D',hidden,'查询~B S N D',
      [[tex`Q_\ell=f_{Q,\ell}(X_\ell)`,'符号化表示查询生成过程，省略未披露的内部投影细节。']],
      'q = query(hidden)');
    def('attend',second?'联合归一化':'稀疏聚合',second?'Single Softmax':'Sparse Attention',second?'purple':'blue','wave',
      second?'将两个库的注意力分数放在同一条候选轴上归一化。两路可以包含相同的 token 位置，每一路都保留自己的表示。':
        '每个查询只在选中的位置上计算注意力。索引器的打分用于选位置，具体读取权重由注意力重新计算。',
      current+'|Softmax 轴~'+(second?'K + W':'K'),
      '查询~B S N D|前缀潜表示~B S K C'+(second?'|本轮局部潜表示~B S W C':''),'逐头结果~B S N F',
      [[second?mixedEq:tex`p_j={\exp(s_j)\over\sum_{i\in I_t}\exp(s_i)}`,'s 表示当前查询对候选条目的匹配分数。'],[tex`o=\sum_j p_jv_j`,'按单个位置、单个头表达逻辑运算。']],
      second?scoresCode:`scores = score(q, selected.keys)
p = softmax(scores, dim=-1)
return p @ selected.values`,second?{open:'scores',openLayer:layer}:{});
    def('oproj','输出投影','Output Projection','blue','grid',
      '各头的注意力结果整合到主干宽度，供 DSA 块后续更新隐状态。这里采用多头注意力的等价逻辑表达。',
      '输入头数~N|每头值维度~F|输出宽度~H','逐头结果~B S N F','注意力输出~B S H',
      [[tex`O=f_{\mathrm{out}}\big([o_1,\ldots,o_N]\big)`,'按头拼接后映射到 H。推理时可以将等价运算融合。']],
      'out = output_project(head_results)');

    // Match two banks by physical layer, keeping entries from different passes distinct.
    const cacheRows=`物理层~L${peer.l}|位置来自~首轮 L${peer.first}|前缀来自~首轮 L${peer.l}|窗口来自~次轮 L${peer.l}`;
    def('saved','首轮潜表示','Pass 1 KV','mint','cache',
      `首轮 L${peer.l} 保留逐位置的 KV 潜向量。第二轮读取相同物理层的表示，引用的稀疏位置由首轮 L${peer.first} 选出。`,
      cacheRows,'首轮潜向量~B T C','缓存潜向量~B T C',
      [[tex`C^{(1)}_{${peer.l}}\in \mathbb{R}^{B\times T\times C}`,'T 是当前可见的前缀长度。图中用 C 表示单个位置的潜表示宽度。']],
      `latent = cache[${peer.l}].latent`,{open:'layer',openLayer:peerStep,openNode:'latent'});
    def('savedIds','首轮位置','Pass 1 Top-k','mint','search',
      `首轮 L${peer.first} 的索引器为这一组每个查询挑选至多 2,048 个位置。次轮 L${peer.l} 直接读取首轮留存的结果。`,
      cacheRows,'首轮选位~B S K','复用位置~B S K',
      [[tex`I^{(2)}_{${peer.l}}=I^{(1)}_{${peer.first}}`,'仅索引沿用组首的结果，KV 内容始终来自首轮对应层。']],
      `ids = cache[${peer.l}].indices`,{open:'index',openLayer:peerStep});
    def('prefix','稀疏前缀','Sparse Prefix','mint','cache',
      `首轮 L${peer.l} 的潜表示按查询选位取回，构成第一个库。它能访问较远的历史，也能包含最近的 token。`,
      cacheRows,'首轮潜向量~B T C|首轮位置~B S K','稀疏前缀~B S K C',
      [[tex`P_t=C^{(1)}_{${peer.l}}\left[I^{(1)}_{${peer.first},t}\right]`,'先按位置找到潜向量，再用于当前查询。'],[tex`K\le \min(T,2048)`,'上限限制每个查询选中的位置数。']],
      `latent, ids = cache[${peer.l}]
prefix = gather(latent, ids)`);
    def('window','次轮滑窗','Pass 2 SWA','purple','cache',
      '第二个库只保留第二轮最近的局部表示。窗口向前滑动时，久远位置可由第一轮稀疏前缀提供。',
      '物理层~L'+peer.l+'|窗口~128 个位置|额外历史~仅局部 KV',
      '次轮新潜向量~B S C|既有局部缓存~B W C','逐查询可见窗口~B S W C',
      [[tex`\mathcal W_t=\{j:\max(1,t-127)\le j\le t\}`,'位置从 1 开始计数，因果窗口包含当前位置。'],[tex`W=\min(T,128)`,'128 限制每个查询可见的第二轮局部位置数。']],
      `def window(t, history):
    start = max(0, t - 127)  # 下标从 0 开始
    return history[start:t + 1]`,{note:'图形按可见窗口表述。实际缓存可以滚动维护，第二轮无需保存全部历史。'});
    def('merge','双库稀疏 MLA','Two-Bank Sparse MLA','purple','grid',
      '第二轮查询同时访问第一轮稀疏前缀和当前轮的滑窗。两库中的相同位置可以共存，因为它们代表不同轮次的特征。',
      '前缀上限~2,048|滑窗上限~128|合计上限~2,176|归一化~1 次 Softmax',
      '次轮 Q~B S N D|稀疏前缀~B S K C|次轮窗口~B S W C','逐头输出~B S N F',
      [[tex`J=K+W\le2048+128=2176`,'计算条目数时保留跨轮重叠位置。'],[mixedEq,'归一化后，两库所有条目的权重之和为 1。']],
      scoresCode,{open:'scores',openLayer:peerStep+28});
    for(const r of [1,2]){
      const left=r===1;
      def(left?'globalScore':'localScore',left?'前缀匹配分数':'窗口匹配分数',left?'Prefix Scores':'Window Scores',left?'mint':'purple','wave',
        left?'用本轮查询评估首轮提供的稀疏候选。索引器只决定哪些位置可读，匹配分数由第二轮查询与相应键决定。':'用同一份第二轮查询与窗口内键匹配。窗口里的键来自更新后的状态，即使与前缀位置重合，分数也可不同。',
        '查询~次轮 Q|键值来源~'+(left?'首轮稀疏前缀':'次轮滑窗')+'|个数上限~'+(left?'2,048':'128'),
        '当前查询~B S N D|可见键~B S N '+(left?'K':'W')+' D','分数~B S N '+(left?'K':'W'),
        [[tex`s^{(${r})}_j=\operatorname{score}(q^{(2)},k^{(${r})}_j)`,'按单个头表示逻辑匹配过程。投影和缩放因子在 score 中省略。']],
        left?'s1 = score(q, prefix.keys)':'s2 = score(q, local.keys)');
    }
    def('joint','联合 Softmax','Single Softmax','purple','sliders',
      '先合并两路分数，再进行一次 Softmax。若两路各自归一化，每路的概率和都会等于 1，便无法直接体现两路间的相对权重。',
      '候选轴~K + W|最多条目~2,176|概率和~1',
      '前缀分数~B S N K|滑窗分数~B S N W','联合概率~B S N J',
      [[mixedEq,'每个查询、每个注意力头独立进行一次归一化。'],[tex`p^{(r)}_j=\frac{\exp s_j^{(r)}}{\sum_{i=1}^K \exp s_i^{(1)}+\sum_{i=1}^W\exp s_i^{(2)}}`,'两路共用分母。例如一条前缀记录与一条窗口记录分数相同且没有其他记录时，二者权重各为 0.5。']],
      scoresCode);
    def('sum','加权汇聚','Weighted Sum','blue','wave',
      '将联合概率按两路候选数分段。分别乘以对应值向量并相加，得到每个注意力头的输出。两路共用一次归一化产生的权重。',
      '权重来源~联合 Softmax|条目数~K + W|单头输出宽度~F',
      '联合概率~B S N J|前缀值~B S N K F|窗口值~B S N W F','逐头结果~B S N F',
      [[tex`o=\sum_{i=1}^Kp^{(1)}_iv^{(1)}_i+\sum_{j=1}^Wp^{(2)}_jv^{(2)}_j`,'这是逻辑上的加权和。推理实现可以直接在潜表示空间执行等价计算。']],
      scoresCode);

    // The gate controls the change across the entire 28-layer sub-stack.
    def('shared','共享层组','Shared Layers','blue','layers',
      '每次把该轮入口状态传给 L27–54 的全部 28 层，产生候选状态 hᵣ。阻尼发生在这一组层的末端。',
      '轮次~r = 1, 2|共享物理层~28|每轮候选~hᵣ','入口状态~B S H','候选状态~B S H',
      [[tex`h_r=F_\theta^{(r)}(x_{r-1})`,'省略缓存参数，重点展示阻尼门与共享层的依赖关系。']],
      'h = shared_stack(x, pass_id=r)',{open:'loop'});
    for(const final of [false,true]){
      def(final?'norm':'gnorm',final?'最终 RMSNorm':'门控 RMSNorm','RMSNorm',final?'gold':'mint','wave',
        final?'对 L78 输出的每个位置沿隐藏维归一化，将结果送入语言模型头。':'用本轮入口状态计算门控信号。沿隐藏维按均方根缩放，使门控对输入尺度变化更稳定。',
        '输入~'+(final?'L78 输出':'本轮入口状态')+'|归一化维度~H|稳定项~未披露',hidden,'归一化结果~B S H',
        [[normalEq,'常规 RMSNorm 写法。γ 表示增益，ε 为数值稳定项。']],
        `scale = rsqrt(mean(x * x, dim=-1, keepdim=True) + eps)
return gamma * x * scale`);
    }
    def('beta','逐轮独立门值','Linear + Sigmoid','gold','sliders',
      '每轮使用独立的门控投影。Sigmoid 把投影值压到 0 和 1 之间，决定每个 token 的候选变化写回多少。',
      '门控数~2|输入~本轮入口状态|激活函数~Sigmoid','归一化结果~B S H','逐位置门值~B S G',
      [[gateEq,'r 表示当前轮。门值按照主干更新所需的形状逐元素应用或广播。'],[tex`\sigma(z)=\frac{1}{1+e^{-z}}`,'β 越大，写回的候选变化越多。']],
      'beta = sigmoid(linear[r](normalized))',{note:'官方图未标注线性投影的输出宽度，用 G 表示可与 H 兼容的门控维度。'});
    def('delta','候选变化量','Candidate Delta','blue','wave',
      '从 28 层输出中减去本轮入口状态，抽取这轮带来的变化。门控随后只缩放这部分变化。',
      '候选状态~hᵣ|入口状态~xᵣ₋₁|输出~Δᵣ',
      '候选状态~B S H|入口状态~B S H','变化量~B S H',
      [[tex`\Delta_r=h_r-x_{r-1}`,'如果候选状态与入口相同，无论门值如何，残差流都会保持原样。']],
      'delta = candidate - x');
    def('write','门控写回','Damped Update','gold','wave',
      '将缩放后的候选变化加回入口状态。较小的门值保留更多原始状态，较大的门值让结果更接近候选状态。',
      '首轮输出~x₁ → L27|次轮输出~x₂ → L55|写回次数~每轮 1 次',
      '入口状态~B S H|门值~B S G|变化量~B S H','写回结果~B S H',
      [[writeEq,'两道门采用相同的更新规则，各有自己的投影。'],[tex`x_r=(1-\beta_r)\odot x_{r-1}+\beta_r\odot h_r`,'示例取单个分量 x = 2、h = 6、β = 0.25，则写回后为 3。']],
      gateCode);
    def('lm','语言模型头','LM Head','gold','output',
      '把归一化的主干向量映射为词表分数。生成下一 token 时，只需读取最后位置的 logits。',
      '输入维度~H|输出维度~V|结果~Logits','归一化结果~B S H','词表分数~B S V',
      [[tex`z_t=\operatorname{LMHead}(y_t)`,'每个词表项对应一个分数。官方资料没有给出确切词表大小和嵌入权重绑定方式。']],
      'logits = lm_head(normalized)');
    def('sample','下一个 token','Token Sampling','gold','token',
      '服务端按采样设置从词表分布生成下一 token。官方模型文档推荐 temperature 为 1、top_p 为 0.95，最大输出为 128K。',
      '推荐温度~1|推荐 top_p~0.95|输出上限~128K','末位置分数~B V','新 token ID~B',
      [[tex`p=\operatorname{softmax}(z/\tau)`,'温度 τ 调节候选概率分布。'],[tex`t_{\rm next}\sim\operatorname{TopP}(p,0.95)`,'按推荐 API 配置说明核采样。服务端的其他生成策略未展开。']],
      `p = softmax(last_logits / temperature)
return sample(top_p(p, threshold=0.95))`,{links:[docs,api]});

    const linksToSource=[
      ['索引 · '+idxSource,'layer','idx',headStep],
      ...(second?[[`KV · 首轮 L${l}`,'layer','latent',pickStep]]:p===1?[[`次轮 L${l}`,'cache','prefix',layer+28]]:[])
    ];
    for(const id of ['idx','indices','share','fetch','latent','attention','attend','block']){
      mods[id].sources=linksToSource.filter(([,v,n,i])=>v!==view||n!==id||i!==layer);
    }
    for(const id of ['saved','savedIds','prefix','window','merge','joint']){
      mods[id].sources=[
        [`首轮索引 L${peer.first}`,'layer','idx',peer.first-1],
        [`首轮 KV L${peer.l}`,'layer','latent',peerStep],
        [`次轮 L${peer.l}`,'attention','attend',peerStep+28]
      ];
    }
    mods.text.openNode='text';
    mods.gate1.openLayer=peerStep;
    mods.gate2.openLayer=peerStep+28;
    mods.gate1.sources=[['首轮入口 · L27','layer','attention',26],['首轮出口 · L54','layer','block',53]];
    mods.gate2.sources=[['次轮入口 · L27','layer','attention',54],['次轮出口 · L54','layer','block',81]];
    mods.pass1.ticks=[26,34,42,50,53];
    mods.pass2.ticks=[54,62,70,78,81];
    mods.loop.sources=[['首轮 · L27','layer','attention',26],['次轮 · L27','layer','attention',54]];
    return mods;
  }


  function makeGraph(view,l=0,mobile=false){
    const {nodes,edges,labels,node,n,tensor,mark,path,line,arc,branch,chain,finish}=graphKit();
    const s=layers[l]||layers[0], second=s.p===2, own=s.own;
    const peer=s.l>=27&&s.l<=54?s:layers[26];
    const src=(second?'首轮 ':'')+'L'+s.first;
    let W=680,H=600;
    if(view==='overview'){
      W=660; H=654;
      node('text',185,50,219,74,'文本输入','Text Tokens','main');
      node('vision',475,50,232,74,'视觉输入','ViT · 24 层','main');
      node('fuse',330,154,288,66,'输入嵌入','Input Embedding','main');
      node('prelude',330,258,330,70,'前段','Prelude · L1 – 26','main','×26');
      node('loop',330,373,350,80,'共享循环块','L27 – 54 · 28 层','main','×2');
      node('coda',330,488,330,70,'后段','Coda · L55 – 78','main','×24');
      node('out',330,594,306,72,'文本输出','RMSNorm + LM Head','main');
      arc(185,87,301,121);arc(475,87,359,121);
      line(330,187,223);line(330,293,333);line(330,413,453);line(330,523,558);
      mark(369,313,'x₀');mark(369,433,'x₂');
      path('M505 394H576Q588 394 588 382V364Q588 352 576 352H505','shared');
      mark(566,373,'x₁ + 缓存','blue');
    }else if(view==='input'){
      H=545;
      tensor(177,54,'文本 token','[B, U]',238);
      tensor(503,54,'图像或视频','Visual Input',238);
      n('text',177,166,'文本嵌入','[B, U, H]',240);
      n('vision',503,166,'视觉编码器','ViT × 24',240);
      n('project',503,273,'视觉投影','[B, A, H]',240);
      n('fuse',340,382,'输入嵌入','Input Embedding',270);
      tensor(340,489,'送入 L1','[B, S, H]',250);
      line(177,77,137);line(503,77,137);line(503,195,244);
      path('M177 195V315Q177 327 189 327H301Q313 327 313 339V353');
      arc(503,302,367,353);line(340,411,466);
    }else if(view==='vision'){
      H=chain([[null,'图像或视频','Visual Input'],['prepare','视觉序列','[B, P, E]'],['vit','视觉主干 × 24','Vision Transformer'],['project','视觉投影','E → H'],[null,'送往输入嵌入','[B, A, H]']],340,44,268);
    }else if(view==='loop'){
      H=650;
      tensor(294,46,'前段状态 x₀','L26 · [B, S, H]',270);
      n('pass1',294,154,'首轮循环','L27 – 54 · 7 组',270);
      n('gate1',294,264,'阻尼门 1','Damp Gate 1',270);
      n('cache',553,264,'跨轮缓存','KV + Top-k',201);
      n('pass2',294,384,'次轮循环','L27 – 54 · 共享权重',270);
      n('gate2',294,494,'阻尼门 2','Damp Gate 2',270);
      tensor(294,604,'写回结果 x₂','进入 L55',270);
      line(294,69,125);line(294,183,235);line(294,293,355);line(294,413,465);line(294,523,581);
      mark(332,209,'h₁');mark(332,324,'x₁');mark(332,439,'h₂');
      branch(159,46,73,264);mark(73,154,'x₀');
      path('M294 324H85Q73 324 73 336V482Q73 494 85 494H159','skip');mark(73,410,'x₁');
      path('M429 154H541Q553 154 553 166V235','shared');
      path('M553 293V372Q553 384 541 384H429','shared');
      mark(553,198,'逐层保存','mint');mark(553,337,'按层复用','mint');
    }else if(view==='layer'){
      H=558;
      const x=own?340:507;
      tensor(x,48,'输入 · '+s.label,'[B, S, H]',240);
      if(!own) tensor(173,48,src+' · 索引','[B, S, K]',230,true);
      n('idx',173,165,own?'索引器':second?'跨轮复用':'组内复用',own?'Top-k · L'+s.first:src+' · Top-k',242);
      n('latent',507,165,second?'局部 KV':'KV 潜向量',second?'SWA · 128':'当前层 L'+s.l,242);
      n('attention',340,290,second?'双库稀疏注意力':'稀疏注意力',second?'Two-Bank MLA':'Sparse MLA',254);
      n('block',340,399,'主干层输出','DSA Block · L'+s.l,254);
      tensor(340,504,s.l===54?'候选状态 h'+(second?'₂':'₁'):s.l===26?'前段状态 x₀':s.l===78?'送往最终归一化':'送往 L'+(s.l+1),'[B, S, H]',248);
      if(own){
        arc(314,71,173,136);arc(366,71,507,136);line(340,71,261);
      }else{
        line(173,71,136,'shared');line(507,71,136);
        path('M405 71V89Q405 101 393 101H352Q340 101 340 113V261');
      }
      arc(173,194,304,261,'shared');arc(507,194,376,261);
      if(second){
        tensor(109,290,'首轮 L'+s.l,'KV Latent',154,true);
        path('M186 290H213','shared');
      }
      path(`M${x+120} 48H641Q653 48 653 60V387Q653 399 641 399H467`,'skip');
      mark(653,244,'X');line(340,319,370);line(340,428,481);
    }else if(view==='index'){
      H=570;
      tensor(318,44,'来源层输入 · '+src,'[B, S, H]',254);
      n('owner',318,142,'索引来源层',src+' · Indexer',254);
      n('indices',318,240,'稀疏位置',s.p===1||second?'Top-2048':'Top-k',254);
      n('share',318,338,s.l<=2?'本层独立使用':second?'次轮直接复用':'组内共享索引','供 '+s.label+' 使用',254);
      n('fetch',318,436,'按位读取','Sparse Gather',254);
      tensor(318,528,'选中潜表示','[B, S, K, C]',254);
      tensor(563,436,(second?'首轮 ':'')+'L'+s.l+' · KV','[B, T, C]',180,true);
      line(318,67,113);line(318,171,211);line(318,269,309,own?'':'shared');line(318,367,407);
      path('M473 436H445','shared');line(318,465,505);
    }else if(view==='attention'){
      H=556;
      const a=second?230:175,b=second?561:505;
      tensor(a,48,'当前层 · '+s.label,'[B, S, H]',240);
      tensor(b,48,second?'首轮 KV 与位置':'本层 KV 与位置','KV + Top-k',208,true);
      n('query',second?120:a,167,'查询投影','[B, S, N, D]',second?198:231);
      if(second){
        n('window',340,167,'次轮滑窗','SWA · 128',198);
        arc(208,71,120,138);arc(252,71,340,138);line(340,196,263);
      }else line(a,71,138);
      n('fetch',b,167,'按位读取','KV · L'+s.l,second?198:231);
      n('attend',340,292,second?'双库联合聚合':'稀疏聚合',second?'Single Softmax':'Softmax · Top-k',262);
      n('oproj',340,400,'输出投影','N × F → H',262);
      tensor(340,504,'注意力输出','[B, S, H]',240);
      line(b,71,138,'shared');arc(second?120:a,196,304,263);arc(b,196,376,263);
      line(340,321,371);line(340,429,481);
    }else if(view==='cache'){
      W=720;H=555;
      n('saved',127,58,'首轮潜表示','Layer '+peer.l,213);
      n('savedIds',360,58,'首轮位置','来自 L'+peer.first,208);
      tensor(594,58,'次轮 L'+peer.l,'当前局部表示',200);
      n('prefix',244,172,'稀疏前缀','Top-2048',237);
      n('window',594,172,'次轮滑窗','SWA · 128',205);
      n('merge',323,296,'双库稀疏 MLA','Single Softmax',256);
      tensor(590,296,'次轮查询 Q','[B, S, N, D]',192,true);
      n('oproj',323,404,'输出投影','N × F → H',256);
      tensor(323,506,'注意力输出','[B, S, H]',234);
      arc(127,87,213,143,'shared');arc(360,87,275,143,'shared');line(594,81,143);
      arc(244,201,291,267,'shared');arc(594,201,355,267);
      path('M494 296H451','shared');line(323,325,375);line(323,433,483);
    }else if(view==='scores'){
      H=576;
      tensor(179,53,'次轮 Q 与前缀 K','首轮 · ≤ 2,048',230,true);
      tensor(501,53,'次轮 Q 与窗口 K','次轮 · ≤ 128',230,true);
      n('globalScore',179,168,'前缀匹配分数','[B, S, N, K]',230);
      n('localScore',501,168,'窗口匹配分数','[B, S, N, W]',230);
      n('joint',340,296,'联合 Softmax','K + W ≤ 2,176',258);
      n('sum',340,412,'加权汇聚','Weighted Sum',258);
      tensor(340,525,'逐头结果','[B, S, N, F]',234);
      line(179,76,139);line(501,76,139);
      arc(179,197,305,267);arc(501,197,375,267);line(340,325,383);
      tensor(102,412,'前缀 V','首轮值向量',157,true);tensor(578,412,'滑窗 V','次轮值向量',157,true);
      path('M180.5 412H211','shared');path('M499.5 412H469','shared');line(340,441,502);
    }else if(view==='gate'){
      H=568;
      tensor(340,46,'本轮入口 xᵣ₋₁','[B, S, H]',252);
      n('gnorm',188,159,'门控 RMSNorm','输入 xᵣ₋₁',227);
      n('shared',492,159,'共享层组','L27 – 54',222);
      n('beta',188,274,'逐轮独立门值','Linear + σ',227);
      n('delta',492,274,'候选变化量','hᵣ − xᵣ₋₁',222);
      n('write',340,405,'门控写回','xᵣ₋₁ + βᵣ ⊙ Δᵣ',264);
      tensor(340,521,'写回状态 xᵣ','[B, S, H]',238);
      arc(310,69,188,130);arc(370,69,492,130);line(188,188,245);line(492,188,245);
      arc(188,303,304,376);arc(492,303,376,376);
      path('M466 46H635Q647 46 647 58V262Q647 274 635 274H603','skip');
      path('M214 46H45Q33 46 33 58V393Q33 405 45 405H208','skip');
      mark(33,220,'xᵣ₋₁');mark(647,159,'xᵣ₋₁');mark(223,326,'βᵣ','gold');mark(526,326,'Δᵣ');
      line(340,434,498);
    }else if(view==='head'){
      H=chain([[null,'后段输出 · L78','[B, S, H]'],['norm','最终 RMSNorm','[B, S, H]'],['lm','语言模型头','H → V'],['sample','下一个 token','Top-p · 0.95'],[null,'Token ID','[B]']],340,44,276);
    }
    if(mobile&&view==='overview'){
      for(const n of nodes){n.y*=1.22;n.h*=1.22}
      for(const mark of labels)mark.y*=1.22;
      for(const edge of edges)edge.t='scale(1 1.22)';
      H*=1.22;
    }
    return finish(W,H);
  }

  registerModel({
    highlights:[['两轮循环','loop','pass1',26],['同层两轮','layer','attention',27],['双库注意力','cache','prefix',55]],
    guide(view,i){
      const s=layers[i];
      if(!['layer','index','attention'].includes(view))return;
      const note='第 '+(i+1)+' / 106 步 · '+s.name+' L'+s.l+' · '+s.note+'。';
      if(s.p===1||s.p===2){
        return layerGuide(view,[s.l-1,s.l+27].map(j=>[j,'第 '+(j+1)+' 步',view,null,layers[j].label]),note,'同一物理层的两轮计算');
      }
      return layerGuide(view,[25,26,54,82].map(j=>[j,layers[j].name,view,null,'L'+layers[j].l]),note);
    },
    series:'GLM',released:'2026-11-23',
    id:'glm-5.4',name:'GLM-5.4',logo:'glm',
    summary:'约 750B · Loop Transformer · 多模态',
    about:'依据智谱 2026 年 11 月发布的 GLM-5.4 官方架构图、技术博客和 API 文档整理。层号从 L1 开始。106 步、21 次索引器执行及 2,176 个候选上限由图中数字推导。截至 2026 年 12 月 15 日，尚未找到官方公开的完整权重与推理源代码。页面以符号说明未披露的张量维度。',
    links:[['技术博客',source.paper,'report'],['架构原图',source.fig,'graph'],['模型文档',source.doc,'book'],['API 参考',source.api,'code']],
    resources:[['Z.ai · 英文模型说明',source.en],['Hugging Face · 智谱公开模型列表',source.hub]],
    metrics:[
      ['参数量级','≈750B','智谱用于描述这一架构的量级，精确总量和每 token 激活量未披露。'],
      ['循环层数','28 <i>×</i> 2','L27–54 使用同一组物理层执行两遍。'],
      ['上下文长度','1M','模型文档标明 1M 上下文，最大输出 128K token。'],
      ['主干深度','78 <i>→</i> 106','78 个物理层，每次前向执行 106 步。另有 24 层视觉编码器。'],
      ['稀疏前缀','2,048','循环区每个查询最多选取 2,048 个前缀位置。第二轮复用首轮索引。'],
      ['次轮滑窗','128 <small>tokens</small>','次轮保留最近 128 个位置的局部 KV，两路候选通过单次 Softmax 归一化。']
    ],
    facts:[['门控','每轮独立的逐 token 阻尼门'],['索引器执行层数','2 + 6 + 7 + 0 + 6 = 21'],['双库条目上限','2,048 + 128 = 2,176'],['输出模态','文本'],['推理代码与权重','未见官方公开版本']],
    weightNote:'尚未找到 GLM-5.4 官方权重索引。表中保留逻辑张量形状，未披露的宽度使用符号表示。',
    codeNote:'这里的伪代码按 GLM-5.4 官方架构图和技术博客编写，用于说明依赖关系与执行顺序。函数名由图解定义。',
    config,symbols,layers,views,startNode,catalog,makeGraph,defaultLayer:26,stepNumbers:true,pad:{overview:68},
    aliases:{'物理层数':'L','循环次数':'R','门函数':'βᵣ','写回':'xᵣ','前缀 Top-k':'K','次轮局部窗口':'W','两库候选数上限':'J'},
    layerViews:['layer','index','attention','cache','scores'],
    validLayer:(view,i)=>Number.isInteger(i)&&i>=0&&i<106&&(!['cache','scores'].includes(view)||(i>=54&&i<82)),
    nav,parents,bands,legend:'跨轮复用',
    scheduleTitle:'主干层级调度表',scheduleHead:'执行顺序与缓存来源',scheduleColumns:['执行步','索引来源','KV 来源'],
    scheduleDescription:'按执行顺序展开 78 个物理层。L27–54 首轮和次轮共享权重。蓝色层计算稀疏索引，绿色层复用组首位置，紫色层读取首轮缓存并加入次轮滑窗。'
  });
})();
