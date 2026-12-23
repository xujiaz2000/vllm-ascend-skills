"use strict";
// MiniMax M4. Physical layer IDs are zero-based. No checkpoint metadata is inferred.
(()=>{
  const repo='https://github.com/MiniMax-AI/MiniMax-M4';
  const pdf=repo+'/blob/main/docs/MiniMax_M4_Technical_Report.pdf';
  const report=anchor=>'https://arxiv.org/html/2612.11484v1'+(anchor?'#'+anchor:'');
  const msaPaper=p=>'https://arxiv.org/pdf/2612.07395#page='+p;
  const ref=(label,anchor)=>['M4 · '+label,report(anchor)];
  const fig=ref('图 3','S2.F3'),setup=ref('§4.2','S4.SS2'),sparse=ref('式 (1)–(2)','S2.E1'),score=ref('式 (3)–(5)','S2.E3'),
        look=ref('式 (6)','S2.E6'),io=ref('图 11','S3.F11'),completion=ref('§3.3.2','S3.SS3.SSS2.Px2'),route=ref('§2.4.1','S2.SS4.SSS1');
  const api='https://platform.minimax.io/docs/guides/text-generation';
  const symbols={
    B:['B','批大小'],S:['S','本次输入长度'],T:['T','含当前位置的可见前缀长度'],H:[7168,'主干隐藏宽度'],
    V:['V','词表投影宽度，报告未给出精确值'],U:['U','文本位置数'],P:['P','段内时空 patch 数'],A:['A','合并后的视觉位置数'],
    Dv:['Dv','视觉隐藏宽度，用符号表示'],K:['≤128','当前查询选中块数'],N:['N','候选块数，单一连续前缀为 ⌈T/16⌉'],
    J:['≤2048','所选块内满足因果条件的位置数'],E:[384,'路由专家数'],F:[5120,'单专家中间宽度'],C:['C','连续视觉片段的 token 数'],
    rKV:['rKV','同请求与层内去重后命中的非固定历史块数'],mKV:['mKV','同请求与层内去重后缺失的历史块数'],
    R:['R','单个专家接收的 token 数'],M:['M','草稿候选位置数，随推理设置而变']
  };
  const config={
    '模型':{'总参数':'2.74T','每 token 激活':'66B','上下文':'1M','隐藏宽度':7168,'主干层数':68,'稠密层':'L0–3','混合专家层':'L4–67','位置编码':'部分 RoPE · YaRN'},
    'MSA2 主路':{'注意力层':'全 68 层','查询头数':128,'共享 KV 头数':1,'Q / K 维度':256,'旋转维度':64,'V 维度':192,'每块 token 数':16,'选块上限':128,'每查询预算':2048},
    '压缩索引':{'查询头':16,'键头':1,'每头维度':128,'旋转维度':64,'池化窗口':4,'每完整块代表键':4,'块分':'跨头与窗口取最大','必选':'首块和局部块','前瞻':'L0–1 本层，L2 起提前两层'},
    '前馈':{'路由专家':384,'文本每次选择':4,'共享专家':1,'专家中间宽度':5120,'视觉路由':'分块 Expert Choice','稠密前馈中间宽度':'报告未披露'},
    '视觉与草稿':{'MiniMax ViT':'约 631M · 32 层','时空块':'2 × 14 × 14','空间合并':'2 × 2','段内注意力':'双向 · 3D RoPE','训练早期':'1 个 MTP 模块','1M 训练阶段起':'5 层稠密 DSpark'},
    'MFlashKV':{'SSD 配置':'本地或远端 SSD 保存完整历史','HBM':'压缩索引、固定块和历史缓存','8 位 KV 块':'16 × 256 B = 4 KiB','读取单位':'仅缺失的历史块','同步条件':'全部所选块可见'},
    '资料范围':{'模型结构':'技术报告 §2、§4.2','服务系统':'§3.1、§3.3.2','权重索引、精确键名':'官方仓库未提供','时序轴':'依赖关系示意，无实测耗时'}
  };
  const bands=[{name:'本层索引 · Dense',from:0,to:1},{name:'两层前瞻 · Dense',from:2,to:3},{name:'两层前瞻 · MoE',from:4,to:67}];
  function layerInfo(id){
    const early=id>=2,src=early?id-2:id,dense=id<4;
    const kind=dense?'Dense':'MoE',origin=early?'L'+src+' 注意力后':'L'+id+' 输入';
    return {id,early,src,dense,kind,origin,mode:early?(dense?'稠密·前瞻':'MoE · 前瞻'):'稠密·本层',
      note:origin+' → L'+id+' 索引 · '+kind,color:!early?'teal':dense?'blue':'purple',
      detail:[origin,'L'+id+' 输入',kind]};
  }
  const layers=Array.from({length:68},(_,i)=>layerInfo(i));
  const views={overview:'架构总览',vision:'视觉与文本',layer:'主干层结构',msa2:'MSA2 双分支',indexer:'压缩多头索引',
    ahead:'提前两层选块',moe:'分模态专家路由',kv:'MFlashKV 分级存储',timeline:'异步预取时序',late:'异步预取时序',hit:'异步预取时序',compare:'对照 M3.1 Flash'};
  const startNode={overview:'stack',vision:'patch',layer:'attn',msa2:'mainKV',indexer:'idxInput',ahead:'tap',moe:'txtRoute',kv:'kvPlan',
    timeline:'timeStart',late:'timeStart',hit:'timeStart',compare:'cmpOverview'};
  const parents={vision:['overview','vision'],layer:['overview','stack'],msa2:['layer','attn'],indexer:['msa2','index'],ahead:['overview','lookahead'],
    moe:['layer','ff'],kv:['overview','cache'],timeline:['kv','kvPlan'],hit:['kv','kvPlan'],late:['kv','kvPlan'],compare:['overview','stack']};
  const nav=[
    {label:'视觉与文本',view:'vision',ic:'vision',tone:'mint',badge:'ViT'},
    {label:'主干网络',view:'layer',ic:'layers',tone:'blue',badge:'×68',expanded:true,children:[
      {label:'本层索引 · Dense',view:'layer',layer:0,range:[0,1],badge:'L0–1'},
      {label:'提前索引 · Dense',view:'layer',layer:2,range:[2,3],badge:'L2–3'},
      {label:'提前索引 · MoE',view:'layer',layer:6,range:[4,67],badge:'L4–67'}]},
    {label:'分模态专家路由',view:'moe',ic:'chip',tone:'purple',badge:'MoE'},
    {label:'输出与草稿',view:'overview',node:'draft',ic:'bolt',tone:'pink',badge:'DSpark'},
    {section:'稀疏注意力'},
    {label:'双分支注意力',ic:'graph',tone:'blue',view:'msa2',badge:'MSA2',expanded:true,children:[
      {label:'共享 KV 与值切片',view:'msa2',node:'mainKV',badge:'MQA'},
      {label:'压缩多头索引',view:'indexer',badge:'4 合 1'},
      {label:'提前两层选块',view:'ahead',badge:'n − 2'}]},
    {section:'推理与对照'},
    {label:'分级存储',view:'kv',ic:'cache',tone:'teal',badge:'MFlashKV'},
    {label:'异步预取时序',view:'timeline',also:['hit','late'],ic:'wave',tone:'gold',badge:'I/O'},
    {label:'对照 M3.1 Flash',view:'compare',ic:'grid',tone:'purple'}
  ];
  function guide(view,i){
    if(!['layer','msa2','ahead'].includes(view))return;
    const s=layers[i];
    return layerGuide(view,[[0,'本层'],[2,'初次前瞻'],[4,'首个 MoE'],[6,'跨两个 MoE']],
      'L'+i+' 主路读本层输入，索引读'+s.origin+'。'+(s.early?'中间经过 '+layers[i-2].kind+'、MSA2、'+layers[i-1].kind+'。':'前两层没有跨层预取窗口。'));
  }
  const indexExample={
    label:'可见长度 T',min:1,max:1000000,initial:8195,presets:[[16,'首块'],[2048,'满预算'],[8195,'尾块'],[1000000,'1M']],
    run(t){
      const n=Math.ceil(t/16),k=Math.min(n,128),used=(t-1)%16+1,visible=(k-1)*16+used;
      return {sub:{idxMax:fmt(n)+' 个候选块',idxPick:'选 '+k+' 块 · 共享块号'},mask:{count:16,used,label:'当前块'},
        rows:[['单一连续前缀',fmt(t)],['完整块 + 当前块',(k-1)+' × 16 + '+used],['因果可见',fmt(visible)]],
        note:'按预算选满，当前块占一席。另有 '+(k-1)+' 个整块，共 '+fmt(visible)+' 个位置。具体块号取决于打分。'};
    }
  };


  function makeGraph(view,i=6,narrow=false){
    if(view==='indexer')return indexGraph(narrow);
    if(view==='kv')return kvGraph(narrow);
    if(view==='compare')return compareGraph(narrow);
    if(['timeline','late','hit'].includes(view))return timeGraph(view);
    const {node,n,tensor,mark,path,line,arc,groups,finish}=graphKit(),s=layers[i];
    if(view==='overview'){
      const block=(id,x,y,label,sub,w=252)=>node(id,x,y,w,76,label,sub,'main');
      block('text',145,52,'文本嵌入','Token → 7,168');
      block('vision',435,52,'视觉编码','32 层 ViT · 3D RoPE');
      arc(145,90,258,126);arc(435,90,322,126);
      n('fusion',290,155,'多模态序列','文本与视觉交错 · 1M',254);
      arc(329,184,435,232);
      n('lookahead',145,260,'提前两层选块','前两层取本层输入',248,64);
      block('cache',145,370,'MFlashKV','HBM ↔ SSD');
      line(145,292,332);
      block('stack',435,370,'MSA2 注意力','128 Q · 共享 1 KV');
      path('M271 370H309','shared');
      tensor(435,255,'主路 · 本层输入','[B, S, 7168]',212);
      line(435,278,332);
      arc(248,184,145,228,'skip');
      path('M309 349H291V260H269','skip');
      line(435,408,438);
      n('backbone',435,470,'前馈与残差','4 Dense + 64 MoE',252,64);
      path('M561 470H573V255H541','skip');
      mark(435,308,'主干 × 68','blue');
      block('head',435,575,'词表投影','LM Head');
      line(435,502,537);
      block('draft',145,575,'DSpark 草稿','5 层 · 推测解码');
      path('M309 470H145V537','draft');
      mark(223,470,'主干特征','pink');
      return finish(590,632);
    }
    if(view==='vision'){
      tensor(144,38,'图片 / 采样帧','高宽对齐 28',226);
      n('patch',144,130,'帧配对与切块','2 × 14 × 14 × 3',238);
      n('vit',144,227,'MiniMax ViT','32 层 · 段内双向',238);
      n('merge',144,324,'空间合并','4 个 patch → 1 token',238);
      line(144,61,101);line(144,159,198);line(144,256,295);
      tensor(409,227,'文本 token','[B, U]',200);
      n('text',409,324,'文本嵌入','[B, U, 7168]',216);line(409,250,295);
      arc(144,353,242,406);arc(409,353,306,406);
      n('fusion',274,435,'多模态序列','统一 1D 位置',252);line(274,464,505);
      tensor(274,528,'主干输入','[B, S, 7168]');
      return finish(548,578);
    }
    if(view==='layer'){
      const mid=270;
      tensor(mid,42,'L'+i+' 输入 xₙ','[B, S, 7168]',230);
      n('attn',mid,141,'MSA2 双分支','索引取自 '+s.origin,286,68);
      line(mid,65,107);line(mid,175,214);
      path('M155 42H70V243H138','skip');
      n('residual',mid,243,'注意力残差 x′ₙ',i<66?'可供 L'+(i+2)+' 的索引器读取':'末段 · 无后续前瞻',264);
      line(mid,272,314);
      n('ff',mid,347,s.dense?'稠密前馈 Dense':'混合专家 MoE',s.dense?'L0–3 · 全部 token':'384 选 4 + 1 共享 · 文本',286,66);
      path('M402 243H470V448H402','skip');
      line(mid,380,419);
      n('add',mid,448,'前馈残差','x′ₙ + FFN 分支',264);
      line(mid,477,517);tensor(mid,540,i===67?'送入 LM Head':'送入 L'+(i+1),'[B, S, 7168]');
      return finish(540,586);
    }
    if(view==='msa2'){
      mark(143,24,'索引分支 · 决定读哪里','purple');
      mark(427,24,'主分支 · 决定读什么','blue');
      n('tap',143,92,s.early?'提前两层取残差':'本层取输入',s.origin+' → L'+i,247,64);
      n('index',143,202,'压缩多头索引','16 Q · 每 4 键合 1',247,64);
      n('blocks',143,312,'共享块号','最多 128 块 × 16',247,64);
      line(143,124,170);line(143,234,280);
      tensor(427,92,'L'+i+' 主路 xₙ','[B, S, 7168]',224);
      n('mainKV',427,202,'共享 KV 向量','K 取 256 · V 取后 192',254,64);
      n('gather',427,312,'按块读原始 KV','因果过滤 · 最多 2,048',254,64);
      line(427,115,170);line(427,234,280);path('M266.5 312H300','shared');
      n('query',143,422,'主查询 Q','128 头 × 256 维',247,64);
      path('M539 92H566V366H143V390');
      n('softmax',427,422,'稀疏 Softmax','每头独立归一化',254,64);
      line(427,344,390);path('M266.5 422H300');
      arc(427,454,285,498);
      n('project',285,530,'拼接与输出投影','128 × 192 → 7,168',262,64);
      return finish(570,585);
    }
    if(view==='ahead'){
      const mid=270;
      n('tap',mid,53,s.early?'L'+s.src+' 注意力后残差':'L'+i+' 本层输入',s.early?'取自前馈之前的 x′ₙ₋₂':'xₙ · 无提前窗口',286,66);
      if(s.early){
        n('earlyFF',396,168,'L'+(i-2)+' · '+layers[i-2].kind,'起点层前馈',220);
        n('middleAttn',396,268,'L'+(i-1)+' · MSA2','中间层注意力',220);
        n('middleFF',396,368,'L'+(i-1)+' · '+layers[i-1].kind,'中间层前馈',220);
        line(396,197,239);line(396,297,339);
      }
      const y=s.early?468:290;
      n('index',144,168,'L'+i+' 的索引器','参数属于目标层',230);
      arc(223,86,144,139,'shared');arc(317,86,396,139);
      if(s.early){
        n('prefetch',144,315,'预取选中块','与右侧主路并行',230,74);
        line(144,197,278,'shared');line(396,397,445);
      }
      tensor(396,s.early?468:162,'L'+i+' 主路 xₙ','[B, S, 7168]',220);
      arc(144,s.early?352:197,218,y+65,'shared');
      arc(396,s.early?491:185,322,y+65);
      n('consume',mid,y+97,'L'+i+' · 稀疏注意力','当前查询与所选 KV 会合',292,64);
      return finish(540,y+153);
    }
    if(view==='moe'){
      tensor(270,43,'前馈输入','[B, S, 7168]');
      n('router',145,140,'路由亲和度','Sigmoid · 384 项',236);
      arc(226,66,145,111);line(145,169,211);
      n('txtRoute',145,242,'文本选专家','每 token 选 4 个',236,62);
      n('visRoute',395,242,'视觉专家选词元','连续片段内按配额选',236,62);
      arc(217,169,395,211);
      n('routed',246,348,'路由专家','SwiGLU · 5,120',232,62);
      arc(145,273,210,317);arc(395,273,282,317);
      n('shared',395,140,'共享专家','所有 token',236);arc(314,66,395,111);
      path('M513 140H529V464H395');
      n('combine',270,464,'合并专家输出','共享 + 路由加权和',250);
      arc(246,379,246,435);
      line(270,493,533);tensor(270,556,'送回残差','[B, S, 7168]');
      return finish(552,600);
    }
    throw Error('未注册的 M4 视图 '+view);
  }


  const eq=String.raw,hidden='隐藏状态~B S H';
  function catalog(i=6,expert=0,vision=0,view='overview'){
    const s=layers[i],mods={};
    const pairs=a=>typeof a==='string'?a.split('|').map(p=>p.split('~')):a;
    function def(id,title,en,tone,ic,desc,rows,ins,outs,eqs,code,extra={}){
      const links=extra.links||[fig,setup];
      mods[id]={id,title,en,tone,ic,desc,rows:pairs(rows),ins:pairs(ins),outs:pairs(outs),eqs,w:[],links,
        snips:[{n:'示意 · '+en,code,url:links[0][1]}],...extra};
    }
    if(view==='indexer')indexDetails(def);
    else if(view==='kv')kvDetails(def);
    else if(view==='compare')compareDetails(def);
    else if(['timeline','late','hit'].includes(view))timeDetails(def,view);
    else if(view==='moe')expertDetails(def);
    else if(view==='vision'||view==='overview')inputDetails(def,view);
    else attentionDetails(def,s,view);
    return mods;
  }
  function inputDetails(def,view){
    const vis={links:[ref('图 4','S2.F4'),ref('§2.2','S2.SS2')]};
    def('text','文本嵌入','Text Embedding','blue','token','文本 token 映射为与视觉投影等宽的向量，进入同一条自回归序列。',
      '主干宽度~7,168|词表大小~报告未披露','文本 ID~B U','文本向量~B U H',
      [[eq`e_i=W_{\rm emb}[t_i]\in\mathbb R^{7168}`,'图 3 的嵌入查表。矩阵名用于说明。']],
      'text = embed(text_ids)',{art:'text',...(view==='overview'?{open:'vision',openNode:'text'}:{})});
    def('fusion','多模态交错','Interleaved Sequence','teal','input',
      '融合后的视觉向量依次填入序列预留位置。主干对文本和视觉统一使用一维位置。视觉编码器内部另用三维位置。',
      '主干位置~1D RoPE|上下文~1M|扩展~YaRN','文本~B U H|视觉~B A H','主干输入~B S H',
      [[eq`X_0=\operatorname{Interleave}(E_{\rm text},E_{\rm vis})`,'S 含实际输入中的边界等特殊位置。']],
      'x0 = interleave(text, visual, placeholders)',{...vis,...(view==='overview'?{open:'vision',openNode:'fusion'}:{})});
    if(view==='vision'){
      def('patch','时空切块','Spatiotemporal Patches','mint','grid',
        '图像复制为一对帧。视频两帧一组，奇数帧时重复最后一帧。高宽对齐 28 像素，每个时空块一次映射为一个 patch 向量。',
        '每个段~最多 8 个采样帧|时间分组~最多 4 对|投影~无偏置','单块 RGB~2 14 14 3','段内 patch~P Dv',
        [[eq`2\cdot14^2\cdot3=1176`,'每块展平为 1,176 个分量后线性投影。']],
        'pairs = pair_frames(repeat_last_if_odd(frames))\nh = patch_project(pairs, stride=(2,14,14))',vis);
      def('vit','MiniMax ViT','Segment Attention','mint','vision','同一视觉段的 patch 相互可见，包括不同帧对。跨段隔离，时间坐标逐段重新开始。',
        '层数~32|参数~约 631M|头维度~80|位置~3D RoPE','时空 patch~P Dv','视觉特征~P Dv',
        [[eq`80=26_t+26_h+26_w+2`,'时间、高、宽各旋转 26 维，另留 2 维不转。'],[eq`\theta_j=10000^{-2j/26},\quad 0\le j\le12`,'式 (7)。各轴坐标乘以对应频率。']],
        'for block in vit_layers:  # 32\n    h = block(h, rope3d, segment_boundaries)',vis);
      def('merge','空间投影与合并','Spatial Merger','mint','grid',
        '先把每个 patch 投到主干宽度，再拼接相邻 2 × 2 个向量，用第二个 MLP 融合。每个输出覆盖 28 × 28 像素。',
        '完整帧对~相对逐帧 patch 压缩 8 倍|静态图~压缩 4 倍','段内特征~P Dv','单段视觉向量~A H',
        [[eq`z_i=f(h_i),\quad e_m=g([z_{4m};\ldots;z_{4m+3}])`,'式 (8)。f 与 g 为两个 GELU MLP。此处 A = P / 4。']],
        'z = project_mlp(h)\nvisual = merge_mlp(group_spatial_2x2(z))',vis);
      return;
    }
    def('vision','视觉编码','MiniMax ViT','mint','vision','图片和视频进入同一编码器。先沿时间合并帧对，再在空间上把四个 patch 合并到一个语言位置。',
      '视觉主干~32 层 · 约 631M|视觉位置~3D RoPE|空间步长~28 像素','单个时空块~2 14 14 3','视觉 token~B A H',
      [[eq`A=P/4`,'以单段为例，P 是帧配对后的 patch 总数。']],
      'visual = merge_2x2(vit(patchify(frames)))',{...vis,art:'vision',open:'vision'});
    def('lookahead','提前两层选块','Indexer Lookahead','purple','bolt',
      '想让 L6 及时读到历史 KV，L4 的注意力结束就可以启动 L6 的索引器。它给出 L6 真正使用的块号。L6 主查询仍等本层输入。',
      'L0–1~取本层输入|L2–67~取前两层注意力后的残差|参数归属~目标层','索引来源~B S H','共享块号~B S K',
      [[eq`x^I_6=\operatorname{RMSNorm}_6(x'_4)`,'x′₄ 位于 L4 注意力相加之后、前馈之前。']],
      'blocks6 = index6(norm6(post_attention4))',{links:[look,io],open:'ahead',openLayer:6,sources:[['压缩索引','indexer'],['预取时序','timeline']]});
    def('cache','MFlashKV 分级存储','Tiered KV Cache','teal','cache',
      '解码时每次选块都可能变化。SSD 配置保存完整历史，HBM 留下压缩索引、固定块和近期缓存。提前拿到块号，就能趁主干计算搬回缺块。',
      '读取粒度~4 KiB / 块（8 位 KV）|后备~本地或远端 SSD|作用域~推理系统','块号~B S K','每个选中块~16 256',
      [[eq`16\cdot256\cdot1\,\mathrm{B}=4\,\mathrm{KiB}`,'一页对应一个完整 KV 块。']],
      'missing = plan(block_ids, hbm)\nsubmit_async(missing)\ncomplete_before_attention()',
      {art:'fuse',links:[io,completion],open:'kv',sources:[['查看计算时序','timeline']]});
    def('stack','MSA2 稀疏注意力','MiniMax Sparse Attention 2','blue','graph',
      '每层先用压缩索引挑块，再用主查询读取块内原始位置的 K 和 V。128 个查询头共享一组块号，各自计算注意力。展开查看两条路径如何会合。',
      '索引~16 头 · 每 4 键合 1|主路~128 Q / 1 KV|每个查询~128 块 × 16 个位置|索引前瞻~从 L2 开始',
      '本层输入~B S H|索引输入~B S H','注意力输出~B S H',
      [[eq`\mathcal A_i=\mathrm{TopK}_b(s_{i,b},128)`,'式 (5)。首块和局部块包含在预算内。'],[eq`O_i=\mathrm{Attn}(Q_i,K_{\mathcal S_i},V_{\mathcal S_i})`,'式 (2)。只读选中块内满足因果约束的位置。']],
      'ids = compressed_index(source)\ny = sparse_attention(x, ids)',
      {art:'encoder',open:'msa2',openLabel:'展开 MSA2 双分支',links:[fig,sparse,score],sources:[['主干层','layer'],['压缩索引','indexer'],['与 M3.1 对照','compare']]});
    def('backbone','前馈与残差','Dense → MoE','purple','layers',
      '68 层都采用 MSA2。注意力后的前馈先用 4 层稠密网络，再用 64 层混合专家。文本和视觉的专家选择方向不同。',
      '稠密~L0–3|混合专家~L4–67|每层隐藏宽度~7,168',hidden,'下一层输入~B S H',
      [[eq`x_{n+1}=x'_n+\mathrm{FFN}_n(x'_n)`,'分支记法包含内部预处理。']],
      'for n in range(68):\n    h = x + msa2_branch(n, x)\n    x = h + ffn_branch(n, h)',
      {range:[0,67],open:'layer',sources:[['首层','layer','attn',0],['首个 MoE','moe','txtRoute',4]]});
    def('head','词表投影','LM Head','gold','output','最后一层残差送入输出头，为每个预测位置生成词表分数。报告图 3 没有细化输出头内部算子。',
      '输入宽度~7,168|词表宽度~V · 未披露|嵌入绑权~未披露',hidden,'词表分数~B S V',
      [[eq`Z=\mathrm{LMHead}(X_{68})`,'X₆₈ 表示 L67 的输出。']],
      'logits = lm_head(backbone_output)',{art:'out'});
    def('draft','DSpark 草稿','Speculative Decoding','pink','bolt','早期联合训练 1 个 MTP 模块。自 1M 长上下文训练阶段起，5 层稠密 DSpark 替换 MTP。训练时草稿损失不反传入主干，推理时草稿由主模型验证。',
      '草稿~5 层 Dense|主干层数~仍为 68|精确取样层与权重名~报告未披露','主干特征（单路）~B S H','草稿候选 ID~B M',
      [[eq`\nabla_{\theta_{\rm main}}\mathcal L_{\rm DSpark}=0`,'只描述草稿损失到主干的梯度。箭头表示使用主干特征，不指定取样层。']],
      'draft = dspark(stop_gradient(features))\naccepted = verify_with_target(draft)',
      {art:'draft',links:[ref('§2.4.3','S2.SS4.SSS3'),ref('在线训练','S6.SS4.SSS2')]});
  }


  function attentionDetails(def,s,view){
    const {id:i,src,kind,early,dense,origin}=s;
    const ids='共享块号~B S K',input='本层输入~B S H';
    const scoreLinks={links:[score,look]};
    if(view==='layer'){
      def('attn','双分支注意力','MSA2','blue','graph',
        'L'+i+' 的主分支读取本层输入，索引器读取'+origin+'。两条分支在按块取 KV 时会合。',
        '主路~128 Q / 1 KV|索引~16 Q / 1 K|共享范围~同一查询的全部主头',input+'|索引来源~B S H','分支输出~B S H',
        [[eq`y_n=\mathrm{MSA2}_n(x_n,\mathcal A_n)`,'块号来自目标层自己的索引器。']],
        'ids = select_blocks(index_input)\ny = main_branch(x, ids)',{open:'msa2',links:[fig,look],sources:[['跟踪索引来源','ahead']]});
      def('residual','注意力后的残差','Pre-FFN Residual','teal','plus',
        '把注意力结果加回输入。'+(i<66?'L'+(i+2)+' 索引器从这里提前取数，此时本层前馈尚未开始。':'这是最后两层之一，后面没有相距两层的主干索引器。'),
        '所在位置~注意力后、前馈前|后续索引~'+(i<66?'L'+(i+2):'无'),input+'|注意力输出~B S H','x′ₙ~B S H',
        [[eq`x'_n=x_n+y_n`,'这是式 (6) 使用的取数点。']],
        'post = x + attention_out',{links:[look,fig],sources:i<66?[['追到 L'+(i+2),'ahead','tap',i+2]]:[]});
      def('ff',dense?'稠密前馈':'混合专家',kind,dense?'blue':'purple','chip',
        dense?'前四层中，每个位置通过同一稠密前馈分支。即便没有专家路由，L2 和 L3 也已启用提前索引。':'每个 token 都通过共享专家。文本按 token 选路由专家，视觉按连续片段让专家选 token。',
        dense?'位置~L0–3|稠密中间宽度~报告未披露':'路由专家~384|共享专家~1|单专家中间宽度~5,120',hidden,'前馈输出~B S H',
        [[dense?eq`u_n=\mathrm{Dense}_n(x'_n)`:eq`u_n=\mathrm{MoE}_n(x'_n)`,'以整个前馈分支为一个算子。']],
        dense?'u = dense_branch(post)':'u = moe_branch(post)',dense?{links:[setup],sources:[['进入首个 MoE','layer','ff',4]]}:{open:'moe',links:[route,setup]});
      def('add','前馈残差','FFN Residual','gold','plus','前馈输出与注意力后的残差相加，保持主干宽度。',
        '下一步~'+(i===67?'输出头':'L'+(i+1)),'残差~B S H|分支输出~B S H','层输出~B S H',
        [[eq`x_{n+1}=x'_n+u_n`,'两项逐位置、逐通道相加。']],
        'return post + u',{sources:i===67?[['词表投影','overview','head']]:[['进入 L'+(i+1),'layer','attn',i+1]]});
      return;
    }
    def('tap','索引取数点','Lookahead Input','purple','layers',
      (early?'L'+src+' 注意力加回残差后，马上用 L'+i+' 自己的归一化和索引参数算块号。此时还没执行 L'+src+' 的前馈。':'L0 和 L1 没有相距两层的前驱。索引与主路从同一层取输入。')+' 提前计算只改变取数时刻，主查询仍从目标层输入产生。',
      '目标~L'+i+'|来源~'+origin+'|归一化与参数~L'+i,'残差源~B S H','索引输入~B S H',
      [[eq`x^I_n=\mathrm{RMSNorm}_n\left(\begin{cases} x'_{n-2}&n\ge2\\x_n&n<2\end{cases}\right)`,'式 (6)。层号从 0 开始，撇号指注意力后、前馈前。']],
      'src = post_attn[n-2] if n >= 2 else inputs[n]\nxI = attn_norm[n](src)',
      {links:[look,fig],...(view==='msa2'?{open:'ahead'}:{}),sources:[['查看 L'+src+' 取数点','layer',early?'residual':'attn',src],['目标层','layer','attn',i]]});
    def('index','压缩多头索引','Compressed Multi-Head Indexer','purple','grid',
      '16 个索引头跟每个完整块的 4 个代表键比较，64 个分数中取最大值作为块分。池化只压缩索引键。',
      '输入来源~'+origin+'|查询~16 × 128|单块~4 个代表键|打分~跨头与窗口取最大','归一化输入~B S H',ids,
      [[eq`s_{i,b}=\max_{h,\mathcal W\subseteq\mathcal B_b}\frac{\langle q^I_{h,i},\bar k^I_{\mathcal W}\rangle}{\sqrt{128}}`,'式 (5)。分值用于选块，不直接加到主注意力分数中。']],
      'q, k = index_project(xI)\nreps = learned_pool(k, window=4)\nids = select_blocks(q, reps)',{...scoreLinks,open:'indexer'});
    if(view==='ahead'){
      if(early){
        for(const [id,j,isAtt] of [['earlyFF',i-2,false],['middleAttn',i-1,true],['middleFF',i-1,false]]){
          const op=isAtt?'MSA2':layers[j].kind;
          def(id,'L'+j+' · '+op,isAtt?'Intervening Attention':'Intervening FFN',isAtt?'blue':'teal',isAtt?'graph':'chip',
            'L'+i+' 的索引工作可与这一步重叠。主干仍依次执行 L'+(i-2)+' 的前馈、L'+(i-1)+' 的注意力和前馈。实际重叠程度取决于部署。',
            '主干层~L'+j+'|计算~'+op+'|目标~L'+i,hidden,'更新后的残差~B S H',
            [[isAtt?eq`x'_{n-1}=x_{n-1}+\mathrm{Attn}_{n-1}(x_{n-1})`:eq`x_{j+1}=x'_j+\mathrm{FFN}_j(x'_j)`,'此处只展开右侧主干，省略分支内的归一化与选块。']],
            isAtt?'post = residual_attention(n-1, x)':'x = residual_ffn('+j+', post)',{links:[look,setup],open:'layer',openNode:isAtt?'attn':'ff',openLayer:j});
        }
        def('prefetch','预取所选历史块','Asynchronous Prefetch','teal','cache',
          '按真实块号查询 HBM。SSD 配置中，只给缺失的历史块分配槽位并提前提交批量读取。若到消费时还没完成，主路会等待。',
          '提前距离~2 层|目标~L'+i+'|选块来源~目标层索引器',ids,'单个历史块~16 256',
          [[eq`\mathcal M=\mathrm{Unique}(\mathcal A)\setminus\mathcal H`,'H 表示 HBM 已就绪的块，此处只考虑历史块。']],
          'submit_if_missing(unique(selected_history))',{open:'kv',links:[io,completion],sources:[['观看 L4 → L6 时序','timeline']]});
      }
      def('consume','主路会合','Consume Selected KV','blue','wave',
        '在 L'+i+'，用本层输入产生主查询和当前 KV。按索引给定的块号取齐历史 KV 后才能执行稀疏注意力。',
        '主路~L'+i+'|索引来源~'+origin,input+'|'+ids,'注意力输出~B S H',
        [[eq`t_{\rm start}\ge\max(t_{\rm main},t_{\rm KV})`,'由依赖关系推出的最早启动条件，未假设具体延迟。']],
        'await_selected_kv(ids)\nreturn main_branch(x, ids)',{open:'msa2',openNode:'softmax',links:[sparse,completion]});
      return;
    }
    def('blocks','所有主头共享块号','Shared Block Selection','purple','grid',
      '每个查询选最多 128 个连续块，每块 16 个位置。首块与局部块必选，占用同一预算。局部块数没有在式 (5) 中写死。',
      '块大小~16|块数上限~128|共享~128 个主查询头','候选块分~B S N',ids,
      [[eq`|\mathcal A_i|\le128,\quad128\cdot16=2048`,'预算与实际可见 token 数要分开，末块可以不完整。']],
      'ids = topk_including_sink_and_local(scores, k=128)',{open:'indexer',openNode:'idxPick',links:[score]});
    def('mainKV','共享 KV 与值切片','Shared-KV MQA','blue','cache',
      '每层每个位置只缓存一个 256 维向量。K 使用旋转后的前 64 维和未旋转的后 192 维。V 直接读取后 192 维，避免旋转再反转的舍入问题。',
      '单个 KV 头~256 维|RoPE~前 64 维|V~后 192 维|每位置主缓存~256 个元素',input,'共享向量~B S 1 256|逻辑 K~B S 1 256|V 切片~B S 1 192',
      [[eq`c_j=[c^R_j;c^N_j]\in\mathbb R^{64+192}`,'式 (1)。K 和 V 是对同一份缓存的两种读取方式。'],[eq`k_j=[R_jc_j^R;c_j^N],\quad v_j=c_j^N`,'值路径不含旋转分量。I/O 列出逻辑视图，不能相加计算容量。']],
      'c = kv_projection_with_norm(x)\nk = concat(rope(c[..., :64]), c[..., 64:])\nv = k[..., 64:]',
      {links:[sparse,fig],sources:[['M3.1 的 KV','compare','cmp3KV'],['查看 4 KiB 页','kv']]});
    def('gather','按块取原始位置','Causal Gather','teal','cache',
      '块号确定候选范围。展开这些块，过滤未来位置。主路读取每一个可见位置的 KV，索引中的代表键只用于选块。',
      '可见条件~j ≤ i|实际数目~J ≤ 2,048|读取单位~16 个位置一块',ids+'|主缓存~B T 1 256','每查询 K~B S J 256|每查询 V~B S J 192',
      [[eq`\mathcal S_i=\{j\le i:\lfloor j/16\rfloor\in\mathcal A_i\}`,'式 (2)。以单条从 0 开始的连续序列表示。']],
      'pos = [j for j in expand(ids, 16) if j <= i]\nk, v = cache[pos], cache[pos, 64:]',
      {links:[sparse,io],note:'按查询展开的张量仅表示访问关系，无需实际复制所有 KV。',sources:[['MFlashKV 取块','kv']]});
    def('query','主查询投影','Main Query','blue','wave',
      '对本层输入做查询投影、逐头归一化和部分 RoPE。主查询在 L'+i+' 计算，和提前计算的 16 个索引查询分开。',
      '头数~128|每头~256|旋转~64',input,'主查询~B S 128 256',
      [[eq`q_{h,i}=\mathrm{RoPE}_{64}(\mathrm{Norm}((W_Q x)_{{h,i}}))`,'按图 3 展开。x 表示进入投影的输入。']],
      'q = partial_rope(head_norm(project_q(x)), dims=64)',{links:[fig,sparse]});
    def('softmax','选中位置上的注意力','Sparse Softmax','blue','wave',
      '每个主头在所有选中且可见的 token 上做一次 Softmax。头间共享位置，但注意力权重由各自的主查询决定。',
      '归一化轴~J 个位置|点积缩放~1 / √256|输出~每头 192 维','查询~B S 128 256|选中 K~B S J 256|选中 V~B S J 192','头输出~B S 128 192',
      [[eq`a_{hij}=\operatorname{softmax}_{j\in\mathcal S_i}\!\left(\frac{q_{h,i}^{\top}k_j}{\sqrt{256}}\right)`,'式 (2) 分解。归一化跨越所有所选块。'],[eq`o_{h,i}=\sum_{j\in\mathcal S_i}a_{hij}v_j`,'对未旋转的 V 加权求和。']],
      'weights = softmax(q @ k.T / 16, dim=-1)\nheads = weights @ v',{links:[ref('式 (2)','S2.E2')]});
    def('project','拼接与输出投影','Output Projection','gold','output',
      '沿特征维拼接 128 个头。每头带回 192 个值分量，合计 24,576 维，投影回 7,168 维才能与主干相加。',
      '拼接宽度~24,576|输出宽度~7,168','头输出~B S 128 192','分支输出~B S H',
      [[eq`y_i=W_O[o_{1,i};\ldots;o_{128,i}]`,'线性映射输入宽度由头数和值维度推导。']],
      'return project_out(concat_heads(heads))',{links:[fig,setup],sources:[['返回注意力残差','layer','residual',i]]});
  }


  function expertDetails(def){
    const links=[route,setup];
    def('router','路由亲和度','Router Affinity','purple','graph','先对 384 个路由专家的 logits 分别取 Sigmoid。文本与视觉使用不同的选择方式，共享专家不参与竞争。',
      '路由专家~384|共享专家~1|统计偏置更新~只计文本',hidden,'亲和度~B S E',
      [[eq`s_{i,e}=\sigma(\ell_{i,e})`,'式 (9)。选中后的混合权重从无偏分数计算。']],
      's = sigmoid(router_logits(x))',{links});
    def('txtRoute','文本选择专家','Token Choice','blue','token',
      '每个文本 token 按带偏置的分数选 4 位专家。混合时去掉负载均衡偏置，将原分数重新归一化并缩放。',
      '候选~384|选中~4|γ~路由缩放系数','单个文本位置~E','专家 ID~4|混合权重~4',
      [[eq`\mathcal E_i=\mathrm{TopK}_e(s_{i,e}+b_e,4)`,'偏置只影响选择。'],[eq`g_{i,e}=\gamma\,s_{i,e}/\sum_{a\in\mathcal E_i}s_{i,a}`,'式 (9)。只对选中的 4 名专家归一化。']],
      'ids = topk(s + bias, 4)\ngates = gamma * normalize_sum(s[ids])',{links});
    def('visRoute','视觉专家选择词元','Block-wise Expert Choice','mint','vision',
      '在一个连续视觉片段内，改由每位专家选取自己的 token。这样可以限制单个专家收到的视觉负载。某一位置实际入选的专家数可能变化。',
      '选择范围~连续视觉片段|决定者~每位专家|文本均衡统计~排除视觉','片段亲和度~C E','门值（逻辑形状）~C E',
      [[eq`c=\min(\lceil 4C/384\rceil,C)`,'式 (10)。C 是连续视觉 token 数，与 16 位置的注意力块无关。'],[eq`\mathcal S_e=\mathrm{TopK}_{i\in\mathcal B}(s_{i,e},c)`,'未选中的门为零。同一 token 在选中它的专家间按无偏亲和度归一化并乘 γ。']],
      'c = min(ceil(4*C/384), C)\nchosen = topk_per_expert(s, c)\ngates = normalize_selected_per_token(s, chosen, gamma)',{links});
    def('routed','路由专家','SwiGLU Experts','purple','chip','每位路由专家只处理分派给它的位置，SwiGLU 中间宽度为 5,120。报告的量化训练方案对路由专家线性层使用分块 FP4。',
      '输入宽度~7,168|中间宽度~5,120|线性层~分块 FP4','分到该专家~R H','门控中间值~R F|输出~R H',
      [[eq`E_e(x)=W_d(\mathrm{SiLU}(W_g x)\odot W_u x)`,'按 §3.3.3 的 SwiGLU 展开，变量为逻辑投影。']],
      'return down(silu(gate(x)) * up(x))',{links:[ref('§3.3.3','S3.SS3.SSS3'),ref('§2.4.2','S2.SS4.SSS2'),setup]});
    def('shared','常开共享专家','Shared Expert','teal','chip','所有位置都经过同一个共享专家分支。它和路由专家的加权结果相加。',
      '每个 MoE 层~1 个|中间宽度~5,120',hidden,'共享分支输出~B S H',
      [[eq`u_i=E_{\rm shared}(x_i)`,'图 3 中的共享路径绕开路由选择。']],
      'u = shared_expert(x)',{links:[fig,setup]});
    def('combine','合并专家输出','Expert Combine','gold','plus',
      '对每个位置合并来自路由专家的输出，并加上共享分支。主干的前馈残差在此后相加。',
      '共享~直接相加|路由~按门值加权求和','共享输出~B S H|路由加权和~B S H','前馈分支~B S H',
      [[eq`y_i=u_i+\sum_{e}g_{i,e}E_e(x_i)`,'视觉位置使用式 (10) 的门值。']],
      'return shared_out + combine(routed_out, gates)',{links:[fig,route],sources:[['前馈残差','layer','add']]});
  }

  function indexGraph(narrow){
    const {nodes,edges,node,n,tensor,mark,arc,line,path,finish}=graphKit();
    const W=narrow?432:568, c=W/2, left=narrow?110:144, right=W-left;
    const col=narrow?198:246, tap=narrow?28:52, probe=narrow?154:182;
    const strip=(id,x,y,title,sub,count)=>{
      node(id,x,y,col,78,title,sub,'scope');
      nodes.at(-1).segments={count,active:count};
    };
    n('idxInput',c,40,'索引输入','[B, S, H] · 目标层归一化',286,54);
    arc(c-25,67,left,93);arc(c+25,67,right,93);
    strip('idxQuery',left,132,'索引查询 Qᴵ','16 头 × 128 维',16);
    strip('idxKey',right,132,'索引键 Kᴵ','单头 · 满块 16 键',16);
    line(right,171,195);
    tensor(left+16,234,'可学习查询 q̂','每层 1 个 · 128 维',probe,true);
    path('M'+(left+16+probe/2)+' 234H'+(right-col/2),'shared');
    strip('idxPool',right,234,'四键加权池化','16 键 → 4 键',4);
    line(tap,171,273);edges.at(-1).marker=false;mark(tap,234,'Qᴵ','blue');
    arc(tap,273,c-38,306);arc(right,273,c+38,306);
    n('idxScore',c,333,'单块点积','16 个查询头 × 4 个代表键',282,54);

    // Columns are query heads. Rows are the four windows of one complete block.
    line(c,360,379);
    const grid=[];
    for(let j=0;j<=16;j++)grid.push('M'+(c-96+j*12)+' 379V419');
    for(let j=0;j<=4;j++)grid.push('M'+(c-96)+' '+(379+j*10)+'h192');
    path(grid.join(''));edges.at(-1).marker=false;
    mark(c-150,399,'每列 1 头','blue');mark(c+150,399,'每行 1 键','teal');
    line(c,419,439);
    n('idxMax',c,466,'取块内最大值','64 个分数 → 1 个块分数',294,54);
    line(c,493,518);
    n('idxPick',c,545,'选出至多 128 块','保留首块与局部块',294,54);
    line(c,572,596);
    tensor(c,619,'共享块号 · 送往主路','[B, S, K] · 128 头共用',284);
    return finish(W,656);
  }

  function indexDetails(def){
    const tx=String.raw;
    const projection=['M4 第 6 页 · 式 (3)',report('S2.E3')];
    const score=['M4 第 6 页 · 式 (5)',report('S2.E5')];
    const overview=['MSA2 第 5 页 · 两条分支',msaPaper(5)];
    def('idxInput','索引输入','Indexer Input','purple','layers',
      '索引器先为每个查询位置挑选历史块。L2 起，第 n 层用第 n−2 层的注意力残差提前选块。L0 和 L1 用各自的输入。两种情况都用目标层 n 的归一化和索引参数。',
      '输入宽度~7,168|L0、L1~本层注意力输入|L2–L67~第 n−2 层注意力残差',
      '所用残差~B S H','索引输入~B S H',
      [[tx`x^I_n=\begin{cases}\mathrm{RMSNorm}_n(x'_{n-2}),&n\ge 2\\\mathrm{RMSNorm}_n(x_n),&n<2\end{cases}`,
        '层号从 0 起算。x′ 取自注意力残差相加之后、前馈网络之前。主路仍从本层的 xₙ 计算。']],
      `source = post_attn[n - 2] if n >= 2 else x[n]
x_i = attn_norm[n](source)`,
      {links:[['M4 第 7 页 · 式 (6)',report('S2.E6')],['MSA2 第 15 页 · 式 (14)',msaPaper(15)]],sources:[['提前预测','ahead']]});
    def('idxQuery','索引查询','Index Queries','blue','search',
      '同一个位置生成 16 个查询头。各头可以匹配不同的历史线索。每个头都与同一组代表键比较，最后共同决定一份块号列表。',
      '查询头数~16|每头宽度~128|旋转维度~每头 64|投影输出宽度~2,048',
      '索引输入~B S H','索引查询~B S 16 128',
      [[tx`Q^I_i=\mathrm{RoPE}_{64}\!\left(\mathrm{Norm}(W^{IQ}x^I_i)\right)`,
        '先投影并按头归一化，再对每个头的 64 维施加旋转位置编码。'],
       [tx`W^{IQ}\in\mathbb R^{(16\cdot128)\times H}`,'按列向量记法推导投影矩阵的逻辑形状。']],
      `q = project_iq(x_i).reshape(B, S, 16, 128)
q_i = rope(norm_q(q), positions, dim=64)`,
      {links:[projection,['M4 第 7 页 · 索引训练',report('S2.E5')]],
       note:'训练时，索引分支与主干分离。每个索引头通过 KL 损失学习同层 8 个主查询头在选中位置上的平均注意力分布。'});
    def('idxKey','索引键','Index Keys','teal','token',
      '每个位置只生成一个 128 维索引键。以同一文档内的完整块为例，块内偏移 0–15 各有一个键。池化按顺序把它们分成四个互不重叠的窗口。',
      '索引键头数~1|每键宽度~128|旋转维度~64|每满块~16 个索引键',
      '索引输入~B S H','新增索引键~B S 1 128',
      [[tx`k^I_j=\mathrm{RoPE}_{64}\!\left(\mathrm{Norm}(W^{IK}x^I_j)\right)`,
        '索引键在池化前已编码位置。主路另有 256 维的共享 KV 向量。'],
       [tx`W^{IK}\in\mathbb R^{128\times H}`,'投影输出只有一个键头。这里使用逻辑形状。']],
      `k = project_ik(x_i).reshape(B, S, 1, 128)
k_i = rope(norm_k(k), positions, dim=64)`,{links:[projection,overview]});
    def('idxPool','四键加权池化','Softmax Pool','teal','grid',
      '完整块内的四个窗口依次覆盖 0–3、4–7、8–11、12–15。目标层有一个可学习向量 q̂，分别在每窗内给 4 个键分配权重，再加权求和。每个代表键仍有 128 维，供后续查询复用。',
      '窗口~同一文档内连续 4 键|步长~4|每满块~16 键 → 4 键|池化参数~每层 1 个 128 维向量',
      '单个满块的索引键~16 128|池化查询 q̂~128','四个窗口的权重~4 4|满块代表键~4 128',
      [[tx`w_j=\operatorname{softmax}_{j\in\mathcal W}\!\left(\frac{\hat q^\top k^I_j}{\sqrt{128}}\right)`,
        '同一窗口内的四个权重之和为 1。所有窗口共享本层的 q̂。'],
       [tx`\bar k^I_{\mathcal W}=\sum_{j\in\mathcal W}w_j k^I_j`,
        '索引缓存按键数压缩至四分之一。主路保留块内各位置原有的 KV。']],
      `# 同一文档内一个完整的 16-token 块
windows = block_keys.reshape(4, 4, 128)
logits = windows @ q_hat / sqrt(128)
weights = softmax(logits, dim=1)
pooled = (weights[..., None] * windows).sum(dim=1)`,
      {links:[['M4 第 6 页 · 式 (4)',report('S2.E4')],overview],note:'这里只展开完整块。尾部未满窗口的缓存写入方式没有在 M4 式 (4) 中规定。'});
    def('idxScore','单块点积','Scaled Index Logits','blue','grid',
      '固定一个查询位置和一个完整候选块。网格每列对应一个查询头，每行对应一个代表键。每个格子计算一次 128 维点积，再除以 √128。这样得到 64 个匹配分数。',
      '计算范围~单个查询 × 单个满块|网格列数~16 个索引头|网格行数~4 个代表键|缩放因子~1 / √128',
      '单位置的查询头~16 128|单块代表键~4 128','单块分数网格~4 16',
      [[tx`Z_{g,h}=\frac{\langle q^I_{h,i},\bar k^I_{\mathcal W_g}\rangle}{\sqrt{128}}`,
        '格子 (g,h) 表示第 h 个查询头对第 g 个窗口的匹配程度。'],
       [tx`Z=\bar K^I_b(Q^I_i)^\top/\sqrt{128}`,'按图中的行列顺序相乘。一次处理一个满块时，矩阵是 4 × 16。']],
      `# 对单个查询 i 和一个完整块 b
q = query_heads[i]            # [16, 128]
keys = pooled_keys[b]         # [4, 128]
grid = (keys @ q.T) / sqrt(128)`,
      {links:[score,overview],note:'网格说明点积的数量和排列。实际实现可以边计算边取最大值。'});
    def('idxMax','取块内最大值','Max over Heads and Keys','purple','sliders',
      '先找出每个代表键收到的最高分，再取四行中的最高分。只要某个查询头与某个窗口高度匹配，这个分数就能代表整块参与排序。',
      '满块归约~64 → 4 → 1|归约轴~索引头、块内窗口|候选块数~N，随可见前缀变化',
      '完整块的分数网格~4 16','单块分数~1|各查询的候选分数~B S N',
      [[tx`s_{i,b}=\max_{\mathcal W_g\subseteq \mathcal B_b}\max_{1\le h\le16} Z_{g,h}`,
        '两次最大值运算可以交换顺序。候选块打分只比较缩放点积，省去逐头 softmax。'],
       [tx`N=\left\lceil T/16\right\rceil`,
        '按从块边界开始的单段连续前缀计算。当前未填满的块也计入候选。']],
      `# 对一个完整候选块的分数网格归约
per_key = grid.amax(dim=1)   # 4 个键
score = per_key.amax()       # 1 个块分数`,
      {links:[score,overview],note:'这里只在推理打分时省去 softmax。四键池化与主路注意力都保留 softmax。'});
    def('idxPick','选出至多 128 块','Shared Top-K Blocks','gold','cache',
      '首块与查询附近的局部块优先保留，剩余名额按块分数从高到低填入。每个查询得到一份块号列表，128 个主查询头共用。主路打开入选块，只读取不晚于当前位置的原始 token。',
      '选块预算~128 块，包含必留块|共享范围~同一查询的 128 个主头|每个块~16 个位置|可见上限~2,048 个位置',
      '候选分数~B S N|必留块掩码~B S N','选中块号~B S K',
      [[tx`K=\min(128,N),\qquad F_i\subseteq\mathcal A_i`,'Fᵢ 表示首块和局部块构成的去重集合。K 是实际选中块数。'],
       [tx`\mathcal A_i=F_i\cup\operatorname{TopK}_{b\notin F_i}\!\left(s_{i,b},K-|F_i|\right)`,
        '将式 (5) 中的必留规则显式展开。排序范围限于当前查询的可见候选块。'],
       [tx`\mathcal S_i=\{j\le i\,:\,\lfloor j/16\rfloor\in\mathcal A_i\}`,
        '从零开始编号。块号决定读取范围，因果约束再排除块内的未来位置。']],
      `# 单个查询，visible 仅含可见块的编号
keep = ({0} | local_blocks(i)) & visible
k = min(128, len(visible))
rest = visible - keep
ids = keep | topk_ids(rest, scores, k - len(keep))`,
      {links:[['M4 第 6 页 · 式 (2) 和 (5)',report('S2.E2')],overview],sources:[['稀疏注意力','msa2'],['提前预测','ahead']],
       note:'报告明确要求保留首块和局部块，未在式 (5) 指定局部块数。实际历史块号依赖模型打分。'});
  }

  // M4 report, §§2.1, 3.1 and 3.3.2. The two branches describe the SSD-backed configuration.
  function kvGraph(narrow){
    const {n,mark,arc,line,path,finish}=graphKit();
    const W=narrow?444:552, c=W/2, L=narrow?108:134, R=W-L, w=narrow?194:230;
    n('kvIndex', L,42,'HBM · 压缩索引',narrow?'每整块 4 个键':'每 16 个位置保留 4 个键',w);
    n('kvWarm',  R,42,'预填充预热',narrow?'复用选中块':'用预填充选块预热解码缓存',w);
    n('kvPlan',c,138,'MFlashKV · 读计划','同一请求、同一层内跨位置去重',296,60);
    arc(L,71,c-64,108);
    arc(R,71,c+64,108,'shared');

    n('kvResident',L,322,narrow?'HBM · 复用':'HBM · 直接复用',narrow?'固定块和历史命中':'首块、局部块和历史命中',w);
    n('kvSubmit',R,238,'缺块 · 异步提交',narrow?'先预留 HBM 槽':'按缺块数预留 HBM 槽位',w);
    n('kvSSD',R,322,narrow?'SSD · 全历史':'SSD · 完整历史',narrow?'本地或远端':'本地或远端 · 每块 4 KiB',w);
    n('kvComplete',R,406,'HBM · 完成确认',narrow?'校验并确保可见':'校验完成并确保数据可见',w);
    n('kvUse',c,506,'第 n 层 · 稀疏注意力','所选块全部就绪，按各自选块计算',302,62);
    // Keep the short hit path and the three-stage read path on the same fork and join.
    path('M'+(c-64)+' 168V178q0 10 -10 10H'+(L+10)+'q-10 0 -10 10V293','shared');
    arc(c+64,168,R,209);
    line(R,267,293);
    line(R,351,377);
    path('M'+L+' 351V445q0 10 10 10H'+(c-74)+'q10 0 10 10V475','shared');
    arc(R,435,c+64,475);
    mark(L,237,'已在 HBM','teal');
    mark(L,405,'无需读盘','teal');
    return finish(W,550);
  }

  // Sixteen distinct, non-pinned historical blocks form a teaching example only.
  const kvExample={
    label:'示例缺块数',min:0,max:16,initial:3,
    presets:[[0,'全命中'],[3,'缺 3 块'],[16,'全缺失']],
    run(m){
      const r=16-m, kib=4*m;
      return {
        note:'假设去重后需查 16 个非固定历史块，命中 '+r+' 块，SSD 读取 '+m+' × 4 KiB = '+kib+' KiB。',
        sub:{
          kvPlan:'去重后命中 '+r+' 块，缺 '+m+' 块',
          kvResident:'固定块 + 命中 '+r+' 块',
          kvSubmit:m?'预留 '+m+' 个 HBM 槽':'无需提交读取',
          kvSSD:m?'读 '+m+' 页 · '+kib+' KiB':'读 0 页 · 0 KiB',
          kvComplete:m?'确认 '+m+' 页可见':'无需等待 SSD'
        },
        rows:[['示例范围','单请求、单层，不计固定块'],['HBM 命中 / 缺失',r+' / '+m+' 块'],['预留 / 读取',m+' 个槽 · '+kib+' KiB']]
      };
    }
  };

  function kvDetails(def){
    const storage=['M4 §3.3.2 · 缓存与图 11',report('S3.SS3.SSS2')];
    const io=['M4 §3.3.2 · 异步 I/O',report('S3.SS3.SSS2.Px2')];
    const page=['M4 §3.1 · 4 KiB 页对齐',report('S3.SS1.SSS0.Px4')];
    const selection=['M4 §2.1 · 式 (2)–(5)',report('S2.E2')];
    const ahead=['M4 §2.1 · 式 (6)',report('S2.E6')];
    const time=['预取时序','timeline'];
    const sparse=['稀疏注意力','msa2'];
    def('kvIndex','HBM 中的压缩索引','Compressed index','blue','search',
      '活跃会话的压缩索引留在 HBM。索引器先用这些键选块，主分支随后读取所选块中的逐位置 KV。第 n 层从 n−2 层提前选块，前两层使用自身输入。',
      '压缩对象~文档内连续 4 个索引键|整块~16 个位置，4 个压缩键|每个查询~128 个主查询头共用选块|提前选块~n ≥ 2 时提前两层',
      '单位置索引查询~16 128|每个完整块的压缩键~4 128','每个查询的块 ID~≤128',
      [[String.raw`\frac{16}{4}=4,\quad \bar K^I_b\in\mathbb R^{4\times128}`,'对文档内对齐的完整块，四个窗口各产生一个 128 维索引键。索引压缩不会把主分支的 16 个位置合成 4 个。']],
      `# 逻辑示意，保留每个查询自己的选块
index_keys = HBM.compressed_index[request, n]
selected = msa2_select(index_query, index_keys,
                       include_sink_and_local=True)`,
      {links:[selection,ahead,storage],sources:[['提前预测','ahead'],sparse],note:'本图只描述索引键的逻辑形状。索引分配和未满窗口的存储布局未在 M4 主报告中披露。'});

    def('kvWarm','预填充选块预热解码缓存','Prefill cache warming','mint','bolt',
      '预填充时的选块能帮助解码缓存提前保留可能再次访问的历史 KV。解码开始后仍按当前查询的实际选块检查命中。',
      '预热依据~预填充阶段的选块|目标~减少解码初期的缺块读取|粒度~按请求和层检查',
      '预填充选中的单个整块~16 256','可复用的单个整块~16 256',
      [[String.raw`\mathcal W\subseteq\bigcup_{i\in\mathrm{prefill}}\mathcal A_i`,'用集合表示预热来源。𝒜ᵢ 是位置 i 选出的块，𝒲 仅指从这些选择中用于预热的块。']],
      `# 可复用哪些块取决于缓存管理
cache = HBM.cache[request, n]
warm_from_prefill(cache, prefill_selections)`,
      {links:[storage],note:'M4 主报告未规定预热保留比例、具体替换策略或首次解码的命中率。'});

    def('kvPlan','MFlashKV 分级存储与读计划','Cache planning','purple','graph',
      'SSD 保存完整历史，HBM 保留索引、固定块和部分历史 KV。规划器合并同一请求、同一层内多个查询的选块，查出需要从 SSD 补读的历史块。去重只影响读取，每个查询仍按原选块计算。',
      '读计划~使用 MSA2 实际选块|固定块~首块和局部块留在 HBM|历史块~命中则复用，缺失才补读|预取粒度~每个不同缺块 4 KiB',
      '单查询的选中块 ID~≤128','历史命中 ID~rKV|历史缺块 ID~mKV',
      [[String.raw`\mathcal D=\Big(\bigcup_i\mathcal A_i\Big)\cap\mathcal H`,'固定请求及目标层。𝒜ᵢ 为位置 i 的选块，ℋ 为非固定历史块集合。取并集后，同一块只查一次。'],
       [String.raw`\mathcal R=\mathcal D\cap\mathcal C,\quad \mathcal M=\mathcal D\setminus\mathcal C`,'𝒞 表示 HBM 缓存的历史块。命中数 rKV = |ℛ|，缺块数 mKV = |ℳ|。集合写法是对报告流程的整理。']],
      `# 在同一请求、同一层内合并读取
unique = union(selected_by_query)
history = unique & non_pinned_history
hits = history & cached_in_hbm
missing = history - hits
slots = reserve_hbm(missing, page_bytes=4096)`,
      {links:[storage,page],sources:[time,['提前预测','ahead']],note:'示例中的 16 个历史块是人为选择的演算规模。模型的选块预算是每个查询最多 128 块，包含首块和局部块。'});

    def('kvResident','HBM 固定块与历史命中','Pinned and cached KV','teal','chip',
      '首块和查询的局部块固定在 HBM 中。已缓存的历史块也能直接复用。二者都可绕过本次 SSD 读取，注意力仍须等其他所选块全部就绪。',
      '固定驻留~首块（sink）和局部块|历史命中~直接引用 HBM 中的 KV|主分支共享 KV~每个位置一份 256 维向量',
      '单个固定整块~16 256|历史命中 ID~rKV','命中的历史 KV 整块~rKV 16 256',
      [[String.raw`\mathcal U=(\mathcal P\cap\bigcup_i\mathcal A_i)\cup\mathcal R`,'𝒫 表示固定块，ℛ 表示命中的非固定历史块。𝒰 是所选块中无需从 SSD 补读的部分。']],
      `pinned = selected & (sink_blocks | local_blocks)
resident_ids = pinned | hits
resident_kv = HBM.lookup(resident_ids)`,
      {links:[storage,selection],note:'固定块单独计算。rKV 只统计去重后已命中的非固定历史块。'});

    def('kvSubmit','为缺块预留 HBM 槽并提交读取','I/O submission','gold','bolt',
      '规划器为每个不同的历史缺块预留一个 HBM 槽。GPU 的提交内核批量发出读取后返回，让前序计算继续进行。读取途中无需常驻轮询内核。',
      '触发条件~存在未命中的历史块|预留单位~1 个缺块对应 1 个 4 KiB 槽|提交路径~GPU 批量发起，两端无需 CPU 逐笔处理',
      '去重后的历史缺块 ID~mKV','预留槽 ID~mKV',
      [[String.raw`N_{\mathrm{slot}}=|\mathcal M|,\quad V_{\mathrm{read}}=4096\,|\mathcal M|\ \mathrm{B}`,'ℳ 为去重后的历史缺块集合。mKV = |ℳ|。这里只计 KV 页的有效读量，不含协议开销。']],
      `if missing:
    # 提交后返回，不在该内核内轮询
    submit_reads_async(missing, slots)`,
      {links:[io,storage],sources:[time],note:'GPU 驱动的 I/O 流程来自 M4 主报告。报告未在本节给出昇腾对应内核的接口或时延。'});

    def('kvSSD','本地或远端 SSD 保存完整历史','SSD-backed KV history','gold','cache',
      '后续查询可能重新选中旧块，因此 SSD 保留完整历史。每个完整块恰好对应一页，只需把本次缺失的页读到预留的 HBM 槽。K 和 V 共用底层向量，V 取其中未旋转的 192 维。',
      '后备位置~本地或远端 SSD|单层单块~16 个位置 × 256 维 × 8 位|页大小~4 KiB，读取和分配同粒度|其他配置~报告也提到可从主机内存预取',
      '单请求单层的逻辑历史~T 256|缺块 ID~mKV','补读的 KV 页~mKV 16 256',
      [[String.raw`16\times256\times\frac{8}{8}=4096\ \mathrm{B}=4\ \mathrm{KiB}`,'按报告的 8 位共享 KV 布局推导。每个位置只计一次 256 维共享向量。此处计算的是主分支 KV，不包含压缩索引。']],
      `# 每个完整 KV 块对应一页
page_bytes = 16 * 256 * 1
for block in missing:
    read_page_async(ssd_page(block), slots[block])`,
      {links:[page,storage,ahead],sources:[sparse],note:'图中采用 SSD 后备配置。主机 DRAM 也可作为 KV 存储，报告没有规定 SSD 读取必须经过 DRAM。'});

    def('kvComplete','校验完成状态与 HBM 可见性','I/O completion','teal','grid',
      '目标层注意力执行前，独立的完成内核检查 SSD 读取结果，并确保数据在预留槽中可见。读取若晚到，注意力会等待。预留槽受保护，直到注意力最后一次使用。',
      '完成条件~读取已完成且数据可见|晚到处理~等待原选块就绪|槽位保护~保持到注意力最后一次使用',
      '预留槽 ID~mKV','已可见的缺块 KV~mKV 16 256',
      [[String.raw`\mathrm{ready}_{\mathrm{IO}}=\bigwedge_{b\in\mathcal M}\mathrm{visible}(b)`,'每个缺块都要在预留槽中可见。若没有历史缺块，本次无需等待 SSD 读取。']],
      `# 在目标层注意力之前运行独立的完成内核
if missing:
    validate_completions(missing)
    ensure_visible(slots)`,
      {links:[io,storage],sources:[time],note:'可见性是读取端的必要条件。SSD 读取能否完全与计算重叠取决于实际执行时间。'});

    def('kvUse','所选块就绪后执行第 n 层注意力','Sparse attention consumption','blue','wave',
      '主分支在 HBM 中读取固定块、命中的历史块和补读完成的块。每个查询只访问自己选出的块内因果可见的位置。所有查询完成最后一次使用后，相关预留槽才可解除保护。',
      '启动条件~所有所选块均已就绪|每个查询~最多 128 块 × 16 个位置|每头输出~192 维，随后拼接和投影',
      '目标层查询~B S 128 256|单个共享 KV 整块~16 256','投影前的每头结果~B S 128 192',
      [[String.raw`\mathcal S_i=\{j\le i:j\in\bigcup_{b\in\mathcal A_i}\mathcal B_b\}`,'式 (2) 给出位置 i 的可见集。ℬᵦ 是第 b 块中的位置。缓存规划跨查询取并集，主注意力仍只使用本查询的 𝒜ᵢ。']],
      `wait_until_ready(selected_by_query)
out = sparse_attention(q, HBM, selected_by_query,
                       causal=True)
unprotect_after_last_use(slots)`,
      {links:[selection,io],sources:[sparse,time]});
  }


  // A vertical slice through Fig. 11. The cursor marks a logical instant shared by all lanes.
  function timeGraph(view){
    const {node,nodes,path,mark,finish}=graphKit(),late=view==='late',hit=view==='hit';
    const end=late?596:510,ready=late?563:459;
    const lane=[86,220,350,480];
    function span(id,col,a,b,t,title,sub){
      node(id,lane[col],(a+b)/2,col?110:122,b-a,title,sub,'phase');
      nodes.at(-1).instant=t;
    }
    ['主干 ↓','索引 / 计划','I/O 内核','SSD 读取'].forEach((name,j)=>mark(lane[j],24,name,['blue','purple','teal','gold'][j]));
    span('timeStart',0,52,114,84,'L4 注意力','取 x′₄');
    span('timeFF4',0,124,302,127,'L4 前馈','MoE');
    span('timeIdx',1,124,177,151,'选块','L6 索引');
    span('timePlan',1,185,238,210,hit?'全部命中':'查缺块','去重查表');
    path('M147 85H220V124','shared');
    if(!hit){
      span('timeSubmit',2,244,297,269,'提交','即刻返回');
      path('M275 221H350V244');
      span('timeSSD',3,303,ready-38,308,'异步读','KV → HBM');
      path('M405 272H480V303');
      mark(350,350,'内核已退出');
      span('timeCheck',2,ready-32,ready+32,ready,'完成校验','HBM 可见');
      path('M480 '+(ready-38)+'V'+ready+'H405');
      path('M295 '+ready+'H269V'+(end+32)+'H147','shared');
    }else{
      mark(350,269,'无需提交','teal');mark(480,269,'零读取','gold');
      path('M220 238V542H147','shared');
    }
    span('timeAttn',0,311,389,348,'L5 注意力','MSA2');
    span('timeFF5',0,398,500,409,'L5 前馈','MoE');
    if(late)span('timeWait',0,510,586,515,'等待 KV','保留原选块');
    span('timeUse',0,end,end+64,end+32,'L6 注意力','读取所选块');
    // Animation order follows events, including overlaps across streams.
    nodes.sort((a,b)=>a.instant-b.instant);
    mark(408,end+27,late?'读迟到 · L6 等待':'KV 就绪 · L6 可读',late?'pink':'teal');
    mark(408,end+52,'示意时序 · 无时间刻度');
    return {...finish(554,end+90),timeline:true};
  }

  function timeDetails(def,view){
    const hit=view==='hit',late=view==='late';
    const meta={links:[io,completion],sources:[['提前两层取数','ahead','tap',6],['分级存储','kv','kvPlan']]};
    const set='所选块号~B S K',pages='缺失的历史块号~mKV',payload='缺失块对应数据~mKV 16 256';
    def('timeStart','从 L4 启动 L6 索引','Lookahead Window','blue','layers',
      '时间向下，同一高度表示可以同时发生的工作。跟随横线查看 L6 所需的一批 KV。L4 注意力结束时，L6 索引器和 L4 前馈都可以启动。',
      '起点~L4 注意力残差|消费~L6 注意力|示例~'+(hit?'全命中':late?'迟到等待':'及时到达'),
      hidden,'取数点 x′₄~B S H',[[eq`x'_4=x_4+\mathrm{Attn}_4(x_4)`,'图 11 中 n = 6 的一条依赖链。各阶段高度不代表时长。']],
      'post4 = x4 + attention_branch4(x4)\nlaunch_index6(post4)',{...meta,links:[io,look]});
    for(const [id,n,att] of [['timeFF4',4,false],['timeAttn',5,true],['timeFF5',5,false]]){
      def(id,'L'+n+(att?' 注意力':' 专家前馈'),att?'Attention':'MoE',att?'blue':'purple',att?'wave':'chip',
        '主干继续执行 L'+n+(att?' 的注意力。L5 使用自己的块号。':' 的前馈与残差相加。')+'L6 的块号和历史读取可以在另一条执行流上推进。',
        '提前窗口~两次 MoE 与一次注意力|计算层~L'+n,hidden,'更新后的残差~B S H',
        [[att?eq`x'_5=x_5+\mathrm{Attn}_5(x_5)`:eq`x_{n+1}=x'_n+\mathrm{MoE}_n(x'_n)`,'此处展示 L4 至 L6 的例子。更早的层可能是 Dense。']],
        att?'post5 = residual_attention(5, x5)':'x = residual_moe('+n+', post)',{links:[fig,io],sources:[['进入 L'+n,'layer',att?'attn':'ff',n]]});
    }
    def('timeIdx','为 L6 选块','Lookahead Index','purple','search',
      '目标层用自己的索引投影和归一化计算一次块号，MFlashKV 直接使用它规划读取。无需训练另一个存储预测器。',
      '来源~L4 的 x′₄|计算归属~L6|结果~L6 实际选块','x′₄~B S H',set,
      [[eq`\mathcal A_6=I_6(\mathrm{RMSNorm}_6(x'_4))`,'I₆ 含投影、压缩索引打分和选块。']],
      'ids = index6(norm6(post4))',{...meta,links:[look,io],open:'indexer'});
    def('timePlan','去重与查表','Plan Reads','teal','cache',
      '同一请求、同一层内，把多个查询需要的历史块合并，再检查 HBM。'+(hit?'本例全部命中，跳过 SSD 读取。':'只为缺失块保留 HBM 槽，保护到注意力最后一次使用。'),
      '范围~L6 · 单请求|历史缺块~'+(hit?'0':'至少一块'),set,pages,
      [[eq`\mathcal M=\mathrm{Unique}(\mathcal A_{\rm hist})\setminus\mathcal H`,'H 为驻留块集合，mKV 为差集大小。']],
      'missing = unique(history_ids) - resident\nreserve_and_protect(missing)',{...meta,open:'kv'});
    if(!hit){
      def('timeSubmit','提交批量读取','Submission Kernel','teal','bolt',
        '提交内核发出本地或远端 SSD 读请求并退出。在途期间无需常驻轮询内核，主干继续计算。',
        '执行者~GPU 提交内核|位置~I/O 流|传输单位~4 KiB',pages,'待读块号~mKV',
        [[eq`D_{\rm read}=4\,\mathrm{KiB}\cdot m_{\rm KV}`,'按 8 位缓存布局计算有效读取量。']],
        'submit_batch(missing, reserved_slots)\nreturn  # no resident poller',meta);
      def('timeSSD','异步读取 KV','SSD → HBM','gold','cache',
        '存储读取与主干计算重叠。传输涉及 L6 缺失的历史 KV，压缩索引仍在 HBM。读完还要确认数据对计算可见。',
        '后备~本地 / 远端 SSD|目的~预留 HBM 页|页面~16 × 256 字节',pages,payload,
        [[eq`t_{\rm submit}\le t_{\rm read}\le t_{\rm visible}`,'按依赖顺序表示提交、传输完成、数据可见三个时刻。']],
        'transfer_async(ssd_pages, hbm_slots)',meta);
      def('timeCheck','检查完成与可见性','Completion Kernel','teal','grid',
        '独立的完成内核检查读请求并确认预留槽中的数据可见。只有全部选中块就绪后才能让注意力开始。',
        '执行者~GPU 完成内核|就绪条件~所有选中块可读',payload,'可见块号~mKV',
        [[eq`t_{\rm KV}=\max_{b\in\mathcal A_6}t_{\rm visible}(b)`,'以最后一个就绪的块为准。']],
        'validate_completions()\nestablish_visibility(hbm_slots)',meta);
    }
    if(late)def('timeWait','等待迟到的 KV','Exposed Wait','pink','wave',
      '主干已到达消费点，仍有选中的历史块没就绪。延后注意力，保持原有块号和数学结果。',
      '等待原因~KV 未就绪|替换或丢块~否',set,set,
      [[eq`\Delta t=\max(0,t_{\rm KV}-t_{\rm main})`,'忽略其他开销，表示 KV 未就绪带来的额外等待。']],
      'wait_until_visible(selected)\nreturn selected',meta);
    def('timeUse','L6 读取所选 KV','Attention Ready','blue','graph',
      (hit?'HBM 已命中全部所需历史块。':late?'完成校验后，等待结束。':'本例中 KV 在主路到达前已就绪。')+'L6 使用当前层查询和原选块执行稀疏注意力。',
      '选择~L6 索引器|实际消费~L6 主分支|主查询来源~L6 输入',set+'|主路~B S H','注意力输出~B S H',
      [[eq`t_{\rm attn}\ge\max(t_{\rm main},t_{\rm KV})`,'取两条依赖的较晚时刻作为最早开始时间。']],
      'return attention6(x6, selected, ready_kv)',{...meta,open:'msa2',openLayer:6,openNode:'softmax'});
  }

  // Each column describes one model. Only connect actual dependencies within it.
  function compareGraph(narrow){
    const {n,mark,line,finish}=graphKit();
    const w=narrow?182:258,gap=narrow?62:90,W=2*w+gap+28;
    const left=14+w/2,right=W-left,mid=W/2,dy=77,h=56;
    n('cmpOverview',mid,44,'M3.1 Flash 与 M4','1M 上下文 · 每头最多 2,048 个位置',narrow?354:368,60);
    const pairs=[
      ['Stack','主干','M3.1 Flash','60 层 · 428B / 23B','M4','68 层 · 2.74T / 66B'],
      ['Vision','视觉','32 层 ViT','投影到 6,144 维','32 层 ViT','投影到 7,168 维'],
      ['Index','索引','本层 · 4 头','每个位置保留 1 个键','前瞻 2 层 · 16 头','4 个键池化为 1 个'],
      ['Block','选块','16 块 × 128','4 组独立选块','128 块 × 16','128 头共享选块'],
      ['KV','注意力','GQA · 64Q / 4KV','主 KV · 1,024 项','MQA · 128Q / 1KV','主 KV · 256 项'],
      ['MoE','专家','128 选 4 + 1 共享','57 层 · 专家宽 3,072','文本 384 选 4','64 层 · 视觉按块路由'],
      ['Draft','草稿','5 层 DSpark','取 5 层特征 · 块长 7','5 层 DSpark','长上下文阶段替换 MTP']
    ];
    pairs.forEach(([key,topic,a,sa,b,sb],i)=>{
      const y=120+i*dy;
      n('cmp3'+key,left,y,a,sa,w,h);
      n('cmp4'+key,right,y,b,sb,w,h);
      mark(mid,y,topic);
      if(i>=3)for(const x of [left,right])line(x,y-dy+h/2,y-h/2,key==='Draft'?'draft':'');
    });
    return finish(W,120+(pairs.length-1)*dy+h/2+18);
  }

  function compareDetails(def){
    const tx=String.raw;
    const hub='https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash';
    const base=hub+'/blob/ce7f4df87d2e05262f5775f373dac4772f134041/';
    const card=['M3.1 Flash 模型卡',hub+'#model-at-a-glance'];
    const cfg=['M3.1 Flash 配置',base+'config.json'];
    const draft=['M3.1 Flash 草稿配置',base+'dspark/config.json'];
    const arch=['M4 §4.2 · 主干配置',report('S4.SS2')],attn=['M4 §2.1 · MSA2',report('S2.E2')];
    const vision=['M4 图 4 · 视觉通路',report('S2.F4')],lookahead=['M4 式 6 · 前瞻',report('S2.E6')];
    const moe=['M4 §2.4.1 · 分模态路由',report('S2.SS4.SSS1')],ds=['M4 §2.4.3 · 草稿模型',report('S2.SS4.SSS3')];
    const recap=['MSA 回顾 · 式 1',msaPaper(4)],msa2=['MSA2 · 式 2–5',msaPaper(5)];
    const first='M3.1 Flash',second='M4';
    const x3='隐状态~B S 6144',x4='隐状态~B S H';
    const blue='blue',teal='teal';
    def('cmpOverview','M3.1 Flash 与 M4','MiniMax · MSA → MSA2','purple','graph',
      '两代都支持 1M 上下文。M4 把每个查询头能读的 2,048 个位置划成更小的块，所有查询头共用一份选择。每层每个位置的主 KV 从 1,024 个元素减到 256 个。下方逐行比较同一环节，左列是 M3.1 Flash，右列是 M4。',
      '总参数~约 428B → 2.74T|每 token 激活~约 23B → 66B|主干层数~60 → 68|隐藏宽度~6,144 → 7,168|主 KV 元素数~1,024 → 256|路由专家数~128 → 384',
      '相同长度的输入~B S','M3.1 Flash 末层~B S 6144|M4 末层~B S H',
      [[tx`16\times128=128\times16=2048`,'左边和右边都按「块数 × 每块位置数」计算。尾块未满或上下文较短时，实际可见位置更少。'],
       [tx`\frac{256}{4\times128\times2}=\frac14`,'分母是 M3.1 Flash 每层每位置的独立 K 与 V。这里只数主 KV 元素，索引缓存、量化格式和分层存储另计。']],
      `# 比较单层、单位置的逻辑元素数
main_kv = [4 * (128 + 128), 256]
max_positions = [16 * 128, 128 * 16]`,
      {links:[card,cfg,['M4 技术报告',report()],arch,msa2]});

    def('cmp3Stack',first+' · 60 层主干','MSA · Dense + MoE',blue,'layers',
      '60 层都用 MSA。L0–2 使用稠密前馈网络，L3–59 使用混合专家。与右列一样，稠密和混合专家描述的是前馈路径。',
      '总量 / 激活~约 428B / 23B|隐藏宽度~6,144|稠密前馈~3 层|混合专家~57 层',
      x3,'主干输出~B S 6144',[[tx`3+57=60`,'层号从 0 开始，视觉编码器和草稿模型单独计数。']],
      `for n in range(60):
    x = msa_residual(n, x)
    x = ffn_residual(n, x, dense=n < 3)`,{links:[cfg,card]});
    def('cmp4Stack',second+' · 68 层主干','MSA2 · Dense + MoE',teal,'layers',
      '68 层都用 MSA2。L0–3 使用稠密前馈网络，L4–67 使用混合专家。L2 和 L3 已启用索引前瞻，前馈仍是稠密的。',
      '总量 / 激活~2.74T / 66B|隐藏宽度~7,168|稠密前馈~4 层|混合专家~64 层',
      x4,'主干输出~B S H',[[tx`4+64=68`,'相比 M3.1 Flash，主干多了 1 层稠密前馈和 7 层混合专家。']],
      `for n in range(68):
    x = msa2_residual(n, x, lookahead=n >= 2)
    x = ffn_residual(n, x, dense=n < 4)`,{links:[arch,lookahead,['M4 摘要',report()]]});

    def('cmp3Vision',first+' · 视觉投影','ViT → 6144',blue,'vision',
      '把图像或视频帧整理为时空块，送入 32 层 ViT。各块特征先投影到 6,144 维，再以 2 × 2 空间窗口合并。右列的视觉编码层数与合并方式相同，接入的语言主干更宽。',
      '时空块~2 × 14 × 14|视觉层~32|空间合并~2 × 2|输出宽度~6,144',
      '一个合并窗口~4 1280','一个视觉位置~1 6144',
      [[tx`4\times6144=24576`,'四个块的投影向量拼接后再压回一个主干向量。']],
      'visual = merge_mlp(concat(project(vit_patches, width=6144)))',{links:[cfg,vision]});
    def('cmp4Vision',second+' · 视觉投影','ViT → 7168',teal,'vision',
      'M4 也用 32 层 ViT 和 3D RoPE。每个 2 × 2 窗口的四个向量分别投影到 7,168 维，拼接后再融合为一个语言位置。融合后的视觉位置与文本交错进入主干。',
      '时空块~2 × 14 × 14|视觉层~32|空间合并~2 × 2|输出宽度~7,168',
      '窗口内的投影~4 H','一个视觉位置~1 H',
      [[tx`4\times7168=28672`,'一个位置覆盖 28 × 28 像素。视频中这个区域可跨两帧。']],
      'visual = merge_mlp(concat(project(vit_patches, width=7168)))',{links:[vision,arch]});

    def('cmp3Index',first+' · 本层索引','MSA · Group Indexer',blue,'search',
      '每个 GQA 组有一个独立的索引查询头。四个头从当前层的输入得到查询，沿因果历史读取同一份逐位置索引键，每组各算一套块分数。',
      '索引查询头~4|索引键头~1|头宽~128|索引键密度~每位置 1 个',
      x3,'索引查询~B S 4 128|历史索引键~B T 1 128',
      [[tx`s_{i,g,b}=\max_{j\in\mathcal B_b,\,j\le i}\frac{(q^I_{i,g})^\top k^I_j}{\sqrt{128}}`,'仅在当前块的可见位置上取最大值。g 表示组，各组保留各自的分数。']],
      `q, k = index_project(norm(x[n]), heads=4)
scores = causal_block_max(q, append(history, k), size=128)`,{links:[cfg,recap]});
    def('cmp4Index',second+' · 两层前瞻','MSA2 · Lookahead + Softmax Pool',teal,'search',
      '从 L2 开始，第 n 层索引器读取第 n−2 层注意力后、前馈前的残差，用第 n 层自己的参数打分。每 4 个索引键经 Softmax Pool 合为 1 个。主分支仍读取本层输入，前瞻给历史 KV 预取留出时间。',
      '索引查询头~16|索引键头~1|头宽~128|首两层~读取各自层输入|完整窗口~4 键合 1',
      '索引来源~B S H','索引查询~B S 16 128|单窗口压缩键~B 1 128',
      [[tx`u_n=\begin{cases}x_n&n<2\\x'_{n-2}&n\ge2\end{cases}`,'例如 L4 读取 L2 注意力后的残差。L4 仍有独立的归一化和索引投影。'],
       [tx`\bar k=\sum_{j\in W}w_j k^I_j,\quad w=\operatorname{softmax}\left(K^I_W\hat q/\sqrt{128}\right)`,'每层用一个可学习的探针向量给窗口内的键加权。主 KV 保留逐位置的向量。']],
      `u = x[n] if n < 2 else post_attention[n-2]
q, k = index_project[n](norm[n](u), heads=16)
pooled = softmax_pool(k, probe[n], window=4)`,{links:[lookahead,attn,msa2]});

    def('cmp3Block',first+' · 各组独立选块','MSA · 16 × 128',blue,'grid',
      '每个位置按 128 个 token 一块划分历史。四组各取最多 16 块，当前块包括在预算内。同组的 16 个主查询头共享块号，各组可以选中不同的历史片段。',
      '块长~128|块数上限~每组 16|固定保留~当前块|选择结果~4 份',
      '示例 · 4,096 位置的候选分数~4 32','每组入选块 ID~4 16',
      [[tx`4096/128=32,\quad16\times128=2048`,'末位置每组从 32 个候选块里选 16 个。每头预算按所属组计算。']],
      'ids = [top_blocks(s, k=16, keep=local) for s in scores]',{links:[cfg,recap]});
    def('cmp4Block',second+' · 全部查询头共享选块','MSA2 · 128 × 16',teal,'grid',
      '每块有 16 个位置，对应 4 个压缩索引键。索引器在 16 个查询头与块内压缩键上取最大值，给每块一个分数。128 个主查询头对相同位置分别计算各自的注意力。',
      '块长~16|块数上限~128|固定保留~首块与本地块|选择结果~1 份',
      '示例 · 4,096 位置的候选分数~256','共享入选块 ID~128',
      [[tx`4096/16=256,\quad128\times16=2048`,'同样的 4,096 个位置产生 256 个候选块。每块只占原先八分之一的位置预算。']],
      `scores = max_over_heads_and_windows(q, pooled, block=16)
ids = top_blocks(scores, k=128, keep=first_and_local)`,{links:[attn,msa2]});

    def('cmp3KV',first+' · 独立键值','MSA · Grouped-Query Attention',blue,'cache',
      '64 个主查询头分成 4 组，每组读取自己的 K 和 V。K 和 V 分别保留 128 个通道，主 KV 在每层的每个位置占 1,024 个元素。',
      '主查询头~64|KV 头~4|每组查询头~16|K / V 宽度~128 / 128',
      '查询~B S 64 128|K 与 V 各~B T 4 128','各头输出~B S 64 128',
      [[tx`4\times(128+128)=1024`,'不含索引键。主注意力只在本组入选且可见的位置上归一化。']],
      `for g in range(4):
    out[g] = attend(q[g], k[g], v[g], ids[g], causal=True)`,{links:[cfg,recap]});
    def('cmp4KV',second+' · 共享键值','MSA2 · Shared-KV MQA',teal,'cache',
      '128 个主查询头共享一个 KV 头。每个位置只存一个 256 维向量。K 使用全部通道，其中 64 维旋转，V 只取另 192 维。MFlashKV 可在解码时异步读取 SSD 上选中的历史块。',
      '主查询头~128|KV 头~1|K / V 宽度~256 / 192|每层每位置~256 个主 KV 元素',
      '查询~B S 128 256|共享向量~B T 1 256','各头输出~B S 128 192',
      [[tx`k_j=[R_jc^R_j,c^N_j],\quad v_j=c^N_j`,'非旋转部分同时供 K 和 V 使用，V 无需另存一份。'],
       [tx`16\times256\times1\,\mathrm{byte}=4\,\mathrm{KiB}`,'按每元素 8 位算一个完整块的主 KV 数据量，不含元数据。']],
      `rot, plain = split(c, [64, 192])
k = concat(rope(rot), plain)
out = attend(q, k, plain, ids, causal=True)`,
      {links:[msa2,['M4 §3.3.2 · MFlashKV',report('S3.SS3.SSS2')],['MiniMax · MFlashKV','https://www.minimax.io/blog/mflashkv-open']]});

    def('cmp3MoE',first+' · 128 个路由专家','MoE · Token Choice',blue,'graph',
      '每个 token 从 128 个路由专家里选 4 个，外加 1 个共享专家。路由偏置只用于选择专家，混合权重由入选专家的原始 sigmoid 分数归一化后乘 2。',
      '范围~L3–59|路由专家~128 选 4|共享专家~1|专家中间宽度~3,072',
      x3,'路由 ID~B S 4|前馈输出~B S 6144',
      [[tx`\mathcal E_i=\operatorname{Top4}_e(s_{i,e}+b_e),\quad g_{i,e}=\frac{2s_{i,e}}{\sum_{j\in\mathcal E_i}s_{i,j}}`,'共享专家直接参与求和，分母只包含入选的路由专家。']],
      `s = sigmoid(router(x))
ids = topk(s + bias, k=4)
out = shared(x) + mix(x, ids, 2 * normalize_sum(s[ids]))`,{links:[cfg]});
    def('cmp4MoE',second+' · 分模态路由','MoE · Token Choice / Expert Choice',teal,'graph',
      '文本 token 从 384 个路由专家中选 4 个。对一整段连续视觉 token，每个专家各自挑选得分最高的一批位置。一个视觉位置被选中的次数可变，另有共享专家处理两种模态。',
      '范围~L4–67|文本~384 选 4|视觉~按连续片段由专家选位置|共享专家~1|专家中间宽度~5,120',
      x4,'前馈输出~B S H',
      [[tx`c=\min\!\left(\left\lceil\frac{4m}{384}\right\rceil,m\right)`,'m 是连续视觉片段长度，与 16 个位置的注意力块分开计算。若 m 为 192，每个专家挑 2 个位置。']],
      `text_ids = topk(text_scores + bias, k=4)
for span in visual_spans:
    c = min(ceil(4 * len(span) / 384), len(span))
    selected = top_tokens_per_expert(scores[span], c)`,{links:[moe,arch]});

    def('cmp3Draft',first+' · 5 层草稿','DSpark · Checkpoint',blue,'bolt',
      '公开草稿配置列出 5 个取样层和长度为 7 的候选块。5 层稠密 DSpark 从主干特征产生候选，实际接受数量由目标模型验证决定。',
      '取样层~L3 / 17 / 31 / 45 / 59|草稿深度~5 层|候选块长~7',
      '主干特征~B S 5 6144','候选 ID~B 7',
      [[tx`C=W_c[x_3,x_{17},x_{31},x_{45},x_{59}]`,'按主干层号提取并拼接，投影到草稿模型使用的宽度。']],
      `ctx = fuse([states[i] for i in (3, 17, 31, 45, 59)])
ids = dspark(ctx, seed, block_size=7)`,{links:[draft,card]});
    def('cmp4Draft',second+' · 5 层草稿','MTP → Dense DSpark',teal,'bolt',
      'M4 先联合训练一个多 token 预测模块。进入 1M 长上下文训练阶段后，由 5 层稠密 DSpark 接替。它利用主干特征训练，草稿损失的梯度在主干处截断。',
      '早期训练~1 个 MTP 模块|长上下文及后训练~5 层稠密 DSpark|草稿损失回传主干~关闭',
      '主干单层特征~B S H','草稿训练损失~1',
      [[tx`\nabla_{\theta_{\rm main}}\mathcal L_{\rm draft}=0`,'只描述草稿损失这一项，主模型仍由自身训练目标更新。']],
      `features = stop_gradient(backbone_features)
loss = dspark_loss(dense_draft(features), targets)`,
      {links:[ds,draft],note:'报告给出草稿深度和训练阶段。M3.1 Flash 的取样层号、候选块长只适用于左列检查点。'});
  }


  const peer=['minimax-m3.1-flash'];
  const relatedModels=Object.fromEntries(compareGraph(false).nodes.filter(o=>o.id).map(o=>['compare/'+o.id,peer]));
  const scenarios=[['按时到达','timeline'],['读取迟到','late'],['全命中','hit']];
  registerModel({
    id:'minimax-m4',name:'MiniMax M4',logo:'minimax',series:'MiniMax',released:'2026-12-04',
    summary:'2.74T · MSA2 · MFlashKV · 多模态',
    about:'依据 MiniMax 官方技术报告图 3、图 4、图 11 和 §4.2。层号从 0 开始。按官方发布页日期排列。MFlashKV 以 SSD 后备部署为例，读量与时序为教学示意。权重和完整推理实现未随此版报告提供。',
    links:[['技术报告',pdf,'report'],['MSA2',msaPaper(5),'book'],['MFlashKV','https://www.minimax.io/blog/mflashkv-open','cache'],['GitHub',repo,'github']],
    resources:[['M4 发布页','https://www.minimax.io/blog/m4'],['技术报告 · 网页版',report()],['MFlashKV · 官方 I/O 引擎','https://github.com/MiniMax-AI/MFlashKV'],fig,score,look,io,setup,['模型 API',api],
      ['M3.1 Flash · 官方模型卡','https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash']],
    metrics:[
      ['总参数','2.74T','原生多模态混合专家模型。总量按报告摘要标注。'],
      ['每次激活','66B','每 token 激活参数量，取自报告摘要。'],
      ['上下文','1M','模型上下文容量。每个查询实际读入注意力的位置受选块预算限制。'],
      ['主干层数','68','全层 MSA2。前 4 层 Dense，后 64 层 MoE。另有视觉编码器与草稿网络。'],
      ['查询 / KV','128 <i>/</i> 1','主路 128 个查询头共享 1 个 KV 头。索引器另有 16 个查询头。'],
      ['选块预算','128 <i>×</i> 16','最多 128 个块，每块 16 个位置。首块和局部块在预算内。']
    ],
    facts:[['单个主 KV','256 维，V 读取非旋转的 192 维'],['索引','4 键合 1 · 前瞻 2 层'],['文本路由','384 选 4 + 1 共享'],['视觉路由','按连续片段由专家选 token'],['权重索引','官方仓库暂未提供']],
    weightNote:'本版官方仓库仅提供技术报告，尚无完整权重索引。这里展示逻辑形状，不推断参数键名、分片或未披露维度。',
    codeVersion:'M4 技术报告',codeNote:'伪代码用于解释计算依赖。函数名和张量布局是教学记法，不代表官方推理源码或特定硬件实现。',
    config,symbols,views,startNode,parents,nav,layers,bands,guide,makeGraph,catalog,relatedModels,
    highlights:[['压缩索引','indexer','idxPool',6],['预取时序','timeline','timeStart',6],['对照 M3.1','compare','cmpOverview',6]],
    layerViews:['layer','msa2','ahead','moe'],defaultLayer:6,validLayer:(v,i)=>Number.isInteger(i)&&i>=0&&i<68&&(v!=='moe'||i>=4),
    examples:{indexer:indexExample,kv:kvExample},legend:'所选 KV',
    viewControls:[{label:'L6 历史 KV 读取情形',note:'时间向下，同一高度表示并行。点选阶段或播放演示，观察 L6 何时能读 KV。',options:scenarios.map(([label,view])=>({view,label}))}],
    scheduleTitle:'主干层级调度表',scheduleDescription:'主干全部 68 层使用 MSA2。L2 起从前两层的注意力后残差取索引输入，索引参数始终属于目标层。L4 起前馈切换为 MoE。',
    scheduleColumns:['索引输入来源','主路来源','前馈'],scheduleNote:'展开任意层，点击注意力残差，可追到使用这份残差的后续索引器。'
  });
})();
