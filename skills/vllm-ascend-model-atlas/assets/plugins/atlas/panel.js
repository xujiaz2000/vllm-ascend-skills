import {runAgent} from './agent.js';
import {authorize,deviceRecord} from './client.js';
import {loadStudy,saveStudy,clearAllStudy,forgetStudy,recordVisit,locationOf,mark,suggestions} from './study.js';
import {escapeText as esc,format,icon} from './format.js';
import {createRetriever} from './compare.js';

const control=(action,label,glyph)=>'<button class="at-icon" type="button" data-at="'+action+'" aria-label="'+label+'" title="'+label+'">'+icon(glyph)+'</button>';
const inputButton=(id,text,glyph)=>'<button data-at="'+id+'">'+icon(glyph,16)+text+'</button>';
const mobile=()=>matchMedia('(max-width:820px)').matches;
export function mount(host){
  const {workspace,masthead,inspector,endpoint,signal}=host;
  const retriever=createRetriever(host.models||[]);
  const multi=host.models?.length>1;
  const panel=document.createElement('aside');
  panel.id='at-assistant';panel.hidden=true;
  panel.setAttribute('aria-label','Atlas 学习助手');
  panel.innerHTML=`
    <div class="at-head">
      <span class="at-emblem">${icon('spark',20)}</span><strong>Atlas</strong><span class="at-sub">学习助手</span>
      ${control('settings','管理本机数据','menu')}${control('close','关闭 Atlas','x')}
    </div>
    <div class="at-topic">
      <div class="at-path"></div>
      <div class="at-node"><strong></strong><button data-at="mark"></button></div>
      <button class="at-progress" data-at="progress" title="查看本模型的学习记录">
        <span class="at-track"><i></i></span><span class="at-count"></span>${icon('book',15)}
      </button>
    </div>
    <section class="at-drawer" hidden></section>
    <div class="at-room">
      <div class="at-scroll" role="log" aria-label="当前模型的对话">
        <div class="at-welcome"></div><div class="at-history"></div>
      </div>
      <div class="at-bottom">
        <div class="at-notice" role="status" hidden></div>
        <form class="at-unlock" hidden>
          <label for="at-pass">${icon('lock',16)} 首次使用，请输入口令</label>
          <div><input id="at-pass" type="password" autocomplete="off" maxlength="128" placeholder="访问口令" required><button type="submit">解锁</button></div>
          <p>解锁后可在此浏览器持续使用。共用设备用完请锁定。</p>
        </form>
        <form class="at-compose" hidden>
          <div class="at-quote" hidden><span></span>${control('unquote','取消引用','x')}</div>
          <textarea aria-label="向 Atlas 提问" rows="2" maxlength="1500" placeholder="有哪里没看懂？"></textarea>
          <div class="at-tools">
            <button data-at="deep" type="button" aria-pressed="false" title="默认用容易理解的方式讲解，打开后深入讲解">${icon('depth',16)} 深入讲解</button>
            <button data-at="web" type="button" aria-pressed="false" title="允许 DeepSeek 按需搜索公开网页，可能增加用量。请勿输入隐私信息。">${icon('globe',16)} 联网搜索</button>
            ${control('hints','当前模块的推荐问题','idea')}
            <span class="at-size"></span>
            <button class="at-send" type="submit" aria-label="发送问题" title="发送问题">${icon('send')}</button>
          </div>
        </form>
        <div class="at-private">对话与进度留在本机 · 提问时将相关内容发给 DeepSeek</div>
      </div>
    </div>`;
  workspace.append(panel);
  const el=s=>panel.querySelector(s),pick=s=>panel.querySelector('[data-at="'+s+'"]');
  const compose=el('.at-compose'),login=el('.at-unlock'),pass=el('#at-pass'),question=el('textarea');
  const submit=el('.at-send'),thread=el('.at-history'),scroller=el('.at-scroll'),welcome=el('.at-welcome');
  const drawer=el('.at-drawer'),room=el('.at-room'),notice=el('.at-notice');
  const selectionButton=document.createElement('button');
  selectionButton.id='at-highlight';selectionButton.hidden=true;
  selectionButton.innerHTML=icon('spark',16)+'问 Atlas';
  document.body.append(selectionButton);
  const shade=document.createElement('div');
  shade.id='at-shade';shade.hidden=true;workspace.append(shade);
  let loc=host.read(),book=loadStudy(loc.id),device=null,ready=false,durable=true,viewMode='';
  let quote='',captured='',deep=false,pending=null,unlocking=null,opener=null,studyOK=true;
  let web=false,previousModel='';
  const drafts=new Map();
  const events=(element,key,fn,options={})=>element.addEventListener(key,fn,{...options,signal});
  const channels=typeof BroadcastChannel==='function'?new BroadcastChannel('atlas-device-v1'):null;
  function info(text=''){notice.textContent=text;notice.hidden=!text}
  function persist(){studyOK=saveStudy(loc.id,book);if(!studyOK)info('当前浏览器无法保存进度，本次记录仅保留在页面中。')}
  function topic(){
    el('.at-path').textContent=[loc.model,loc.page,loc.section].join(' / ');
    el('.at-node strong').textContent=loc.title;
    const done=book.known.some(x=>x.picked===loc.picked);
    pick('mark').innerHTML=icon(done?'check':'tick',15)+(done?'已懂':'我懂了');
    pick('mark').setAttribute('aria-pressed',String(done));
    pick('mark').title=done?'取消已懂标记':'把当前模块标记为已懂';
    el('.at-track i').style.width=Math.min(100,100*book.seen.length/loc.total)+'%';
    el('.at-count').textContent='已看 '+book.seen.length+' / '+loc.total+' 个视图';
    question.placeholder=multi?'问当前模块、其他模型或任何感兴趣的问题…':'向 Atlas 提问…';
  }
  function hintList(){
    return '<div class="at-suggest">'+suggestions(loc).map((q,i)=>'<button data-at="hint" data-i="'+i+'">'+icon(['idea','depth','book'][i],17)+esc(q)+'</button>').join('')+'</div>'+inputButton('local','查看图谱原文','node');
  }
  function drawWelcome(){
    welcome.hidden=!!device&&book.history.length>0;
    if(welcome.hidden)return;
    welcome.innerHTML='<div class="at-intro"><b>从「'+esc(loc.topic)+'」开始</b>'+
      '<p>直接提问就好，我会先用简单的例子解释。'+
      (multi?'我能查全站图谱，也能回答开放问题。':'想看推导时，可以再追问。')+'</p></div>'+hintList();
    scroller.scrollTop=0;
  }
  function controls(){
    login.hidden=!ready||!!device;
    compose.hidden=!ready||!device;
    pick('hints').hidden=!welcome.hidden;
    pick('deep').setAttribute('aria-pressed',String(deep));
    pick('web').setAttribute('aria-pressed',String(web));
    el('.at-private').textContent=web?'允许按需联网 · 复杂问题会额外核验':'仅检索站内资料 · 由 DeepSeek 规划与回答';
    el('.at-size').textContent=question.value.length>1250?question.value.length+'/1500':'';
    submit.disabled=!pending&&!question.value.trim();
    submit.setAttribute('aria-label',pending?'停止生成':'发送问题');
    submit.title=pending?'停止生成':'发送问题，Shift + Enter 换行';
    submit.innerHTML=icon(pending?'stop':'send');
    el('.at-quote').hidden=!quote;
    el('.at-quote span').textContent=quote;
    if(!ready)info('正在读取本机授权…');
    else if(!durable&&device)info('本机存储不可用，刷新后需要重新解锁。');
    else if(!studyOK)info('无法保存进度，记录仅保留在当前页面。');
  }
  // Revalidate sources on every render, including restored history.
  function webSources(data){
    if(!Array.isArray(data?.sources))return [];
    return data.sources.slice(0,10).flatMap(item=>{
      try{
        if(typeof item?.url!=='string'||item.url.length>1600)return [];
        const url=new URL(item.url);
        if(url.protocol!=='https:'||url.username||url.password||!url.hostname.includes('.')||
           /(?:^|\.)(?:localhost|local|internal|\d+)$/.test(url.hostname))return [];
        return [{url:url.href,domain:url.hostname,title:String(item.title||url.hostname).slice(0,148)}];
      }catch{return []}
    });
  }
  function sources(t){
    const group=(label,items)=>items.length?'<details><summary>'+esc(label)+' · '+items.length+'</summary>'+items.join('')+'</details>':'';
    const records=new Set();
    const local=(Array.isArray(t.refs)?t.refs:[]).slice(0,38).flatMap(ref=>{
      if(typeof ref?.route!=='string'||ref.route.length>600||typeof ref.title!=='string')return [];
      const p=new URLSearchParams(ref.route);
      const model=host.models.find(m=>m.id===p.get('model')&&Object.hasOwn(m.views,p.get('view')));
      if(!model)return [];
      const config=!model.fromData&&!records.has(model.id)&&model.links?.find(([,url])=>url===ref.config&&/^https:\/\/huggingface\.co\/[^?#]+\/config\.json$/.test(url))?.[1];
      records.add(model.id);
      const link=config?'<a href="'+esc(config)+'" target="_blank" rel="noopener noreferrer">'+esc(model.name)+' · 原始配置 ↗</a>':'';
      return ['<a href="#'+esc(String(p))+'" target="_blank" rel="noopener noreferrer">'+esc((ref.id?String(ref.id).slice(0,7)+' · ':'')+ref.title.slice(0,160))+'</a>'+link];
    });
    const papers=(retriever.papersFor?.(t.retrieval?.papers)||[]).map((p,i)=>
      '<a href="'+esc(p.url)+'" target="_blank" rel="noopener noreferrer">'+esc([t.retrieval.paperSources?.[i],p.title].filter(Boolean).join(' · '))+
      '<small>'+esc(p.firstAuthor)+' · arXiv '+p.preprintYear+' ↗</small></a>');
    const proof=[];
    for(const item of (Array.isArray(t.review?.order)?t.review.order:[]).slice(0,3)){
      if(typeof item?.relation==='string')proof.push('<div>'+esc(item.label)+'<br><strong>'+esc(item.relation)+'</strong></div>');
    }
    for(const item of (Array.isArray(t.review?.checks)?t.review.checks:[]).slice(0,6)){
      if(Array.isArray(item))proof.push('<div>'+esc(item[0])+' · '+esc(item[1])+'</div>');
    }
    for(const item of (Array.isArray(t.review?.math)?t.review.math:[]).slice(0,6)){
      if(Number.isFinite(item?.value)&&Array.isArray(item.sources))proof.push('<div>'+esc(item.label)+'<br><strong>'+
        esc(item.expression)+' = '+esc(item.value)+'</strong> · '+esc(item.sources.join(' / '))+'</div>');
    }
    const rows=webSources(t.web);
    const links=rows.map(item=>'<a target="_blank" rel="noopener noreferrer" referrerpolicy="no-referrer" href="'+esc(item.url)+'">'+
      esc(item.title)+'<small>'+esc(item.domain)+'</small></a>');
    const status={searching:'正在联网检索…',unused:'本轮未执行联网搜索',empty:'已搜索，未返回可核验的网页',
      failed:'联网搜索未完成，本轮无网页依据',pending:'已开启联网搜索'};
    const state=t.web?.status;
    const hint=t.web&&!links.length?(t.state==='error'?'联网回答未完成':status[state]||status.empty):'';
    return (hint?'<span role="status">'+esc(hint)+'</span>':'')+
      group('图谱收录 · 论文原文',papers)+group(state==='cited'?'已联网 · 引用网页':'已联网 · 检索结果（未标注引用）',links)+group('摘录与计算',proof)+group('图谱依据',local);
  }
  function conversationItem(t){
    const row=document.createElement('article');
    row.className='at-turn';
    row.innerHTML='<button class="at-return" data-at="return" title="回到提问时的位置">'+icon('node',14)+esc(t.loc.title)+' · '+esc(t.loc.section)+'</button>'+
      '<div class="at-question">'+(t.quote?'<small>'+esc(t.quote.slice(0,100))+'</small>':'')+esc(t.q)+'</div>'+
      '<div class="at-author">'+icon('spark',16)+' Atlas'+(t.deep?'<small>深入讲解</small>':'')+'</div>'+
      '<div class="at-answer"></div><div class="at-sources"></div><div class="at-feedback"></div>';
    finishRow(row,t);
    return row;
  }
  function finishRow(row,t){
    const answer=row.querySelector('.at-answer');
    if(t.state==='pending'){
      answer.textContent=t.a||(t.web?.status==='searching'?'正在联网检索…':t.web?'正在准备联网回答…':'正在思考…');answer.classList.add('at-working');return;
    }
    answer.classList.remove('at-working');answer.innerHTML=format(t.a||'');
    row.querySelector('.at-sources').innerHTML=sources(t);
    const feedback=row.querySelector('.at-feedback');
    feedback.innerHTML='<span>'+esc(t.error||t.notice||(t.review?.incomplete?'本轮核验不完整，请查看原始依据。':t.review?.rejected?'已排除未通过校验的摘录或算式。':''))+'</span>'+
      (t.a?control('copy','复制回答','copy'):'')+
      (t.state!=='done'?inputButton('local','看图谱原文','node')+control('retry','重新提问','retry'):'');
  }
  function conversation(){
    thread.replaceChildren();
    if(device)book.history.forEach(t=>thread.append(conversationItem(t)));
    drawWelcome();controls();
    scroller.scrollTop=welcome.hidden?scroller.scrollHeight:0;
  }
  function drawDrawer(mode,confirm=''){
    viewMode=mode;drawer.hidden=!mode;room.hidden=!!mode;
    if(!mode){drawer.replaceChildren();return}
    const progress=mode==='progress';
    let content='';
    if(mode==='hints'){
      content=hintList();
    }else if(mode==='local'){
      const d=loc.details;
      const io=(label,items)=>items.length?'<h4>'+label+'</h4>'+items.map(([name,value])=>'<p>'+esc(name)+' <code>'+esc(value)+'</code></p>').join(''):'';
      content='<div class="at-excerpt"><h3>'+esc(d.module)+'</h3><p>'+esc(d.description)+'</p>'+
        (d.note?'<p>'+esc(d.note)+'</p>':'')+io('输入',d.inputs)+io('输出',d.outputs)+
        d.equations.map(([eq,note])=>'<div class="at-answer">'+format('$'+eq+'$')+'</div><p>'+esc(note)+'</p>').join('')+
        '<p>摘自当前图谱，无需调用 AI。</p></div>';
    }else if(progress){
      const section=(arr,label,key)=>'<h4>'+label+' · '+arr.length+'</h4>'+
        (arr.length?arr.map((l,i)=>'<button class="at-location" data-at="visit" data-list="'+key+'" data-i="'+i+'">'+
          icon(key==='known'?'tick':'book',16)+'<span>'+esc(l.title)+'<small>'+esc(l.page+' · '+l.section)+'</small></span></button>').join(''):'<p>选中模块并点击「我懂了」，即可在这里复习。</p>');
      content=section(book.known,'已懂模块','known')+section(book.seen,'最近浏览的视图','seen');
    }else if(confirm){
      const detail={reset:'将清除当前模型在本机保存的全部对话、浏览进度和已懂标记。',history:'只清除当前模型的对话，保留学习进度。',purge:'将锁定此浏览器，并清除全部模型的 Atlas 对话和学习记录。'};
      content='<p>'+detail[confirm]+'此操作无法撤销。</p><div class="at-confirm"><button data-at="settings">取消</button><button class="at-danger" data-at="confirm" data-kind="'+confirm+'">确认清除</button></div>';
    }else{
      content='<h4>'+esc(loc.model)+'</h4>'+
        (device?inputButton('history','清除本模型对话','bubble'):'')+inputButton('reset','重置本模型学习记录','erase')+
        '<h4>当前浏览器</h4>'+(device?inputButton('lock','锁定此浏览器','lock'):'')+inputButton('purge','清除 Atlas 全部本机数据','erase')+
        '<p>按模型保留最近 40 轮对话。提问时，DeepSeek 会收到问题、公开型号目录与匹配标题、当前节点和选文、图谱摘录，以及本模型最近最多 4 轮问答。需要时会附上学习进度。其他模型的私人对话与进度不会被检索。</p>'+
        '<p>联网搜索默认关闭。开启后，DeepSeek 可按问题检索公开网页，可能增加用量。刷新或锁定后恢复关闭。请勿输入个人信息、口令或密钥。</p>'+
        '<p>当前使用 DeepSeek V4.1 Flash。每轮按需规划、核验和回答，最多 3 次模型调用。每台设备每分钟最多 10 次提问，全站每天共 200 次，北京时间零点重置。AI 可能出错，请核对图谱原始资料。</p>';
    }
    const title={progress:'学习记录',local:'图谱原文',settings:'本机数据',hints:'推荐问题'}[mode];
    const back=control('chat','返回对话','x');
    drawer.innerHTML='<div class="at-section"><strong>'+title+'</strong>'+back+'</div>'+content;
    drawer.scrollTop=0;
  }
  function sync(){
    const next=host.read();
    const changed=next.id!==loc.id;
    if(changed){
      cancel();
      previousModel=loc.id;
      drafts.set(loc.id,question.value);
      question.value=drafts.get(next.id)||'';
      quote='';deep=false;book=loadStudy(next.id);
      drawDrawer('');info();
    }
    if(next.route!==loc.route){quote='';selectionButton.hidden=true}
    loc=next;
    if(recordVisit(loc,book))persist();
    topic();
    if(changed)conversation();
    else {drawWelcome();controls()}
    if(viewMode&&viewMode!=='settings')drawDrawer(viewMode);
  }
  function launchers(){
    let launch=masthead.querySelector('.at-launch');
    if(!launch){
      launch=document.createElement('button');
      launch.className='at-launch';
      launch.innerHTML=icon('spark',18)+'<span>Atlas</span>';
      launch.setAttribute('aria-label','Atlas 学习助手');
      launch.setAttribute('aria-controls',panel.id);
      launch.title='Atlas 学习助手 (A)';
      masthead.querySelector('.utilities')?.prepend(launch);
      launch.onclick=()=>panel.hidden?open():close();
    }
    launch.setAttribute('aria-expanded',String(!panel.hidden));
    const actions=inspector.querySelector('.panehead>span:last-child');
    if(actions&&!actions.querySelector('.at-inquire')){
      const b=document.createElement('button');
      b.className='tool at-inquire';b.title='向 Atlas 提问';
      b.setAttribute('aria-label',b.title);b.innerHTML=icon('spark',17);
      b.onclick=()=>open();actions.prepend(b);
    }
  }
  function focusInput(){
    if(ready&&!panel.hidden&&!viewMode)(device?question:pass).focus({preventScroll:true});
  }
  function open(){
    if(panel.hidden)opener=document.activeElement;
    host.beforeOpen();sync();drawDrawer('');
    workspace.setAttribute('data-atlas-open','');
    panel.hidden=shade.hidden=false;selectionButton.hidden=true;launchers();
    scroller.scrollTop=welcome.hidden?scroller.scrollHeight:0;
    if(!mobile())focusInput();
  }
  function close(){
    if(panel.hidden)return;
    panel.hidden=shade.hidden=true;pass.value='';
    workspace.removeAttribute('data-atlas-open');launchers();
    (opener?.isConnected&&opener!==selectionButton?opener:masthead.querySelector('.at-launch'))?.focus({preventScroll:true});
  }
  function prefill(text,citation=''){
    question.value=text;quote=citation;controls();focusInput();
    if(!device)info('已记下问题，解锁后点击发送。');
  }
  async function lock(notify=true){
    cancel();unlocking?.abort();pass.value='';device=null;
    web=false;previousModel='';
    drafts.clear();quote='';question.value='';deep=false;drawDrawer('');conversation();
    if(notify)channels?.postMessage({action:'lock'});
    info('本机已锁定。');
    try{await deviceRecord('delete')}
    catch{info('未能删除本机授权，请在浏览器设置中清除此站点的数据。')}
  }
  async function clear(kind,id=loc.id,notify=true){
    if(kind==='purge'||id===loc.id)cancel();
    let failed=false;
    try{
      if(kind==='purge')clearAllStudy();
      else if(kind==='history'){
        const target=loadStudy(id);target.history=[];failed=!saveStudy(id,target);
      }else forgetStudy(id);
    }catch{failed=true}
    if(kind==='purge')await lock(false);
    if(kind==='purge'||id===loc.id){
      book=loadStudy(loc.id);drafts.delete(loc.id);
      question.value=quote='';drawDrawer('');conversation();topic();
      if(!failed&&kind!=='purge')info('所选记录已清除。');
      if(failed)info('浏览器未能完成清除，请检查站点存储设置。');
    }
    if(notify)channels?.postMessage({action:kind,id});
  }
  if(channels)events(channels,'message',({data})=>{
    if(data?.action==='lock')lock(false);
    if(['reset','purge','history'].includes(data?.action))clear(data.action,data.id,false);
  });
  events(login,'submit',async event=>{
    event.preventDefault();
    if(unlocking||!pass.value||device)return;
    const c=unlocking=new AbortController();
    const timer=setTimeout(()=>c.abort(),20000);
    const btn=login.querySelector('button');
    btn.disabled=true;pass.disabled=true;info('正在验证口令…');
    try{
      const result=authorize(endpoint,pass.value,c.signal);
      pass.value='';
      const auth=await result;
      if(c.signal.aborted)return;
      try{await deviceRecord('save',auth);durable=true}catch{durable=false}
      if(c.signal.aborted)return;
      device=auth;info();conversation();focusInput();
    }catch(e){
      info(c.signal.aborted?'验证已取消，请重试。':e.code?e.message:'未能完成授权，请检查浏览器设置。');
    }finally{
      clearTimeout(timer);unlocking=null;pass.disabled=btn.disabled=false;
    }
  });
  function cancel(){
    if(!pending)return;
    const {controller,turn,row}=pending;
    pending=null;controller.abort();
    turn.state='error';turn.error='已停止生成。';
    finishRow(row,turn);persist();controls();
  }
  async function send(){
    if(pending||!device||!question.value.trim())return;
    const q=question.value.trim();
    const turn={q,a:'',loc:locationOf(loc),quote,deep,web:web?{status:'pending'}:undefined,state:'pending'};
    const controller=new AbortController();
    book.history.push(turn);
    if(book.history.length>40){book.history.shift();thread.firstElementChild?.remove()}
    const row=conversationItem(turn);
    thread.append(row);welcome.hidden=true;
    const answer=row.querySelector('.at-answer');
    const job=pending={controller,turn,row};
    const timer=setTimeout(()=>controller.abort(),157000);
    question.value=quote='';info();controls();focusInput();
    scroller.scrollTop=scroller.scrollHeight;
    try{
      const truncated=await runAgent({index:retriever,loc,book,turn,previousModel,signal:controller.signal,endpoint,device,web,
        progress:label=>{if(pending===job&&!turn.a)answer.textContent=label},
        onText:part=>{
        if(pending!==job)return;
        const stick=scroller.scrollHeight-scroller.scrollTop-scroller.clientHeight<80;
        turn.a+=part;answer.textContent=turn.a;
        if(stick)scroller.scrollTop=scroller.scrollHeight;
      },onWeb:report=>{
        if(pending!==job||!turn.web)return;
        turn.web={status:report.status,sources:webSources(report)};
        if(!turn.a)finishRow(row,turn);
      }});
      if(pending!==job)return;
      if(turn.web&&['pending','searching'].includes(turn.web.status))turn.web={status:'failed'};
      turn.state='done';
      if(truncated)turn.error='已达单次长度上限，可继续追问。';
    }catch(e){
      if(pending!==job)return;
      turn.state='error';turn.error=controller.signal.aborted?'等待回答超时。':e.code?e.message:'未能生成回答，请稍后再试。';
      if(e.code==='device'){
        pending=null;persist();await lock();
        question.value=q;info(e.message);focusInput();return;
      }
    }finally{clearTimeout(timer)}
    if(pending!==job)return;
    const stick=scroller.scrollHeight-scroller.scrollTop-scroller.clientHeight<80;
    pending=null;finishRow(row,turn);persist();controls();
    if(stick)scroller.scrollTop=scroller.scrollHeight;
  }
  events(compose,'submit',event=>{event.preventDefault();pending?cancel():send()});
  events(question,'input',controls);
  events(question,'keydown',e=>{
    if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&e.keyCode!==229){
      e.preventDefault();if(!pending)send();
    }
  });
  events(panel,'click',event=>{
    event.stopPropagation();
    const target=event.target.closest('[data-at]');
    if(!target)return;
    event.preventDefault();
    const {at,i,list,kind}=target.dataset;
    const row=target.closest('.at-turn');
    const turn=row&&book.history[Array.from(thread.children).indexOf(row)];
    switch(at){
      case 'close':close();break;
      case 'hints':case 'local':case 'progress':case 'settings':drawDrawer(viewMode===at?'':at);break;
      case 'chat':drawDrawer('');controls();focusInput();break;
      case 'web':web=!web;controls();focusInput();break;
      case 'hint':drawDrawer('');prefill(suggestions(loc)[+i]);break;
      case 'mark':
        mark(loc,book);persist();topic();
        if(viewMode==='progress')drawDrawer('progress');
        break;
      case 'unquote':quote='';controls();focusInput();break;
      case 'deep':deep=!deep;controls();focusInput();break;
      case 'visit':case 'return':{
        const dest=at==='visit'?book[list]?.[+i]:turn?.loc;
        if(dest){drawDrawer('');host.showTopic(dest.route);if(mobile())close()}
        break;
      }
      case 'copy':if(turn?.a)host.copy(turn.a);break;
      case 'retry':
        if(turn){
          deep=turn.deep;
          if(turn.loc.route!==loc.route)host.showTopic(turn.loc.route);
          prefill(turn.q,turn.quote);
        }
        break;
      case 'lock':lock();break;
      case 'history':case 'reset':case 'purge':drawDrawer('settings',at);break;
      case 'confirm':clear(kind);break;
    }
  });
  events(shade,'click',close);
  events(document,'keydown',e=>{
    if(e.isComposing||e.ctrlKey||e.metaKey||e.altKey||document.querySelector('dialog[open],#model-menu:not([hidden])'))return;
    if(e.key==='Escape'&&!panel.hidden&&!workspace.matches('.drawer')){
      e.preventDefault();e.stopPropagation();viewMode?drawDrawer(''):close();
    }else if(e.key.toLowerCase()==='a'&&!e.repeat&&!e.target.closest('input,select,textarea,[contenteditable]')){
      e.preventDefault();e.stopPropagation();panel.hidden?open():close();
    }
  },{capture:true});
  events(panel,'keydown',e=>e.stopPropagation());
  events(document,'selectionchange',()=>{
    selectionButton.hidden=true;
    const selection=getSelection();
    if(!selection?.rangeCount||selection.isCollapsed)return;
    const range=selection.getRangeAt(0),source=range.commonAncestorContainer;
    if(!(source.nodeType===1?source:source.parentElement)?.closest('#inspector .detail-body,#world'))return;
    const text=selection.toString().trim();
    if(!text||text.length>350)return;
    captured=text;
    const box=range.getBoundingClientRect();
    selectionButton.style.left=Math.max(8,Math.min(innerWidth-122,box.left+box.width/2-52))+'px';
    selectionButton.style.top=(box.top<52?box.bottom+6:box.top-44)+'px';
    selectionButton.hidden=false;
  });
  events(selectionButton,'pointerdown',e=>e.preventDefault());
  events(selectionButton,'click',()=>{
    const text=captured;
    getSelection()?.removeAllRanges();open();
    prefill('这里的「'+text.slice(0,56)+(text.length>56?'…':'')+'」怎么理解？',text);
  });
  events(document,'scroll',()=>selectionButton.hidden=true,{capture:true,passive:true});
  events(window,'resize',()=>selectionButton.hidden=true);
  const observer=new MutationObserver(()=>{
    try{launchers();sync()}catch{window.AtlasAssistant?.destroy()}
  });
  observer.observe(inspector,{childList:true});
  observer.observe(masthead,{childList:true});
  launchers();sync();
  deviceRecord('read').then(record=>{
    if(record?.key?.type==='secret'&&!record.key.extractable&&record.id)device=record;
  }).catch(()=>{durable=false}).finally(()=>{
    if(signal.aborted)return;
    ready=true;info();conversation();
    if(!mobile())focusInput();
  });
  return {open,close,destroy(){
    observer.disconnect();cancel();unlocking?.abort();channels?.close();
    workspace.removeAttribute('data-atlas-open');
    masthead.querySelector('.at-launch')?.remove();inspector.querySelector('.at-inquire')?.remove();
    for(const node of [panel,selectionButton,shade])node.remove();
  }};
}
