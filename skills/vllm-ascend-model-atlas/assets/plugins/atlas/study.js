const PREFIX='model-atlas:study:v1:';
const memory=new Map();
const fresh=()=>({seen:[],known:[],history:[]});
const validLocation=l=>['route','picked','title','section','view','page'].every(k=>typeof l?.[k]==='string');
export function loadStudy(id){
  if(memory.has(id))return memory.get(id);
  let book=fresh();
  try{
    const parsed=JSON.parse(localStorage.getItem(PREFIX+id)||'null');
    if(parsed&&['seen','known','history'].every(k=>Array.isArray(parsed[k]))){
      book.seen=parsed.seen.filter(validLocation);
      book.known=parsed.known.filter(validLocation);
      book.history=parsed.history.filter(t=>validLocation(t?.loc)&&typeof t.q==='string'&&typeof t.a==='string'&&
        (!t.quote||typeof t.quote==='string')).slice(-40);
      for(const turn of book.history){
        if(turn.state==='pending'){turn.state='error';turn.error='上次生成中断。'}
      }
    }
  }catch{/* Browser storage may be disabled. Use the in-memory book. */}
  memory.set(id,book);
  return book;
}
export function saveStudy(id,book){
  memory.set(id,book);
  try{localStorage.setItem(PREFIX+id,JSON.stringify(book));return true}
  catch{return false}
}
export function clearAllStudy(){
  memory.clear();
  for(const key of Object.keys(localStorage))if(key.startsWith(PREFIX))localStorage.removeItem(key);
}
export function forgetStudy(id){
  memory.delete(id);localStorage.removeItem(PREFIX+id);
}
export function locationOf(loc){
  return {view:loc.view,page:loc.page,title:loc.title,section:loc.section,route:loc.route,picked:loc.picked};
}
export function recordVisit(loc,book){
  if(loc.playing||book.seen[0]?.route===loc.route)return false;
  book.seen=[locationOf(loc),...book.seen.filter(v=>v.view!==loc.view)].slice(0,160);
  return true;
}
export function mark(loc,book){
  const was=book.known.some(x=>x.picked===loc.picked);
  book.known=book.known.filter(x=>x.picked!==loc.picked);
  if(!was)book.known.unshift(locationOf(loc));
}
export function requestFor(loc,book,question,deep,highlight,search,reserve=0){
  const progress={
    viewed:book.seen.length,viewCount:loc.total,
    recent:book.seen.slice(0,5).map(v=>v.page+' / '+v.title),
    marked:book.known.length,understoodHere:book.known.some(v=>v.picked===loc.picked),
    understoodTopics:book.known.slice(0,6).map(v=>v.title)
  };
  const context=!search||search.includeHere?
    {...loc.details,progress,selection:highlight||undefined}:{model:'全站图谱'};
  // Leave room for evidence from each named model inside the existing 7,200-character limit.
  const size=()=>JSON.stringify(context).length;
  const target=search?(search.state.ids.length<=1?3200:1950):6900;
  for(const key of ['visibleModules','weights','modelFacts','dimensions','implementation','note','parameters']){
    if(size()<=target)break;
    delete context[key];
  }
  if(size()>target){
    progress.recent=progress.recent.slice(0,2);progress.understoodTopics=progress.understoodTopics.slice(0,2);
    for(const key of ['equations','inputs','outputs','description']){
      if(size()<=target)break;
      delete context[key];
    }
  }
  if(search){
    context.retrieval=search.collect(7060-size()-reserve);
    if(size()>7160)throw new RangeError('retrieval');
  }
  const history=book.history.filter(t=>t.a&&t.state==='done').slice(-4)
    .map(t=>{
      const ids=t.retrieval?.ids||t.comparison?.ids;
      const group=Array.isArray(ids)&&ids.length&&ids.length<=4?' · 相关型号 '+ids.join(' / '):'';
      return {q:'['+t.loc.title+' · '+t.loc.section+group+'] '+t.q.slice(0,340),a:t.a.slice(0,1000)};
    });
  return {question,deep,history,context};
}
export function suggestions(loc){
  const t=loc.topic;
  const bySection=loc.section==='公式'?'逐个解释公式里的符号':loc.section.startsWith('I/O')?'输入和输出的维度怎么变？':
    /代码|实现/.test(loc.section)?'带我逐步读这段实现':'用一个小例子走一遍';
  return ['「'+t+'」是做什么的？',bySection,'接下来适合学什么？'];
}
