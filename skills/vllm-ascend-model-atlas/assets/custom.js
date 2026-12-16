"use strict";
// Only data produced by atlas_spec.py enters here. All models use the same graph and inspector.
function registerAtlasData(spec) {
  const {bands,modules}=spec, pages=Object.entries(spec.views);
  const layers=bands.flatMap(b=>Array.from({length:b.to-b.from+1},(_,j)=>({
    id:b.from+j,color:b.color,mode:b.mode,note:b.note
  })));
  const layout=(id,i)=>{
    const page=spec.views[id];
    return page.variants[layers[i]?.mode]||page.rows;
  };
  const views={},startNode={},nav=[],parents={};
  for(const [id,page] of pages){
    views[id]=page.title;
    startNode[id]=page.start;
    const first=modules[page.start];
    if(id!=='overview'){
      const link={view:id,label:page.title,ic:first.ic,tone:first.tone};
      if(id==='layer'){
        link.badge='×'+layers.length;
        link.expanded=true;
        link.children=bands.map(b=>({
          view:id,label:b.name,layer:b.from,range:[b.from,b.to],badge:'L'+b.from+' – '+b.to
        }));
      }
      nav.push(link);
    }
    for(const rows of [page.rows,...Object.values(page.variants)]){
      for(const key of rows.flat()){
        const next=modules[key].open;
        if(next&&next!==id&&!parents[next])parents[next]=[id,key];
      }
    }
  }
  function catalog(layer){
    const active=s=>s.replaceAll('{layer}',String(layer)).replaceAll('{mode}',layers[layer]?.mode||'');
    return Object.fromEntries(Object.entries(modules).map(([id,m])=>{
      const refs=m.links.length?m.links:spec.links.slice(0,1);
      return [id,{...m,id,desc:active(m.desc),links:refs,openLayer:m.range?.[0],
        rows:m.rows.map(([key,value])=>[key,active(value)]),w:[],
        snips:[{n:'伪代码 · '+m.en,code:active(m.code),url:refs[0][1]}]}];
    }));
  }
  function makeGraph(view,i,mobile=false){
    const {node,arc,finish}=graphKit();
    const main=view==='overview',rows=layout(view,i);
    const split=rows.some(row=>row.length>1);
    const width=split?640:420, h=main?(mobile?92:78):64, gap=main?44:38;
    let y=24,previous=[];
    for(const row of rows){
      const centers=row.length===2?[164,476]:[width/2];
      const w=row.length===2?282:348;
      for(const [column,id] of row.entries()){
        const m=modules[id],x=centers[column];
        const badge=m.range?'×'+(m.range[1]-m.range[0]+1):'';
        node(id,x,y+h/2,w,h,m.title,m.en,main?'main':'op',main&&row.length===1?badge:'');
        // One-to-two forks, two-to-one merges, two-to-two keeps the lanes independent.
        for(const [source,px] of previous.entries()){
          if(previous.length===2&&centers.length===2&&source!==column)continue;
          arc(px,y-gap,x,y);
        }
      }
      previous=centers;
      y+=h+gap;
    }
    return finish(width,y-gap+24);
  }
  registerModel({
    id:spec.id,name:spec.name,logo:'example',summary:spec.summary,about:spec.about,fromData:true,atlasPublic:spec.atlasPublic===true,
    series:spec.series,released:spec.released,
    links:spec.links.slice(0,4),resources:spec.links.slice(4),metrics:spec.metrics,facts:spec.facts,
    weightNote:spec.weightNote,config:spec.config,symbols:spec.symbols,
    scheduleDescription:'按主干执行顺序编号。层号从 L0 开始，点击层号查看其计算图。',
    layerViews:pages.filter(([,p])=>p.layered).map(([id])=>id),entry:layers.length?'layer':null,
    layers,views,startNode,bands,nav,parents,catalog,makeGraph
  });
}
