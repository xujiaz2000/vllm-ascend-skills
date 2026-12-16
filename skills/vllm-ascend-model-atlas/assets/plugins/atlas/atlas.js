// The only host-specific adapter. Remove the script tag to unplug the assistant.
(() => {
  'use strict';
  const script=document.currentScript;
  if(!script||script.dataset.enabled!=='true'||window.AtlasAssistant||!/^https?:$/.test(location.protocol))return;
  const endpoint=script.dataset.api;
  const workspace=document.getElementById('workspace'),masthead=document.getElementById('mast');
  const inspector=document.getElementById('inspector');
  if(!workspace||!masthead||!inspector||typeof model==='undefined'||!model)return;
  const base=new URL('.',script.src);
  const clip=(s,n=150)=>String(s??'').replace(/<\/?[a-z][^>]*>/gi,' ').replace(/\s+/g,' ').trim().slice(0,n);
  const pairs=(list,n=6)=>Array.from(list||[]).slice(0,n).map(([a,b])=>[clip(a,50),clip(b,110)]);
  const read=()=>{
    const m=mods[selected],l=layers[layer];
    const slot=isLayer()?level(layer):'';
    const page=clip(model.headerTitle?.(view,layer)||views[view]);
    const section=['概览',model.weights?'I/O 与权重':'I/O 与维度','公式',model.codeLabel||'伪代码'][tab];
    const topic=clip(m.title,80);
    const mode=slot&&l?clip(l.mode):'';
    const title=[slot,topic].filter(Boolean).join(' · ');
    const picked=[view,selected,slot,mode,m.expert?expert:'',m.vision?vision:''].join('/');
    // Only graph values are used. No free-form URL values, unrelated DOM text, or cookies.
    const route=String(routeParams());
    const neighbors=graph.nodes.filter(n=>n.id&&mods[n.id]).map(n=>clip(mods[n.id].title,32)).slice(0,20);
    const fields=[...new Set([...m.ins,...m.outs].flatMap(item=>String(item[1]).split(' ')))];
    const details={
      model:model.name,summary:clip(model.summary),view:page,module:topic,english:clip(m.en),
      section,layer:slot||undefined,attention:mode||undefined,layerNote:slot?clip(l?.note):undefined,
      range:m.range?.map(i=>level(i)),expert:m.expert?expert:undefined,visionLayer:m.vision?vision:undefined,
      description:clip(m.desc,490),note:clip(m.note,260),parameters:pairs(m.rows,7),
      inputs:pairs(m.ins),outputs:pairs(m.outs),
      dimensions:fields.filter(s=>symbols[s]).slice(0,10).map(s=>[s,clip(symbols[s][0],30),clip(symbols[s][1],55)]),
      equations:m.eqs.slice(0,tab===2?3:1).map(([eq,note])=>[clip(eq,380),clip(note,125)]),
      modelFacts:pairs(model.metrics),visibleModules:neighbors,
      subview:m.open?clip(views[m.open]):undefined
    };
    if(tab===1)details.weights=m.w.slice(0,5).map(w=>[clip(w.key,140),clip(w.dtype),w.shape]);
    if(tab===3)details.implementation={type:section,code:m.snips[0]?.code?.slice(0,820)};
    return {id:model.id,model:model.name,view,page,topic,section,title,slot,mode,picked,route,details,
      total:Object.keys(views).length,playing:!!tour};
  };
  const link=document.createElement('link');
  link.rel='stylesheet';link.href=new URL('atlas.css',base).href;
  const controller=new AbortController();
  let instance;
  function destroy(){
    controller.abort();
    instance?.destroy();
    link.remove();
    delete window.AtlasAssistant;
  }
  window.AtlasAssistant=Object.freeze({destroy,open:()=>instance?.open(),close:()=>instance?.close()});
  const css=new Promise((resolve,reject)=>{link.onload=resolve;link.onerror=reject;document.head.append(link)});
  Promise.all([import(new URL('panel.js',base).href),css]).then(([plugin])=>{
    if(controller.signal.aborted)return;
    instance=plugin.mount({
      endpoint,workspace,masthead,inspector,read,signal:controller.signal,
      // Registry entries are read-only sources. Never navigate to gather another model's facts.
      models:Array.from(models.values()),
      beforeOpen(){if(tour)stopTour();dismiss();closeMenu()},
      showTopic(route){
        const p=new URLSearchParams(route);
        if(p.get('model')!==model.id||!Object.hasOwn(views,p.get('view')))return;
        location.hash=p.toString();
      },
      copy:copyText,notify:toast
    });
  }).catch(()=>{destroy();console.warn('Atlas 未能加载，图谱可继续使用。')});
})();
