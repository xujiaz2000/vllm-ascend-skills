"use strict";
// One registry for the canvas, routing, search, navigation, inspector and data browsers.
const models = new Map();
const logoURL = name => embeddedLogos[name] || embeddedLogos.example;
const fmt = n => n.toLocaleString('en-US');
function registerModel(model) {
  if(!/^[a-z0-9.-]+$/.test(model.id)||models.has(model.id))throw Error('模型 ID 缺失或重复 '+model.id);
  if(!model.views?.overview || !model.startNode?.overview || !model.makeGraph || !model.catalog)throw Error('模型缺少架构总览 '+model.id);
  const spec = {
    logo:'deepseek', layers:[], config:{}, symbols:{}, facts:[], metrics:[], links:[], resources:[], parents:{},
    defaultLayer:0, layerViews:[], validLayer:()=>true, scheduleTitle:'层级调度表', bands:[], nav:[],
    ...model
  };
  spec.entry = spec.entry || spec.layerViews[0];
  spec.levels = view => spec.layers.filter(p=>spec.validLayer(view,p.id));
  spec.resolveLayer = (view,i) => {
    if(!spec.layerViews.includes(view)||spec.validLayer(view,i))return i;
    return spec.levels(view)[0]?.id??spec.defaultLayer;
  };
  spec.label = i => spec.layers[i]?.label || 'L'+i;
  spec.route = (view,i) => typeof spec.parents[view]==='function' ? spec.parents[view](i) : spec.parents[view]||['overview'];
  models.set(spec.id,spec);
}

// A shared model.js can register several variants in a single pass.
function selectAtlasModels(ids) {
  const selected = ids.map(id => {
    if (!models.has(id)) throw Error('模型未注册 '+id);
    return [id,models.get(id)];
  });
  models.clear();
  for(const [id,spec] of selected)models.set(id,spec);
}

// Node positions refer to centres. SVG and HTML share this coordinate space.
function graphKit(){
  const nodes=[],edges=[],labels=[],groups=[];
  let W=680,H=610;
  const node=(id,x,y,w,h,label,sub,kind='op',extra='')=>nodes.push({id,x,y,w,h,label,sub,kind,extra});
  const n=(id,x,y,name,sub='',w=226,h=58)=>node(id,x,y,w,h,name,sub);
  const tensor=(x,y,name,shape,w=216,ext=false)=>node(null,x,y,w,46,name,shape,ext?'external':'tensor');
  const mark=(x,y,text,tone='')=>labels.push({x,y,text,tone});
  function path(d,kind='',from='',to=''){edges.push({d,kind,from,to})}
  const line=(x,y,b,k='')=>path(`M${x} ${y}V${b}`,k);
  const arc=(x,y,b,c,k='')=>{
    if(x===b) return line(x,y,c,k);
    const r=Math.min(Math.abs(b-x)/2,Math.abs(c-y)/4,12),m=(y+c)/2,dx=Math.sign(b-x),dy=Math.sign(c-y);
    path(`M${x} ${y}V${m-r*dy}q0 ${r*dy} ${r*dx} ${r*dy}H${b-r*dx}q${r*dx} 0 ${r*dx} ${r*dy}V${c}`,k);
  };
  const branch=(x,y,b,c,k='skip')=>{
    const r=12,dx=Math.sign(b-x);
    path(`M${x} ${y}H${b-r*dx}q${r*dx} 0 ${r*dx} ${r}V${c-r}q0 ${r} ${-r*dx} ${r}H${x}`,k)
  };
  function chain(list,x=340,gap=34,w=258){
    let y=38;
    list.forEach(([id,title,sub,kind],i)=>{
      const h=(id?58:46);
      if(i) line(x,y-gap,y);
      if(!id)tensor(x,y+h/2,title,sub,w-20,kind==='external');
      else n(id,x,y+h/2,title,sub,w,h);
      y+=h+gap;
    });
    return H=y-gap+38;
  }
  const finish=(width=W,height=H)=>({W:width,H:height,nodes,edges,labels,groups});
  return {nodes,edges,labels,groups,node,n,tensor,mark,path,line,arc,branch,chain,finish};
}

// A shortcut can stay in the current diagram or follow a different type of layer.
function layerGuide(view,steps,note,label='代表层'){
  const options=steps.map(([layer,caption,target=view,node,title])=>({
    label:title??'L'+layer,caption,layer,view:target,node
  }));
  return {options,label,note};
}
