// Local retrieval over registered documents. No network, routing decisions,
// model names or access to study storage. The agent supplies intent and scope.
import {library} from './library.js';

const clean=(v,n=180)=>String(v??'').replace(/<\/?[a-z][^>]*>/gi,' ').replace(/\s+/g,' ').trim().slice(0,n);
const distinct=xs=>[...new Set(xs)];
const size=x=>JSON.stringify(x).length;
const key=s=>String(s||'').normalize('NFKC').toLowerCase().replace(/[\s_‐‑–—-]/g,'');
const textPairs=(rows,n=6)=>Array.from(rows||[]).slice(0,n).map(([a,b])=>clean(a,42)+'='+clean(b,92)).join('；');
const pause=()=>new Promise(resolve=>setTimeout(resolve,0));
const D=192;

function tokens(text){
  const out=[];
  for(const word of String(text).normalize('NFKC').toLowerCase().match(/[a-z][a-z0-9]*|\d+(?:\.\d+)?|\p{Script=Han}+/gu)||[]){
    if(/[a-z0-9]/.test(word))out.push(word);
    else for(let i=0;i+1<word.length;i++)out.push(word.slice(i,i+2));
  }
  return out;
}
function norm(v){
  let n=0;
  for(let i=0;i<D;i++)n+=v[i]*v[i];
  if(n>0){n=Math.sqrt(n);for(let i=0;i<D;i++)v[i]/=n}
  return v;
}
function dot(a,b){
  let n=0;
  for(let i=0;i<D;i++)n+=a[i]*b[i];
  return n;
}
// Distributional semantics via Random Indexing. Each document contributes a
// sparse context vector to its terms. Words used in similar graph contexts
// become neighbors even if their spellings share no characters.
export function hybridIndex(documents){
  const vocab=new Map();
  let length=0;
  const rows=documents.map((doc,k)=>{
    const tf=new Map();
    for(const [part,weight] of [[doc.title,4],[doc.path,1.6],[doc.text,1],[doc.extra,.6]]){
      for(const t of tokens(part||''))tf.set(t,Math.min(9,(tf.get(t)||0)+weight));
    }
    const len=tf.size||1;
    length+=len;
    let seed=Math.imul(k+1,0x9e3779b1);
    const axes=[];
    for(let j=0;j<10;j++){
      seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;
      axes.push([(seed>>>1)%D,(seed&1)?1:-1]);
    }
    for(const [t,f] of tf){
      let term=vocab.get(t);
      if(!term){term={df:0,vec:new Float32Array(D)};vocab.set(t,term)}
      term.df++;
      for(const [axis,sign] of axes)term.vec[axis]+=sign*Math.sqrt(f);
    }
    return {doc,tf,len};
  });
  const avg=length/Math.max(1,rows.length);
  for(const t of vocab.values()){
    t.idf=Math.log(1+(rows.length-t.df+.5)/(t.df+.5));
    norm(t.vec);
  }
  function embed(tf){
    const v=new Float32Array(D);
    for(const [t,f] of tf){
      const term=vocab.get(t);if(!term)continue;
      const w=Math.sqrt(f*term.idf);
      for(let i=0;i<D;i++)v[i]+=w*term.vec[i];
    }
    return norm(v);
  }
  for(const row of rows)row.v=embed(row.tf);
  return (query,meaning='',filter=()=>true)=>{
    const terms=new Map();
    for(const [part,weight] of [[query,1],[meaning,.7]])for(const t of tokens(part)){
      if(vocab.has(t))terms.set(t,Math.max(terms.get(t)||0,weight));
      if(terms.size>=90)break;
    }
    if(!terms.size)return [];
    const vector=embed(terms);
    const result=[];
    let peak=0;
    for(const {doc,len,tf,v} of rows){
      if(!filter(doc))continue;
      let lexical=0;
      for(const [t,w] of terms){
        const f=tf.get(t);
        if(f)lexical+=vocab.get(t).idf*w*2.25*f/(f+1.25*(.32+.68*len/avg));
      }
      const semantic=dot(v,vector);
      if(lexical>0||semantic>.21){
        result.push({doc,lexical,semantic});
        peak=Math.max(peak,lexical);
      }
    }
    for(const row of result)row.score=.56*row.lexical/Math.max(1,peak)+.44*Math.max(0,row.semantic);
    return result.sort((a,b)=>b.score-a.score);
  };
}

function route(m,view,op,index){
  const p=new URLSearchParams({model:m.id,view,op});
  if(index!==undefined)p.set(m.stepNumbers?'step':'layer',index+(m.stepNumbers?1:0));
  return String(p);
}
function layersFor(m,view,requested){
  if(!m.layerViews.includes(view))return requested.length?[]:[m.defaultLayer];
  const valid=m.levels(view);
  if(requested.length)return valid.filter(l=>requested.includes(key(m.label(l.id)))||
    requested.includes(key(m.label(l.id).split(' ')[0]))).map(l=>l.id);
  const chosen=new Set(m.searchLayers||[]),seen=new Set();
  for(const l of valid){
    const shape=JSON.stringify(Object.entries(l).filter(([k,x])=>typeof x==='boolean'||typeof x==='string'&&x.length<24&&!/\d/.test(x)));
    if(!seen.has(shape)){chosen.add(l.id);seen.add(shape)}
  }
  chosen.add(m.defaultLayer);
  return valid.filter(l=>chosen.has(l.id)).map(l=>l.id).slice(0,16);
}
const ports=rows=>(rows||[]).slice(0,8).map(([name,shape])=>[key(name),key(shape)].join('|')).filter(p=>!p.startsWith('|')&&!p.endsWith('|'));
function graphDocs(m,requested=[]){
  const docs=[];
  const home=route(m,'overview',m.startNode.overview);
  if(!requested.length){
    docs.push({model:m.id,title:m.name,path:m.views.overview,route:home,kind:'overview',
      text:clean([m.summary,textPairs(m.metrics,10),textPairs(m.facts,10)].join('；'),760)});
    // Numeric and boolean settings only. No raw blobs, file paths or arbitrary strings.
    const visit=(obj,prefix='',depth=0)=>{
      if(!obj||depth>4||Array.isArray(obj)||typeof obj!=='object')return;
      const fields=[];
      for(const [k,v] of Object.entries(obj).slice(0,360)){
        if(!/^[\w.-]{1,70}$/.test(k))continue;
        if(typeof v==='number'||typeof v==='boolean')fields.push(k+'='+v);
        else if(typeof v==='object')visit(v,prefix+k+'.',depth+1);
      }
      for(let i=0;i<fields.length;i+=8)docs.push({model:m.id,path:prefix||m.name,title:prefix+'config',
        text:fields.slice(i,i+8).join('；'),route:home,kind:'config'});
    };
    if(!m.fromData)visit(m.config);
  }
  const seen=new Set();
  for(const [view,label] of Object.entries(m.views)){
    const layered=m.layerViews.includes(view);
    for(const i of layersFor(m,view,requested)){
      const cat=m.catalog(i,0,0,view),graph=m.makeGraph(view,i,false);
      for(const {id} of graph.nodes){
        const d=id&&cat[id];if(!d)continue;
        const title=clean(d.title,70),path=clean(label,56),layer=layered?clean(m.label(i),32):'';
        const mode=layered?clean(m.layers[i]?.mode,26):'';
        const text=clean([clean(d.en,70),clean(d.desc,300),textPairs(d.rows,8),clean(d.note,140)].filter(Boolean).join('；'),660);
        const identity=[view,id,title,text,mode,requested.length?layer:''].join('|');
        if(seen.has(identity))continue;
        seen.add(identity);
        const equation=clean(d.eqs?.flat().join(' '),330);
        const io=clean([textPairs(d.ins,4),textPairs(d.outs,4),d.w?.slice(0,4).map(w=>[w.key,w.dtype,w.shape].join(' ')).join(' ')].join(' '),330);
        const code=clean(d.snips?.[0]?.code,350);
        const extra=[mode,equation,io,code].join(' ');
        docs.push({model:m.id,title,path,view,op:id,open:d.open,inputs:ports(d.ins),outputs:ports(d.outs),layer,mode,text,extra,equation,io,code,kind:'module',
          route:route(m,view,id,layered?i:undefined)});
      }
    }
  }
  return docs;
}

// Keep the user's own vocabulary as an independent retrieval path. An agent
// expansion can be plausible yet point to a completely different subgraph.
function anchors(q,m,find,docs){
  const names=new Set(tokens([m.name,m.series,m.id].join(' ')));
  const terms=new Set(tokens(q).filter(t=>t.length>1&&!names.has(t)&&!/^\d/.test(t)));
  if(!terms.size)return [];
  const literal=find([...terms].join(' '),'',d=>d.kind==='module'&&tokens(d.title).some(t=>terms.has(t)));
  if(!literal.length)return [];
  const exact=diverse(literal,2);
  const seed=exact[0];
  const parent=d=>d.open===seed.view;
  const child=d=>seed.open===d.view;
  const sibling=d=>d.view===seed.view;
  const neighbor=find(seed.title,seed.text,d=>d.kind==='module'&&(sibling(d)||child(d)||parent(d)));
  // Follow the graph's own drill-down edges. Only reserve a few slots so that
  // multi-part alternatives, configuration and semantic matches can still surface.
  const related=[];
  for(const edge of [child,parent,sibling]){
    const hit=neighbor.find(({doc})=>edge(doc)&&!exact.some(x=>x.title===doc.title||x.view===doc.view&&x.open&&x.open===doc.open));
    if(hit)related.push(hit.doc);
  }
  // A producer can have a different name from the operation the user asked
  // about. Join typed ports in the same view, then follow its detailed view.
  const producer=(view,layer)=>docs.find(d=>d.view===view&&d!==seed&&(!layer||!d.layer||d.layer===layer)&&
    d.outputs.some(p=>seed.inputs.includes(p)));
  const upstream=seed.inputs.length&&producer(seed.view,seed.layer);
  const flow=upstream?[upstream]:[];
  if(upstream?.open){
    const output=producer(upstream.open,upstream.layer);
    if(output)flow.push(output);
  }
  const next=neighbor.filter(r=>!exact.some(x=>x.title===r.doc.title)).map(r=>r.doc);
  return diverse([],4+flow.length,[...exact,...flow,...related,...next]);
}
function paperRecords(ids){
  if(!Array.isArray(ids))return [];
  return library.filter(p=>ids.includes(p.id)).map(p=>({...p,url:'https://arxiv.org/abs/'+p.id}));
}
const papers=library.map(p=>({title:p.title,text:p.firstAuthor+' '+p.id,id:p.id}));
const librarySearch=hybridIndex(papers);
const canonicalLayer=s=>typeof s==='number'||/^\d+$/.test(s)?'l'+s:key(s);
function summarize(doc,fields){
  const row={title:doc.title,path:doc.path,layer:doc.layer||undefined,mode:doc.mode||undefined,text:doc.text};
  for(const field of fields)if(['equation','io','code'].includes(field)&&doc[field])row[field]=doc[field];
  return row;
}
function diverse(ranked,n,pinned=[],exact=false){
  const result=[],seen=new Set();
  for(const d of [...pinned,...ranked.map(r=>r.doc)]){
    const id=d.kind==='module'?[d.title,exact?d.layer:''].join('|'):d.kind;
    if(seen.has(id)||result.length>=n)continue;
    seen.add(id);result.push(d);
  }
  return result;
}

export function createRetriever(list){
  const cache=new Map(),outlines=new Map();
  function outline(m){
    if(outlines.has(m.id))return outlines.get(m.id);
    const result=[];
    for(const [view,path] of Object.entries(m.views)){
      const i=m.defaultLayer;
      try{
        const cat=m.catalog(i,0,0,view);
        for(const {id} of m.makeGraph(view,i,false).nodes){
          const d=cat[id];
          if(d?.title)result.push({label:clean(path+' / '+d.title,64),terms:distinct(tokens(d.title+' '+(d.en||'')))});
        }
      }catch{/* A view may only be available at a different layer. */}
    }
    outlines.set(m.id,result);
    return result;
  }
  const visible=loc=>list.filter(m=>!m.fromData||m.id===loc.id||m.atlasPublic===true);
  function directory(loc,q=''){
    const terms=new Set(tokens(q).filter(t=>t.length>1&&!/^\d/.test(t)));
    return visible(loc).map(m=>{
      const item={id:m.id,name:m.name,series:m.series};
      if(!terms.size)return item;
      const hints=outline(m).map(r=>({label:r.label,score:r.terms.filter(t=>terms.has(t)).length/Math.sqrt(r.terms.length||1)}))
        .filter(r=>r.score>0).sort((a,b)=>b.score-a.score).slice(0,2);
      if(hints.length)item.matches=hints.map(r=>r.label);
      return item;
    });
  }
  function select(loc,plan){
    const choices=visible(loc),byName=new Map();
    for(const m of choices)for(const s of [m.id,m.name])byName.set(key(s),m);
    const wanted=new Map();
    for(const item of Array.isArray(plan.targets)?plan.targets:[]){
      const m=byName.get(key(item?.id));
      if(!m)continue;
      const prev=wanted.get(m);
      const layers=Array.isArray(item.layers)?item.layers.filter(x=>typeof x==='string'||Number.isInteger(x)).map(canonicalLayer):[];
      wanted.set(m,{query:clean([prev?.query,item.query].filter(Boolean).join(' '),160),
        layers:distinct([...(prev?.layers||[]),...layers]).slice(0,6)});
    }
    if(plan.scope==='current'||plan.page){
      const m=byName.get(key(loc.id));
      if(m&&!wanted.has(m))wanted.set(m,{query:'',layers:[]});
    }
    if(plan.scope==='all'||!wanted.size&&plan.scope!=='general')for(const m of choices){
      if(!wanted.has(m))wanted.set(m,{query:'',layers:[]});
    }
    return wanted;
  }
  async function search(loc,q,plan,signal){
    const wanted=select(loc,plan);
    const fields=Array.isArray(plan.fields)?plan.fields:[];
    const query=clean(plan.query,180)||q;
    const meaning=clean(plan.meaning,290);
    const groups=[];
    const includeHere=!!plan.page||plan.scope==='current';
    const referenceIds=new Set();
    for(const text of Array.isArray(plan.papers)?plan.papers.slice(0,6):[]){
      if(typeof text!=='string')continue;
      const hits=librarySearch(text);
      for(const {doc} of hits){
        if(key(text)===key(doc.title)||text===doc.id||key(text).startsWith(key(doc.title))&&key(doc.title).length>=7){
          referenceIds.add(doc.id);break;
        }
      }
    }
    const primary=paperRecords([...referenceIds]).map((paper,i)=>({...paper,source:'S'+(i+1)}));
    let lastYield=performance.now();
    for(const [m,target] of wanted){
      signal?.throwIfAborted();
      let set=target.layers.length?null:cache.get(m.id);
      try{
        if(!set){
          const docs=graphDocs(m,target.layers);
          set={docs,find:hybridIndex(docs)};
          if(!target.layers.length)cache.set(m.id,set);
        }
      }catch{
        groups.push({m,docs:[],score:0,missing:true});continue;
      }
      const {docs,find}=set;
      const base=target.query||query;
      const ranked=find(base,meaning+' '+query+' '+q.slice(0,220));
      const pinned=[];
      if(includeHere&&m.id===loc.id){
        const current=docs.find(d=>d.view===loc.view&&d.title===loc.topic&&(!loc.slot||d.layer===loc.slot));
        if(current)pinned.push(current);
      }
      for(const layer of target.layers){
        const hit=ranked.find(({doc})=>key(doc.layer)===layer||key(doc.layer?.split(' ')[0])===layer);
        if(hit)pinned.push(hit.doc);
      }
      const overview=docs.find(d=>d.kind==='overview');
      const direct=anchors(q,m,find,docs);
      if(direct.length)pinned.push(direct[0]);
      if(fields.includes('overview')&&overview)pinned.push(overview);
      if(ranked.length)pinned.push(ranked[0].doc);
      pinned.push(...direct.slice(1));
      // One hit from each independent semantic expansion before taking neighbors.
      for(const t of Array.isArray(plan.aspects)?plan.aspects.slice(0,3):[]){
        const hit=find(clean(t,80),'')[0];
        if(hit&&hit.lexical>0)pinned.push(hit.doc);
      }
      const rows=diverse(ranked,8,pinned,!!target.layers.length);
      if(!rows.length&&overview)rows.push(overview);
      const strength=ranked[0];
      groups.push({m,docs:rows,score:strength?Math.log1p(strength.lexical)+2*strength.semantic:0,missing:!strength});
      if(performance.now()-lastYield>20){await pause();lastYield=performance.now()}
    }
    let picked=groups;
    if(plan.scope==='search'&&!plan.targets?.length){
      const ranked=groups.sort((a,b)=>b.score-a.score);
      picked=ranked.filter(g=>g.score>0&&g.score>=ranked[0].score*.63).slice(0,5);
    }
    const state={ids:picked.map(x=>x.m.id),focus:query,papers:primary.map(p=>p.id),paperSources:primary.map(p=>p.source)};
    const refs=[],sources=new Map();
    function collect(budget){
      refs.length=0;sources.clear();
      for(const p of primary){
        const card={source:p.source,title:p.title,text:[p.firstAuthor,p.preprintYear,p.id].join(' ')};
        sources.set(p.source,{card});
      }
      const data={scope:plan.scope,query,models:[],primaryPapers:primary.length?primary:undefined};
      const remaining=()=>budget-size(data);
      const handles=new Map();
      for(const {m,missing} of picked){
        const entry={model:clean(m.name,70),id:m.id,modules:[]};
        if(!wanted.get(m)?.layers?.length)entry.layers='代表性示例';
        if(missing)entry.gap='未检索到直接证据';
        if(size(entry)+40>remaining()){data.partial=true;break}
        data.models.push(entry);handles.set(m,entry);
      }
      // Round robin across targets. Absolute IDs are stable for the audit and citations.
      for(let round=0;round<8;round++)for(const {m,docs} of picked){
        const entry=handles.get(m),doc=docs[round];
        if(!entry||!doc)continue;
        const id='S'+(sources.size+1);
        const limit=round===0?Math.floor((remaining()-25)/Math.max(1,handles.size-refs.length)):remaining()-25;
        const card={source:id,...summarize(doc,fields)};
        if(size(card)>limit-5){
          for(const f of ['code','io','equation','mode','path']){
            if(size(card)<=limit-5)break;
            delete card[f];
          }
          if(size(card)>limit-5)card.text=clean(card.text,Math.max(0,limit-size({...card,text:''})-10));
        }
        if(!card.text||size(card)>limit-3){data.partial=true;continue}
        entry.modules.push(card);
        const ref={id,route:doc.route,title:[m.name,doc.layer,doc.title].filter(Boolean).join(' · ')};
        if(!m.fromData){
          const origin=m.links?.find(([,url])=>typeof url==='string'&&/\/config\.json(?:$|[?#])/.test(url));
          if(origin)ref.config=origin[1];
        }
        refs.push(ref);sources.set(id,{card,ref,model:m.id});
      }
      return data;
    }
    return {collect,includeHere,state,refs,sources};
  }
  return {directory,search,papersFor:paperRecords};
}
