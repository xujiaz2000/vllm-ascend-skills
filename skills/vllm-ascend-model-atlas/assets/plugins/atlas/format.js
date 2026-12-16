// Inline text only. No HTML interpretation, remote images, or links from model output.
export const escapeText=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const tokens=/\x60{3}([^\n\x60]*)\n([\s\S]*?)\x60{3}|\x60([^\n\x60]+)\x60|\$\$([\s\S]*?)\$\$|\\\[([\s\S]*?)\\\]|\\\((.*?)\\\)|\$([^$\n]+?)\$|\*\*([^\n]+?)\*\*/g;
function math(tex,display){
  if(window.katex&&tex.length<=1300){
    try{return '<span class="'+(display?'at-display':'at-inline')+'">'+window.katex.renderToString(tex,{displayMode:display,trust:false,strict:'ignore',maxSize:8,maxExpand:220,throwOnError:true})+'</span>'}catch{}
  }
  return '<code>'+escapeText(tex)+'</code>';
}
function inlineText(answer){
  let html='',end=0;
  function plain(text){
    return escapeText(text).replace(/^#{1,5}\s+(.+)$/gm,'<b>$1</b>').replace(/^\s*[-*]\s+/gm,'• ').replaceAll('\n','<br>');
  }
  for(const match of String(answer).matchAll(tokens)){
    html+=plain(answer.slice(end,match.index));
    const [,lang,block,code,display,brackets,parens,inline,strong]=match;
    if(block!==undefined)html+='<pre><code>'+escapeText(block.trimEnd())+'</code></pre>';
    else if(code!==undefined)html+='<code>'+escapeText(code)+'</code>';
    else if(strong!==undefined)html+='<strong>'+escapeText(strong)+'</strong>';
    else html+=math(display??brackets??parens??inline,display!==undefined||brackets!==undefined);
    end=match.index+match[0].length;
  }
  return html+plain(answer.slice(end));
}

// Recognize simple pipe tables outside fenced code. Each cell uses the same
// escaped text/KaTeX rendering path as prose. Keep unsupported syntax intact.
function cells(line){
  const s=line?.trim();
  if(!s?.startsWith('|')||!s.endsWith('|'))return [];
  return s.slice(1,-1).split(/(?<!\\)\|/).map(x=>x.trim().replaceAll('\\|','|'));
}
export function format(answer){
  const lines=String(answer).split('\n');
  let html='',start=0,fenced=false;
  for(let i=0;i<lines.length-2;i++){
    if(/^\s*\x60{3}/.test(lines[i])){fenced=!fenced;continue}
    if(fenced)continue;
    const head=cells(lines[i]);
    if(head.length<2||head.length>10)continue;
    const rule=cells(lines[i+1]);
    if(rule.length!==head.length||!rule.every(v=>/^:?-{2,}:?$/.test(v)))continue;
    const rows=[];
    let j=i+2;
    while(j<lines.length){
      const row=cells(lines[j]);
      if(row.length!==head.length)break;
      rows.push(row);j++;
    }
    if(!rows.length)continue;
    const render=(row,tag)=>'<tr>'+row.map(value=>'<'+tag+'>'+inlineText(value)+'</'+tag+'>').join('')+'</tr>';
    html+=inlineText(lines.slice(start,i).join('\n'))+
      '<div class="at-table" role="region" aria-label="回答表格" tabindex="0"><table><thead>'+
      render(head,'th')+'</thead><tbody>'+rows.map(row=>render(row,'td')).join('')+'</tbody></table></div>';
    start=j;i=j-1;
  }
  return html+inlineText(lines.slice(start).join('\n'));
}

const shapes={
  spark:'<path fill="currentColor" stroke="none" d="M10.1 3.4c.2-.9 1.5-.9 1.7 0 1.2 5.6 2.8 7.2 8.3 8.5.9.2.9 1.4 0 1.6-5.5 1.3-7.1 2.9-8.3 8.5-.2.9-1.5.9-1.7 0-1.3-5.6-2.9-7.2-8.4-8.5-.9-.2-.9-1.4 0-1.6 5.5-1.3 7.1-2.9 8.4-8.5Z"/><path d="M19 1v6m-3-3h6"/>',
  x:'<path d="M6 6l12 12M6 18 18 6"/>',
  menu:'<circle cx="5" cy="12" r="1.25"/><circle cx="12" cy="12" r="1.25"/><circle cx="19" cy="12" r="1.25"/>',
  book:'<path d="M12 6c-3-2-6-2-10-1v14q5-2 10 1 5-3 10-1V5q-5-2-10 1Zm0 0v14"/>',
  lock:'<rect x="5" y="10" width="14" height="11" rx="3"/><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 5v2"/>',
  check:'<path d="m4 12 5 5L20 6"/>',
  tick:'<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
  node:'<rect x="8" y="2" width="8" height="6" rx="2"/><rect x="2" y="16" width="7" height="6" rx="2"/><rect x="15" y="16" width="7" height="6" rx="2"/><path d="M5.5 16v-4h13v4M12 8v4"/>',
  send:'<path d="M21 3 3 10.2l7.3 3.4 3.5 7.4L21 3Zm0 0L10.3 13.6"/>',
  copy:'<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M15 6V5q0-2-2-2H5Q3 3 3 5v8q0 2 2 2h1"/>',
  retry:'<path d="M3 5v6h6M3 11a9 9 0 1 1 2 8"/>',
  stop:'<rect fill="currentColor" x="6" y="6" width="12" height="12" rx="2"/>',
  idea:'<path d="M9 18h6m-5 3h4M9 15c0-2-4-2.5-4-7a7 7 0 0 1 14 0c0 4.5-4 5-4 7"/>',
  globe:'<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/>',
  depth:'<path d="m2 8 10-5 10 5-10 5L2 8Zm0 5 10 5 10-5M2 17l10 5 10-5"/>',
  erase:'<path d="M4 6h16m-13 0 1 15h8l1-15M10 3h4m-4 7v7m4-7v7"/>',
  bubble:'<path d="M21 11a9 9 0 0 1-12 8l-6 2 1.9-5A9 9 0 1 1 21 11ZM8 10h8m-8 4h5"/>'
};
export const icon=(name,size=18)=>'<svg aria-hidden="true" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none">'+shapes[name]+'</svg>';
