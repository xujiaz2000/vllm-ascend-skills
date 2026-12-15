"use strict";
const paths = {
  report:'<path d="M5 3h10l4 4v14H5z M14 3v5h5M8 12h8m-8 4h6"/>',
  code:'<path d="m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16"/>',
  github:'<path fill="currentColor" stroke="none" d="M12 .8a11.5 11.5 0 0 0-3.6 22.4c.58.1.78-.25.78-.56v-2.2c-3.2.7-3.87-1.36-3.87-1.36-.52-1.32-1.28-1.67-1.28-1.67-1.04-.71.08-.7.08-.7 1.15.08 1.76 1.18 1.76 1.18 1.03 1.75 2.69 1.25 3.35.96.1-.74.4-1.25.73-1.54-2.55-.29-5.23-1.28-5.23-5.68 0-1.25.45-2.28 1.18-3.08-.12-.29-.51-1.46.11-3.04 0 0 .97-.31 3.17 1.18a10.96 10.96 0 0 1 5.77 0c2.2-1.49 3.16-1.18 3.16-1.18.63 1.58.24 2.75.12 3.04.74.8 1.18 1.83 1.18 3.08 0 4.41-2.69 5.38-5.25 5.67.42.36.78 1.06.78 2.14v3.2c0 .31.21.67.79.56A11.5 11.5 0 0 0 12 .8"/>',
  help:'<circle cx="12" cy="12" r="9"/><path d="M9.3 9a2.8 2.8 0 1 1 4.2 2.43c-1.1.6-1.5 1.07-1.5 2.1m0 3.03v.1"/>',
  moon:'<path d="M21 13A9 9 0 0 1 11 3a9 9 0 1 0 10 10z"/>',
  sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4 19 5"/>',
  search:'<circle cx="10.5" cy="10.5" r="6.8"/><path d="m16 16 5 5"/>',
  layers:'<path d="m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5"/>',
  graph:'<rect x="8.5" y="2" width="7" height="6" rx="1.4"/><rect x="2" y="16" width="7" height="6" rx="1.4"/><rect x="15" y="16" width="7" height="6" rx="1.4"/><path d="M12 8v4m-6.5 4v-4h13v4"/>',
  grid:'<rect x="3" y="3" width="7" height="7" rx="1.3"/><rect x="14" y="3" width="7" height="7" rx="1.3"/><rect x="3" y="14" width="7" height="7" rx="1.3"/><rect x="14" y="14" width="7" height="7" rx="1.3"/>',
  square:'<rect x="3" y="3" width="18" height="18" rx="4"/><path d="M8 9h8m-8 5h5"/>',
  input:'<rect x="3" y="5" width="18" height="14" rx="3"/><path d="M7 9h2m3 0h5M7 14h10"/>',
  output:'<path d="M4 4h16v16H4zM8 9l3 3-3 3m5 0h3"/>',
  token:'<path d="M4 7V4h16v3m-8-3v16m-4 0h8"/>',
  vision:'<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.6"/><path d="m3 17 4-4 4 4 5-6 5 5"/>',
  cube:'<path d="M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5m-9 5v10"/>',
  chip:'<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m14 0h3M2 15h3m14 0h3M9 9h6v6H9z"/>',
  cache:'<ellipse cx="12" cy="6" rx="8" ry="3.2"/><path d="M4 6v12a8 3.2 0 0 0 16 0V6M4 12a8 3.2 0 0 0 16 0"/>',
  bolt:'<path d="M13.5 2 4 14h7l-.5 8L20 10h-7z"/>',
  wave:'<path d="M2 12h4l3-8 5 16 3-8h5"/>',
  table:'<rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M3 10h18M3 15h18M9 10v10m6-10v10"/>',
  book:'<path d="M12 6c-2-2-6-2-10-1v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-4-1-8-1-10 1v14"/>',
  settings:'<path d="M3 7h3m4 0h11M3 17h11m4 0h3"/><circle cx="8" cy="7" r="2.25"/><circle cx="16" cy="17" r="2.25"/>',
  panel:'<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/>',
  rightpanel:'<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M15 4v16"/>',
  right:'<path d="m9 6 6 6-6 6"/>', left:'<path d="m15 6-6 6 6 6"/>',down:'<path d="m6 9 6 6 6-6"/>',
  play:'<path fill="currentColor" d="M6 4.9a1 1 0 0 1 1.5-1l12 7.2a1 1 0 0 1 0 1.8l-12 7.2a1 1 0 0 1-1.5-1z"/>',
  pause:'<path stroke-width="4" d="M8 5v14m8-14v14"/>',
  close:'<path d="m6 6 12 12M6 18 18 6"/>',
  plus:'<path d="M4 12h16M12 4v16"/>',minus:'<path d="M4 12h16"/>',
  fit:'<path d="M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5"/><rect x="8" y="9" width="8" height="6" rx="1"/>',
  focus:'<path d="M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5"/>',
  shrink:'<path d="M8 4v5H3m18 0h-5V4M3 15h5v5m8 0v-5h5"/>',
  copy:'<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M15 6V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h1"/>',
  link:'<path d="M10 13a5 5 0 0 0 7 .3l3-3a5 5 0 0 0-7-7l-1.7 1.8M14 11a5 5 0 0 0-7-.3l-3 3a5 5 0 0 0 7 7l1.7-1.8"/>',
  dot:'<circle cx="12" cy="12" r="4" fill="currentColor" stroke="none"/>',
  sliders:'<path d="M4 18V8m8 10V4m8 14v-6"/>',
  spark:'<path d="m12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5z"/>',
  pin:'<path d="m14 3 7 7-3 1-4 4v4l-9-9h4l4-4zM9 15l-6 6"/>',
  info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.2"/>',
  expand:'<rect x="3" y="3" width="18" height="18" rx="4"/><path d="M8 12h8m-4-4v8"/>',
  keyboard:'<rect x="2" y="5" width="20" height="14" rx="3"/><path d="M6 9h.2m3.8 0h.2m3.8 0h.2m3.8 0h.2M6 12h.2m3.8 0h.2m3.8 0h.2m3.8 0h.2M9 15h6"/>'
};
function icon(name,size=18){
  return `<svg class="icon" width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">${paths[name]||paths.cube}</svg>`
}

// Miniature isometric illustrations. A different silhouette for each stage.
function art(kind,tone,key=kind){
  let uid='art-'+key, img='';
  let edge=`stroke="currentColor" stroke-width="1.1" stroke-linejoin="round"`;
  let fill=`fill="url(#${uid})"`, bright=`fill="url(#light-${uid})"`;
  function slab(y,w=1,lid=false){
    return `<g transform="translate(32 ${y}) scale(${w})">
    <path d="M-26 0 0-13 26 0v5L0 18l-26-13Z" ${fill} ${edge}/>
    <path d="M0 13 26 0v5L0 18Z" fill="#0c132e" opacity=".4"/>
    <path d="M-26 0 0-13 26 0 0 13Z" ${lid?bright:fill} ${edge}/>
    <path d="m-26 0 26 13 26-13M0 13v5" stroke="white" stroke-opacity=".65" fill="none"/>
    <path d="M-20 6l6 3m2 1 2 1" stroke="white" opacity=".9" stroke-linecap="round"/>
    </g>`;
  }
  if(kind==='encoder'||kind==='decoder'){
    img=[43,35,27,19].map((y,i)=>slab(y,1,i===3)).join('')+
    `<g transform="translate(32 19) scale(1 .5) rotate(45)" stroke="white" stroke-opacity=".53" stroke-width="1" fill="none">
    <rect x="-12" y="-12" width="24" height="24" rx="1.5"/>
    ${kind==='encoder'?'<path d="M-4-12v24M4-12v24M-12-4h24M-12 4h24"/>':'<rect x="-7" y="-7" width="14" height="14" rx="1.5" fill="white" fill-opacity=".4"/>'}</g>`;
  } else if(kind==='loop'){
    img=slab(39,.74)+slab(32,.74)+slab(25,.74,true)+
      `<g stroke-linecap="round" stroke-linejoin="round">
      <path d="M6 32a26 26 0 0 1 46-16m6 16a26 26 0 0 1-46 16" stroke="currentColor" stroke-width="3.6" fill="none"/>
      <path d="M41 17l12 1-1-12M23 47l-12-1 1 12" fill="currentColor" stroke="currentColor" stroke-width="2"/>
      <path d="M6 33a26 26 0 0 1 37-24m15 23a26 26 0 0 1-37 24" stroke="white" stroke-opacity=".83" stroke-width="1.1" fill="none"/>
      </g>`;
  } else if(kind==='text'){
    img=`<g ${edge}><path d="M13 9h27L53 22v33H13z" ${fill}/><path d="M9 5h27L49 18v33H9z" ${bright}/><path d="M36 5v13h13" fill="#fff" fill-opacity=".36"/><path d="M17 17h10m-10 8h24m-24 7h24m-24 7h15" stroke="white" stroke-width="2.6" stroke-linecap="round" opacity=".92"/></g>`;
  } else if(kind==='vision'){
    img=`<g ${edge}><rect x="10" y="6" width="49" height="41" rx="5" ${fill}/><rect x="4" y="13" width="49" height="41" rx="5" ${bright}/><circle cx="18" cy="25" r="4.4" fill="white" stroke="none"/><path d="m8 46 11-10 5 4 13-16 12 16v9H8Z" fill="#fff" fill-opacity=".83" stroke="none"/></g>`;
  } else if(kind==='fuse'){
    img=slab(39)+slab(30)+[0,1,2].map((i)=>`<g transform="translate(${i*12+7} ${i*6+15}) skewY(26)" ${edge}><rect width="25" height="10" y="-10" ${bright} transform="skewY(-45) scale(.72 1) translate(0 4)"/></g>`).join('');
  } else if(kind==='out'){
    img=slab(41,.94)+[19,31,43].map((x,i)=>`<g transform="translate(${x} ${34+i*1.4})" ${edge}><path d="m-5 0 5 2.5L5 0v-${14+9*i}l-5-2.5-5 2.5Z" ${fill}/><path d="M0 2.5V-${11.5+9*i}" stroke="white" opacity=".65"/><path d="m-5 -${14+9*i} 5-2.5 5 2.5-5 2.5Z" ${bright}/></g>`).join('');
  } else {
    img=`<path d="m36 4-27 33h17l-4 23 32-37H35Z" ${fill} ${edge}/><path d="m36 4-27 33h17l-4 23 25-34H30Z" ${bright}/><path d="M36 4 9 37h17" stroke="white" fill="none" stroke-width="1.4"/>`;
  }
  return `<svg class="art ${tone}" viewBox="0 0 64 64" aria-hidden="true"><defs>
  <linearGradient id="${uid}" x2=".94" y2=".35"><stop stop-color="currentColor"/><stop offset="1" stop-color="currentColor" stop-opacity=".23"/></linearGradient>
  <linearGradient id="light-${uid}" x2=".58" y2="1"><stop stop-color="white" stop-opacity=".96"/><stop offset=".52" stop-color="currentColor" stop-opacity=".94"/><stop offset="1" stop-color="currentColor" stop-opacity=".48"/></linearGradient></defs>${img}</svg>`
}
