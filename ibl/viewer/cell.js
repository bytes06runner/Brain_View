'use strict';
const byId=id=>document.getElementById(id);
const canvas=byId('cell'), context=canvas.getContext('2d');
const colors={input:'#66d5ca',output:'#ffac70'};
function limits(points){return [0,1,2].map(axis=>[Math.min(...points.map(v=>v[axis])),Math.max(...points.map(v=>v[axis]))])}
const singleBounds=limits(CELL.vertices),pairBounds=limits([...CELL.vertices,...CELL.partner.vertices]);
let bounds=pairBounds,midpoint=bounds.map(([a,b])=>(a+b)/2);
let origin=midpoint, yaw=.45, pitch=.12, zoom=1, selected=null, visible=[], points=[], drag=null;
function project(point){
    const [x,y,z]=point.map((v,i)=>v-origin[i]);
    const u=x*Math.cos(yaw)+z*Math.sin(yaw),v=z*Math.cos(yaw)-x*Math.sin(yaw);
    return [u,y*Math.cos(pitch)-v*Math.sin(pitch),v*Math.cos(pitch)+y*Math.sin(pitch)];
}
function draw(){
    const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(devicePixelRatio,2);
    canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);context.scale(d,d);
    const span=Math.max(...bounds.map(([a,b])=>b-a));
    const scale=Math.min(w*.79,h*.77)/span*zoom;
    const pixel=p=>{const [x,y,z]=project(p);return [w*.5+x*scale,h*.49+y*scale,z]};
    if(byId('pair').checked){
        const partner=CELL.partner.vertices.map(pixel);
        context.lineWidth=.85;context.strokeStyle='#b385ae';context.beginPath();
        for(const [a,b] of CELL.partner.edges){context.moveTo(partner[a][0],partner[a][1]);context.lineTo(partner[b][0],partner[b][1])}
        context.stroke();
    }
    const vertices=CELL.vertices.map(pixel);
    context.lineCap='round'; context.strokeStyle='#c7d7c7';
    context.lineWidth=Math.max(.85,Math.min(2,zoom));
    context.beginPath();
    for(const [a,b] of CELL.edges){context.moveTo(...vertices[a].slice(0,2));context.lineTo(...vertices[b].slice(0,2))}
    context.stroke();
    points=visible.map(i=>({i,p:pixel(CELL.contacts[i][3])})).sort((a,b)=>a.p[2]-b.p[2]);
    for(const {i,p} of points){
        context.fillStyle=colors[CELL.contacts[i][1]];
        context.globalAlpha=.68;context.beginPath();context.arc(p[0],p[1],(byId('pair').checked?3.6:Math.min(3,.95+.28*zoom)),0,2*Math.PI);context.fill();
    }
    context.globalAlpha=1;
    const soma=pixel(CELL.soma);context.fillStyle='#faf4d2';context.beginPath();context.arc(soma[0],soma[1],4,0,2*Math.PI);context.fill();
    context.font='12px system-ui';context.fillText('Soma',soma[0]+8,soma[1]-5);
    if(selected!==null){
        const [x,y]=pixel(CELL.contacts[selected][3]);
        context.strokeStyle='#fff4b6';context.lineWidth=1.5;context.beginPath();context.arc(x,y,7,0,2*Math.PI);context.stroke();
    }
    const target=w*.13/scale/1000,unit=10**Math.floor(Math.log10(target));
    const size=([5,2,1].find(k=>k*unit<=target)||1)*unit;
    context.strokeStyle='#d5e1da';context.lineWidth=2;context.beginPath();context.moveTo(23,h-63);context.lineTo(23+size*1000*scale,h-63);context.stroke();
    context.fillStyle='#d5e1da';context.fillText(size+' µm',23,h-70);
}
function inspect(i){
    selected=i;byId('contact').value=i===null?'':String(i);
    const list=byId('contactInfo');list.replaceChildren();
    byId('focus').disabled=i===null;
    if(i!==null){
        const [id,kind,partner,coord]=CELL.contacts[i];
        for(const [k,v] of [['Synapse ID',id],[kind==='input'?'Presynaptic partner ID':'Postsynaptic partner ID',partner==='0'?'Unassigned':partner],['Contact center · x, y, z (µm)',coord.map(x=>(x/1000).toFixed(3)).join(', ')]]){
            const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=v;list.append(dt,dd);
        }
    }
    junction(i);draw();
}
function junction(i){
    const box=byId('junction'),note=byId('junctionNote');box.hidden=i===null;
    if(i===null){note.textContent='';return}
    const row=CELL.contacts[i],center=row[3],pre=row[4],post=row[5];
    // Project onto the plane of the three annotation points, preserving all pairwise distances.
    const diff=(a,b)=>a.map((v,j)=>v-b[j]),dot=(a,b)=>a.reduce((n,v,j)=>n+v*b[j],0);
    const side=diff(post,pre),length=Math.hypot(...side),axis=length?side.map(v=>v/length):[1,0,0];
    const offset=diff(center,pre),along=dot(offset,axis),perp=Math.sqrt(Math.max(0,dot(offset,offset)-along*along));
    const pts=[[0,0,'Pre','#66d5ca'],[along,perp,'Center','#fbe1ac'],[length,0,'Post','#ffac70']];
    const w=box.clientWidth,h=box.clientHeight,d=Math.min(devicePixelRatio,2);
    box.width=w*d;box.height=h*d;const g=box.getContext('2d');g.scale(d,d);
    const left=Math.min(0,along),right=Math.max(length,along),s=Math.min((w-62)/(right-left||1),(h-44)/(perp||1));
    for(const [u,v,label,color] of pts){const x=30+(u-left)*s,y=h-21-v*s;
        g.beginPath();g.fillStyle=color;g.arc(x,y,3.5,0,2*Math.PI);g.fill();g.font='11px system-ui';g.textAlign='center';
        g.fillText(label,x,y+(label==='Center'?-7:14));
    }
    note.textContent='Annotated points · pre-to-post distance '+Math.round(length)+' nm. Distances are between annotation points, not a measurement of cleft width.';
}
function layers(){
    const pair=byId('pair').checked;
    const rows=CELL.contacts.filter(r=>!pair||r[2]===CELL.partner.cell);
    for(const [kind,key] of [['input','inCount'],['output','outCount']]){
        byId(key).textContent=rows.filter(r=>r[1]===kind).length.toLocaleString()+(kind==='input'?' inputs to focal cell':' outputs from focal cell');
    }
    byId('partnerInfo').textContent=pair?'Mauve branches · partner '+CELL.partner.cell+' · '+CELL.partner.shared.length+' synapses matched in both source files.':'Showing the focal cell and its contacts with all partners.';
    visible=CELL.contacts.map((_,i)=>i).filter(i=>(!pair||CELL.contacts[i][2]===CELL.partner.cell)&&byId(CELL.contacts[i][1]).checked);
    const select=byId('contact');
    select.replaceChildren(new Option(visible.length?'Choose a synapse':'Both contact layers are hidden',''),...visible.map(i=>new Option(CELL.contacts[i][1]+' · '+CELL.contacts[i][0],i)));
    inspect(visible.includes(selected)?selected:null);
}
function fit(){bounds=byId('pair').checked?pairBounds:singleBounds;midpoint=bounds.map(([a,b])=>(a+b)/2);origin=midpoint;yaw=.45;pitch=.12;zoom=1;draw()}
function magnify(f){zoom=Math.min(16,Math.max(.6,zoom*f));draw()}
byId('identity').textContent='Root '+CELL.cell;
byId('counts').textContent=CELL.vertices.length.toLocaleString()+' skeleton points · '+CELL.edges.length.toLocaleString()+' traced segments';
for(const [kind,k] of [['input','inCount'],['output','outCount']]){
    const n=CELL.contacts.filter(row=>row[1]===kind).length;byId(k).textContent=n.toLocaleString()+' '+kind+'s';byId(kind).onchange=layers;
}
byId('contact').onchange=e=>inspect(e.target.value===''?null:Number(e.target.value));
byId('focus').onclick=()=>{if(selected!==null){origin=CELL.contacts[selected][3];zoom=Math.max(zoom,5);draw()}};
byId('pair').onchange=()=>{layers();fit();inspect(visible[0]??null)};byId('reset').onclick=fit;byId('plus').onclick=()=>magnify(1.4);byId('minus').onclick=()=>magnify(1/1.4);
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,a:yaw,b:pitch,moved:false}};
canvas.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.hypot(dx,dy)>3)drag.moved=true;
    if(drag.moved){yaw=drag.a+dx*.009;pitch=drag.b+dy*.009;draw()}};
canvas.onpointerup=e=>{if(drag&&!drag.moved){const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
    let hit=null,dist=13;for(const {i,p} of points){const d=Math.hypot(p[0]-x,p[1]-y);if(d<=dist){dist=d;hit=i}}if(hit!==null)inspect(hit)}drag=null};
canvas.onpointercancel=()=>{drag=null};
canvas.onkeydown=e=>{if(!e.key.startsWith('Arrow'))return;e.preventDefault();yaw+=({'ArrowRight':.15,'ArrowLeft':-.15}[e.key]||0);pitch+=({'ArrowUp':-.15,'ArrowDown':.15}[e.key]||0);draw()};
layers();inspect(visible[0]??null);new ResizeObserver(()=>{draw();junction(selected)}).observe(canvas);byId('error').hidden=true;
