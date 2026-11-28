'use strict';
const $=id=>document.getElementById(id);
const options=(el,labels)=>el.replaceChildren(...labels.map((s,i)=>new Option(s,i)));
const unpack=(s,T)=>new T(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
let S, waves, trials, unit, ti, sites, projected, frame=0, last=0, yaw=.88,pitch=.57,zoom=1;
const brain=$('brain'), base=document.createElement('canvas');
function surface(canvas){
    const r=canvas.getBoundingClientRect(), d=Math.min(devicePixelRatio,2);
    canvas.width=Math.round(r.width*d); canvas.height=Math.round(r.height*d);
    const ctx=canvas.getContext('2d');ctx.scale(d,d);
    return [ctx,r.width,r.height];
}
function geometry(){
    const [ctx,w,h]=surface(brain);
    const scale=Math.min(w/16,h/13.4)*zoom;
    const cy=Math.cos(yaw), sy=Math.sin(yaw), cp=Math.cos(pitch),sp=Math.sin(pitch);
    function project(v){
        const [x,y,z]=[v[0],v[1]+1.2,v[2]+3.5];
        const a=x*cy+y*sy,b=y*cy-x*sy;
        return [w*.49+a*scale,h*.46-(z*cp+b*sp)*scale,b*cp-z*sp];
    }
    base.width=brain.width;base.height=brain.height;
    const g=base.getContext('2d');g.scale(brain.width/w,brain.height/h);
    // Draw the translucent CCF outer surface first, then depth-sort visible regional faces.
    const palette={'root':[103,141,150],'cerebellum':[189,143,100],'hippocampal formation':[180,130,174],
        'visual areas':[121,170,198],'somatosensory areas':[109,173,156],'main olfactory bulb':[171,157,196]};
    const colored=$('regions').getAttribute('aria-pressed')==='true';
    const shell=[], regions=[];
    for(const mesh of ATLAS.mesh){
        const outer=mesh.name==='root';
        if(!outer&&!colored)continue;
        const verts=mesh.v.map(project), rgb=palette[mesh.name];
        for(const face of mesh.f){
            const [a,b,c]=face.map(i=>verts[i]);
            const dx=b[0]-a[0],dy=b[1]-a[1],ex=c[0]-a[0],ey=c[1]-a[1],nz=dx*ey-dy*ex;
            if(nz<=0)continue;
            const dz=(b[2]-a[2])*scale,ez=(c[2]-a[2])*scale,nx=dy*ez-dz*ey,ny=dz*ex-dx*ez;
            const norm=Math.hypot(nx,ny,nz);
            const light=.68+.37*(-nx*.4-ny*.72+nz*.56)/norm;
            const rim=16*(1-nz/norm)**2;
            const ink='rgba('+rgb.map(k=>Math.round(k*light+rim)).join(',')+','+(outer&&colored?.65:.97)+')';
            (outer?shell:regions).push({a,b,c,ink,z:a[2]+b[2]+c[2]});
        }
    }
    for(const layer of [shell,regions]){
        layer.sort((a,b)=>b.z-a.z);
        for(const {a,b,c,ink} of layer){
            g.fillStyle=ink;g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.lineTo(c[0],c[1]);g.closePath();g.fill();
        }
    }
    if(!$('areas').childElementCount){
        for(const mesh of ATLAS.mesh.filter(m=>m.name!=='root')){
            const label=document.createElement('span');label.style.setProperty('--area','rgb('+palette[mesh.name].join(',')+')');
            label.textContent=mesh.name;$('areas').append(label);
        }
    }
    $('areas').hidden=!colored;
    projected=sites.map(s=>({...s,p:project(s.xyz)}));
    const o=project([0,-1.2,-3.5]);
    for(const [v,label] of [[[1,-1.2,-3.5],'R'],[[0,-.2,-3.5],'A'],[[0,-1.2,-2.5],'D']]){
        const q=project(v),x=w-56,y=h-88,xx=x+(q[0]-o[0])/scale*22,yy=y+(q[1]-o[1])/scale*22;
        g.strokeStyle='#839f99';g.beginPath();g.moveTo(x,y);g.lineTo(xx,yy);g.stroke();g.fillStyle='#cde0d7';g.font='10px monospace';g.fillText(label,xx+2,yy);
    }
    paint();
}
function paint(){
    const ctx=brain.getContext('2d'),w=brain.clientWidth,h=brain.clientHeight;
    ctx.clearRect(0,0,w,h);ctx.drawImage(base,0,0,w,h);
    const ms=+$('seek').value,trial=trials[ti],active=new Set();
    {for(let i=0;i<trial.t.length;i++)if(trial.t[i]<=ms*1000 && trial.t[i]>(ms-35)*1000)active.add(trial.u[i]);}
    for(const s of projected){
        const [x,y]=s.p,hot=s.units.some(i=>active.has(i));ctx.fillStyle=hot?'#d9fff4':'#4fdbba';ctx.beginPath();ctx.arc(x,y,hot?3.5:2,0,7);ctx.fill();
    }
    const s=projected.find(s=>s.units.includes(unit));if(!s)return;
    const [x,y]=s.p;ctx.strokeStyle='#ffc27c';ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(x,y,8,0,7);ctx.stroke();ctx.fillStyle='#ffc27c';ctx.beginPath();ctx.arc(x,y,3,0,7);ctx.fill();
    const side=x>w*.65?-1:1,xx=x+side*33,yy=y-30;ctx.beginPath();ctx.moveTo(x+5*side,y-5);ctx.lineTo(xx,yy);ctx.lineTo(xx+side*15,yy);ctx.stroke();
    ctx.font='600 12px system-ui';ctx.textAlign=side===1?'left':'right';ctx.fillText(S.region[unit],xx+side*19,yy+3);ctx.textAlign='left';
}
function plots(){
    const [g,w,h]=surface($('wave')),wave=waves.subarray(unit*128,(unit+1)*128),lo=Math.min(...wave),hi=Math.max(...wave);
    if(S.valid[unit]){g.strokeStyle='#226e65';g.lineWidth=2;g.beginPath();wave.forEach((v,i)=>{const x=4+i*(w-8)/127,y=h-5-(v-lo)/(hi-lo||1)*(h-10);i?g.lineTo(x,y):g.moveTo(x,y)});g.stroke();}
    else g.fillText('Template unavailable',8,25);
    const [r,rw,rh]=surface($('raster'));
    trials.forEach((t,i)=>{const y=(i+.5)*rh/trials.length;if(i===ti){r.fillStyle='#f6d9ae';r.fillRect(0,y-1,rw,2)}
        r.fillStyle=i===ti?'#603a1b':'#316e66';for(let j=0;j<t.u.length;j++)if(t.u[j]===unit)r.fillRect(t.t[j]/1e6*rw,y,1,1)});
}
function inspect(){
    const coord=S.coords[unit],n=coord?sites.find(s=>s.units.includes(unit)).units.length:0;
    $('unit').value=unit;$('unitTitle').textContent=S.region[unit]+' · Unit '+unit;
    $('regionName').textContent=ATLAS.names?.[S.region[unit]] || S.region[unit];
    $('site').textContent=coord?n+' sorted unit'+(n===1?'':'s')+' at this site':'Recording position unavailable';
    $('xyz').textContent=coord?['ML','AP','DV'].map((s,i)=>s+' '+coord[i].toFixed(2)).join('   ')+' mm':'';
    $('scope').textContent=trials.length+' held-out trials · one row per trial';
    const t=trials[ti],count=t.u.reduce((n,j)=>n+(j===unit),0),pred=Number(t.p>=.5);
    $('trialTitle').textContent='Trial '+t.id;
    $('details').textContent=count+' spikes from this unit in the 1 s before movement · Mouse chose '+(t.choice?'left':'right')+' · Decoder P(left) '+t.p.toFixed(3)+' · '+(pred===t.choice?'Correct prediction':'Prediction error');
    plots();seek();
}
function stop(){cancelAnimationFrame(frame);frame=0;$('play').textContent='▶ Play'}
function seek(){const v=+$('seek').value;$('time').textContent=(v-1000)+' ms to movement';const [g,w,h]=surface($('strip')),t=trials[ti];g.fillStyle='#247660';for(let i=0;i<t.t.length;i++)if(t.u[i]===unit)g.fillRect(t.t[i]/1e6*w,3,1.5,h-6);g.fillStyle='#bd681e';g.fillRect(Math.min(w-2,v*w/1000),0,2,h);paint()}
function load(){
    stop();S=ATLAS.sessions[+$('session').value];waves=unpack(S.wave,Float32Array);
    trials=S.trials.map(r=>({...r,t:unpack(r.t,Uint32Array),u:unpack(r.u,Uint16Array)}));
    const grouped=new Map();S.coords.forEach((xyz,i)=>{if(!xyz)return;const k=xyz.join();if(!grouped.has(k))grouped.set(k,{xyz,units:[]});grouped.get(k).units.push(i)});
    sites=Array.from(grouped.values());ti=0;
    const firing=new Set(trials[0].u);
    const first=S.region.findIndex((region,i)=>S.coords[i] && !['void','root'].includes(region) && firing.has(i));
    unit=first>=0?first:(sites[0]?.units[0]??0);
    options($('unit'),S.ids.map((id,i)=>i+' · '+S.region[i]+' · '+id));options($('trial'),trials.map(r=>'Trial '+r.id));
    $('seek').value=1000;geometry();inspect();seek();
}
$('regions').onclick=()=>{const b=$('regions');b.setAttribute('aria-pressed',String(b.getAttribute('aria-pressed')!=='true'));geometry()};
options($('session'),ATLAS.sessions.map(s=>s.subject+' · '+s.ids.length+' units'));
$('session').onchange=load;$('unit').onchange=()=>{unit=+$('unit').value;inspect()};$('trial').onchange=()=>{stop();ti=+$('trial').value;inspect()};
$('seek').oninput=()=>{stop();seek()};$('play').onclick=()=>{if(frame){stop();return}if(+$('seek').value>=1000)$('seek').value=0;
    last=performance.now()-Number($('seek').value);$('play').textContent='Ⅱ Pause';function tick(now){$('seek').value=Math.min(1000,now-last);seek();if(now-last>=1000)stop();else frame=requestAnimationFrame(tick)}frame=requestAnimationFrame(tick)};
let drag=null;
brain.onpointerdown=e=>{brain.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,a:yaw,b:pitch,moved:false}};
brain.onpointermove=e=>{if(!drag)return;const x=e.clientX-drag.x,y=e.clientY-drag.y;if(Math.hypot(x,y)>3)drag.moved=true;if(drag.moved){yaw=drag.a+x*.009;pitch=Math.max(-1.45,Math.min(1.45,drag.b+y*.009));geometry()}};
brain.onpointerup=e=>{if(drag&&!drag.moved){const rect=brain.getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;
    const dist=s=>Math.hypot(s.p[0]-x,s.p[1]-y),s=projected.reduce((a,b)=>!a||dist(b)<dist(a)?b:a,null);
    if(s&&dist(s)<18){unit=s.units[(s.units.indexOf(unit)+1)%s.units.length];inspect()}}drag=null};
brain.onpointercancel=()=>{drag=null};
function scale(f){zoom=Math.min(4,Math.max(.6,zoom*f));geometry()}
$('plus').onclick=()=>scale(1.15);$('minus').onclick=()=>scale(1/1.15);
$('reset').onclick=()=>{yaw=.88;pitch=.57;zoom=1;geometry()};
brain.onkeydown=e=>{if(!['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','+','-'].includes(e.key))return;e.preventDefault();if(e.key==='+')return scale(1.15);if(e.key==='-')return scale(1/1.15);yaw+=({'ArrowLeft':-.15,'ArrowRight':.15}[e.key]||0);pitch=Math.max(-1.45,Math.min(1.45,pitch+({'ArrowUp':.15,'ArrowDown':-.15}[e.key]||0)));geometry()};
load();new ResizeObserver(()=>{geometry();plots()}).observe(brain);

$('raster').onclick=e=>{const r=$('raster').getBoundingClientRect();ti=Math.min(trials.length-1,Math.floor((e.clientY-r.top)*trials.length/r.height));$('trial').value=ti;stop();inspect()};
$('export').onclick=()=>{
    const lines=['session,unit_id,region,trial,movement_onset_s,spike_us_relative_to_movement'];
    for(const t of trials)for(let i=0;i<t.u.length;i++)if(t.u[i]===unit)lines.push([S.session,S.ids[unit],S.region[unit],t.id,t.onset,t.t[i]-1000000].join(','));
    const url=URL.createObjectURL(new Blob([lines.join('\n')+'\n'],{type:'text/csv'})),a=document.createElement('a');a.href=url;a.download=S.ids[unit]+'-spikes.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};

const findings=$('findings'), table=document.createElement('table');
const caption=table.createCaption();caption.textContent='Error-ranking AUROC on previously unused mice. Higher values rank more errors above correct predictions.';
for(const row of [['Mouse','Trials','Confidence','Task disagreement','Combined'],...(ATLAS.followup||[]).map(s=>[s.subject,s.results.confidence.trials,...['confidence','prior_opposition','augmented'].map(k=>s.results[k].auc.toFixed(3))])]){
    const tr=table.insertRow();for(const value of row){const cell=document.createElement(tr.rowIndex===0?'th':'td');cell.textContent=value;tr.append(cell)}
}
findings.append(table);const note=document.createElement('p');note.textContent='The task changed which side was more likely between blocks. These scores compare the neural decoder’s confidence with disagreement between its choice and the block prior. Each animal had its own training data. Hardware failure remains unconfirmed in the inspected voltage windows.';findings.append(note);

$('loadStatus').hidden=true;
