'use strict';
(()=>{
    const pane=document.getElementById('voltage'), select=document.getElementById('traceSelect');
    const canvas=document.getElementById('voltagePlot'), info=document.getElementById('traceInfo');
    VOLTAGE.forEach((r,i)=>select.add(new Option(r.subject+' · trial '+r.trial+' · raw site '+r.raw_site,i)));
    function plot(){
        if(!pane.open || !VOLTAGE.length)return;
        const r=VOLTAGE[Number(select.value)], samples=r.adc_counts;
        const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(devicePixelRatio,2);
        canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
        const g=canvas.getContext('2d');g.scale(d,d);
        const lo=Math.min(0,...samples),hi=Math.max(0,...samples);
        const x=i=>48+(w-72)*i/(samples.length-1),y=v=>16+(h-45)*(hi-v)/(hi-lo||1);
        g.font='11px monospace';g.textAlign='right';
        for(const v of new Set([lo,0,hi])){
            g.fillStyle='#375249';g.fillText(String(v),39,y(v)+3);
            g.strokeStyle='#d6e3d9';g.beginPath();g.moveTo(45,y(v));g.lineTo(w-20,y(v));g.stroke();
        }
        g.textAlign='left';g.fillText('0 ms',48,h-8);g.textAlign='right';
        g.fillText(((samples.length-1)*1000/r.rate).toFixed(3)+' ms',w-19,h-8);
        g.strokeStyle='#206d61';g.lineWidth=1.4;g.beginPath();
        samples.forEach((v,i)=>{if(i)g.lineTo(x(i),y(v));else g.moveTo(x(i),y(v))});g.stroke();
        info.textContent=samples.length+' native samples at '+(r.rate/1000)+' kHz · amplitude in ADC counts · first sample '+r.first_sample+' · clip start relative to movement '+((r.start_session_seconds-r.movement)*1000).toFixed(2)+' ms · session '+r.session;
    }
    select.onchange=plot;pane.ontoggle=plot;new ResizeObserver(plot).observe(canvas);
    if(location.hash==='#voltage')pane.open=true;
})();
