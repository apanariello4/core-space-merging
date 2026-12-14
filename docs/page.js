const el = id => document.getElementById(id)
const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches
const mix=(a,b,t)=>a+(b-a)*t
const clamp=t=>Math.max(0,Math.min(1,t))
function ease(t){t=clamp(t);return t*t*(3-2*t)}

// Orthographic projection. Draw the three visible faces of each voxel back to front.
const c=el('cube').getContext('2d')
c.scale(2,2)
const palette=[['#628cff','#315de8','#173ab8'],['#76e3db','#2eb9b6','#06888d'],['#ffbb86','#ff8a4c','#e75a29']]
function voxel(x,y,w,colors){
  const u=w*.51,h=w*1.14
  const faces=[[[0,-2*u],[w,-u],[0,0],[-w,-u]],[[-w,-u],[0,0],[0,h],[-w,h-u]],[[0,0],[w,-u],[w,h-u],[0,h]]]
  faces.forEach((face,i)=>{
    c.beginPath()
    face.forEach(([a,b])=>c.lineTo(x+a,y+b))
    c.closePath()
    c.fillStyle=colors[i];c.fill()
    c.strokeStyle='#ffffff7a';c.lineWidth=.85;c.stroke()
  })
}
function cube(t){
  c.clearRect(0,0,550,500)
  c.fillStyle='#7796cd52'
  for(let i=-11;i<12;i++)for(let j=-11;j<12;j++){
    const x=275+(i-j)*22,y=256+(i+j)*11
    if(x>15&&x<535&&y>16&&y<460)c.fillRect(x,y,1.8,1.8)
  }
  c.save();c.translate(275,382);c.scale(1,.32)
  const shadow=c.createRadialGradient(0,0,0,0,0,204)
  shadow.addColorStop(0,'#1d4cb149');shadow.addColorStop(1,'#204fc500')
  c.fillStyle=shadow;c.fillRect(-210,-210,420,420);c.restore()
  c.setLineDash([4,6]);c.strokeStyle='#7996d9a8'
  for(let angle of [-.42,.42]){
    c.beginPath();c.ellipse(275,238,262,97,angle,0,Math.PI*2);c.stroke()
  }
  c.setLineDash([])
  ;[[59,156,11,2],[470,336,13,0],[85,362,8,1],[438,85,9,1],[506,192,6,2],[140,68,6,0],[43,290,5,0],[384,404,6,2]].forEach(([x,y,w,i])=>voxel(x,y,w,palette[i]))
  for(let z=0;z<6;z++){
    const k=Math.floor(z/2)
    for(let i=0;i<6;i++)for(let j=0;j<6;j++){
      const x=275+(i-j)*28+(k-1)*t*34
      const y=218+(i+j-5)*14.28-(z-2.5)*32-(k-1)*t*35
      voxel(x,y,27.5-13*t,palette[k])
    }
  }
}
let expanded=false,amount=.52,frame
cube(amount)
el('explode').onclick=()=>{
  expanded=!expanded
  const target=expanded?1:0,from=amount,start=performance.now()
  cancelAnimationFrame(frame)
  function move(now){
    const t=reduced?1:clamp((now-start)/650)
    amount=mix(from,target,ease(t));cube(amount)
    if(t<1)frame=requestAnimationFrame(move)
  }
  frame=requestAnimationFrame(move)
  el('explode').textContent=expanded?'⇵  Merge layers':'⇵  Separate layers'
}

// The timeline interpolates factor positions and matrix dimensions independently.
const ctx=el('flow').getContext('2d')
ctx.scale(2,2)
const colors=['#315de8','#099b99','#ec7536']
const steps=[...document.querySelectorAll('.steps button')]
const seek=el('seek')
let time=0,playing=false,anim,start
function matrix(x,y,w,h,color,alpha=1){
  if(alpha<=0)return
  ctx.save()
  ctx.globalAlpha=alpha
  ctx.fillStyle=color
  ctx.fillRect(x-w/2,y-h/2,w,h)
  ctx.strokeStyle='#ffffffa3';ctx.lineWidth=1
  ctx.beginPath()
  for(let i=1;i<Math.round(w/10);i++){
    const a=x-w/2+i*w/Math.round(w/10)
    ctx.moveTo(a,y-h/2);ctx.lineTo(a,y+h/2)
  }
  for(let i=1;i<Math.round(h/10);i++){
    const b=y-h/2+i*h/Math.round(h/10)
    ctx.moveTo(x-w/2,b);ctx.lineTo(x+w/2,b)
  }
  ctx.stroke();ctx.restore()
}
function label(x,y,s,alpha=1){
  ctx.globalAlpha=alpha;ctx.fillStyle='#1b335c';ctx.textAlign='center'
  ctx.font='600 '+(innerWidth<600?26:19)+'px Arial'
  ctx.fillText(s,x,y);ctx.globalAlpha=1
}
// Each pose is a function of timeline position, including reverse scrubbing.
function draw(t){
  time=t
  const r=16,n=3*r,side=42+1.65*r
  const phase=(lo,hi)=>ease((t-lo)/(hi-lo))
  const lift=phase(.04,.23),stack=phase(.23,.94),svd=phase(1.16,1.88)
  const shrink=phase(2.12,2.52),project=phase(2.52,2.91)
  const gather=phase(3.12,3.69),blend=phase(3.69,3.96)
  const lineUp=phase(4.05,4.35),left=phase(4.43,4.65),right=phase(4.71,4.96)
  const stage=Math.min(5,Math.floor(t+.72)),w=14+.55*r,full=130
  const y=mix(182,96,lift)+87*lineUp
  const lane=i=>128+i*232
  const blue='#284491',teal='#087578',purple='#6844c9'
  ctx.clearRect(0,0,720,380)
  // Trace both projection paths before the two factors meet.
  const link=phase(1.96,2.17)*(1-phase(2.7,3))
  function trace(x0,y0,x1,y1,color){
    ctx.save();ctx.globalAlpha=link;ctx.strokeStyle=color;ctx.lineWidth=2
    ctx.setLineDash([6,6]);ctx.lineDashOffset=-t*110
    ctx.beginPath();ctx.moveTo(x0,y0);ctx.bezierCurveTo(x0,194,x1,218,x1,y1);ctx.stroke()
    ctx.restore()
  }
  if(link)colors.forEach((_,i)=>{
    trace(130,273,mix(lane(i)-69,lane(i),project),y,blue)
    trace(590,273,mix(lane(i)+33,lane(i),project),y,teal)
  })
  // Keep the originals in place. Copies leave each pair and form the stacks.
  colors.forEach((color,i)=>{
    const x=lane(i)
    if(stack>0 && svd<1){
      // Route the vertical factors down first, followed by the horizontal ones.
      const dropB=phase(.23,.44),slideB=phase(.38,.66)
      const dropA=phase(.55,.76),slideA=phase(.71,.95)
      ctx.save()
      if(svd>0){
        ctx.beginPath();ctx.rect(0,272-full/2+full*svd,720,full);ctx.clip()
      }
      matrix(mix(x-69,130+(i-1)*w,slideB),mix(y,272,dropB),w,full,color)
      matrix(mix(x+33,590,slideA),mix(y,272+(i-1)*w,dropA),full,w,color)
      ctx.restore()
    }
    const cx=mix(x,360,gather)
    const cy=y+(i-1)*Math.sin(gather*Math.PI)*29
    if(blend<1){
      const fw=mix(w,side,project),fh=mix(full,side,shrink)
      const bx=mix(x-69,cx,project),ax=mix(x+33,cx,project)
      // Clip each factor to a complementary half as they form their product.
      ctx.save()
      ctx.beginPath();ctx.rect(0,0,bx+fw/2*(1-project),380);ctx.clip()
      matrix(bx,cy,fw,fh,color);ctx.restore()
      ctx.save()
      ctx.beginPath();ctx.rect(ax-fh/2*(1-project),0,720,380);ctx.clip()
      matrix(ax,cy,fh,fw,color);ctx.restore()
    }
    label(x,y-70,'Task '+(i+1),1-phase(3.04,3.35))
    label(x,y+94,['B₁ × A₁','B₂ × A₂','B₃ × A₃'][i],(1-phase(.20,.26)+phase(.77,.90))*(1-phase(2.05,2.24)))
    label(x,y+84,['M₁','M₂','M₃'][i],phase(2.78,2.99)*(1-phase(3.07,3.39)))
  })
  label(130,364,'Stack B',phase(.58,.68)*(1-phase(1.16,1.45)))
  label(590,364,'Stack A',phase(.86,.99)*(1-phase(1.16,1.45)))
  label(360,277,'SVD',phase(1,1.2)*(1-phase(1.78,2)))
  const basisY=mix(272,y,lineUp)
  const ux=mix(mix(130,175,lineUp),360,left)
  const vx=mix(mix(590,545,lineUp),360,right)
  const extent=side
  // A scan across the stacked factors reveals the two orthonormal bases.
  if(svd>0){
    ctx.save()
    ctx.beginPath();ctx.rect(0,basisY-full/2,720,full*svd);ctx.clip()
    matrix(ux,basisY,extent,full,blue)
    matrix(vx,basisY,full,extent,teal)
    ctx.restore()
    label(ux,basisY+92,'U',phase(1.52,1.88)*(1-phase(4.43,4.52)))
    label(vx,basisY+92,'Vᵀ',phase(1.52,1.88)*(1-phase(4.71,4.81)))
  }
  if(gather>0){
    // Interleave the three tasks in the overlap before the merge completes.
    if(blend<1){
      const overlap=Math.max(0,side-464*(1-gather))
      for(let j=0;j<9;j++)if(overlap>0)
        matrix(360,y+side*(j-4)/9,overlap,side/9,colors[j%3])
    }
    if(blend>0){
      const width=mix(side,full,right),height=mix(side,full,left)
      ctx.save();ctx.beginPath()
      ctx.rect(360-width/2,y-height/2,width*blend,height);ctx.clip()
      matrix(360,y,width,height,purple);ctx.restore()
    }
    label(360,y+92,'Merged core',phase(3.69,3.93)*(1-phase(4.43,4.56)))
    label(360,y+92,'U M',phase(4.56,4.65)*(1-phase(4.71,4.81)))
    label(360,y+92,'ΔW',phase(4.82,4.98))
    label(265,y+7,'×',lineUp*(1-phase(4.43,4.52)))
    label(458,y+7,'×',lineUp*(1-phase(4.65,4.74)))
  }
  const notes=[
    'Each color follows one task. Its B matrix has '+r+' columns and its A matrix has '+r+' rows. Together they encode one update.',
    'Copies of the three B matrices stack side by side. Copies of the A matrices stack vertically. The original pairs stay above.',
    'An SVD of each stack gives a shared basis. U spans the columns of the B matrices, and V spans the rows of the A matrices.',
    'Use Uᵀ and V to project each pair, then multiply the smaller factors. Each core has at most '+n+' × '+n+' entries. Keep both bases for later.',
    'Combine the three cores using a merging rule such as TSV. The purple core has at most '+(n*n).toLocaleString('en-US')+' entries. The shared bases stay unchanged.',
    'Multiply the merged core by U to restore the rows, then by Vᵀ to restore the columns. This produces the full weight update ΔW.'
  ]
  const formulas=['ΔWᵢ = Bᵢ Aᵢ','[ B₁  B₂  B₃ ]   ,   [ A₁ᵀ  A₂ᵀ  A₃ᵀ ]ᵀ','Shared bases  U, V','Mᵢ = (Uᵀ Bᵢ)(Aᵢ V)','M = Merge(M₁, M₂, M₃)','ΔW = U M Vᵀ']
  if(el('explain').textContent!==notes[stage]){
    el('explain').textContent=notes[stage]
    el('formula').textContent=formulas[stage]
    steps.forEach((btn,i)=>btn.setAttribute('aria-pressed',i===stage))
  }
  seek.value=Math.round(t*500)
  const clock='0:'+String(Math.floor(t*5)).padStart(2,'0')
  el('clock').value=clock
  seek.setAttribute('aria-valuetext',clock+' — '+steps[stage].textContent)
}
function stop(){
  cancelAnimationFrame(anim);playing=false
  el('play').textContent=time===5?'↻':'▶'
  el('play').setAttribute('aria-label',time===5?'Replay animation':'Play animation')
}
function play(){
  if(playing)return stop()
  cancelAnimationFrame(anim)
  playing=true
  start=performance.now()-(time===5?0:time*5000)
  el('play').textContent='Ⅱ';el('play').setAttribute('aria-label','Pause animation')
  function tick(now){
    draw(5*clamp((now-start)/25000))
    if(time<5)anim=requestAnimationFrame(tick)
    else stop()
  }
  anim=requestAnimationFrame(tick)
}
el('play').onclick=play
seek.oninput=()=>{draw(+seek.value/500);stop()}
steps.forEach((button,i)=>button.onclick=()=>{
  stop()
  const from=time,began=performance.now()
  function jump(now){
    const t=reduced?1:clamp((now-began)/(Math.abs(i-from)*1150||1))
    draw(mix(from,i,ease(t)))
    if(t<1)anim=requestAnimationFrame(jump)
    else stop()
  }
  anim=requestAnimationFrame(jump)
})
draw(0)
// Start once when the diagram is visible. Manual controls always take priority.
if(!reduced && 'IntersectionObserver' in window){
  const observer=new IntersectionObserver(entries=>{
    if(entries.some(entry=>entry.intersectionRatio>=0.6)){
      observer.disconnect()
      if(!playing && time===0)play()
    }
  },{threshold:0.6})
  observer.observe(el('flow'))
  const cancelAutoplay=()=>observer.disconnect()
  for(const control of [el('play'),seek,...steps]){
    control.addEventListener(control===seek?'input':'click',cancelAutoplay,{once:true})
  }
}
// Tables 2 and 3. Columns are Full, KnOTS and Core, respectively.
const results=[
  {TSV:[[92.55,90.87,94.16],[3360,4800,12]],TIES:[[91.08,92.53,93.30],[72,3000,8]],
   'DARE-TIES':[[89.44,91.10,93.32],[108,3180,8]],'Iso-C':[[57.08,72.53,90.33],[540,4860,8]]},
  {TSV:[[66.66,64.19,66.41]],TIES:[[63.70,67.73,68.63]],'DARE-TIES':[[63.65,64.91,69.39]],
   'Iso-C':[[73.60,71.97,75.92]],CART:[[71.52,69.59,73.44]],'TIES + Iso-C':[[67.03,72.47,75.44]],
   'DARE-TIES + Iso-C':[[66.48,67.36,75.70]],'TSV + Iso-C':[[71.55,74.02,76.43]],'CART + Iso-C':[[75.06,71.09,76.15]]}
]
const choice=el('methodChoice')
const models=[...document.querySelectorAll('.chart .switch button')]
let model=0
function render(){
  const rows=results[model][choice.value]
  const graphs=rows.map((numbers,time)=>{
    const max=time?Math.ceil(Math.max(...numbers)/400)*400:100
    const bars=numbers.map((n,i)=>
      '<div class="row '+(i===2?'core':'')+'">'+['Full','KnOTS','Core'][i]+'<div class="track"><i style="width:'+100*n/max+'%"></i></div><span>'+(time?n.toLocaleString('en-US')+' s':n.toFixed(2)+'%')+'</span></div>'
    ).join('')
    const ticks=Array.from({length:5},(_,i)=>'<span>'+i*max/4+'</span>').join('')
    return '<section><div class="metric"><b>'+(time?'Merge time (s)':'Normalized accuracy (%)')+'</b><span>'+(time?'Lower is better ↓':'Higher is better ↑')+'</span></div>'+bars+'<div class="axis"><div>'+ticks+'</div></section>'
  }).join('')
  const diff=rows[0][2]-rows[0][0]
  const speed=model?'':' The merge runs <b>'+Number((rows[1][1]/rows[1][2]).toFixed(2))+'× faster</b> than KnOTS.'
  el('data').innerHTML=graphs+'<div class="insight">With '+choice.value+', Core Space scores <b>'+Math.abs(diff).toFixed(2)+' percentage points '+(diff>0?'above':'below')+'</b> Full Space.'+speed+'</div>'
}
function setModel(i){
  model=i
  models.forEach((btn,j)=>btn.setAttribute('aria-pressed',j===i))
  const prev=choice.value
  choice.replaceChildren(...Object.keys(results[i]).map(name=>new Option(name,name,false,name===prev)))
  render()
}
models.forEach((btn,i)=>btn.onclick=()=>setModel(i))
choice.onchange=render
setModel(0)
el('copy').onclick=async()=>{
  const pre=document.querySelector('pre')
  try{
    await navigator.clipboard.writeText(pre.textContent)
    el('copy').textContent='Copied!'
  }catch{
    window.getSelection().selectAllChildren(pre)
    el('copy').textContent=document.execCommand('copy')?'Copied!':'Selected'
  }
  setTimeout(()=>el('copy').textContent='Copy BibTeX',2200)
}

// ViT-B/32 per-task normalized accuracies, Table 3, TSV + Iso-C.
const tasks=[
  ['Cars','Car models',79.38,82.98],['DTD','Textures',80.38,85.12],
  ['EuroSAT','Land cover',57.99,50.95],['GTSRB','Traffic signs',65.64,84.25],
  ['MNIST','Handwritten digits',64.22,71.14],['RESISC','Aerial scenes',79.74,84.39],
  ['SUN397','Scenes',98.59,99.06],['SVHN','House numbers',46.49,53.53]
]
function selectTask(i){
  const [name,subject,full,core]=tasks[i]
  el('taskStats').innerHTML='<b>'+subject+'</b><span>Full '+full.toFixed(2)+'%</span><strong>Core '+core.toFixed(2)+'%</strong>'
  Array.from(el('tasks').children).forEach((button,j)=>button.setAttribute('aria-pressed',j===i))
}
tasks.forEach(([name,subject],i)=>{
  const button=document.createElement('button')
  button.innerHTML='<i></i>'+name
  button.setAttribute('aria-label',name+', '+subject)
  button.firstChild.style.backgroundPosition=(i%4)*100/3+'% '+Math.floor(i/4)*100+'%'
  button.onclick=()=>selectTask(i)
  el('tasks').append(button)
})
selectTask(3)

// Figure 1 uses the same Llama measurements as the detailed results.
const methods=[...el('methods').children]
const spaces=['Full','KnOTS','Core']
const hues=['#576985','#07817f','#254dd9']
const plot=el('plot')
const xPos=s=>100*Math.log10(s/5)/Math.log10(8000/5)
const yPos=a=>100*(95.4-a)/6.7
function tick(axis,position,text){
  const node=document.createElement('div')
  node.className='tick '+axis+'Tick'
  node.style[axis==='x'?'left':'top']=position+'%'
  node.innerHTML='<span>'+text+'</span>'
  plot.append(node)
}
for(let n=89;n<=95;n++)tick('y',yPos(n),n)
for(const n of [10,100,1000,5000])tick('x',xPos(n),n)
plot.insertAdjacentHTML('beforeend',`<svg aria-hidden="true">
  <defs><marker id="head" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#4669e5"/></marker></defs>
  <g id="leaders"></g>
  <path id="path" stroke="#4669e5" stroke-width="2" fill="none" stroke-dasharray="6 5" marker-end="url(#head)"/>
</svg>`)
const tags=spaces.map((space,i)=>{
  const tag=document.createElement('span')
  tag.className='tag'
  tag.style.color=hues[i]
  plot.append(tag)
  return tag
})
let highlighted=0,arrowFrame
const points=[]
methods.forEach((method,j)=>{
  method.onclick=()=>highlight(j)
  const name=method.textContent
  const [scores,seconds]=results[0][name]
  spaces.forEach((space,i)=>{
    const dot=document.createElement('button')
    dot.dataset.shape=j
    dot.style.setProperty('--hue',hues[i])
    dot.setAttribute('aria-label',name+' · '+space+' · '+scores[i].toFixed(2)+'% · '+seconds[i]+' s')
    dot.onclick=()=>highlight(j)
    plot.append(dot)
    points.push({dot,method:j,space:i,x:xPos(seconds[i])/100,y:yPos(scores[i])/100})
  })
})

// Draw the horizontal time saving first, then the accuracy improvement.
function arrow(from,to,animate){
  cancelAnimationFrame(arrowFrame)
  const path=el('path'),horizontal=from.x-to.x-13,vertical=from.y-to.y-14
  const start=performance.now()
  function drawArrow(now){
    const t=animate&&!matchMedia("(prefers-reduced-motion: reduce)").matches?ease((now-start)/720):1
    const distance=t*(horizontal+vertical)
    const x=from.x-13-Math.min(horizontal,distance)
    const dy=Math.max(0,distance-horizontal)
    path.setAttribute('d','M'+(from.x-13)+' '+from.y+' H'+x+(dy?' v-'+dy:''))
    path.style.opacity=Math.min(1,distance/12)
    if(t<1)arrowFrame=requestAnimationFrame(drawArrow)
  }
  drawArrow(start)
}
function highlight(index,animate=true){
  highlighted=index
  const [scores,seconds]=results[0][methods[index].textContent]
  const ref=el('baseline').selectedIndex
  methods.forEach((b,i)=>b.setAttribute('aria-pressed',i===index))
  const width=plot.clientWidth,height=plot.clientHeight
  const coords=points.map(p=>({...p,x:p.x*width,y:p.y*height}))
  const active=coords.filter(p=>p.method===index)
  const from=active[ref],to=active[2]
  const blocks=[]
  const free=(x,y,w,h)=>x>=0&&y>=0&&x+w<=width&&y+h<=height&&
    blocks.every(b=>x+w<=b.x||b.x+b.w<=x||y+h<=b.y||b.y+b.h<=y)
  function place(p,x,y){
    p.dot.style.left=x+'px'
    p.dot.style.top=y+'px'
    p.dot.classList.toggle('far',x>width/2)
    p.dot.setAttribute('aria-pressed',p.method===index)
    blocks.push({x:x-14,y:y-14,w:28,h:28})
  }
  // All three selected measurements stay at their exact coordinates.
  active.forEach(p=>place(p,p.x,p.y))
  blocks.push({x:to.x-2,y:from.y-3,w:from.x-to.x+4,h:6},
              {x:to.x-3,y:to.y,w:6,h:from.y-to.y})
  for(const i of [2,0,1]){
    const tag=tags[i],{x,y}=active[i]
    tag.textContent=spaces[i]+' · '+scores[i].toFixed(2)+'%'
    const w=tag.offsetWidth,h=tag.offsetHeight
    const center=Math.max(0,Math.min(width-w,x-w/2))
    const left=[x-w-17,y-h-5],right=[x+17,y-h-5]
    const below=[center,y+18],above=[center,y-h-18]
    const options=i===2?[right,above,below]:[left,below,above,right,[x-w-17,y+5]]
    const [tx,ty]=options.find(([a,b])=>free(a,b,w,h))||above
    tag.style.left=tx+'px';tag.style.top=ty+'px'
    blocks.push({x:tx-3,y:ty-3,w:w+6,h:h+6})
  }
  // Offset only crowded background markers and connect them to their data coordinates.
  let leaders=''
  for(const p of coords.filter(p=>p.method!==index)){
    let x=p.x,y=p.y
    search: for(let radius=0;radius<=110;radius+=3){
      for(let j=0;j<24;j++){
        const a=j*Math.PI/12
        const u=p.x+radius*Math.cos(a),v=p.y+radius*Math.sin(a)
        if(free(u-12,v-12,24,24)){x=u;y=v;break search}
      }
    }
    place(p,x,y)
    if(Math.hypot(x-p.x,y-p.y)>1){
      leaders+='<g stroke="'+hues[p.space]+'" opacity=".65"><line x1="'+p.x+'" y1="'+p.y+'" x2="'+x+'" y2="'+y+'"/><circle cx="'+p.x+'" cy="'+p.y+'" r="1.7" fill="'+hues[p.space]+'"/></g>'
    }
  }
  el('leaders').innerHTML=leaders
  arrow(from,to,animate)
  el('readings').innerHTML=spaces.map((space,i)=>'<div style="--hue:'+hues[i]+'"><b>'+space+'</b><strong>'+scores[i].toFixed(2)+'%</strong>'+seconds[i].toLocaleString('en-US')+' s</div>').join('')
  el('gain').textContent=Number((seconds[ref]/seconds[2]).toFixed(2))+'× faster · +'+(scores[2]-scores[ref]).toFixed(2)+' percentage points'
}
el('baseline').onchange=()=>highlight(highlighted)
new ResizeObserver(()=>highlight(highlighted,false)).observe(plot)
highlight(0,false)
