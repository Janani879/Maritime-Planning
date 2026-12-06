import {useId,useMemo,useState,useRef} from "react";
import type {PointerEvent,ReactNode} from "react";
import {SERIES_COLORS,LAYERS,label,number,format} from "./data";
import type {Cell,Coord,FleetPlaceholder,Leg,Row,Spatial,Task,Vessel} from "./types";

export function Icon({name,size=18}:{name:string;size?:number}){
 const paths:Record<string,ReactNode>={
   anchor:<><circle cx="12" cy="5" r="2"/><path d="M12 7v13M4 13H2v3m18-3h2v3M4 13c0 5 4 8 8 8s8-3 8-8M8 11h8"/></>,
   overview:<><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></>,
   map:<><path d="m3 6 6-3 6 3 6-3v15l-6 3-6-3-6 3zM9 3v15m6-12v15"/></>,
   route:<><circle cx="6" cy="18" r="3"/><circle cx="18" cy="6" r="3"/><path d="M6 15V8c0-3 3-4 5-2l3 3"/></>,
   compare:<><path d="M4 6h16M4 18h16m-10-6h4M8 3v6m8 6v6"/></>,
   layers:<><path d="m12 3 9 5-9 5-9-5zM3 12l9 5 9-5M3 16l9 5 9-5"/></>,
   brain:<><circle cx="12" cy="12" r="3"/><circle cx="5" cy="5" r="2"/><circle cx="19" cy="5" r="2"/><circle cx="5" cy="19" r="2"/><circle cx="19" cy="19" r="2"/><path d="m6 6 4 4m8-4-4 4m-8 8 4-4m8 4-4-4"/></>,
   play:<path d="m8 4 12 8-12 8z"/>, pause:<path d="M9 5v14m6-14v14"/>,
   step:<path d="m5 5 10 7-10 7zm14 0v14"/>,
   reset:<path d="M3 10a9 9 0 1 1 2 8m-2-4v-4h4"/>,
   chart:<><path d="M3 3v18h18M8 16v-4m5 4V8m5 8V5"/></>,
   book:<><path d="M3 4h7l2 2 2-2h7v15h-7l-2 2-2-2H3zm9 2v15"/></>,
   plus:<path d="M12 5v14M5 12h14"/>, minus:<path d="M5 12h14"/>,
   download:<path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/>,
   eye:<><path d="M2 12s4-6 10-6 10 6 10 6-4 6-10 6-10-6-10-6z"/><circle cx="12" cy="12" r="2"/></>,
 };
 return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]??paths.overview}</svg>;
}

const WIDTH=770,HEIGHT=610,X0=78,X1=702,Y0=30,Y1=571;
function project([lon,lat]:Coord):Coord{
 return [X0+(lon-64)/12*(X1-X0),Y1-(lat-7)/16*(Y1-Y0)];
}
const toPath=(points:Coord[])=>points.map((c,i)=>{const [x,y]=project(c);return (i?"L":"M")+x.toFixed(1)+" "+y.toFixed(1)}).join(" ");
const formatDegree=(v:number, axis:"E"|"N")=>v+"°"+axis;
const zero="#e1eff0";
function fill(value:number,limit:number,target:string){
 const hex=target.match(/[a-f\d]{2}/gi)??["00","77","66"];
 const part=Math.min(1,Math.max(0,value/limit));
 const alpha=Math.sqrt(part);
 return "rgb("+[225,239,240].map((v,i)=>Math.round(v+(parseInt(hex[i],16)-v)*alpha)).join(",")+")";
}
const taskColor=(t:Task)=>t.task_type==="priority"?"#be6a2b":t.task_type==="mixed"?"#86549f":"#22758e";
export type MapProps={data:Spatial; layer?:string; selected?:string; selectedTask?:string; opacity?:number; tasks?:boolean; routes?:Leg[]; fleet?:Vessel[]; vesselFilter?:number; covered?:string[]; positions?:{index:number;coord:Coord}[]; interactive?:boolean; onCell?:(cell:Cell)=>void; onTask?:(task:Task)=>void; small?:boolean};
export function MapView({data,layer="spi",selected,selectedTask,opacity=.92,tasks=true,routes=[],fleet=[],vesselFilter,covered=[],positions=[],interactive=true,onCell,onTask,small=false}:MapProps){
 const id=useId().replaceAll(":","");
 const [view,setView]=useState({zoom:1,x:0,y:0});
 const drag=useRef<{x:number;y:number;original:{zoom:number;x:number;y:number};moved:boolean}|null>(null);
 const moved=useRef(false);
 const cells=useMemo(()=>new Map(data.cells.map(c=>[c.cell_id,c])),[data.cells]);
 const coveredSet=useMemo(()=>new Set([...covered,...(selectedTask ? data.footprints?.[selectedTask]??[] : [])]),[covered,data.footprints,selectedTask]);
 const spec=LAYERS[layer]??{name:label(layer),unit:"",color:"#287d7b"};
 const maximum=spec.range??data.cells.reduce((m,c)=>Math.max(m,number(c[layer])??0),0);
 const taskPoints = data.tasks.flatMap((t)=>{
   const cell=cells.get(t.representative_cell_id);
   const lon=t.longitude??cell?.longitude,lat=t.latitude??cell?.latitude;
   return lon!==undefined && lat!==undefined?[{t,coords:[lon,lat] as Coord}]:[];
 });
 function move(e:PointerEvent<SVGSVGElement>){
   if(!drag.current)return;
   const rect=e.currentTarget.getBoundingClientRect();
   const dx=(e.clientX-drag.current.x)*WIDTH/rect.width,dy=(e.clientY-drag.current.y)*HEIGHT/rect.height;
   if(Math.abs(dx)+Math.abs(dy)>3){drag.current.moved=true;moved.current=true}
   if(drag.current.moved)setView({...drag.current.original,x:drag.current.original.x+dx,y:drag.current.original.y+dy});
 }
 const visibleRoutes=routes.filter(l=>l.path_lonlat?.length>1);
 const numbered=new Map<number,number>();
 return <div className={"map-shell "+(small?"map-small":"")}>
  <svg className="maritime-map" viewBox={"0 0 "+WIDTH+" "+HEIGHT} aria-label="Arabian Sea study grid" role="group"
       onPointerDown={e=>{if(!interactive||e.button!==0)return;moved.current=false;drag.current={x:e.clientX,y:e.clientY,original:view,moved:false}}}
       onPointerMove={move} onPointerUp={()=>drag.current=null} onPointerLeave={()=>drag.current=null}>
   <defs><clipPath id={id+"clip"}><rect width={WIDTH} height={HEIGHT}/></clipPath>
     <pattern id={id+"cover"} width="6" height="6" patternUnits="userSpaceOnUse"><path d="M-2 6 6-2m0 8 2-2" stroke="#127b74" strokeWidth=".7" opacity=".55"/></pattern>
     {SERIES_COLORS.map((c,i)=><marker key={i} id={id+"arr"+i} markerWidth="6" markerHeight="6" refX="4" refY="3" orient="auto-start-reverse"><path d="M0 0 6 3 0 6 1.5 3z" fill={c}/></marker>)}
   </defs>
   <rect width={WIDTH} height={HEIGHT} fill="#e6f0f2"/>
   <g clipPath={"url(#"+id+"clip)"}>
    <g transform={"translate("+view.x+" "+view.y+") translate(385 305) scale("+view.zoom+") translate(-385 -305)"}>
     {[64,66,68,70,72,74,76].map(lon=>{const [x]=project([lon,7]);return <g key={lon}><path d={"M"+x+" 10V587"} stroke="#c4d9df" strokeWidth=".7"/><text x={x} y={590} className="axis-map" textAnchor="middle">{formatDegree(lon,"E")}</text></g>})}
     {[8,10,12,14,16,18,20,22].map(lat=>{const [,y]=project([64,lat]);return <g key={lat}><path d={"M64 "+y+"H716"} stroke="#c4d9df" strokeWidth=".7"/><text x={55} y={y+3} className="axis-map" textAnchor="end">{formatDegree(lat,"N")}</text></g>})}
     <g opacity={opacity}>
     {data.cells.map(c=>{
       const [x1,y1]=project([c.longitude-.25,c.latitude+.25]),[x2,y2]=project([c.longitude+.25,c.latitude-.25]);
       const val=number(c[layer]);
       const chosen=c.cell_id===selected;
       const cv=coveredSet.has(c.cell_id);
       return <g key={c.cell_id}>
        <rect x={x1} y={y1} width={x2-x1} height={y2-y1} fill={val===null?"#dce2e4":fill(val,maximum||1,spec.color)}
            stroke={chosen?"#14303b":zero} strokeWidth={chosen?2:.65} className={interactive?"map-cell":""}
            onClick={()=>{if(interactive&&!moved.current)onCell?.(c)}}><title>{c.cell_id+" · "+spec.name+" "+format(val,5)+" "+spec.unit}</title></rect>
        {cv&&<rect x={x1+.6} y={y1+.6} width={x2-x1-1.2} height={y2-y1-1.2} fill={"url(#"+id+"cover)"} stroke="#168e82" strokeWidth=".6" pointerEvents="none"/>}
       </g>;
     })}
     </g>
     {data.coastline?.map((segment,i)=><path key={i} d={toPath(segment)} fill="none" stroke="#668e96" strokeWidth=".85" pointerEvents="none"/>)}
     <text className="sea-label" x="320" y="260" pointerEvents="none">ARABIAN SEA</text>
     {tasks&&taskPoints.map(({t,coords})=>{
       const [x,y]=project(coords),chosen=selectedTask===t.task_id, color=taskColor(t);
       return <g key={t.task_id} transform={"translate("+x+" "+y+")"} className={interactive?"map-task":""} onClick={()=>{if(interactive&&!moved.current)onTask?.(t)}}>
         <title>{t.task_id+" · "+label(t.task_type)}</title>
         {t.task_type==="priority"?<path d="M0-4 4 0 0 4-4 0Z" fill={color} stroke={chosen?"#0f303d":"white"} strokeWidth={chosen?2:1.1}/>:<circle r={chosen?5.7:3.1} fill={color} stroke={chosen?"#0f303d":"white"} strokeWidth={chosen?2:1.05}/>}
       </g>;
     })}
     {visibleRoutes.map((l,i)=>{
       const key=l.vessel%SERIES_COLORS.length;
       const highlight=vesselFilter===undefined||vesselFilter===l.vessel;
       const isCancelled=l.status==="cancelled";
       const [x,y]=project(l.path_lonlat.at(-1)!);
       const n=l.task_id&&l.status!=="planned"?(numbered.get(l.vessel)??0)+1:0;
       if(n)numbered.set(l.vessel,n);
       return <g key={i} opacity={highlight?1:.23}>
        <path d={toPath(l.path_lonlat)} fill="none" stroke={isCancelled?"#bd5557":SERIES_COLORS[key]} strokeWidth={l.status==="executed"?3.3:2.5}
         strokeDasharray={l.status==="planned"?"6 5":isCancelled?"1 5":undefined}
         markerEnd={!isCancelled&&l.status!=="planned"?"url(#"+id+"arr"+key+")":undefined}>
         <title>{(fleet[l.vessel]?.name??("Vessel "+(l.vessel+1)))+" · "+String(l.task_id??"Transit")}</title>
        </path>
        {!!n&&!small&&<g><circle cx={x} cy={y} r="8.5" fill={SERIES_COLORS[key]} stroke="white" strokeWidth="1.2"/><text x={x} y={y+3} textAnchor="middle" className="stop-number">{n}</text></g>}
       </g>
     })}
     {fleet.map((v,i)=>{
       const c=cells.get(v.start); const end=cells.get(v.terminal);
       if(!c)return null;
       const [x,y]=project([c.longitude,c.latitude]);
       const endCoordinates=end&&!positions.length&&v.start!==v.terminal?project([end.longitude,end.latitude]):null;
       return <g key={i}><rect x={x-4} y={y-4} width="8" height="8" rx="1.3" fill="#fff" stroke={SERIES_COLORS[i%6]} strokeWidth="1.8"><title>{v.name+" staging location"}</title></rect>{endCoordinates&&<path d={"M"+(endCoordinates[0]-3)+" "+endCoordinates[1]+"h6m-3-3v6"} stroke={SERIES_COLORS[i%6]} strokeWidth="2"><title>{v.name+" terminal"}</title></path>}</g>;
     })}
     {positions.map(({index,coord})=>{const [x,y]=project(coord);return <path key={index} d={"M"+x+" "+(y-7)+"l6 12-6-3-6 3z"} fill={SERIES_COLORS[index%6]} stroke="white" strokeWidth="1.6"><title>{fleet[index]?.name??("Vessel "+(index+1))}</title></path>;})}
    </g>
   </g>
   <g transform="translate(650 58)"><path d="M0-10 5 5 0 1-5 5Z" fill="#406171"/><text x="0" y="-15" textAnchor="middle" className="axis-map">N</text></g>
   <path d="M626 544h50m-50-3v6m50-6v6" stroke="#406171"/><text x="651" y="537" textAnchor="middle" className="axis-map">≈ 100 km</text>
  </svg>
  {interactive&&<div className="map-actions" aria-label="Map view controls">
   <button type="button" className="icon-btn" title="Zoom in" aria-label="Zoom in" onClick={()=>setView(v=>({...v,zoom:Math.min(4,v.zoom*1.22)}))}><Icon name="plus"/></button>
   <button type="button" className="icon-btn" title="Zoom out" aria-label="Zoom out" onClick={()=>setView(v=>({...v,zoom:Math.max(.85,v.zoom/1.22)}))}><Icon name="minus"/></button>
   <button type="button" className="icon-btn" title="Reset map" aria-label="Reset map" onClick={()=>setView({x:0,y:0,zoom:1})}><Icon name="reset"/></button>
  </div>}
  <div className="map-legend"><div className="scale"><span>0</span><span className="gradient" style={{backgroundImage:"linear-gradient(to right,"+zero+","+spec.color+")"}}/><span>{format(maximum,3)} {spec.unit}</span></div>
   {tasks&&<div className="map-key"><span><b className="sym-priority">◆</b> Priority</span><span><b className="sym-information">●</b> Information</span><span><b className="sym-mixed">●</b> Mixed</span></div>}
  </div>
 </div>;
}

export type Trace={label:string;values:Row[];x:string;y:string;color?:string};
export function LineChart({traces,axisLabel,yLabel,compact=false}:{traces:Trace[];axisLabel:string;yLabel:string;compact?:boolean}){
 const points=traces.map(s=>s.values.flatMap(v=>{const x=number(v[s.x]),y=number(v[s.y]);return x===null||y===null?[]:[{x,y}]}).sort((a,b)=>a.x-b.x));
 const samples=points.flat();
 if(!samples.length)return <div className="empty chart-empty">No values available for this selection.</div>;
 const minX=Math.min(...samples.map(x=>x.x)),maxX=Math.max(...samples.map(x=>x.x));
 const minY=Math.min(...samples.map(x=>x.y)),maxY=Math.max(...samples.map(x=>x.y));
 const lowY=minY===maxY?minY-.02:minY,highY=minY===maxY?maxY+.02:maxY;
 const originX=55,endX=503,originY=185,endY=17;
 const X=(v:number)=>originX+(v-minX)/Math.max(1e-9,maxX-minX)*(endX-originX);
 const Y=(v:number)=>originY+(v-lowY)/(highY-lowY)*(endY-originY);
 return <figure className={"line-chart "+(compact?"compact":"")}>
 <svg viewBox="0 0 530 226" aria-label={yLabel+" by "+axisLabel} role="img">
   {Array.from({length:5},(_,i)=>{const y=lowY+(highY-lowY)*i/4;return <g key={i}>
     <path d={"M"+originX+" "+Y(y)+"H"+endX} stroke="#dce6e9"/><text x={originX-6} y={Y(y)+3} textAnchor="end">{format(y,3)}</text>
   </g>;})}
   {Array.from({length:minX===maxX?1:5},(_,i)=>{const x=minX+(maxX-minX)*i/4;return <text key={i} x={X(x)} y={originY+15} textAnchor="middle">{format(x,1)}</text>})}
   <text x="18" y="109" transform="rotate(-90 18 109)" textAnchor="middle">{yLabel}</text>
   <text x="280" y="219" textAnchor="middle">{axisLabel}</text>
   {points.map((trace,i)=>{const color=traces[i].color??SERIES_COLORS[i%6];
     return <g key={i}>{trace.length>1&&<polyline points={trace.map(p=>X(p.x)+","+Y(p.y)).join(" ")} fill="none" stroke={color} strokeWidth="2.1"/>}
     {trace.map((p,n)=><circle key={n} cx={X(p.x)} cy={Y(p.y)} r={trace.length>30?1.1:2.4} fill={color}><title>{traces[i].label+" · "+format(p.x,4)+", "+format(p.y,5)}</title></circle>)}</g>;
   })}
 </svg>
 <figcaption>{traces.map((s,i)=><span key={i}><i style={{background:s.color??SERIES_COLORS[i%6]}}/>{s.label}</span>)}</figcaption>
 </figure>;
}
export function Matrix({data,title,range,diverging=false}:{data:number[][];title:string;range:number;diverging?:boolean}){
 if(!data.length)return <div className="empty">This run recorded a single pheromone memory.</div>;
 const dim=data.length;
 return <figure className="matrix"><svg viewBox={"0 0 "+dim+" "+dim} role="img" aria-label={title}>
   {data.map((r,y)=>r.map((v,x)=><rect key={y+"-"+x} x={x} y={y} width="1" height="1" fill={v===0?"#edf2f3":fill(Math.abs(v),range||1,v<0&&diverging?"#ad574c":"#226e81")}><title>{(y+1)+" → "+(x+1)+" · "+format(v,5)}</title></rect>))}
 </svg><figcaption>{title}</figcaption></figure>;
}

