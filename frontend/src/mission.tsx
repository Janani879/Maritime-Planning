import {useState} from "react";
import type {FormEvent} from "react";
import {algorithmName,format,label,number,percent,LAYERS,SERIES_COLORS} from "./data";
import type {Cell,Job,Meta,Mission,Result,Row,Spatial,Task,Vessel,Weights} from "./data";
import {Empty,Field,Panel,Pill,Stat,Table} from "./ui";
import {Icon,MapView} from "./visuals";

export function CellDetails({cell,task,spatial}:{cell?:Cell;task?:Task;spatial:Spatial}){
 if(task){
  return <div className="inspector"><h3>{task.task_id}</h3><Pill tone={task.task_type==="priority"?"warn":"info"}>{label(task.task_type)} task</Pill><dl>
    <div><dt>Representative cell</dt><dd>{task.representative_cell_id}</dd></div>
    <div><dt>Modeled footprint</dt><dd>{spatial.footprints?.[task.task_id]?.length??"—"} cells</dd></div>
    <div><dt>Priority</dt><dd>{format(task.priority_score,5)}</dd></div>
    <div><dt>Expected information</dt><dd>{format(task.information_gain_nats??task.expected_information_gain,5)} nats</dd></div>
    <div><dt>Service</dt><dd>{format(task.estimated_service_time_hours??task.service_hours)} h</dd></div>
    <div><dt>Deadline</dt><dd>{format(task.deadline_hours)} h</dd></div>
  </dl></div>
 }
 if(!cell)return <Empty>Select a marine cell or task to inspect its observations and service footprint.</Empty>;
 return <div className="inspector"><h3>{cell.cell_id}</h3><div className="caption">{format(cell.latitude)}°N · {format(cell.longitude)}°E</div>
 <dl>{Object.entries(LAYERS).map(([key,l])=><div key={key}><dt>{l.name}</dt><dd>{format(cell[key],5)} {l.unit}</dd></div>)}</dl></div>;
}
export function MetricCards({metrics,planned=true}:{metrics?:Row;planned?:boolean}){
 return <div className="stats result-stats">
 <Stat title={planned?"Mission objective":"Mission reward"} value={format(metrics?.objective??metrics?.cumulative_mission_reward,4)} description="Common weighted objective" tone="emphasis"/>
 <Stat title="Priority coverage" value={percent(metrics?.priority_coverage)} description="Unique covered priority"/>
 <Stat title="Information acquired" value={format(metrics?.information_nats,3)} description="Modeled nats"/>
 <Stat title="Patrol distance" value={format(metrics?.distance_km,1)} description="Water-graph kilometers"/>
 </div>
}
function NumberField({title,value,newValue,min,max,step=1}:{title:string;value:number;newValue:(v:number)=>void;min:number;max:number;step?:number}){
 return <Field label={title}><input required type="number" min={min} max={max} step={step} value={Number.isFinite(value)?value:""} onChange={e=>newValue(e.target.valueAsNumber)}/></Field>;
}
export function MissionForm({mission,meta,spatial,onChange,onSubmit,busy,job,cancel}:{mission:Mission;meta:Meta;spatial:Spatial;onChange:(m:Mission)=>void;onSubmit:()=>void;busy:boolean;job?:Job;cancel?:()=>void}){
 const [advanced,setAdvanced]=useState(false);
 const cells=spatial.cells;
 const update=(key:keyof Mission,value:Mission[keyof Mission])=>onChange({...mission,[key]:value});
 const replaceVessel=(i:number,key:keyof Vessel,v:string|number)=>update("fleet",mission.fleet.map((a,n)=>i===n?{...a,[key]:v}:a));
 function submit(e:FormEvent){e.preventDefault();onSubmit()}
 return <form className="mission-form" onSubmit={submit}>
  <div className="controls">
   <Field label="Optimization algorithm" wide><select value={mission.algorithm} onChange={e=>update("algorithm",e.target.value)}>
    {meta.algorithms.map(a=><option key={a} value={a}>{algorithmName(a)}</option>)}
   </select></Field>
   <NumberField title="Vessels" min={1} max={6} value={mission.fleet.length} newValue={raw=>{
     const size=Math.min(6,Math.max(1,raw||1));
     const starting=meta.fleet[0];
     if(starting)update("fleet",Array.from({length:size},(_,i)=>mission.fleet[i]??{...starting,name:"Vessel "+(i+1)}));
   }}/>
   <NumberField title="Service duration (h)" min={.25} max={24} step={.25} value={mission.service_hours??2} newValue={v=>update("service_hours",v)}/>
  </div>
  <details className="fleet-box"><summary>Fleet positions and endurance</summary>
   {mission.fleet.map((v,i)=><fieldset key={i}><legend><i style={{background:SERIES_COLORS[i]}}/>{v.name}</legend><div className="controls">
     <Field label="Vessel name" wide><input required maxLength={36} value={v.name} onChange={e=>replaceVessel(i,"name",e.target.value)}/></Field>
     {(["start","terminal"] as const).map(k=><Field key={k} label={k==="start"?"Start cell":"Terminal cell"}><select value={v[k]} onChange={e=>replaceVessel(i,k,e.target.value)}>
      {!cells.some(c=>c.cell_id===v[k])&&<option>{v[k]}</option>}
      {cells.map(c=><option key={c.cell_id} value={c.cell_id}>{c.cell_id} · {format(c.latitude)}°N {format(c.longitude)}°E</option>)}
     </select></Field>)}
     <NumberField title="Speed (knots)" min={1} max={45} step={.5} value={v.speed_knots} newValue={n=>replaceVessel(i,"speed_knots",n)}/>
     <NumberField title="Endurance (h)" min={1} max={240} step={.5} value={v.endurance_hours} newValue={n=>replaceVessel(i,"endurance_hours",n)}/>
   </div></fieldset>)}
  </details>
  <button className="text-button" type="button" aria-expanded={advanced} onClick={()=>setAdvanced(a=>!a)}>{advanced?"Hide objective and search settings":"Edit objective and search settings"}</button>
  {advanced&&<div className="controls advanced">
   {(Object.keys(mission.weights) as (keyof Weights)[]).map(k=><NumberField key={k} title={label(k)+" weight"} min={0} max={5} step={.01} value={mission.weights[k]} newValue={v=>update("weights",{...mission.weights,[k]:v})}/>)}
   <NumberField title="Ant count" min={1} max={50} value={mission.ants} newValue={v=>update("ants",v)}/>
   <NumberField title="Iteration budget" min={1} max={100} value={mission.iterations} newValue={v=>update("iterations",v)}/>
   <NumberField title="Random seed" min={0} max={2147483647} value={mission.seed} newValue={v=>update("seed",v)}/>
   <NumberField title="Priority deadline (h)" min={.5} max={240} step={.5} value={mission.deadline_hours??20} newValue={v=>update("deadline_hours",v)}/>
   <Field label="Deadline mode"><select value={mission.hard_deadlines?"hard":"soft"} onChange={e=>update("hard_deadlines",e.target.value==="hard")}><option value="soft">Soft</option><option value="hard">Hard</option></select></Field>
  </div>}
  <div className="row-actions"><button className="button primary" disabled={busy} type="submit"><Icon name="play" size={15}/>{busy?"Optimizing…":"Run optimization"}</button>
  {busy&&cancel&&<button className="button subtle" type="button" onClick={cancel}>Cancel</button>}</div>
  {job&&<JobProgress job={job}/>}
 </form>
}
export function JobProgress({job}:{job:Job}){
 const done=["completed","done","succeeded"].includes(job.status);
 const failure=["failed","error","cancelled"].includes(job.status);
 if(done||failure)return <Pill tone={done?"ok":"warn"}>{label(job.status)}</Pill>;
 const normalized=Math.max(0,Math.min(100,job.progress??0));
 const value=normalized<=1?normalized*100:normalized;
 return <div className="job-progress" role="status"><span>{label(job.status)}{value?" · "+format(value,0)+"%":""}</span><progress {...(value?{value,max:100}:{})}/></div>;
}
function routeHours(route:Row,direct:string){
 const from=number(route.start_time??route.start_time_hours??route.start??route.departure_hours??route.depart);
 const to=number(route.end_time??route.end_time_hours??route.end??route.arrival_hours??route.arrival);
 return number(route[direct])??(from!==null&&to!==null?Math.max(0,to-from):null);
}
export function MissionResult({mission,spatial,result}:{mission:Mission;spatial:Spatial;result:Result}){
 const [vessel,setVessel]=useState<number|undefined>();
 const [cell,setCell]=useState<Cell>();
 const [task,setTask]=useState<Task>();
 const routes=result.routes??[];
 const coverage=new Set<string>();
 for(const path of routes)if(path.task_id)for(const cellId of spatial.footprints?.[path.task_id]??[])coverage.add(cellId);
 const activeCells=Array.isArray(result.metrics?.covered_cell_ids)?(result.metrics.covered_cell_ids as string[]):[...coverage];
 const violations=number(result.metrics?.violations);
 const effectiveMission=result.mission??mission;
 const stopRows=(result.assignments??[]).length?result.assignments??[]:routes.filter(x=>x.task_id).map(x=>x as Row);
 return <div className="page-stack"><MetricCards metrics={result.metrics}/>
  <div className="map-layout result-map"><Panel title="Optimized patrol routes" subtitle="Route order, credited service footprints and marine staging locations." action={<Pill tone={violations===0?"ok":violations===null?"quiet":"warn"}>{violations===0?"Validated":violations===null?"Unrated":format(violations,0)+" violations"}</Pill>}>
    <MapView data={spatial} fleet={effectiveMission.fleet} routes={routes} vesselFilter={vessel} covered={activeCells} selected={cell?.cell_id} selectedTask={task?.task_id} onCell={c=>{setCell(c);setTask(undefined)}} onTask={t=>{setTask(t);setCell(undefined)}}/>
  </Panel><Panel title="Route inspector">
    <div className="vessel-selector"><button className={"button subtle "+(vessel===undefined?"chosen":"")} onClick={()=>setVessel(undefined)}>All vessels</button>{effectiveMission.fleet.map((v,i)=><button key={i} className={"button subtle "+(vessel===i?"chosen":"")} onClick={()=>setVessel(i)}><i style={{background:SERIES_COLORS[i]}}/>{v.name}</button>)}</div>
    <CellDetails cell={cell} task={task} spatial={spatial}/>
  </Panel></div>
  <Panel title="Vessel schedule" subtitle="Travel and service account for the return segment.">
   {effectiveMission.fleet.map((v,i)=>{
    const legs=routes.filter(r=>r.vessel===i);
    const travel=legs.reduce((s,p)=>s+(routeHours(p,"travel_hours")??0),0);
    const service=legs.reduce((s,p)=>s+(number(p.service_hours)??0),0);
    const kilometers=legs.reduce((s,p)=>s+(number(p.distance_km)??0),0);
    return <div key={i} className="vessel-schedule"><div className="schedule-label"><strong>{v.name}</strong><span>{format(kilometers,1)} km · {format(travel,2)} h travel · {format(service,2)} h service</span><Pill tone={legs.length&&violations===0?"ok":"quiet"}>{legs.length?legs.at(-1)?.task_id?"Planned terminal unreported":"Terminal segment shown":"Idle"}</Pill></div>
     <div className="schedule-strip">{legs.map((p,n)=><button key={n} type="button" style={{flex:Math.max(1,routeHours(p,"travel_hours")??1),background:SERIES_COLORS[i%6]}} onClick={()=>{setVessel(i);setTask(spatial.tasks.find(t=>t.task_id===p.task_id))}}><span>{String(p.task_id??"Terminal")}</span></button>)}</div>
     <span className="caption">Endurance used {percent((travel+service)/Math.max(1,v.endurance_hours))}</span></div>;
   })}
  </Panel>
  <Panel title="Task assignments"><Table rows={stopRows} onRow={r=>{setTask(spatial.tasks.find(t=>t.task_id===r.task_id));setVessel(number(r.vessel)??undefined)}}/></Panel>
 </div>;
}

