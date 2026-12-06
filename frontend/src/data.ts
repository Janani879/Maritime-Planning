export type Row = Record<string, unknown>;
export type Coord = [number, number];
export type Cell = Row & {cell_id:string; latitude:number; longitude:number};
export type Task = Row & {task_id:string; representative_cell_id:string; latitude?:number; longitude?:number; task_type?:string};
export type Spatial = {cells:Cell[]; tasks:Task[]; footprints?:Record<string,string[]>; coastline?:Coord[][]};
export type Vessel = {name:string; start:string; terminal:string; speed_knots:number; endurance_hours:number};
export type Weights = {priority:number; information:number; distance:number; lateness:number};
export type Mission = {month:number; algorithm:string; fleet:Vessel[]; weights:Weights; iterations:number; ants:number; seed:number; hard_deadlines:boolean; service_hours?:number; deadline_hours?:number; scenario?:string; strategy?:string; event_epoch?:number};
export type Meta = {months:number[]; algorithms:string[]; fleet:Vessel[]; scenarios:string[]; strategies:string[]; layers?:Record<string,string>; phase3?:boolean; weights?:Weights};
export type Leg = Row & {path_lonlat:Coord[]; vessel:number; task_id?:string; epoch?:number; status?:string};
export type Snapshot = {iteration:number; priority:number[][]; information:number[][]};
export type Result = {metrics?:Row; routes?:Leg[]; executed?:Leg[]; plans?:Row[]; trajectory?:Row[]; observations?:Row[]; assignments?:Row[]; convergence?:Row[]; pheromones?:Snapshot[]; states?:Row[]; action_history?:Row[]; trajectory_data?:Row[]; event_task?:string; month?:number; seed?:number; algorithm?:string; mission?:Mission};
export type Job = {id:string; status:string; progress:number; result?:Result; error?:string};
export type Dataset = {id:string; label:string; rows?:Row[]; csv?:string; json?:string; provenance?:string};
export type Figure = {id?:string; title:string; caption?:string; png:string; pdf?:string; provenance?:string};

export const LAYERS: Record<string,{name:string; unit:string; color:string; range?:number}> = {
  spi:{name:"Surveillance priority",unit:"SPI",color:"#138875",range:1},
  uncertainty:{name:"Observational uncertainty",unit:"index",color:"#624887",range:1},
  fishing_hours:{name:"AIS fishing effort",unit:"hours",color:"#2866a7"},
  unmatched_sar_count:{name:"Unmatched SAR detections",unit:"detections",color:"#7948a1"},
  encounter_count:{name:"Vessel encounters",unit:"events",color:"#b36121"},
  predictive_variance:{name:"Predictive uncertainty",unit:"normalized variance",color:"#6a51a3"},
  expected_information_gain_nats:{name:"Expected information gain",unit:"nats",color:"#266c9b"},
  persistence:{name:"Temporal persistence",unit:"index",color:"#187e6e",range:1},
  hotspot_fixed:{name:"Priority hotspots",unit:"flag",color:"#ac552e",range:1},
};
export const SERIES_COLORS=["#008578","#3275ba","#b46d21","#914f88","#578146","#72684f"];
export const MONTHS=["January","February","March","April","May","June","July","August","September","October","November","December"];
export const algorithmNames: Record<string,string> = {
 greedy_priority:"Greedy priority", greedy_multi:"Greedy multi-objective", traditional_aco:"Traditional ACO", priority_boosted:"Priority-boosted ACO", adapted_apb:"Adapted APB-ACO", aligned_apb:"Objective-aligned APB-ACO", single_multi:"Aligned single ACO", fixed_dual:"Fixed dual ACO", tuned_dual:"Tuned fixed dual", rule_dual:"Rule-based dual", random_dual:"Random dual controller", ppo_dual:"PPO dual with GAT", ppo_no_gat:"PPO dual without GAT", ppo_neighbors:"PPO with neighborhood state", exact:"Exact HiGHS MILP",
};
export const label=(value:unknown):string=>String(value??"").split("_").filter(Boolean).map(x=>x==="ppo"?"PPO":x==="aco"?"ACO":x).join(" ").replace(/^./,x=>x.toUpperCase());
export const algorithmName=(a:string)=>algorithmNames[a]??label(a);
export function number(value:unknown):number|null {
  if(value===null||value===undefined||value==="") return null;
  if(typeof value==="boolean") return Number(value);
  if(typeof value!=="number" && typeof value!=="string") return null;
  const n=Number(value);
  return Number.isFinite(n)?n:null;
}
export const format=(x:unknown,digits=2)=>{const v=number(x);return v===null?"—":new Intl.NumberFormat("en",{maximumFractionDigits:digits}).format(v)};
export const percent=(x:unknown)=>{const v=number(x);return v===null?"—":format(v*100,1)+"%"};
export const resultNumber=(m:Row|undefined,keys:string[])=>keys.map(k=>number(m?.[k])).find(x=>x!==null)??null;
export const jobDone=(status:string)=>["completed","failed","cancelled","succeeded","error","done"].includes(status);
export const fetchJson=async<T,>(path:string,init?:RequestInit):Promise<T>=>{
  const r=await fetch(path,init);
  if(!r.ok){
    const failure=await r.json().catch(()=>null);
    const detail=typeof failure?.detail==="string"?failure.detail:
      Array.isArray(failure?.detail)?failure.detail.map((f:Row)=>String(f.msg??"Invalid value")).join(" "):
      typeof failure?.error==="string"?failure.error:null;
    throw new Error(detail??("Request failed ("+r.status+")"));
  }
  return r.json() as Promise<T>;
};
export const post=(data:unknown):RequestInit=>({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
export function activeLegs(rows:Leg[]|undefined,epoch:number):Leg[]{return (rows??[]).filter(x=>x.epoch===undefined||x.epoch<=epoch)}
export function positions(rows:Leg[],fleet:Vessel[],cells:Cell[]):{index:number;coord:Coord}[]{
  const indexed=new Map(cells.map(c=>[c.cell_id,c]));
  return fleet.flatMap((v,index)=>{
    const last=rows.filter(l=>l.vessel===index).at(-1)?.path_lonlat.at(-1);
    const cell=indexed.get(v.start);
    return last?[{index,coord:last}]:cell?[{index,coord:[cell.longitude,cell.latitude] as Coord}]:[];
  });
}
export function materializePlan(plan:Row|undefined,epoch:number,status="planned"):Leg[]{
  if(!Array.isArray(plan?.path_lonlat))return [];
  return (plan.path_lonlat as Coord[][]).flatMap((line,vessel)=>line.length<2?[]:[{path_lonlat:line,vessel,status,epoch}]);
}
export function rowsToCsv(rows:Row[]){
 const keys=[...new Set(rows.flatMap(Object.keys))];
 const escaped=(v:unknown)=>'"'+String(typeof v==="object" && v!==null?JSON.stringify(v):v??"").replaceAll('"','""')+'"';
 return [keys.map(escaped).join(","),...rows.map(r=>keys.map(k=>escaped(r[k])).join(","))].join("\n");
}
export function download(name:string,content:string,type:string){
 const url=URL.createObjectURL(new Blob([content],{type}));
 const a=document.createElement("a"); a.href=url;a.download=name;a.click();
 window.setTimeout(()=>URL.revokeObjectURL(url),5000);
}
export function mixMatrices(p:number[][],i:number[][],weight:number,mode:"combined"|"difference"){
 return p.map((row,y)=>row.map((v,x)=>mode==="combined"?weight*v+(1-weight)*(i[y]?.[x]??0):v-(i[y]?.[x]??0)));
}

