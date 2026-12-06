import {createRoot} from "react-dom/client";
import {useEffect,useState} from "react";
import {fetchJson,MONTHS} from "./data";
import type {Meta,Mission,Result,Row,Spatial} from "./data";
import {ErrorNotice,Loading,MonthSelect,Pill,Panel,useApi} from "./ui";
import type {ResearchIndex} from "./ui";
import {Icon} from "./visuals";
import {MissionForm,MissionResult} from "./mission";
import {Analytics,Comparison,Controller,Intelligence,Methodology,Overview,Pheromones,Simulation} from "./screens";
import {useJobManager} from "./jobs";
import "./styles.css";

const NAV=[
 {id:"overview",name:"Mission overview",icon:"overview",title:"Mission overview",detail:"Inspect monthly surveillance evidence and reference patrol plans for the Arabian Sea."},
 {id:"intelligence",name:"Maritime intelligence",icon:"map",title:"Maritime intelligence",detail:"Explore observed maritime activity, model uncertainty and surveillance task footprints."},
 {id:"planner",name:"Mission planner",icon:"route",title:"Mission planner",detail:"Configure a simulated fleet and solve the coverage-aware patrol optimization problem."},
 {id:"compare",name:"Algorithm comparison",icon:"compare",title:"Algorithm comparison",detail:"Compare research baselines and run algorithms on a shared mission configuration."},
 {id:"trails",name:"Pheromone intelligence",icon:"layers",title:"Pheromone intelligence",detail:"Inspect the independent priority and information trails and the resulting search trajectory."},
 {id:"controller",name:"PPO controller",icon:"brain",title:"PPO controller",detail:"Review checkpoint diagnostics, validation objectives and the policy’s recorded actions."},
 {id:"simulation",name:"Dynamic simulator",icon:"play",title:"Dynamic simulator",detail:"Replay simulated patrol execution, inject operational changes and replan the remaining mission."},
 {id:"research",name:"Research analytics",icon:"chart",title:"Research analytics",detail:"Inspect saved benchmark tables, statistical comparisons and manuscript figures."},
 {id:"methods",name:"Methodology",icon:"book",title:"Methodology",detail:"Consult objective definitions, assumptions, limitations and reproduction instructions."},
];
type Page=typeof NAV[number];
function parsePage():Page{return NAV.find(i=>i.id===location.hash.slice(1))??NAV[0]}
const defaultWeights={priority:.46,information:.44,distance:.10,lateness:.18};
function init(meta:Meta):Mission{
 return {month:meta.months.includes(12)?12:(meta.months.at(-1)??12),algorithm:meta.algorithms.includes("fixed_dual")?"fixed_dual":(meta.algorithms[0]??"fixed_dual"),
  fleet:meta.fleet.map(v=>({...v,terminal:v.terminal??v.start})),weights:meta.weights??defaultWeights,iterations:15,ants:6,seed:42,hard_deadlines:false};
}
const spatialCache=new Map<number,Spatial>();
async function loadMonth(month:number,signal?:AbortSignal){
 if(spatialCache.has(month))return spatialCache.get(month)!;
 const spatial=await fetchJson<Spatial>("/api/spatial/"+month,{signal});
 spatialCache.set(month,spatial);
 return spatial;
}
function Workbench({meta}:{meta:Meta}){
 const [page,setPage]=useState(parsePage);
 const [mission,setMission]=useState<Mission>(()=>init(meta));
 const [monthState,setMonthState]=useState<{value?:Spatial;error?:string;loading:boolean}>({loading:true});
 const [trend,setTrend]=useState<Row[]>([]);
 const [retry,setRetry]=useState(0);
 const manager=useJobManager();
 const research=useApi<ResearchIndex>("/api/research");
 const demo=useApi<Result|{result:Result}>(page.id==="overview"||page.id==="trails"?"/api/demo?month="+mission.month:null);
 const reference=demo.value&&"result" in demo.value?demo.value.result:demo.value;
 useEffect(()=>{
  const listener=()=>setPage(parsePage());window.addEventListener("hashchange",listener);
  return ()=>window.removeEventListener("hashchange",listener);
 },[]);
 useEffect(()=>{
  const abort=new AbortController();
  setMonthState({loading:true});
  loadMonth(mission.month,abort.signal).then(value=>{if(!abort.signal.aborted)setMonthState({value,loading:false})}).catch(error=>{if(!abort.signal.aborted)setMonthState({error:error.message,loading:false})});
  return ()=>abort.abort();
 },[mission.month,retry]);
 useEffect(()=>{
  if(page.id!=="overview"||trend.length)return;
  const abort=new AbortController();
  const t=window.setTimeout(async()=>{
   const outcomes:Row[]=[];
   for(const value of meta.months){
    if(abort.signal.aborted)break;
    try{const dataset=await loadMonth(value,abort.signal);outcomes.push({month:value,priority:dataset.tasks.filter(x=>x.task_type==="priority"||x.task_type==="mixed").length,information:dataset.tasks.filter(x=>x.task_type==="information").length})}
    catch{if(abort.signal.aborted)break;}
   }
   if(!abort.signal.aborted)setTrend(outcomes);
  },450);
  return ()=>{window.clearTimeout(t);abort.abort()};
 },[page.id,meta.months,trend.length]);
 const latest=manager.jobs.plan?.result;
 const shown=latest&&(latest.month===mission.month||latest.month===undefined)?latest:undefined;
 const spatial=monthState.value;
 const datasets=research.value?.datasets??[];
 const go=(id:string)=>{location.hash=id;window.scrollTo({top:0,behavior:"instant"})};
 const simulation=manager.jobs.simulate;
 function runOptimize(){void manager.run("plan","/api/jobs/optimize",mission)}
 function runComparison(algorithms:string[]){void Promise.all(algorithms.map(a=>manager.run("compare:"+a,"/api/jobs/optimize",{...mission,algorithm:a})))}
 function runSimulation(scenario:string,strategy:string,epoch:number){void manager.run("simulate","/api/jobs/simulate",{...mission,scenario,strategy,event_epoch:epoch})}
 function updateSimulation(command:"event"|"replan",args:Row){if(simulation?.id)void manager.run("simulate","/api/jobs/"+encodeURIComponent(simulation.id)+"/"+command,args)}
 function currentPage(){
  if(page.id==="methods")return <Methodology/>;
  if(page.id==="research")return research.loading?<Loading/>:research.error?<ErrorNotice message={research.error} retry={research.retry}/>:<Analytics index={datasets}/>;
  if(page.id==="controller")return <Controller result={shown?.algorithm?.includes("ppo")?shown:undefined} index={datasets}/>;
  if(page.id==="trails")return <Pheromones result={shown??reference} onRun={()=>go("planner")}/>;
  if(!spatial)return monthState.loading?<Loading label="Loading the monthly maritime grid…"/>:<ErrorNotice message={monthState.error??"No spatial data was returned."} retry={()=>setRetry(x=>x+1)}/>;
  if(page.id==="overview")return <Overview spatial={spatial} month={mission.month} meta={meta} latest={shown} demo={reference} trend={trend} onPlan={()=>go("planner")} onExplore={()=>go("intelligence")}/>;
  if(page.id==="intelligence")return <Intelligence spatial={spatial} month={mission.month}/>;
  if(page.id==="compare")return <Comparison meta={meta} mission={mission} spatial={spatial} jobs={manager.jobs} index={datasets} onRun={runComparison}/>;
  if(page.id==="simulation")return <Simulation mission={mission} meta={meta} spatial={spatial} job={simulation?.result?.month===undefined||simulation.result.month===mission.month?simulation:undefined} busy={manager.busy.includes("simulate")} onStart={runSimulation} cancel={()=>void manager.cancel("simulate")} onEvent={(scenario,epoch)=>updateSimulation("event",{scenario,epoch})} onReplan={epoch=>updateSimulation("replan",{epoch})}/>;
  return <div className="page-stack">
   <Panel title="Mission configuration" subtitle="Patrol assignments use a simulated fleet and land-filtered water graph.">
    <MissionForm mission={mission} meta={meta} spatial={spatial} onChange={setMission} onSubmit={runOptimize} busy={manager.busy.includes("plan")} job={manager.jobs.plan} cancel={()=>void manager.cancel("plan")}/>
   </Panel>
   {shown?<MissionResult mission={mission} spatial={spatial} result={shown}/>:<Panel title="Patrol area" subtitle="Surveillance tasks and starting locations for the configured mission."><div className="planner-map"><OverviewPreview spatial={spatial} mission={mission}/></div></Panel>}
  </div>;
 }
 return <div className="app-shell">
  <aside className="sidebar">
   <a className="brand" href="#overview"><span className="brand-icon"><Icon name="anchor" size={23}/></span><span><strong>MARIS</strong><small>Surveillance research</small></span></a>
   <nav aria-label="Main navigation">
    <div className="nav-group"><span>Mission workspace</span>{NAV.slice(0,4).map(item=><a key={item.id} href={"#"+item.id} aria-current={page.id===item.id?"page":undefined}><Icon name={item.icon}/>{item.name}</a>)}</div>
    <div className="nav-group"><span>Research tools</span>{NAV.slice(4).map(item=><a key={item.id} href={"#"+item.id} aria-current={page.id===item.id?"page":undefined}><Icon name={item.icon}/>{item.name}</a>)}</div>
   </nav>
   <footer className="sidebar-footer"><span>Arabian Sea</span><small>2022 · Research simulation</small></footer>
  </aside>
  <main>
   <header className="topbar"><div className="work-label"><span className="region-mark"><Icon name="map" size={15}/></span><span>Arabian Sea <em>Research workspace</em></span></div>
   <div className="row-actions"><Pill tone="info">Offline marine graph</Pill><MonthSelect month={mission.month} months={meta.months} onChange={month=>setMission(m=>({...m,month}))}/></div></header>
   <div className="main-content"><header className="page-heading"><div><h1>{page.title}</h1><p>{page.detail}</p></div></header>
   {manager.error&&<div className="job-error"><ErrorNotice message={manager.error}/><button className="button subtle" onClick={manager.clearError}>Dismiss</button></div>}
   {currentPage()}
   <footer className="main-footer">MARIS · Maritime Adaptive Reconnaissance and Intelligence System<span>Simulation results and historical research data</span></footer></div>
  </main>
 </div>;
}
import {MapView} from "./visuals";
function OverviewPreview({spatial,mission}:{spatial:Spatial;mission:Mission}){return <MapView data={spatial} fleet={mission.fleet}/>}

function App(){
 const metadata=useApi<Meta>("/api/meta");
 if(metadata.loading)return <div className="startup"><Icon name="anchor" size={32}/><h1>MARIS</h1><Loading label="Connecting to the research workspace…"/></div>;
 if(metadata.error||!metadata.value)return <div className="startup"><Icon name="anchor" size={32}/><h1>MARIS</h1><ErrorNotice message={metadata.error??"No mission metadata was returned."} retry={metadata.retry}/></div>;
 return <Workbench meta={metadata.value}/>;
}
createRoot(document.getElementById("root")!).render(<App/>);

