import {useEffect,useMemo,useState} from "react";
import {activeLegs,algorithmName,download,fetchJson,format,label,materializePlan,mixMatrices,MONTHS,number,percent,positions,post,rowsToCsv,LAYERS} from "./data";
import type {Cell,Dataset,Figure,Job,Leg,Meta,Mission,Result,Row,Spatial,Task} from "./data";
import {CellDetails,JobProgress,MetricCards} from "./mission";
import {DataExplorer,Empty,ErrorNotice,ExportRows,Field,Gallery,Loading,missionColumns,Panel,Pill,Stat,Table,useApi} from "./ui";
import type {ResearchIndex} from "./ui";
import {Icon,LineChart,MapView,Matrix} from "./visuals";

export function Overview({spatial,month,demo,latest,meta,onPlan,onExplore,trend}:{spatial:Spatial;month:number;demo?:Result;latest?:Result;meta:Meta;onPlan:()=>void;onExplore:()=>void;trend:Row[]}){
 const result=latest??demo;
 return <div className="page-stack">
 <div className="stats">
  <Stat title="Surveillance tasks" value={spatial.tasks.length} description={MONTHS[month-1]+" 2022 screening"} tone="emphasis"/>
  <Stat title="Priority and mixed" value={spatial.tasks.filter(t=>t.task_type==="priority"||t.task_type==="mixed").length} description="Deadline-sensitive tasks"/>
  <Stat title="Information tasks" value={spatial.tasks.filter(t=>t.task_type==="information").length} description="Observation candidates"/>
  <Stat title="Marine grid cells" value={format(spatial.cells.length,0)} description="0.5° spatial grid"/>
 </div>
 <div className="overview-grid">
 <Panel title="Surveillance priority" subtitle="Causal monthly SPI across the Arabian Sea." action={<button className="button subtle" onClick={onExplore}><Icon name="layers" size={16}/> Explore layers</button>}>
  <MapView data={spatial} interactive={false} routes={result?.routes} fleet={result?.routes?.length?meta.fleet:[]}/>
 </Panel>
 <aside className="page-stack overview-aside">
 <Panel title="Mission brief" subtitle={latest?"Latest interactive optimization":demo?"Saved reference plan":"Active simulated fleet"}>
  {result?.metrics?<div className="brief-objective"><span>Common objective</span><strong>{format(result.metrics.objective,4)}</strong><span>{algorithmName(String(result.algorithm??""))}</span></div>:<Empty>Run the planner to evaluate this month’s patrol mission.</Empty>}
  <div className="brief-list">{[
    ["Planned priority",percent(result?.metrics?.priority_coverage)],
    ["Planned information",format(result?.metrics?.information_nats,3)+" nats"],
    ["Patrol distance",format(result?.metrics?.distance_km,1)+" km"],
    ["Constraint violations",format(result?.metrics?.violations,0)],
  ].map(([k,v])=><div key={k}><span>{k}</span><strong>{v}</strong></div>)}</div>
  <button className="button primary wide" onClick={onPlan}><Icon name="route" size={17}/> Open mission planner</button>
 </Panel>
 <Panel title="Reference fleet" subtitle="Research staging locations and modeled endurance.">
  <div className="brief-list">{meta.fleet.map((v,i)=><div key={i}><span>{v.name} · {v.start}</span><strong>{v.endurance_hours} h</strong></div>)}</div>
 </Panel>
 </aside>
 </div>
 {trend.length>0&&<Panel title="Monthly surveillance trend" subtitle="Number of exported priority and information tasks by decision month.">
  <LineChart traces={[{label:"Priority and mixed",values:trend,x:"month",y:"priority"},{label:"Information",values:trend,x:"month",y:"information"}]} axisLabel="Decision month (2022)" yLabel="Tasks"/>
 </Panel>}
 </div>;
}

export function Intelligence({spatial,month}:{spatial:Spatial;month:number}){
 const [layer,setLayer]=useState("spi");
 const [second,setSecond]=useState("expected_information_gain_nats");
 const [split,setSplit]=useState(false);
 const [tasks,setTasks]=useState(true);
 const [opacity,setOpacity]=useState(.92);
 const [cell,setCell]=useState<Cell>();
 const [task,setTask]=useState<Task>();
 useEffect(()=>{setCell(undefined);setTask(undefined)},[month]);
 const selectLayer=(value:string,onChange:(x:string)=>void)=><select value={value} onChange={e=>onChange(e.target.value)}>{Object.entries(LAYERS).map(([key,s])=><option key={key} value={key}>{s.name}</option>)}</select>;
 const map=(field:string)=><MapView data={spatial} layer={field} selected={cell?.cell_id} selectedTask={task?.task_id} opacity={opacity} tasks={tasks}
  onCell={c=>{setTask(undefined);setCell(c)}} onTask={t=>{setCell(undefined);setTask(t)}}/>;
 function exportLayer(){
  const table=spatial.cells.map(c=>({cell_id:c.cell_id,latitude:c.latitude,longitude:c.longitude,[layer]:c[layer],...(split?{[second]:c[second]}:{})}));
  download("maris-layer-"+month+".csv",rowsToCsv(table),"text/csv");
 }
 return <div className="map-layout"><Panel title="Marine intelligence layers" subtitle="Choose a normalized or source-data layer. Select any cell to view its exact values." action={<button className="button subtle" onClick={exportLayer}><Icon name="download" size={16}/> Export view</button>}>
 <div className="filter-row map-filter"><Field label="Primary layer">{selectLayer(layer,setLayer)}</Field>
 {split&&<Field label="Second layer">{selectLayer(second,setSecond)}</Field>}
 <Field label={"Layer opacity "+Math.round(opacity*100)+"%"}><input type="range" min=".1" max="1" step=".05" value={opacity} onChange={e=>setOpacity(Number(e.target.value))}/></Field>
 <label className="check"><input type="checkbox" checked={tasks} onChange={e=>setTasks(e.target.checked)}/> Task markers</label>
 <label className="check"><input type="checkbox" checked={split} onChange={e=>setSplit(e.target.checked)}/> Compare layers</label>
 </div><div className={split?"split-map":""}>{map(layer)}{split&&map(second)}</div>
 </Panel><Panel title="Cell and task inspector"><CellDetails cell={cell} task={task} spatial={spatial}/></Panel></div>;
}

export function Comparison({meta,mission,jobs,onRun,spatial,index}:{meta:Meta;mission:Mission;jobs:Record<string,Job>;onRun:(algorithms:string[])=>void;spatial:Spatial;index:Dataset[]}){
 const [selected,setSelected]=useState(["traditional_aco","fixed_dual"]);
 const [tab,setTab]=useState("interactive");
 const complete=Object.entries(jobs).filter(([key,val])=>key.startsWith("compare:")&&val.result?.metrics).map(([key,val])=>({name:key.slice(8),data:val.result!})).filter(x=>x.data.month===undefined||x.data.month===mission.month);
 const rows=complete.map(({name,data})=>({algorithm:name,...data.metrics}));
 const busy=Object.entries(jobs).some(([key,val])=>key.startsWith("compare:")&&["queued","running"].includes(val.status));
 const first=rows[0] as Row|undefined;
 const diffs=rows.map(r=>({algorithm:r.algorithm,delta_objective:(number((r as Row).objective)??0)-(number(first?.objective)??0),delta_km:(number((r as Row).distance_km)??0)-(number(first?.distance_km)??0)}));
 const recent=Object.entries(jobs).filter(([key])=>key.startsWith("compare:"));
 const saved=index.find(d=>/static|compare|bench/i.test(d.id))?.id;
 return <div className="page-stack"><div className="segmented" role="group" aria-label="Comparison data source">
 <button className={tab==="interactive"?"active":""} onClick={()=>setTab("interactive")}>Interactive runs</button>
 <button className={tab==="saved"?"active":""} onClick={()=>setTab("saved")}>Saved benchmarks</button></div>
 {tab==="saved"?<DataExplorer index={index} initial={saved}/>:<>
 <Panel title="Shared mission setup" subtitle="Each selected algorithm receives the current planner inputs and random seed.">
  <div className="selection-grid">{meta.algorithms.filter(a=>a!=="exact").map(a=><label className="check" key={a}><input type="checkbox" checked={selected.includes(a)} onChange={e=>setSelected(old=>e.target.checked?[...old,a]:old.filter(x=>x!==a))}/>{algorithmName(a)}</label>)}</div>
  <div className="row-actions"><button className="button primary" disabled={!selected.length||busy} onClick={()=>onRun(selected)}>{busy?"Comparison running…":"Run paired comparison"}</button>
  {recent.map(([key,j])=><span className="inline-status" key={key}>{algorithmName(key.slice(8))} <JobProgress job={j}/></span>)}</div>
 </Panel>
 <Panel title="Interactive comparison" subtitle="One shared mission and seed. Statistical analyses are under Research analytics.">
  <Table rows={rows} columns={missionColumns}/>
 </Panel>
 {rows.length>1&&<Panel title="Differences from the first result"><Table rows={diffs}/></Panel>}
 {!!complete.length&&<Panel title="Convergence"><LineChart traces={complete.map(({name,data})=>({label:algorithmName(name),values:data.convergence??[],x:(data.convergence?.[0]?.evaluations?"evaluations":"iteration"),y:"objective"}))} axisLabel="Search progress (evaluations when recorded)" yLabel="Objective"/></Panel>}
 {!!complete.length&&<div className="split-map comparison-maps">{complete.map(({name,data})=><Panel key={name} title={algorithmName(name)}><MapView data={spatial} routes={data.routes} fleet={mission.fleet} small interactive={false}/></Panel>)}</div>}
 </>}
 </div>;
}

export function Pheromones({result,onRun}:{result?:Result;onRun:()=>void}){
 const [frame,setFrame]=useState(0);
 const history=result?.pheromones??[];
 useEffect(()=>setFrame(Math.max(0,history.length-1)),[history.length,result]);
 if(!history.length)return <Panel title="Pheromone matrices"><Empty>Run an ACO mission in the planner to inspect its saved search states.</Empty><button className="button primary" onClick={onRun}>Open mission planner</button></Panel>;
 const entry=history[Math.min(history.length-1,frame)];
 const trace=result?.convergence??[];
 const action=trace.filter(x=>(number(x.iteration)??0)<=entry.iteration).at(-1);
 const lambda=number(action?.mixing??action?.lambda)??(entry.information?.length?null:1);
 const p=entry.priority??[],i=entry.information??[];
 const scale=Math.max(1e-9,...[...p,...i].map(row=>Math.max(...row.map(Math.abs))));
 return <div className="page-stack"><Panel title="Arc-memory snapshots" subtitle="Rows represent originating tasks or staging nodes. Columns represent destinations." action={<Pill tone="info">Iteration {entry.iteration}</Pill>}>
 <div className="filter-row">
 <Field label="Saved iteration"><input type="range" min="0" max={Math.max(0,history.length-1)} value={frame} onChange={e=>setFrame(Number(e.target.value))}/></Field>
 <div className="detail-inline"><span>Priority mixing</span><strong>{format(lambda,3)}</strong></div>
 <div className="detail-inline"><span>Current objective</span><strong>{format(action?.objective,5)}</strong></div>
 </div><div className="matrix-grid">
  <Matrix data={p} title="Priority memory" range={scale}/><Matrix data={i} title="Information memory" range={scale}/>
  {i.length>0&&lambda!==null&&<><Matrix data={mixMatrices(p,i,lambda,"combined")} title="Combined memory" range={scale}/><Matrix data={mixMatrices(p,i,lambda,"difference")} title="Priority minus information" range={scale} diverging/></>}
 </div><p className="provenance">The two trails reinforce normalized priority and information returns along eligible arcs. The mixing coefficient changes their influence on transition probabilities.</p>
 </Panel><div className="split-map">
 <Panel title="Memory specialization"><LineChart traces={[
  {label:"Priority diversity",values:trace,x:"iteration",y:"priority_diversity"},
  {label:"Information diversity",values:trace,x:"iteration",y:"information_diversity"},
  {label:"Matrix divergence",values:trace,x:"iteration",y:"matrix_divergence"},
 ]} axisLabel="Search iteration" yLabel="Diversity / divergence"/></Panel>
 <Panel title="Objective and trail updates"><LineChart traces={[{label:"Incumbent objective",values:trace,x:"iteration",y:"objective"}, {label:"Reinforcement / evaporation",values:trace,x:"iteration",y:"reinforcement_evaporation_ratio"}]} axisLabel="Search iteration" yLabel="Recorded value"/></Panel>
 </div><Panel title="Search log"><Table rows={trace}/></Panel></div>;
}

function matching(index:Dataset[],pattern:RegExp){return index.find(d=>pattern.test(d.id));}
function useDataset(entry:Dataset|undefined){const t=useApi<Dataset>(entry&&!entry.rows?"/api/research/"+encodeURIComponent(entry.id):null);return entry?.rows??t.value?.rows??[]}
function getFigureList(value:unknown):Figure[]{
 if(Array.isArray(value))return value as Figure[];
 if(value&&typeof value==="object"&&"figures" in value&&Array.isArray(value.figures))return value.figures as Figure[];
 return [];
}
export function Controller({result,index}:{result?:Result;index:Dataset[]}){
 const training=useDataset(matching(index,/ppo.*train|train.*ppo|ppo_history/));
 const validation=useDataset(matching(index,/ppo.*val|val.*ppo/));
 const saved=useDataset(matching(index,/controller|ppo.*action/));
 const trace=result?.action_history??result?.convergence??saved;
 const actions=trace.filter(row=>row.mixing!==undefined||row.lambda!==undefined);
 const latest=actions.at(-1);
 const reward=training.map((r,i)=>({...r,step:r.step??r.timesteps??r.total_timesteps??i,reward:r.reward??r.mean_reward??r.episode_reward??r.mean_search_reward}));
 const trainingLabels=[...new Set(reward.map(r=>String((r as Row).variant??(r as Row).algorithm??"Recorded PPO")))];
 return <div className="page-stack">
 <div className="stats">
 <Stat title="Priority mixing λ" value={format(latest?.mixing??latest?.lambda,4)} description="Priority versus information trail"/>
 <Stat title="Priority evaporation ρₚ" value={format(latest?.priority_evaporation,4)} description="Priority memory decay"/>
 <Stat title="Information evaporation ρᵢ" value={format(latest?.information_evaporation,4)} description="Information memory decay"/>
 <Stat title="Controller records" value={actions.length} description={result?"Latest mission trace":"Saved research trace"}/>
 </div>
 <div className="split-map">
 <Panel title="Controller actions" subtitle="Recorded policy outputs during search, interpreted alongside optimization progress."><LineChart traces={[
  {label:"Priority mixing",values:actions,x:"iteration",y:actions[0]?.mixing!==undefined?"mixing":"lambda"},
  {label:"Priority evaporation",values:actions,x:"iteration",y:"priority_evaporation"},
  {label:"Information evaporation",values:actions,x:"iteration",y:"information_evaporation"},
 ]} axisLabel="Iteration" yLabel="Controller action"/></Panel>
 <Panel title="Training reward" subtitle="Recorded training summaries, grouped by controller representation."><LineChart traces={trainingLabels.map(text=>({label:label(text),values:reward.filter(r=>String((r as Row).variant??(r as Row).algorithm??"Recorded PPO")===text),x:"step",y:"reward"}))} axisLabel="Training exposures" yLabel="Recorded reward"/></Panel>
 </div>
 <Panel title="Policy state and actions" subtitle="Use observed state and action traces to assess adaptation. The trace gives no causal explanation of internal policy behavior."><Table rows={result?.states??actions}/></Panel>
 <Panel title="Validation and reference policies"><Table rows={validation}/></Panel>
 </div>;
}

type StateFrame={epoch:number;executed?:Leg[];planned?:Leg[];cancelled?:Leg[];observations?:Row[];
 spatial_updates?:Row[];vessels?:{vessel:number;latitude:number;longitude:number;remaining_endurance:number}[];
 metrics?:Row};
export function Simulation({mission,meta,spatial,job,busy,onStart,onEvent,onReplan,cancel}:{mission:Mission;meta:Meta;spatial:Spatial;job?:Job;busy:boolean;onStart:(scenario:string,strategy:string,epoch:number)=>void;onEvent:(s:string,e:number)=>void;onReplan:(e:number)=>void;cancel:()=>void}){
 const [scenario,setScenario]=useState(meta.scenarios.includes("stable")?"stable":meta.scenarios[0]??"stable");
 const [strategy,setStrategy]=useState(meta.strategies.includes("adaptive")?"adaptive":meta.strategies[0]??"adaptive");
 const [step,setStep]=useState(0);
 const [playing,setPlaying]=useState(false);
 const [layer,setLayer]=useState("expected_information_gain_nats");
 const [event,setEvent]=useState(meta.scenarios.find(s=>s==="emerging_priority")??meta.scenarios[0]??"stable");
 const result=job?.result;
 const epochs=result?.trajectory??[];
 const maximum=Math.max(0,...epochs.map(e=>number(e.epoch)??0));
 const clock=epochs.find(e=>e.epoch===step)??epochs.at(Math.min(step,epochs.length-1));
 const executed=activeLegs(result?.executed,step);
 const snapshots=(result?.plans??[]).filter(p=>(number(p.epoch)??0)<=step);
 const latestPlan=snapshots.at(-1);
 const selections=useApi<StateFrame>(result&&job?.id?"/api/jobs/"+encodeURIComponent(job.id)+"/state?epoch="+step:null);
 const current=selections.value?.epoch===step?selections.value:undefined;
 function setCursor(next:number,announce=false){
   const target=Math.max(0,Math.min(maximum,next));
   setStep(target);
   if(announce&&job?.id)void fetchJson("/api/jobs/"+encodeURIComponent(job.id)+"/advance",post({epoch:target})).catch(()=>undefined);
 }
 useEffect(()=>{setStep(0);setPlaying(false)},[job?.id]);
 useEffect(()=>{
  if(!playing||step>=maximum){if(playing&&step>=maximum)setPlaying(false);return}
  const t=window.setTimeout(()=>setStep(i=>Math.min(maximum,i+1)),950);
  return()=>window.clearTimeout(t);
 },[step,playing,maximum]);
 const observations=current?.observations??(result?.observations??[]).filter(r=>(number(r.epoch)??0)<=step);
 const routes=(current?.executed??executed).map(r=>({...r,status:"executed"}));
 const future=current?.planned??materializePlan(latestPlan,step);
 const previousPlan=snapshots.at(-2);
 const cancelled=current?.cancelled??(latestPlan&&previousPlan&&latestPlan.epoch===step?materializePlan(previousPlan,step,"cancelled"):[]);
 const updates=new Map((current?.spatial_updates??[]).map(r=>[r.cell_id,r]));
 const mapData=updates.size?{...spatial,cells:spatial.cells.map(c=>({...c,...updates.get(c.cell_id)}))}:spatial;
 const vesselPositions=current?.vessels?.map(v=>({index:v.vessel,coord:[v.longitude,v.latitude] as [number,number]}));
 const endurance=current?.vessels?.map(v=>v.remaining_endurance)??(Array.isArray(latestPlan?.remaining_endurance)?latestPlan.remaining_endurance:[]);
 const metrics=current?.metrics??clock??(step===maximum?result?.metrics:undefined);
 const branchEpoch=step+1;
 const canBranch=branchEpoch<=maximum&&branchEpoch<6;
 return <div className="page-stack"><Panel title="Mission simulator" subtitle="Simulated patrol observations update the research state after executed service." action={<Pill tone="warn">Research simulation</Pill>}>
  <div className="filter-row">
   <Field label="Starting scenario"><select value={scenario} onChange={e=>setScenario(e.target.value)}>{meta.scenarios.map(a=><option key={a} value={a}>{label(a)}</option>)}</select></Field>
   <Field label="Replanning schedule"><select value={strategy} onChange={e=>setStrategy(e.target.value)}>{meta.strategies.map(a=><option key={a} value={a}>{label(a)}</option>)}</select></Field>
   <button className="button primary" disabled={busy} onClick={()=>onStart(scenario,strategy,1)}>{busy?"Simulating…":"Start simulation"}</button>
   {busy&&<button className="button subtle" onClick={cancel}>Cancel</button>}
   {job&&<JobProgress job={job}/>}
 </div>
 </Panel>
 {result?<><MetricCards metrics={metrics} planned={false}/><div className="map-layout"><Panel title="Mission replay" subtitle="Solid paths were executed. Dashed lines show the remaining plan. Dotted coral paths mark cancelled plans.">
  <div className="filter-row playback">
   <button className="button subtle" onClick={()=>setPlaying(p=>!p)} disabled={step>=maximum&&!playing}><Icon name={playing?"pause":"play"} size={15}/>{playing?"Pause":"Play"}</button>
   <button className="button subtle" onClick={()=>setCursor(step+1,true)} disabled={step>=maximum}><Icon name="step" size={15}/> Step</button>
   <button className="button subtle" onClick={()=>{setPlaying(false);setCursor(0,true)}}><Icon name="reset" size={15}/> Reset</button>
   <Field label={"Epoch "+step+" of "+maximum}><input type="range" min={0} max={maximum} value={step} onChange={e=>{setPlaying(false);setCursor(Number(e.target.value),true)}}/></Field>
   <Field label="Map layer"><select value={layer} onChange={e=>setLayer(e.target.value)}>{Object.entries(LAYERS).map(([k,v])=><option key={k} value={k}>{v.name}</option>)}</select></Field>
  </div>
  <MapView data={mapData} layer={layer} fleet={mission.fleet} routes={[...cancelled,...future,...routes]} positions={vesselPositions??positions(executed,mission.fleet,spatial.cells)}
    covered={observations.map(v=>String(v.cell_id??"")).filter(Boolean)}/>
 </Panel>
 <Panel title="Events and remaining resources" subtitle="Branch at the next decision epoch, preserving service already shown.">
  <div className="controls"><Field label="Inject event" wide><select value={event} onChange={e=>setEvent(e.target.value)}>{meta.scenarios.map(a=><option key={a} value={a}>{label(a)}</option>)}</select></Field></div>
  <div className="row-actions"><button className="button primary" disabled={busy||!canBranch||(event==="sequential_changes"&&branchEpoch>=5)} onClick={()=>{setPlaying(false);onEvent(event,branchEpoch)}}>Apply event</button><button className="button subtle" disabled={busy||!canBranch} onClick={()=>{setPlaying(false);onReplan(branchEpoch)}}>Replan</button></div>
  <div className="brief-list"><div><span>Mission clock</span><strong>{format(clock?.clock_hours??clock?.time_hours,2)} h</strong></div><div><span>Observed cells</span><strong>{observations.length}</strong></div>
  <div><span>Posterior variance reduction</span><strong>{format(metrics?.modeled_variance_reduction??metrics?.posterior_variance_reduction,6)}</strong></div>
  {endurance.map((v,i)=><div key={i}><span>{mission.fleet[i]?.name??("Vessel "+(i+1))}</span><strong>{format(v,1)} h left</strong></div>)}</div>
 </Panel></div>
 <Panel title="Observation updates through this epoch"><Table rows={observations}/></Panel>
 <Panel title="Replanning history"><Table rows={epochs}/></Panel>
 </>:<Empty>Start a mission to inspect its route execution, simulated events, and observation history.</Empty>}
 </div>;
}
export function Analytics({index}:{index:Dataset[]}){
 const tabs=["Results explorer","Figure gallery"];
 const [tab,setTab]=useState(tabs[0]);
 const assets=useApi<unknown>(tab==="Figure gallery"?"/api/figures":null);
 return <div className="page-stack"><div className="segmented" role="group" aria-label="Research view">
 {tabs.map(t=><button key={t} onClick={()=>setTab(t)} className={tab===t?"active":""}>{t}</button>)}</div>
 {tab==="Results explorer"?<DataExplorer index={index}/>:assets.loading?<Loading/>:assets.error?<ErrorNotice message={assets.error} retry={assets.retry}/>:<Gallery figures={getFigureList(assets.value)}/>}
 </div>;
}
type Doc={text:string;title?:string};
function TextDoc({source}:{source:string}){
 const chunks=source.split(/\r?\n\s*\n/);
 return <article className="doc-text">{chunks.map((chunk,i)=>{
  if(chunk.startsWith("# ")){return <h2 key={i}>{chunk.slice(2)}</h2>}
  if(chunk.startsWith("## ")){return <h3 key={i}>{chunk.slice(3)}</h3>}
  if(chunk.startsWith("### ")){return <h4 key={i}>{chunk.slice(4)}</h4>}
  if(chunk.startsWith("\\[")||chunk.startsWith("~~~")||chunk.startsWith("```")||chunk.startsWith("|"))return <pre key={i}>{chunk}</pre>;
  if(/^[-*] /.test(chunk))return <ul key={i}>{chunk.split(/\r?\n/).filter(x=>/^[-*] /.test(x)).map((l,j)=><li key={j}>{l.slice(2)}</li>)}</ul>;
  return <p key={i}>{chunk}</p>;
 })}</article>
}
export function Methodology(){
 const docs=[
  ["final_methodology","Mathematical methodology"],["data_limitations","Data and limitations"],["final_project_report","Execution report"],["readme","Reproduction commands"],
 ];
 const [doc,setDoc]=useState(docs[0][0]);
 const content=useApi<Doc>("/api/docs/"+doc);
 return <div className="page-stack">
 <Panel title="Decision model and observation updates" subtitle="Common objective and governing relationships from the project methodology.">
 <div className="formula-grid">
  <div><span>Fleet objective</span><math display="block" aria-label="Maximum weighted priority and information less distance and lateness"><mtext>maximize</mtext><mspace width=".7em"/><mi>J</mi><mo>=</mo><msub><mi>w</mi><mi>P</mi></msub><msub><mi>C</mi><mi>P</mi></msub><mo>+</mo><msub><mi>w</mi><mi>I</mi></msub><msub><mi>C</mi><mi>I</mi></msub><mo>−</mo><msub><mi>w</mi><mi>D</mi></msub><msub><mi>C</mi><mi>D</mi></msub><mo>−</mo><msub><mi>w</mi><mi>L</mi></msub><msub><mi>C</mi><mi>L</mi></msub></math></div>
  <div><span>Dual pheromone mixing</span><math display="block" aria-label="Combined pheromone equals lambda times priority memory plus one minus lambda times information memory"><msup><mi>τ</mi><mo>*</mo></msup><mo>=</mo><mi>λ</mi><msub><mi>τ</mi><mi>P</mi></msub><mo>+</mo><mo>(</mo><mn>1</mn><mo>−</mo><mi>λ</mi><mo>)</mo><msub><mi>τ</mi><mi>I</mi></msub></math></div>
  <div><span>Expected information gain</span><math display="block" aria-label="Information equals one half times the log of one plus variance divided by noise"><mi>I</mi><mo>=</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mi>ln</mi><mo>(</mo><mn>1</mn><mo>+</mo><mfrac><mi>v</mi><mi>r</mi></mfrac><mo>)</mo></math></div>
 </div>
 </Panel>
 <Panel title="Project documentation" action={<a className="button subtle" href={"/api/docs/"+doc+"?download=1"} download={doc+".md"}><Icon name="download" size={15}/> Markdown</a>}>
  <div className="segmented">{docs.map(([id,name])=><button key={id} className={id===doc?"active":""} onClick={()=>setDoc(id)}>{name}</button>)}</div>
  {content.loading?<Loading/>:content.error?<ErrorNotice message={content.error} retry={content.retry}/>:<TextDoc source={content.value?.text??""}/>}
 </Panel>
 </div>;
}

