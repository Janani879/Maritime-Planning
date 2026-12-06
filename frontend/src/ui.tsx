import {useEffect,useState} from "react";
import type {ReactNode} from "react";
import {algorithmName,download,fetchJson,format,label,percent,rowsToCsv,MONTHS} from "./data";
import type {Dataset,Figure,Row} from "./data";
import {Icon} from "./visuals";

export function useApi<T>(url:string|null){
 const [state,setState]=useState<{value?:T;error?:string;loading:boolean}>({loading:!!url});
 const [retry,setRetry]=useState(0);
 useEffect(()=>{
  if(!url){setState({loading:false});return}
  const abort=new AbortController();
  setState({loading:true});
  fetchJson<T>(url,{signal:abort.signal}).then(value=>setState({value,loading:false})).catch(e=>{if(!abort.signal.aborted)setState({error:e.message,loading:false})});
  return ()=>abort.abort();
 },[url,retry]);
 return {...state,retry:()=>setRetry(i=>i+1)};
}
export function Panel({title,subtitle,action,children,className=""}:{title?:string;subtitle?:string;action?:ReactNode;children:ReactNode;className?:string}){
 return <section className={"panel "+className}>{(title||action)&&<header className="panel-head"><div>{title&&<h2>{title}</h2>}{subtitle&&<p>{subtitle}</p>}</div>{action}</header>}{children}</section>;
}
export function Empty({children}:{children:ReactNode}){return <div className="empty">{children}</div>}
export function ErrorNotice({message,retry}:{message:string;retry?:()=>void}){
 return <div className="error" role="alert"><strong>Request unavailable</strong><span>{message}</span>{retry&&<button className="button" type="button" onClick={retry}>Retry</button>}</div>;
}
export function Loading({label:caption="Loading research data…"}:{label?:string}){
 return <div className="loading" role="status"><span className="spinner" aria-hidden="true"/>{caption}</div>;
}
export function Pill({children,tone="quiet"}:{children:ReactNode;tone?:"quiet"|"ok"|"warn"|"info"}){
 return <span className={"pill "+tone}>{children}</span>;
}
export function Stat({title,value,description,tone}:{title:string;value:ReactNode;description?:string;tone?:string}){
 return <div className={"stat "+(tone??"")}><span>{title}</span><strong>{value}</strong>{description&&<small>{description}</small>}</div>;
}
export function Field({label:caption,children,wide=false}:{label:string;children:ReactNode;wide?:boolean}){
 return <label className={"field "+(wide?"field-wide":"")}><span>{caption}</span>{children}</label>;
}
export const MonthSelect=({month,months,onChange}:{month:number;months:number[];onChange:(month:number)=>void})=>
 <select aria-label="Observation month" value={month} onChange={e=>onChange(Number(e.target.value))}>{months.map(x=><option key={x} value={x}>{MONTHS[x-1]} 2022</option>)}</select>;
export type Column={key:string;label?:string;format?:(value:unknown,row:Row)=>ReactNode};
export function Table({rows,columns,limit=15,onRow}:{rows:Row[];columns?:Column[];limit?:number;onRow?:(row:Row)=>void}){
 const [page,setPage]=useState(1);
 useEffect(()=>setPage(1),[rows,limit]);
 if(!rows.length)return <Empty>No records match the current selection.</Empty>;
 const keys=columns??Object.keys(rows[0]).slice(0,12).map(key=>({key} as Column));
 const start=(page-1)*limit;
 function value(v:unknown,key:string){
  if(v===null||v===undefined)return "—";
  if(key==="algorithm"||key==="control")return algorithmName(String(v));
  if(typeof v==="number")return format(v,5);
  if(typeof v==="boolean")return v?"Yes":"No";
  if(typeof v==="object")return JSON.stringify(v);
  return String(v);
 }
 return <div className="table-block"><div className="table-scroll"><table>
 <thead><tr>{keys.map(k=><th key={k.key}>{k.label??label(k.key)}</th>)}</tr></thead>
 <tbody>{rows.slice(start,start+limit).map((r,i)=><tr key={i} className={onRow?"clickable":""} onClick={onRow?()=>onRow(r):undefined}>
 {keys.map(k=><td key={k.key}>{k.format?k.format(r[k.key],r):value(r[k.key],k.key)}</td>)}</tr>)}</tbody>
 </table></div>{rows.length>limit&&<div className="pagination"><span>{format(start+1,0)}–{format(Math.min(start+limit,rows.length),0)} of {format(rows.length,0)}</span><button className="button subtle" onClick={()=>setPage(i=>i-1)} disabled={page<=1}>Previous</button><button className="button subtle" onClick={()=>setPage(i=>i+1)} disabled={start+limit>=rows.length}>Next</button></div>}</div>;
}
export function ExportRows({rows,name}:{rows:Row[];name:string}){
 return <div className="row-actions">
  <button className="button subtle" type="button" disabled={!rows.length} onClick={()=>download(name+".csv",rowsToCsv(rows),"text/csv")}><Icon name="download" size={15}/> CSV</button>
  <button className="button subtle" type="button" disabled={!rows.length} onClick={()=>download(name+".json",JSON.stringify(rows,null,2),"application/json")}>JSON</button>
 </div>;
}
export type ResearchIndex={datasets:Dataset[]};
export function DataExplorer({index,initial}:{index:Dataset[];initial?:string}){
 const [dataset,setDataset]=useState(initial??index[0]?.id??"");
 const entry=index.find(d=>d.id===dataset)??index[0];
 const loaded=useApi<Dataset>(entry&&!entry.rows?"/api/research/"+encodeURIComponent(entry.id):null);
 const rows=entry?.rows??loaded.value?.rows??[];
 const [where,setWhere]=useState<Record<string,string>>({});
 const filterKeys=["algorithm","scenario","month","complexity","size","fleet","fleet_name","fleet_configuration","seed","strategy"].filter(key=>rows.some(x=>x[key]!==undefined&&x[key]!==null));
 const filters=rows.filter(row=>filterKeys.every(key=>!where[key]||String(row[key])===where[key]));
 return <Panel title="Research result tables" subtitle="Filter observed results within a saved experimental dataset." action={<ExportRows rows={filters} name={entry?.id??"results"}/>}>
  {index.length?<><div className="filter-row">
  <Field label="Dataset"><select value={entry?.id??""} onChange={e=>{setDataset(e.target.value);setWhere({})}}>{index.map(d=><option key={d.id} value={d.id}>{d.label}</option>)}</select></Field>
  {filterKeys.map(key=><Field key={key} label={label(key)}><select value={where[key]??""} onChange={e=>setWhere(w=>({...w,[key]:e.target.value}))}><option value="">All</option>{[...new Set(rows.map(row=>row[key]).filter(x=>x!==null&&x!==undefined).map(String))].sort((a,b)=>a.localeCompare(b,"en",{numeric:true})).map(x=><option key={x} value={x}>{key==="algorithm"?algorithmName(x):label(x)}</option>)}</select></Field>)}
  </div>{loaded.loading?<Loading/>:loaded.error?<ErrorNotice message={loaded.error} retry={loaded.retry}/>:<Table rows={filters}/>}
  {entry?.provenance&&<p className="provenance">{entry.provenance}</p>}</>:<Empty>No research tables are registered.</Empty>}
 </Panel>;
}
export function Gallery({figures}:{figures:Figure[]}){
 const [term,setTerm]=useState("");
 const shown=figures.filter(f=>(f.title+" "+(f.caption??"")).toLowerCase().includes(term.toLowerCase()));
 return <Panel title="Publication figure gallery" subtitle="Rendered figures from the saved research artifacts." action={<input aria-label="Find figures" placeholder="Search figures" value={term} onChange={e=>setTerm(e.target.value)}/>}>
  {shown.length?<div className="gallery">{shown.map((f,i)=><article key={f.id??i}>
  <a href={f.png} target="_blank" rel="noreferrer"><img src={f.png} loading="lazy" alt={f.title}/></a>
  <div className="gallery-text"><h3>{f.title}</h3>{f.caption&&<p>{f.caption}</p>}{f.provenance&&<span className="provenance">{f.provenance}</span>}
  <div className="row-actions"><a className="button subtle" href={f.png} download>PNG</a>{f.pdf&&<a className="button subtle" href={f.pdf} download>PDF</a>}</div></div>
  </article>)}</div>:<Empty>No figures match the current selection.</Empty>}
 </Panel>;
}

export const missionColumns:Column[]=[
 {key:"algorithm",label:"Algorithm",format:x=>algorithmName(String(x??""))},
 {key:"objective",label:"Objective J"},
 {key:"priority_coverage",label:"Priority coverage",format:percent},
 {key:"information_nats",label:"Information (nats)"},
 {key:"distance_km",label:"Distance (km)"},
 {key:"vessel_hours",label:"Vessel-hours"},
 {key:"runtime_seconds",label:"Runtime (s)"},
 {key:"violations",label:"Violations"},
];

