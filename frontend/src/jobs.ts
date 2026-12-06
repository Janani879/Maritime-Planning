import {useEffect,useRef,useState} from "react";
import {fetchJson,jobDone,post} from "./data";
import type {Job} from "./data";

export function useJobManager(){
 const [jobs,setJobs]=useState<Record<string,Job>>({});
 const [error,setError]=useState("");
 const [busy,setBusy]=useState<string[]>([]);
 const inflight=useRef(new Map<string,AbortController>());
 useEffect(()=>()=>{for(const control of inflight.current.values())control.abort()},[]);
 async function run(key:string,path:string,request:unknown):Promise<Job|undefined>{
  setError("");
  inflight.current.get(key)?.abort();
  const control=new AbortController();
  inflight.current.set(key,control);
  setBusy(list=>list.includes(key)?list:[...list,key]);
  try{
   let j=await fetchJson<Job>(path,{...post(request),signal:control.signal});
   setJobs(old=>({...old,[key]:j}));
   while(!jobDone(j.status)){
    await new Promise(resolve=>window.setTimeout(resolve,550));
    if(control.signal.aborted)return;
    j=await fetchJson<Job>("/api/jobs/"+encodeURIComponent(j.id),{signal:control.signal});
    setJobs(old=>({...old,[key]:j}));
   }
   if(j.error||["failed","error"].includes(j.status))setError(j.error??"The backend could not complete this job.");
   return j;
  } catch(e){
   if(!control.signal.aborted)setError(e instanceof Error?e.message:"Unexpected job error.");
  } finally {
   if(inflight.current.get(key)===control){
    inflight.current.delete(key);
    setBusy(list=>list.filter(k=>k!==key));
   }
  }
 }
 async function cancel(key:string){
  const id=jobs[key]?.id;
  if(!id)return;
  try{
   await fetchJson("/api/jobs/"+encodeURIComponent(id),{method:"DELETE"});
  } catch(e) {setError(e instanceof Error?e.message:"Unable to cancel this job.");}
 }
 return {jobs,error,busy,run,cancel,clearError:()=>setError("")};
}

