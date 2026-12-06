import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {mkdtemp,mkdir,writeFile} from "node:fs/promises";
import {join,resolve} from "node:path";

const url=process.env.MARIS_URL??"http://127.0.0.1:8001";
const root=resolve("outputs/phase3/v1/research/reports");
await mkdir(root,{recursive:true});
const profiles=resolve("outputs/phase3/browser-work");
await mkdir(profiles,{recursive:true});
const profile=await mkdtemp(join(profiles,"edge-"));
const browser=process.env.MARIS_BROWSER??join(process.env["ProgramFiles(x86)"]??"C:/Program Files (x86)",
  "Microsoft","Edge","Application","msedge.exe");
const port=9254;
const processHandle=spawn(browser,["--headless=new","--disable-gpu","--no-first-run","--disable-background-networking",
  "--remote-debugging-address=127.0.0.1","--remote-debugging-port="+port,"--user-data-dir="+profile,"about:blank"],
  {windowsHide:true,stdio:"ignore"});
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function until(fn, description, seconds=30){
  for(let i=0;i<seconds*5;i++){
    try {const result=await fn();if(result)return result;}catch{}
    await sleep(200);
  }
  throw new Error("Timed out waiting for "+description);
}
let socket;
try{
  const tabs=await until(async()=>await (await fetch("http://127.0.0.1:"+port+"/json/list")).json(),"Edge debugger");
  const page=tabs.find(x=>x.type==="page");
  socket=new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{socket.onopen=resolve;socket.onerror=reject;});
  const waiting=new Map();
  let id=0;
  const traffic=[];
  socket.onclose=()=>{
    for(const [,reject] of waiting.values())reject(new Error("Edge closed its DevTools connection."));
    waiting.clear();
  };
  socket.onmessage=e=>{
    const data=JSON.parse(e.data);
    if(data.method==="Network.responseReceived"&&data.params.response.url.includes("/api/")) traffic.push(data.params.response);
    if(data.id&&waiting.has(data.id)){
      const [accept,reject]=waiting.get(data.id);waiting.delete(data.id);
      if(data.error)reject(data.error);else accept(data.result);
    }
  };
  const send=(method,params={})=>new Promise((resolve,reject)=>{
    const request=++id;
    const timeout=setTimeout(()=>{waiting.delete(request);reject(new Error("DevTools did not answer "+method));},10000);
    waiting.set(request,[r=>{clearTimeout(timeout);resolve(r)},e=>{clearTimeout(timeout);reject(e)}]);
    socket.send(JSON.stringify({id:request,method,params}));
  });
  const evaluate=async expression=>(await send("Runtime.evaluate",{expression,returnByValue:true,awaitPromise:true})).result.value;
  const text=()=>evaluate("document.body.innerText");
  const pageText=x=>until(async()=>((await text())??"").includes(x),x);
  const change=async key=>{await evaluate("location.hash="+JSON.stringify(key));};
  const click=async label=>await evaluate("Array.from(document.querySelectorAll('button')).find(b=>b.textContent.trim()==="+JSON.stringify(label)+")?.click()");
  async function screenshot(name){
    const image=await send("Page.captureScreenshot",{format:"png",captureBeyondViewport:false});
    await writeFile(join(root,name+".png"),Buffer.from(image.data,"base64"));
  }
  await send("Page.enable");await send("Network.enable");
  await send("Emulation.setDeviceMetricsOverride",{width:1440,height:1000,deviceScaleFactor:1,mobile:false});
  await send("Page.navigate",{url});
  await pageText("Mission overview");
  await until(()=>traffic.some(r=>r.url.includes("/api/spatial/")&&r.status===200),"real spatial payload");
  await until(()=>traffic.some(r=>r.url.includes("/api/demo")&&r.status===200),"saved demo payload");
  await sleep(400);
  await screenshot("maris_overview");
  for(const [key,title] of [["intelligence","Maritime intelligence"],["compare","Algorithm comparison"],["trails","Pheromone intelligence"],
      ["controller","PPO controller"],["research","Research analytics"],["methods","Methodology"]]){
    await change(key);await until(async()=>await evaluate("document.querySelector('h1')?.textContent")==title,title);
  }
  await change("planner");await pageText("Run optimization");
  await click("Run optimization");
  await until(()=>traffic.some(r=>r.url.includes("/api/jobs/optimize")&&r.status<300),"optimization request");
  await until(async()=>await evaluate("!!document.querySelector('.schedule-strip')"),"actual mission schedule",60);
  await screenshot("maris_planner");
  await change("simulation");await pageText("Dynamic simulator");
  const buttons=await evaluate("Array.from(document.querySelectorAll('button')).map(b=>b.textContent.trim())");
  const start=buttons.find(t=>/^(Start|Run|Generate).*?(simulation|mission)/i.test(t));
  assert.ok(start, JSON.stringify(buttons));
  await click(start);
  await until(()=>traffic.some(r=>r.url.includes("/api/jobs/simulate")&&r.status<300),"simulation request");
  const enabled=label=>evaluate("Array.from(document.querySelectorAll('button')).some(b=>!b.disabled&&b.textContent.trim()==="+JSON.stringify(label)+")");
  await until(()=>enabled("Apply event"),"interactive event button",60);
  await click("Apply event");
  await until(()=>traffic.some(r=>r.url.endsWith("/event")&&r.status<300),"interactive event request");
  await until(()=>enabled("Replan"),"event branch completed",60);
  await click("Replan");
  await until(()=>traffic.some(r=>r.url.endsWith("/replan")&&r.status<300),"interactive replan request");
  await until(()=>enabled("Step"),"replanned playback",60);
  await click("Step");
  await until(()=>traffic.some(r=>r.url.endsWith("/advance")&&r.status<300),"advance request");
  await sleep(350);
  await screenshot("maris_simulation");
  const figures=await (await fetch(url+"/api/figures")).json();
  const first=figures.figures[0];
  assert.ok(first?.pdf);
  const pdf=await fetch(new URL(first.pdf,url));
  assert.equal(pdf.status,200);
  assert.equal(Buffer.from(await pdf.arrayBuffer()).subarray(0,4).toString(),"%PDF");
  console.log("MARIS navigation, genuine optimization, event branching, replanning, playback and PDF download verified.");
}finally{
  socket?.close();
  processHandle.kill();
}

