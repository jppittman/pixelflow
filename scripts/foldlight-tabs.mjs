// Exercise separate connection pools. Tabs in a single profile alone can
// serialize enough requests to hide a small HTTP listen backlog.
import {spawn} from "node:child_process";
import {once} from "node:events";
import {mkdtemp, rm} from "node:fs/promises";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {setTimeout as delay} from "node:timers/promises";

const origin = new URL("http://127.0.0.1:" + (process.argv[2] ?? "8770"));
const rounds = 8;
const tabs = 3;

async function testProfile(profile) {
    const chrome = spawn(process.env.CHROME ?? "google-chrome", [
        "--headless", "--no-first-run", "--disable-background-networking",
        "--remote-debugging-pipe", "--user-data-dir=" + profile, "about:blank",
    ], {stdio:["ignore","ignore","inherit","pipe","pipe"]});
    const exited = once(chrome,"exit");
    const pending = new Map();
    let seq = 0, buffer = "";
    const errors = [];
    function send(method, params={}, sessionId) {
        const id = ++seq;
        const reply = Promise.withResolvers();
        pending.set(id,reply);
        chrome.stdio[3].write(JSON.stringify({id,method,params,sessionId})+"\0");
        return reply.promise;
    }
    chrome.stdio[4].setEncoding("utf8").on("data",chunk=>{
        buffer += chunk;
        for (let end; (end=buffer.indexOf("\0"))>=0;) {
            const {id,result,error,method,params}=JSON.parse(buffer.slice(0,end));
            buffer = buffer.slice(end+1);
            if (method==="Network.loadingFailed" && !params.canceled) errors.push(params.errorText);
            if (!id) continue;
            const reply=pending.get(id);
            pending.delete(id);
            if (error) reply.reject(Error(error.message));
            else reply.resolve(result);
        }
    });
    async function openTab() {
        const {targetId}=await send("Target.createTarget",{url:"about:blank",background:true});
        const {sessionId}=await send("Target.attachToTarget",{targetId,flatten:true});
        const call=(method,params)=>send(method,params,sessionId);
        await call("Network.enable");
        return {
            navigate:url=>call("Page.navigate",{url}),
            async check() {
                // Foldlight deliberately pauses animation in hidden tabs.
                await send("Target.activateTarget",{targetId});
                for (let i=0;i<100;i++) {
                    const {result}=await call("Runtime.evaluate",{
                        expression:"[document.body?.dataset.result,document.querySelector('pre')?.textContent]",
                        returnByValue:true,
                    });
                    const [state,message]=result.value;
                    if (state==="simd") return;
                    if (state==="failed") throw Error(message);
                    await delay(50);
                }
                throw Error("No SIMD frame in "+targetId);
            },
        };
    }
    async function exercise() {
        const pages=await Promise.all(Array.from({length:tabs},openTab));
        for (let round=0;round<rounds;round++) {
            if (round) await Promise.all(pages.map(p=>p.navigate("about:blank")));
            await Promise.all(pages.map(p=>p.navigate(origin.href+"?round="+round)));
            for (const page of pages) await page.check();
            if (errors.length) throw Error("Network failures: "+errors.join(", "));
        }
    }
    const timer=setTimeout(()=>chrome.kill(),90000);
    try {
        await Promise.race([exercise(),exited.then(([code,signal])=>{
            throw Error("Chromium exited during startup test: "+(signal??code));
        })]);
    } finally {
        clearTimeout(timer);
        if (chrome.exitCode===null && !chrome.signalCode) chrome.kill();
        await exited;
    }
}

const results=await Promise.allSettled([0,1].map(async()=>{
    const profile=await mkdtemp(join(tmpdir(),"foldlight-tabs-"));
    try { await testProfile(profile); }
    finally { await rm(profile,{recursive:true,maxRetries:3}); }
}));
const failures=results.filter(r=>r.status==="rejected");
if (failures.length) throw new AggregateError(failures.map(r=>r.reason),"Foldlight startup failed");
console.log("PASS: two profiles × "+tabs+" tabs × "+rounds+" rounds");
