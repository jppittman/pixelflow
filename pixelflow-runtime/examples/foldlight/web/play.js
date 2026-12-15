import {openRuntime} from "./runtime.js";

const status = document.querySelector("output");
const alert = document.querySelector("pre");
const room = document.querySelector("#room");
const query = new URLSearchParams(location.search);
const stop = new AbortController();

const requested = query.get("renderer") ?? "simd";
function fail(error) {
    if (stop.signal.aborted) return;
    stop.abort(error);
    document.body.dataset.result = "failed";
    alert.textContent = String(error);
    status.textContent = "Stopped";
    console.error(error);
}
window.addEventListener("error", e=>fail(e.error ?? e.message));
window.addEventListener("unhandledrejection", e=>fail(e.reason));

async function start() {
    const buttons = document.querySelectorAll("[data-mode]");
    const {play,draw,key,connect,wait}=await openRuntime({
        mount:document.querySelector("section"),signal:stop.signal,fail,
        onRenderer(mode) {
            for (const b of buttons) b.setAttribute("aria-pressed",String(b.dataset.mode===mode));
        },
    });
    if (query.has("test")) {
        const {verify} = await import("./verify.js");
        alert.textContent = await wait(verify(draw,key,connect,Number(query.get("rate")??48000)));
        status.textContent = "Parity passed";
        document.body.dataset.result = "passed";
        return;
    }

    let frames=0,since=0;
    const {input,select}=play(requested,({mode,time,presented,width,height,args,slots})=>{
        const menu=args[slots[4]];
        room.textContent=menu===3 ? "Complete · R to play again" : "Room "+(menu+1)+" / 3";
        document.body.dataset.result=mode;
        frames++;
        if (!presented || !since || time-since>=500) {
            const rate=since ? Math.round(1000*frames/(time-since))+" FPS" : "Playing";
            status.textContent=width+" × "+height+" · "+(presented?rate:"Idle");
            since=presented?time:0;
            frames=0;
        }
    });
    for (const button of buttons) button.onclick = ()=>{
        const mode=button.dataset.mode;
        if (stop.signal.aborted) location.search="?renderer="+mode;
        select(mode);
    };
    const controls = [...document.querySelectorAll("[data-key]")];
    for (const button of controls) button.onclick = ()=>input(button.dataset.key);
    const arrows = new Map([["ArrowUp","w"],["ArrowDown","s"],["ArrowLeft","a"],["ArrowRight","d"]]);
    window.addEventListener("keydown", e=>{
        if (e.altKey || e.metaKey || e.ctrlKey) return;
        const action = arrows.get(e.key) ?? e.key.toLowerCase();
        if (action!=="f" && !controls.some(b=>b.dataset.key===action)) return;
        e.preventDefault();
        if (!e.repeat) input(action);
    });
}
start().catch(fail);
