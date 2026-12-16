import {runShared} from "./shared.js";
import {webgpu} from "./gpu.js";

async function asset(path) {
    const response = await fetch(path);
    if (!response.ok) throw Error(path+" HTTP "+response.status);
    return response;
}

// One page owns one reactor and one outstanding frame loan.
export async function openRuntime({mount,signal,fail,onRenderer=()=>{}}) {
    const [layout,module,pixels] = await Promise.all([
        asset("layout.json").then(r=>r.json()),
        WebAssembly.compileStreaming(asset("play.wasm")),
        WebAssembly.compileStreaming(asset("pixels.wasm")),
    ]);
    const {extent:[width,height],slots,defaults} = layout;
    const args = new Float32Array(defaults.length);
    const online = Promise.withResolvers();
    async function wait(promise) {
        signal.throwIfAborted();
        const interrupted=Promise.withResolvers();
        const reject=()=>interrupted.reject(signal.reason);
        signal.addEventListener("abort",reject,{once:true});
        try {
            return await Promise.race([promise,interrupted.promise]);
        } finally {
            signal.removeEventListener("abort",reject);
        }
    }
    let app,memory,pending;
    const display = {
        ready: online.resolve,
        skipped() {
            if (!pending || pending.readback) throw Error("Unexpected skipped frame");
            pending.resolve(false);
            pending=null;
        },
        present(address,params,n,gpu) {
            if (!pending || pending.gpu!==!!gpu || n!==args.length) throw Error("Unexpected frame");
            args.set(new Float32Array(memory.buffer,params,n));
            const bytes = new Uint8ClampedArray(memory.buffer,address,width*height*4);
            // Copy or submit synchronously while WindowKeeper still owns the loan.
            pending.resolve(pending.draw(bytes,pending.readback));
            pending=null;
        },
    };
    // The device links all resident entries before the worklet starts pulling.
    const entries=new Map();
    const prepared=Promise.withResolvers();
    const kernel={
        ready: prepared.resolve,
        prepare(id,address,size) {
            if (entries.has(id)) return;
            const bytes=new Uint8Array(memory.buffer,address,size).slice();
            entries.set(id,WebAssembly.compile(bytes));
        },
    };
    // Both modules import the same memory. The reactor embeds the scene
    // tables, and the pixel module also needs one output plane and arguments.
    const runtimePages=256;
    const initial=Math.max(runtimePages+layout.tablePages,layout.pixelPages);
    runShared(module,signal,{
        initial, modules:{pixels}, principal:{display,kernel},
        started(exports,heap) {app=exports;memory=heap;exports.start();},
    }).then(()=>fail(Error("Engine exited")),fail);
    const startup=setTimeout(()=>fail(Error("Browser driver did not start")),15000);
    try { await wait(online.promise); }
    finally { clearTimeout(startup); }
    const renderers = new Map();
    async function draw(mode,fixture=0,interval=1000/60) {
        if (mode!=="gpu" && mode!=="simd") throw Error("Unknown renderer "+mode);
        if (!renderers.has(mode)) {
            const canvas = document.createElement("canvas");
            canvas.width=width;
            canvas.height=height;
            if (mode==="gpu") {
                const tables=new Uint8Array(memory.buffer,app.tables(),app.table_bytes()).slice();
                const submit=await webgpu(canvas,args,tables,fail);
                renderers.set(mode,{canvas,draw:(_,readback)=>submit(readback)});
            } else {
                const ctx=canvas.getContext("2d",{alpha:false});
                const image=ctx.createImageData(width,height);
                renderers.set(mode,{canvas,draw(bytes,readback){
                    image.data.set(bytes);
                    ctx.putImageData(image,0,0);
                    if (readback) return image.data;
                }});
            }
        }
        const renderer=renderers.get(mode);
        if (!renderer.canvas.isConnected) {
            mount.replaceChildren(renderer.canvas);
            onRenderer(mode);
        }
        if (pending) throw Error("Overlapping frame requests");
        const frame=Promise.withResolvers();
        pending={resolve:frame.resolve,draw:renderer.draw,readback:fixture!==0,gpu:mode==="gpu"};
        const timeout=setTimeout(()=>fail(Error("No frame returned by the runtime")),15000);
        try {
            app.refresh(pending.gpu,fixture,interval);
            const result=await wait(frame.promise);
            return result ?? true;
        } finally {
            clearTimeout(timeout);
        }
    }
    async function connect(context) {
        await context.audioWorklet.addModule("./worklet.js");
        app.audio_open(context.sampleRate);
        const device=await wait(prepared.promise);
        const programs=await Promise.all(Array.from(entries,async ([id,code])=>[id,await code]));
        entries.clear();
        const stack=app.audio_stack();
        const node=new AudioWorkletNode(context,"pixelflow",{
            numberOfInputs:0,outputChannelCount:[1],
            processorOptions:{module,memory,programs,device,stack},
        });
        node.onprocessorerror=e=>fail(Error("Audio worklet failed: "+e.message));
        node.connect(context.destination);
    }
    function key(k) {
        if (k.length!==1 || k.charCodeAt(0)>127) throw Error("Expected a single ASCII key");
        app.key(k.charCodeAt(0));
    }
    function play(requested="simd",onFrame=()=>{}) {
        let busy=false, dirty=false, previous;
        function invalidate() {
            dirty=true;
            if (busy || document.hidden || signal.aborted) return;
            busy=true;
            requestAnimationFrame(time=>animate(time).catch(fail));
        }
        async function animate(time) {
            if (document.hidden || signal.aborted) {busy=false;return;}
            dirty=false;
            const mode=requested;
            const interval=previous===undefined ? 1000/60 : Math.max(1,time-previous);
            const presented=await draw(mode,0,interval);
            previous=presented && !document.hidden ? time : undefined;
            onFrame({mode,time,presented,width,height,args,slots});
            busy=false;
            if (dirty || presented) invalidate();
        }
        let audio;
        function input(k) {
            if (!audio && app.has_audio()) {
                audio=new AudioContext();
                connect(audio).catch(fail);
                signal.addEventListener("abort",()=>audio.close().catch(console.error),{once:true});
            }
            if (audio && audio.state!=="running") audio.resume().catch(fail);
            key(k);
            invalidate();
        }
        document.addEventListener("visibilitychange",()=>{
            previous=undefined;
            invalidate();
        },{signal});
        invalidate();
        return {input,select(mode){requested=mode;invalidate();}};
    }
    return {play,draw,key,connect,wait};
}
