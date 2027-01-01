// The principal prepares the device and transfers exclusive access to this
// processor. No WASI startup, thread spawning or browser callbacks on a pull.
class PixelFlowAudio extends AudioWorkletProcessor {
    constructor({processorOptions:{module,memory,programs,device,stack}}) {
        super();
        const imports = {env:{memory}};
        const kernels=new Map();
        for (const [id,program] of programs) {
            const {exports}=new WebAssembly.Instance(program,{env:{memory}});
            kernels.set(id,exports.collapse);
        }
        imports.jit={
            invoke(id,ptr,len,origin,pitch,tables,args,out) {
                const run=kernels.get(id);
                if (!run) throw Error("Unprepared worklet entry "+id);
                run(origin,pitch,tables,args,out);
            },
        };
        for (const {module:ns,name,kind} of WebAssembly.Module.imports(module)) {
            if (ns in imports && name in imports[ns]) continue;
            if (kind!=="function") throw Error("Unexpected worklet import "+ns+"."+name);
            (imports[ns]??={})[name]=()=>{throw Error("Forbidden audio callback "+ns+"."+name);};
        }
        const {exports}=new WebAssembly.Instance(module,imports);
        exports.__stack_pointer.value=stack;
        this.render=exports.audio_render;
        this.device=device;
        this.heap=new Float32Array(memory.buffer);
    }
    process(_,outputs) {
        const channel=outputs[0][0];
        for(let offset=0;offset<channel.length;offset+=256) {
            const count=Math.min(256,channel.length-offset);
            const time=currentTime+offset/sampleRate;
            const start=this.render(this.device,count,time)>>>2;
            for(let i=0;i<count;i++) channel[offset+i]=this.heap[start+i];
        }
        return true;
    }
}
registerProcessor("pixelflow",PixelFlowAudio);
