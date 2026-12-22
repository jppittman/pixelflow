import {startActor} from "./callback.js";
import {reactorImports,linkModules} from "./wasi.js";

// Each WASI thread spawn starts one dedicated worker. All workers use the
// same Rust heap, with distinct stacks and TLS established by wasi-libc.
export async function runShared(module, signal, {
    initial=128, growthPages=1024, modules={}, principal={}, bridge={}, started,
} = {}) {
    if (!crossOriginIsolated) throw new Error("Shared Wasm needs cross-origin isolation");
    // Reserve growth for WASI thread stacks and the heap independently of
    // the application's static tables. Only initial pages are committed here.
    const maximum = Math.min(65536, initial + growthPages);
    const memory = new WebAssembly.Memory({initial, maximum, shared: true});
    const workers = [];
    const reserved = Object.fromEntries(Object.entries(principal).map(([name,obj])=>[name,Object.keys(obj)]));
    const bridgeSpec = Object.fromEntries(Object.entries(bridge).map(([name,obj])=>[name,Object.keys(obj)]));
    const bridgePrincipal = Object.fromEntries(Object.entries(bridgeSpec).map(([ns,methods])=>[
        ns,
        Object.fromEntries(methods.map(fn=>[fn,()=>{
            throw new Error(ns+"."+fn+" requires a worker thread");
        }])),
    ]));
    const failure = Promise.withResolvers();
    const abort = () => failure.reject(signal.reason);
    let actor;
    let mainFinished = false;
    let bridgeQueue = Promise.resolve();

    const imports = reactorImports(memory, argument => {
        if (!actor || mainFinished) throw new Error("thread spawn outside main dispatch");
        const tid = workers.length + 2;
        const worker = new Worker(new URL("./thread.js", import.meta.url), {type: "module"});
        const exit = Promise.withResolvers();
        workers.push({worker, exited: exit.promise});
        const fail = reason => failure.reject(new Error(`worker ${tid}: ${reason}`));
        worker.onerror = event => fail(event.message || "Unable to start thread.js");
        worker.onmessageerror = () => fail("unreadable control message");
        worker.onmessage = ({data}) => {
            switch (data.type) {
                case "wake":
                    // A notification already in transit can outlive the final drain.
                    if (!mainFinished) actor.wake();
                    return;
                case "bridge": {
                    const {ns, fn, args, ctrl} = data;
                    const handler = bridge[ns]?.[fn];
                    bridgeQueue = bridgeQueue.then(async () => {
                        if (!handler) throw new Error(`missing bridge ${ns}.${fn}`);
                        const result = await handler(...args);
                        if (ctrl) {
                            Atomics.store(ctrl, 1, result | 0);
                            Atomics.store(ctrl, 0, 1);
                            Atomics.notify(ctrl, 0, 1);
                        }
                    }).catch(error => {
                        if (ctrl) {
                            Atomics.store(ctrl, 0, -1);
                            Atomics.notify(ctrl, 0, 1);
                        }
                        fail(error?.message ?? String(error));
                    });
                    return;
                }
                case "exited": exit.resolve(); return;
                case "failed": fail(data.message + "\n" + data.stack); return;
                default: fail("invalid worker event " + data.type);
            }
        };
        worker.postMessage({module, memory, tid, argument, modules, reserved, bridge: bridgeSpec});
        return tid;
    });

    try {
        await linkModules(imports,modules,{});
        actor = await startActor(module, {...imports,...bridgePrincipal,...principal});
        started?.(actor.exports,memory);
        signal?.throwIfAborted();
        signal?.addEventListener("abort", abort, {once: true});
        await Promise.race([actor.finished, failure.promise]);
        mainFinished = true;
        // Only the main actor can spawn. Its completion seals the worker list.
        await Promise.race([Promise.all(workers.map(entry => entry.exited)), failure.promise]);
        return {exports: actor.exports, workers: workers.length};
    } finally {
        signal?.removeEventListener("abort", abort);
        for (const {worker} of workers) worker.terminate();
        actor?.close();
    }
}
