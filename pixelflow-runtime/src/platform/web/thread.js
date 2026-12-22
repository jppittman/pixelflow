import {reactorImports,linkModules} from "./wasi.js";

self.onmessage = async ({data: {module, memory, tid, argument, modules, reserved, bridge = {}}}) => {
    try {
        const imports = reactorImports(memory, () => { throw new Error("nested thread spawn"); });
        await linkModules(imports,modules,reserved);
        const ctrl = new Int32Array(new SharedArrayBuffer(8));
        for (const [ns, methods] of Object.entries(bridge)) {
            imports[ns] = Object.fromEntries(methods.map(fn => [fn, (...args) => {
                Atomics.store(ctrl, 0, 0);
                postMessage({type: "bridge", ns, fn, args, ctrl});
                while (Atomics.load(ctrl, 0) === 0) {
                    Atomics.wait(ctrl, 0, 0);
                }
                if (Atomics.load(ctrl, 0) < 0) {
                    throw new Error(`bridge call ${ns}.${fn} failed`);
                }
                return Atomics.load(ctrl, 1) >>> 0;
            }]));
        }
        imports.scheduler = {
            request_callback(address) {
                if (address !== 0) throw new Error("unknown destination " + address);
                postMessage({type: "wake"});
            },
        };
        const {exports} = await WebAssembly.instantiate(module, imports);
        // wasi-libc establishes the worker's stack and TLS from the spawn
        // argument. Only the original instance may call _initialize.
        exports.wasi_thread_start(tid, argument);
        postMessage({type: "exited"});
        self.close();
    } catch (error) {
        postMessage({type: "failed", message: String(error), stack: error?.stack ?? ""});
    }
};
