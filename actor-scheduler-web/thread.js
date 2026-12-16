import {reactorImports,linkModules} from "./wasi.js";

self.onmessage = async ({data: {module, memory, tid, argument, modules, reserved}}) => {
    try {
        const imports = reactorImports(memory, () => { throw new Error("nested thread spawn"); });
        await linkModules(imports,modules,reserved);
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
