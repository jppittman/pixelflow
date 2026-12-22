// One scheduler per Wasm instance. Each peer gets a dedicated MessagePort
// carrying only wake tokens. The caller transfers port ownership at startup.
export async function startActor(module, imports = {}, {address = 0, peers = new Map()} = {}) {
    const {port1, port2} = new MessageChannel();
    let pending = false;
    let closed = false;
    let resolve, reject;
    const finished = new Promise((ok, fail) => { resolve = ok; reject = fail; });

    function close() {
        closed = true;
        port1.close();
        port2.close();
        for (const port of peers.values()) port.close();
    }

    function wake() {
        if (closed) throw new Error("wake after actor shutdown");
        if (pending) return;
        pending = true;
        port2.postMessage(null);
    }

    function requestCallback(destination) {
        // WebAssembly i32 arguments arrive as signed JS numbers.
        destination >>>= 0;
        if (destination === address) return wake();
        const peer = peers.get(destination);
        if (!peer) throw new Error("no route to scheduler " + destination);
        peer.postMessage(null);
    }

    try {
        if (address !== (address >>> 0) || peers.has(address)) {
            throw new Error("expected a unique u32 scheduler address");
        }
        const {exports} = await WebAssembly.instantiate(module, {
            ...imports,
            scheduler: {...imports.scheduler, request_callback: requestCallback},
        });
        if (typeof exports.dispatch !== "function") {
            throw new TypeError("actor module must export dispatch()");
        }
        if (exports._initialize) exports._initialize();
        port1.onmessage = () => {
            // A wake during dispatch must schedule a distinct future task.
            pending = false;
            try {
                const running = exports.dispatch();
                if (running === 1) return;
                if (running !== 0) throw new Error("invalid actor dispatch result");
                close();
                resolve();
            } catch (error) {
                close();
                reject(error);
            }
        };
        for (const peer of peers.values()) peer.onmessage = wake;
        wake();
        return {exports, finished, wake, close};
    } catch (error) {
        close();
        throw error;
    }
}
