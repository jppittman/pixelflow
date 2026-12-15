import {runShared} from "../shared.js";
import {connected, probe} from "./probe.js";

export async function run(module, sharedModule) {
    const main = await probe(module);
    const worker = new Worker(new URL("./worker.js", import.meta.url), {type: "module"});
    try {
        const {port1, port2} = new MessageChannel();
        const result = new Promise((resolve, reject) => {
            worker.onerror = event => reject(new Error(event.message));
            worker.onmessage = ({data}) => data.error ? reject(new Error(data.error)) : resolve(data.values);
        });
        const mainDone = connected(module, 0, port1, () => worker.postMessage({module, port: port2}, [port2]));
        const [values] = await Promise.all([result, mainDone]);
        if (main.join() !== values.join()) throw new Error("worker and main disagree");
    } finally {
        worker.terminate();
    }
    const {exports, workers} = await runShared(sharedModule, AbortSignal.timeout(9000));
    if (workers !== 2) throw new Error("expected two completed workers, got " + workers);
    const received = exports.received();
    if (received !== 1024) throw new Error("incomplete reply count " + received);
    return {received, workers};
}
