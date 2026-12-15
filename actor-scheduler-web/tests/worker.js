import {connected, probe} from "./probe.js";

self.onmessage = async ({data: {module, port}}) => {
    try {
        const values = await probe(module);
        await connected(module, 1, port, actor => actor.notify(0));
        postMessage({values});
    } catch (error) {
        postMessage({error: String(error)});
    }
};
