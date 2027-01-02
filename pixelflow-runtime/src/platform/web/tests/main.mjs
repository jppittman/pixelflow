import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {openRuntime} from "../runtime.js";

globalThis.crossOriginIsolated = true;
async function run(file, exit) {
    const image = readFileSync(file);
    globalThis.fetch = async path => {
        if (path === "layout.json") return Response.json({extent:[1,1], imageBytes:image.length});
        assert.equal(path, "play.wasm");
        return new Response(image, {headers:{"Content-Type":"application/wasm"}});
    };
    const stopped = Promise.withResolvers();
    const signal = AbortSignal.timeout(5000);
    const startup = openRuntime({
        signal,
        fail: stopped.resolve,
        prepareImports: ({memory}) => ({
            fixture: {
                principal: {status() {
                    assert.ok(memory() instanceof WebAssembly.Memory);
                    return exit;
                }},
                worker: {},
            },
        }),
    });
    if (exit) {
        await assert.rejects(startup, /Rust main returned status 7/);
    } else {
        const app = await startup;
        app.key("x");
        assert.equal((await stopped.promise).message, "Engine exited");
    }
}
await run(process.argv[2], 0);
await run(process.argv[2], 7);
