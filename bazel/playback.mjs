// Exercise the distributed reactor, including the browser's worker module cache.
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {pathToFileURL} from "node:url";
import assert from "node:assert/strict";
import {isMainThread, parentPort, Worker, workerData} from "node:worker_threads";

if (isMainThread) {
    const dist = pathToFileURL(process.argv[2] + "/");
    globalThis.fetch = async path => {
        try {
            return new Response(readFileSync(new URL(path, dist)));
        } catch (error) {
            if (error.code !== "ENOENT") throw error;
            return new Response(null, {status: 404});
        }
    };
    const {openRuntime} = await import(new URL("runtime.js", dist));
    const [width, height] = JSON.parse(readFileSync(new URL("layout.json", dist))).extent;
    const inputs = process.argv[3] === "--inputs" ? JSON.parse(process.argv[4]) : [];
    const frames = await testApplication(openRuntime, embedded(dist), 1, inputs);
    for (const frame of frames) {
        assert.equal(frame.length, width * height * 4);
        const pixels = new Uint32Array(frame.buffer);
        assert.ok(pixels.some(pixel => pixel !== pixels[0]), "flat frame");
    }
} else {
    // Let the packaged thread.js own WASI initialization, TLS and bridge calls.
    globalThis.DedicatedWorkerGlobalScope = class {};
    globalThis.self = new DedicatedWorkerGlobalScope();
    globalThis.postMessage = data => parentPort.postMessage(data);
    self.close = () => parentPort.close();
    observe(workerData.archive);
    await import(workerData.url);
    parentPort.on("message", data => self.onmessage({data}));
}

// Both live and linked rows enter jit.invoke. Inspect the actual modules
// installed on each worker, without modifying the packaged runtime.
function embedded(dist) {
    const wasm = gunzipSync(readFileSync(new URL("play.wasm.gz", dist)));
    const image = new SharedArrayBuffer(wasm.length);
    Buffer.from(image).set(wasm);
    const magic = Buffer.from([0, 97, 115, 109, 1, 0, 0, 0]);
    const offsets = [];
    for (let i = wasm.indexOf(magic, 8); i >= 0; i = wasm.indexOf(magic, i + 8)) {
        offsets.push(i);
    }
    return {image, offsets, installs: new Int32Array(new SharedArrayBuffer(4))};
}

function observe({image, offsets, installs}) {
    const wasm = Buffer.from(image);
    WebAssembly.Module = new Proxy(WebAssembly.Module, {
        construct(target, [body, ...rest]) {
            const bytes = Buffer.from(body);
            assert.ok(offsets.some(i => wasm.subarray(i, i + bytes.length).equals(bytes)),
                "playback compiled a module missing from the distribution");
            Atomics.add(installs, 0, 1);
            return new target(body, ...rest);
        },
    });
}

async function testApplication(openRuntime, archive, count, inputs) {
    const Original = WebAssembly.Module;
    observe(archive);
    // Capture the principal's input ABI. Named keys and pointer events are
    // normally delivered by input.js, outside the headless draw loop.
    const instantiate = WebAssembly.instantiate;
    let app;
    if (inputs.length) WebAssembly.instantiate = async (...args) => {
        const instance = await instantiate(...args);
        if (instance.exports?.refresh) app = instance.exports;
        return instance;
    };
    globalThis.crossOriginIsolated = true;
    globalThis.Worker = class extends Worker {
        constructor(url) {
            super(new URL(import.meta.url), {workerData: {url: url.href, archive}});
            this.on("message", data => this.onmessage({data}));
            this.on("error", error => this.onerror(error));
        }
    };
    // No adapter is installed. The actual canvas driver must present the
    // CPU lattice through the browser's frame loan.
    const frames = [];
    const context = {
        createImageData: (w, h) => ({data: new Uint8ClampedArray(w*h*4)}),
        putImageData(image) { frames.push(image.data.slice()); },
    };
    globalThis.document = {createElement: () => ({getContext: () => context})};
    const mount = {
        querySelector: () => null,
        replaceChildren(canvas) { canvas.isConnected = true; },
    };
    const controller = new AbortController();
    try {
        const progress = [];
        const runtime = await openRuntime({
            mount, signal: controller.signal, fail: error => controller.abort(error),
            onInstallProgress: value => progress.push(value),
        });
        assert.equal(progress[0], 0);
        assert.equal(progress.at(-1), 100);
        assert.ok(progress.some(value => value > 0 && value < 100));
        assert.ok(progress.every((value, i) => i === 0 || value > progress[i - 1]));
        for (let i = 0; i < count; i++) await runtime.draw();
        if (inputs.length) assert.equal(typeof app.wants_tab, "function");
        for (const [name, input, ticks = 0] of inputs) {
            // A static page can advance its input clock without presenting.
            for (let i = 0; i < ticks; i++) {
                await runtime.wait(new Promise(resolve => setTimeout(resolve, 16)));
                app.refresh(16);
            }
            const before = Buffer.from(frames.at(-1).buffer);
            if (Array.isArray(input)) {
                app.mouse_button(true, 0, ...input, 0);
                app.mouse_button(false, 0, ...input, 0);
            } else {
                if (input === -4) assert.ok(app.wants_tab(), name + " would lose Tab to the browser");
                app.key(typeof input === "string" ? input.codePointAt(0) : input, 0);
            }
            await runtime.draw().catch(cause => { throw new Error("drawing " + name, {cause}); });
            const after = Buffer.from(frames.at(-1).buffer);
            assert.ok(!after.equals(before), name + " did not change pixels");
        }
        controller.signal.throwIfAborted();
        assert.equal(frames.length, count + inputs.length);
        assert.ok(Atomics.load(archive.installs, 0) > 0, "no packed rows observed");
        return frames;
    } finally {
        WebAssembly.instantiate = instantiate;
        WebAssembly.Module = Original;
        controller.abort();
    }
}
