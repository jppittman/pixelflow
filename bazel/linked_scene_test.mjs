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
    const {loadBundle, openRuntime} = await import(new URL("runtime.js", dist));
    const [width, height] = JSON.parse(readFileSync(new URL("layout.json", dist))).extent;
    const fixture = process.argv[3] === "--fixture";
    const frames = await testApplication(openRuntime, embedded(dist), fixture ? 2 : 1);
    for (const frame of frames) {
        assert.equal(frame.length, width * height * 4);
        const pixels = new Uint32Array(frame.buffer);
        assert.ok(pixels.some(pixel => pixel !== pixels[0]), "flat frame");
    }
    if (fixture) {
        assert.deepEqual([width, height], [129, 7]);
        for (const frame of frames) {
            assert.equal(frame[0], 1);
            assert.equal(frame[2], 3);
            assert.equal(frame[3], 255);
        }
        assert.notEqual(frames[0][1], frames[1][1]);
        const [,reactor] = await loadBundle();
        await testBindings(dist, reactor);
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

async function testApplication(openRuntime, archive, count) {
    const Original = WebAssembly.Module;
    observe(archive);
    globalThis.crossOriginIsolated = true;
    globalThis.Worker = class extends Worker {
        constructor(url) {
            super(new URL(import.meta.url), {workerData: {url: url.href, archive}});
            this.on("message", data => this.onmessage({data}));
            this.on("error", error => this.onerror(error));
        }
    };
    // No adapter is installed. The actual canvas driver must present the
    // linked raster fallback through the browser's frame loan.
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
        controller.signal.throwIfAborted();
        assert.equal(frames.length, count);
        assert.ok(Atomics.load(archive.installs, 0) > 0, "no packed rows observed");
        return frames;
    } finally {
        WebAssembly.Module = Original;
        controller.abort();
    }
}

async function testBindings(dist, reactor) {
    await testSurface(dist, reactor);
    // Each failed draw traps its own reactor.
    await testSurface(dist, reactor, "setup");
    await testSurface(dist, reactor, "install");
    await testSurface(dist, reactor, "render");
}

async function testSurface(dist, reactor, failure) {
    const {reactorImports} = await import(new URL("wasi.js", dist));
    const memory = new WebAssembly.Memory({initial: 1024, maximum: 16384, shared: true});
    const imports = reactorImports(memory, () => -1);
    // A fresh instance isolates the counters and the recording GPU bridge.
    const unexpected = () => assert.fail("bindings test entered the application driver");
    imports.scheduler = {request_callback: unexpected};
    imports.kernel = Object.fromEntries(
        ["ready", "prepare", "open_sink", "close_sink", "list_audio_devices"].map(name => [name, unexpected]),
    );
    imports.display = {ready: unexpected, present: unexpected};
    const modules = new Map();
    const invoke = imports.jit.invoke;
    imports.jit.invoke = (id, ptr, len, ...args) => {
        const bytes = new Uint8Array(memory.buffer, ptr, len);
        if (modules.has(id)) assert.deepEqual(bytes, modules.get(id));
        else modules.set(id, bytes.slice());
        invoke(id, ptr, len, ...args);
    };
    // Record the synchronous worker bridge. A missing device must reuse the SIMD
    // fallback and must not retry pipeline creation on every frame.
    let probes = 0, links = 0, releases = 0, available = true;
    const frames = [];
    imports.webgpu = {
        pf_wg_caps(ptr, words, message, capacity) {
            probes++;
            if (failure === "setup") {
                new Uint8Array(memory.buffer, message, capacity).set(new TextEncoder().encode("device setup failed\0"));
                return 2;
            }
            if (!available) return 0;
            new Uint32Array(memory.buffer, ptr, words).set([0, 8]);
            return 1;
        },
        pf_wg_link(kind, ptr, len, tables, words) {
            assert.deepEqual([...new Float32Array(memory.buffer, tables, words)], [1, 0.5, 0.25, 0.125]);
            const source = new TextDecoder().decode(new Uint8Array(memory.buffer, ptr, len).slice());
            assert.match(source, /@fragment/);
            links++;
            return failure === "install" ? 0 : 1;
        },
        pf_wg_render(handle, w, h, args, n) {
            assert.equal(handle, 1);
            frames.push([w, h, ...new Float32Array(memory.buffer, args, n)]);
            return failure === "render" ? 0 : 1;
        },
        pf_wg_release(handle) {
            assert.equal(handle, 1);
            releases++;
        },
    };
    const instance = await WebAssembly.instantiate(reactor, imports);
    instance.exports._initialize?.();
    if (failure) {
        assert.throws(() => instance.exports.canvas_frames(), /unreachable|WASI exit/);
        assert.equal(links, failure === "setup" ? 0 : 1);
        assert.equal(frames.length, failure === "render" ? 1 : 0);
        return;
    }
    instance.exports.link_resize_change_count_and_animate_without_compiling();
    assert.ok(modules.size >= 2);
    assert.equal(links, 0);
    assert.equal(instance.exports.canvas_frames(), 4);
    assert.equal(links, 1);
    assert.equal(releases, 1);
    assert.deepEqual(frames.map(f => f.slice(0, 2)), [[129,7],[129,7],[257,15],[257,15]]);
    assert.notDeepEqual(frames[0], frames[1]);
    available = false;
    instance.exports.reject_invalid_surface_capture();
    assert.equal(probes, 1);
    assert.equal(instance.exports.canvas_frames(), 0);
    assert.equal(probes, 2);
    assert.equal(links, 1);
    assert.equal(releases, 1);
}
