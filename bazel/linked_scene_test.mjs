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
    const inputs = fixture ? [["key", "a"], ["pointer", [1, 1]]]
        : process.argv[3] === "--inputs" ? JSON.parse(process.argv[4]) : [];
    const frames = await testApplication(openRuntime, embedded(dist), fixture ? 2 : 1, inputs);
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
        assert.equal(frames[0][1], 31);
        assert.equal(frames[1][1], 191);
        assert.equal(frames[2][1], 143, "keyboard binding");
        assert.equal(frames[3][1], 159, "pointer binding");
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

async function testBindings(dist, reactor) {
    await testSurface(dist, reactor);
    await testSurface(dist, reactor, undefined, true);
    // Each failed draw traps its own reactor.
    await testSurface(dist, reactor, "setup");
    await testSurface(dist, reactor, "install");
    await testSurface(dist, reactor, "render");
}

async function testSurface(dist, reactor, failure, fit = false) {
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
    let invocations = 0;
    imports.jit.invoke = (id, ptr, len, ...args) => {
        invocations++;
        const bytes = new Uint8Array(memory.buffer, ptr, len);
        if (modules.has(id)) assert.deepEqual(bytes, modules.get(id));
        else modules.set(id, bytes.slice());
        invoke(id, ptr, len, ...args);
    };
    // Record the synchronous worker bridge. A missing device must reuse the SIMD
    // fallback and must not retry pipeline creation on every frame.
    let probes = 0, links = 0, releases = 0, available = true;
    const frames = [];
    let source;
    let inkOffset;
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
        pf_wg_link_v2(kind, ptr, len, tables, words, planes, msg, cap, frameWords) {
            assert.deepEqual([...new Float32Array(memory.buffer, tables, words)], [1, 0.5, 0.25, 0.125]);
            assert.equal(frameWords, 6);
            assert.equal(planes, 0);
            source = new TextDecoder().decode(new Uint8Array(memory.buffer, ptr, len).slice());
            assert.match(source, /@fragment/);
            links++;
            return failure === "install" ? 0 : 1;
        },
        pf_wg_render_v2(handle, w, h, args, n, out, outLen, msg, cap, ptr, count) {
            assert.equal(handle, 1);
            const step = frames.length % 4;
            // First presentation uploads both tables. A clock tick or a
            // resize keeps both. Editing ink and restoring a retained frame
            // each replace only that table.
            const changed = step >= 2;
            assert.equal(count, frames.length === 0 ? 2 : Number(changed));
            const updates = new Uint32Array(memory.buffer, ptr, count * 3);
            for (let i = 0; i < updates.length; i += 3) {
                const offset = updates[i], data = updates[i + 1], size = updates[i + 2];
                const samples = [...new Float32Array(memory.buffer, data, size)];
                if (size === 2) {
                    assert.equal(frames.length, 0);
                    assert.deepEqual(samples, [0.25, 0.25]);
                    inkOffset = offset === 0 ? 2 : 0;
                    assert.equal(offset, inkOffset === 0 ? 4 : 0);
                } else {
                    assert.deepEqual(samples, Array(4).fill(step === 2 ? 0.5 : 0.125));
                    inkOffset ??= offset;
                    assert.equal(offset, inkOffset);
                }
                // Captures occupy the first four words of the same binding.
                assert.ok(source.includes("tables[" + (4 + offset) + "u + "));
            }
            frames.push([w, h, ...new Float32Array(memory.buffer, args, n)]);
            return failure === "render" ? 0 : 1;
        },
        pf_wg_release(handle) {
            assert.equal(handle, 1);
            releases++;
        },
    };
    const names = WebAssembly.Module.imports(reactor)
        .filter(entry => entry.module === "webgpu").map(entry => entry.name);
    assert.ok(names.includes("pf_wg_link_v2") && names.includes("pf_wg_render_v2"));
    const instance = await WebAssembly.instantiate(reactor, imports);
    instance.exports._initialize?.();
    const draw = fit ? instance.exports.fitted_frames : instance.exports.canvas_frames;
    if (failure) {
        assert.throws(() => draw(), /unreachable|WASI exit/);
        assert.equal(links, failure === "setup" ? 0 : 1);
        assert.equal(frames.length, failure === "render" ? 1 : 0);
        return;
    }
    instance.exports.link_resize_change_count_and_animate_without_compiling();
    assert.ok(modules.size >= 2);
    assert.equal(links, 0);
    instance.exports.raster_only_frame();
    assert.equal(probes, 0, "raster-only target requested a device");
    const beforeCanvas = invocations;
    assert.equal(draw(), 8);
    assert.equal(invocations, beforeCanvas, "GPU presentation ran CPU kernels");
    assert.equal(links, 1);
    assert.equal(releases, 1);
    assert.deepEqual(frames.map(f => f.slice(0, 2)), [...Array(4).fill([129,7]), ...Array(4).fill([257,15])]);
    assert.notDeepEqual(frames[0], frames[1]);
    assert.deepEqual(frames[1], frames[2]);
    assert.deepEqual(frames[0], frames[3]);
    if (fit) {
        const resized = frames[4].slice(2);
        for (const value of [-257 / 2, -15 / 2, Math.fround(1 / Math.fround(257 / 129))]) {
            assert.ok(resized.includes(value), "missing viewport coordinate " + value + " in " + resized);
        }
    }
    available = false;
    instance.exports.reject_invalid_surface_capture();
    assert.equal(probes, 1);
    assert.equal(draw(), 0);
    assert.ok(invocations > beforeCanvas, "missing device did not render the queued CPU frames");
    assert.equal(probes, 2);
    assert.equal(links, 1);
    assert.equal(releases, 1);
}
