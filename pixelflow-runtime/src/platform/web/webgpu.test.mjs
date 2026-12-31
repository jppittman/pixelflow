import assert from "node:assert/strict";
import test from "node:test";
import {
    CAP_BGRA8UNORM_STORAGE,
    CAP_SHADER_F16,
    CAP_SUBGROUPS,
    KIND_ARGS_STORAGE,
    KIND_SURFACE,
    createWebGpuBridge,
    negotiateDeviceDescriptor,
    readGpuCaps,
} from "./runtime.js";

const GPU_BUFFER_USAGE = {
    MAP_READ: 0x0001,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    UNIFORM: 0x0040,
    STORAGE: 0x0080,
};
const GPU_SHADER_STAGE = {VERTEX: 0x1, FRAGMENT: 0x2, COMPUTE: 0x4};
const GPU_TEXTURE_USAGE = {COPY_SRC: 0x01, RENDER_ATTACHMENT: 0x10};
const GPU_MAP_MODE = {READ: 0x0001};

function installWebGpuGlobals(t, gpu) {
    const saved = {
        navigator: Object.getOwnPropertyDescriptor(globalThis, "navigator"),
        document: Object.getOwnPropertyDescriptor(globalThis, "document"),
        GPUBufferUsage: Object.getOwnPropertyDescriptor(globalThis, "GPUBufferUsage"),
        GPUShaderStage: Object.getOwnPropertyDescriptor(globalThis, "GPUShaderStage"),
        GPUTextureUsage: Object.getOwnPropertyDescriptor(globalThis, "GPUTextureUsage"),
        GPUMapMode: Object.getOwnPropertyDescriptor(globalThis, "GPUMapMode"),
    };
    const restore = (key, desc) => {
        if (desc) Object.defineProperty(globalThis, key, desc);
        else delete globalThis[key];
    };
    t.after(() => {
        for (const [k, desc] of Object.entries(saved)) restore(k, desc);
    });
    Object.defineProperty(globalThis, "navigator", {
        value: {gpu},
        configurable: true,
        writable: true,
    });
    Object.defineProperty(globalThis, "document", {
        value: {
            createElement() {
                return {
                    style: {},
                    getContext() {
                        return {
                            configure() {},
                            getCurrentTexture() {
                                return {createView() { return {}; }};
                            },
                        };
                    },
                };
            },
        },
        configurable: true,
        writable: true,
    });
    globalThis.GPUBufferUsage = GPU_BUFFER_USAGE;
    globalThis.GPUShaderStage = GPU_SHADER_STAGE;
    globalThis.GPUTextureUsage = GPU_TEXTURE_USAGE;
    globalThis.GPUMapMode = GPU_MAP_MODE;
}

function mockWebGpu({
    features = [],
    maxStorageBuffersPerShaderStage = 8,
    maxUniformBufferBindingSize = 65536,
    maxStorageBufferBindingSize = 134217728,
    maxBufferSize = 268435456,
    format = "rgba8unorm",
    rejectSharedWriteBuffer = false,
    failMapAsync = null,
    fillTexturePixel = null,
} = {}) {
    const adapterFeatures = new Set(features);
    const records = {
        deviceDescriptors: [],
        bindGroupLayouts: [],
        bindGroups: [],
        buffers: [],
        writes: [],
        writeAttempts: [],
        dispatches: [],
        draws: 0,
    };
    let resolveLost = null;
    const triggerDeviceLost = (message = "simulated device loss") => {
        resolveLost?.({message});
    };

    const adapter = {
        features: adapterFeatures,
        limits: {
            maxStorageBuffersPerShaderStage,
            maxUniformBufferBindingSize,
            maxStorageBufferBindingSize,
            maxBufferSize,
        },
        async requestDevice(descriptor = {}) {
            records.deviceDescriptors.push(descriptor);
            const enabledFeatures = new Set(
                (descriptor.requiredFeatures ?? []).filter(f => adapterFeatures.has(f)),
            );
            const limit = descriptor.requiredLimits?.maxStorageBuffersPerShaderStage ?? 8;
            if (limit > maxStorageBuffersPerShaderStage) {
                throw Error("requested limit exceeds adapter limit");
            }
            const lost = new Promise(resolve => {
                resolveLost = resolve;
            });
            const device = {
                features: enabledFeatures,
                limits: {
                    maxStorageBuffersPerShaderStage: limit,
                    maxUniformBufferBindingSize,
                    maxStorageBufferBindingSize,
                    maxBufferSize,
                },
                lost,
                queue: {
                    writeBuffer(buffer, offset, data) {
                        const shared = typeof SharedArrayBuffer !== "undefined" &&
                            data.buffer instanceof SharedArrayBuffer;
                        records.writeAttempts.push({buffer, offset, byteLength: data.byteLength, shared, data});
                        if (rejectSharedWriteBuffer && shared) {
                            throw new TypeError("SharedArrayBuffer view not allowed in writeBuffer");
                        }
                        const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
                        buffer.data.set(bytes, offset);
                        records.writes.push({buffer, offset, byteLength: bytes.byteLength, shared, data});
                    },
                    submit() {},
                },
                createShaderModule({code}) {
                    return {
                        code,
                        async getCompilationInfo() { return {messages: []}; },
                    };
                },
                createBuffer({size, usage}) {
                    const buf = {
                        size,
                        usage,
                        data: new Uint8Array(size),
                        destroyed: false,
                        mapped: false,
                        mapCount: 0,
                        unmapCount: 0,
                        mappedRanges: [],
                        async mapAsync() {
                            if (buf.destroyed) throw Error("cannot map destroyed buffer");
                            if (buf.mapped) throw Error("buffer is already mapped");
                            if (failMapAsync) {
                                const err = typeof failMapAsync === "function" ? failMapAsync(buf) : failMapAsync;
                                if (err) throw err;
                            }
                            buf.mapped = true;
                            buf.mapCount += 1;
                        },
                        getMappedRange(offset = 0, len = size - offset) {
                            if (buf.destroyed) throw Error("cannot getMappedRange on destroyed buffer");
                            if (!buf.mapped) throw Error("buffer is not mapped");
                            if (offset < 0 || len < 0 || offset + len > size) {
                                throw RangeError("mapped range out of bounds");
                            }
                            buf.mappedRanges.push({offset, len});
                            return buf.data.buffer.slice(offset, offset + len);
                        },
                        unmap() {
                            if (buf.destroyed) throw Error("cannot unmap destroyed buffer");
                            if (!buf.mapped) throw Error("buffer is not mapped");
                            buf.mapped = false;
                            buf.unmapCount += 1;
                        },
                        destroy() {
                            buf.mapped = false;
                            buf.destroyed = true;
                        },
                    };
                    records.buffers.push(buf);
                    return buf;
                },
                createBindGroupLayout(desc) {
                    records.bindGroupLayouts.push(desc);
                    return desc;
                },
                createPipelineLayout(desc) { return desc; },
                createBindGroup(desc) {
                    records.bindGroups.push(desc);
                    return desc;
                },
                async createRenderPipelineAsync(desc) { return desc; },
                async createComputePipelineAsync(desc) { return desc; },
                createCommandEncoder() {
                    let currentGroup = null;
                    return {
                        beginRenderPass() {
                            return {
                                setPipeline() {},
                                setBindGroup(_, g) { currentGroup = g; },
                                draw() { records.draws += 1; },
                                end() {},
                            };
                        },
                        beginComputePass() {
                            return {
                                setPipeline() {},
                                setBindGroup(_, g) { currentGroup = g; },
                                dispatchWorkgroups(cols, rows) {
                                    records.dispatches.push({cols, rows, group: currentGroup});
                                    // Stamp a deterministic pattern into output buffer binding 0.
                                    const outBuf = currentGroup.entries[0].resource.buffer;
                                    const view = new Uint32Array(outBuf.data.buffer);
                                    for (let i = 0; i < view.length; i++) {
                                        view[i] = ((cols << 16) | rows ^ i) >>> 0;
                                    }
                                },
                                end() {},
                            };
                        },
                        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
                            if (src.destroyed || src.mapped) throw Error("invalid copy source buffer state");
                            if (dst.destroyed || dst.mapped) throw Error("invalid copy destination buffer state");
                            dst.data.set(src.data.subarray(srcOff, srcOff + size), dstOff);
                        },
                        copyTextureToBuffer(_src, {buffer, bytesPerRow}, [rw, rh]) {
                            if (buffer.destroyed || buffer.mapped) throw Error("invalid texture copy destination buffer state");
                            if (bytesPerRow * rh > buffer.size) throw RangeError("texture copy exceeds destination buffer");
                            if (fillTexturePixel) {
                                const first = fillTexturePixel(0, 0);
                                if (first) {
                                    for (let y = 0; y < rh; y++) {
                                        for (let x = 0; x < rw; x++) {
                                            const [c0, c1, c2, c3] = fillTexturePixel(x, y);
                                            const off = y * bytesPerRow + x * 4;
                                            buffer.data[off] = c0;
                                            buffer.data[off + 1] = c1;
                                            buffer.data[off + 2] = c2;
                                            buffer.data[off + 3] = c3;
                                        }
                                    }
                                }
                            }
                        },
                        finish() { return {}; },
                    };
                },
            };
            return device;
        },
    };

    const gpu = {
        async requestAdapter() { return adapter; },
        getPreferredCanvasFormat() { return format; },
    };
    return {gpu, records, triggerDeviceLost};
}

function writeCString(memory, offset, text) {
    const bytes = new TextEncoder().encode(text);
    new Uint8Array(memory.buffer, offset, bytes.length).set(bytes);
    return bytes.length;
}

function readCString(memory, offset, maxLen) {
    const view = new Uint8Array(memory.buffer, offset, maxLen);
    const end = view.indexOf(0);
    return new TextDecoder().decode(view.subarray(0, end < 0 ? maxLen : end));
}

test("negotiateDeviceDescriptor requests only advertised optional features and raised storage limit", () => {
    const minimal = negotiateDeviceDescriptor({
        features: new Set(["timestamp-query"]),
        limits: {maxStorageBuffersPerShaderStage: 8},
    });
    assert.deepEqual(minimal, {
        requiredFeatures: [],
        requiredLimits: {maxStorageBuffersPerShaderStage: 8},
    });

    const partial = negotiateDeviceDescriptor({
        features: new Set(["shader-f16", "bgra8unorm-storage", "unrelated"]),
        limits: {maxStorageBuffersPerShaderStage: 16},
    });
    assert.deepEqual(partial, {
        requiredFeatures: ["shader-f16", "bgra8unorm-storage"],
        requiredLimits: {maxStorageBuffersPerShaderStage: 16},
    });

    const full = negotiateDeviceDescriptor({
        features: new Set(["shader-f16", "subgroups", "bgra8unorm-storage"]),
        limits: {maxStorageBuffersPerShaderStage: 32},
    });
    assert.deepEqual(full, {
        requiredFeatures: ["shader-f16", "subgroups", "bgra8unorm-storage"],
        requiredLimits: {maxStorageBuffersPerShaderStage: 32},
    });

    const caps = readGpuCaps({
        features: new Set(["shader-f16", "subgroups"]),
        limits: {maxStorageBuffersPerShaderStage: 16},
    });
    assert.deepEqual(caps, {
        shaderF16: true,
        subgroups: true,
        bgra8unormStorage: false,
        maxStorageBuffersPerShaderStage: 16,
        featureBits: CAP_SHADER_F16 | CAP_SUBGROUPS,
    });

    assert.throws(
        () => readGpuCaps({features: new Set(), limits: {maxStorageBuffersPerShaderStage: 4}}),
        /invalid WebGPU maxStorageBuffersPerShaderStage/,
    );
    assert.throws(
        () => readGpuCaps({features: new Set(), limits: {}}),
        /invalid WebGPU maxStorageBuffersPerShaderStage/,
    );
});

test("pf_wg_caps reports negotiated device capabilities into Wasm memory", async t => {
    const {gpu, records} = mockWebGpu({
        features: ["shader-f16", "subgroups", "bgra8unorm-storage"],
        maxStorageBuffersPerShaderStage: 16,
    });
    installWebGpuGlobals(t, gpu);
    const memory = new WebAssembly.Memory({initial: 1});
    const host = createWebGpuBridge({
        width: 16,
        height: 8,
        getMemory: () => memory,
        browserInput: false,
        fail(err) { throw err; },
    });

    const ok = await host.bridge.pf_wg_caps(64, 2);
    assert.equal(ok, 1);
    const words = new Uint32Array(memory.buffer, 64, 2);
    assert.equal(words[0], CAP_SHADER_F16 | CAP_SUBGROUPS | CAP_BGRA8UNORM_STORAGE);
    assert.equal(words[1], 16);
    assert.deepEqual(records.deviceDescriptors, [{
        requiredFeatures: ["shader-f16", "subgroups", "bgra8unorm-storage"],
        requiredLimits: {maxStorageBuffersPerShaderStage: 16},
    }]);
    assert.equal(host.caps().maxStorageBuffersPerShaderStage, 16);

    // Invalid output buffers are errors even when the caller can fall back to SIMD.
    const sentinel = new Uint32Array(memory.buffer, 128, 2);
    sentinel.set([0xdeadbeef, 0xcafebabe]);
    assert.equal(await host.bridge.pf_wg_caps(0, 2, 512, 256), 2);
    assert.equal(await host.bridge.pf_wg_caps(128, 1, 512, 256), 2);
    assert.equal(await host.bridge.pf_wg_caps(128, 0, 512, 256), 2);
    assert.match(readCString(memory, 512, 256), /invalid WebGPU capability buffer/);
    assert.deepEqual(Array.from(sentinel), [0xdeadbeef, 0xcafebabe]);
});

test("pf_wg_caps returns 0 gracefully when adapter is unavailable and pf_wg_link_v2 reports diagnostic", async t => {
    installWebGpuGlobals(t, {
        async requestAdapter() { return null; },
        getPreferredCanvasFormat() { return "rgba8unorm"; },
    });
    const memory = new WebAssembly.Memory({initial: 1});
    const host = createWebGpuBridge({
        width: 8,
        height: 8,
        getMemory: () => memory,
        browserInput: false,
        fail(err) { throw err; },
    });
    assert.equal(await host.bridge.pf_wg_caps(64, 2), 0);
    const srcLen = writeCString(memory, 128, "// empty");
    const handle = await host.bridge.pf_wg_link_v2(1, 128, srcLen, 0, 0, 0, 512, 256);
    assert.equal(handle, 0);
    assert.match(readCString(memory, 512, 256), /WebGPU adapter unavailable/);
});

test("surface draws update only changed frame tables while keeping captures and the pipeline", async t => {
    const {gpu, records} = mockWebGpu();
    installWebGpuGlobals(t, gpu);
    const memory = new WebAssembly.Memory({initial: 1, maximum: 1, shared: true});
    const {bridge} = createWebGpuBridge({
        width: 8, height: 4, getMemory: () => memory, browserInput: false,
        fail(err) { throw err; },
    });
    const srcLen = writeCString(memory, 128, "// surface");
    const msg = 512;
    const captured = 1024, first = 1100, second = 1200, updates = 1300;
    new Float32Array(memory.buffer, captured, 2).set([42, 43]);
    new Float32Array(memory.buffer, first, 3).set([1, 2, 3]);
    new Float32Array(memory.buffer, second, 1).set([4]);
    const handle = await bridge.pf_wg_link_v2(KIND_SURFACE, 128, srcLen, captured, 2, 0, msg, 256, 4);
    assert.ok(handle);
    const draw = (...words) => {
        new Uint32Array(memory.buffer, updates, words.length).set(words);
        return bridge.pf_wg_render_v2(handle, 8, 4, 0, 0, 0, 0, msg, 256, updates, words.length / 3);
    };
    assert.equal(await draw(0, first, 3, 3, second, 1), 1);
    const table = records.bindGroups[0].entries[1].resource.buffer;
    const values = new Float32Array(table.data.buffer);
    assert.deepEqual([...values], [42, 43, 1, 2, 3, 4]);
    new Float32Array(memory.buffer, second, 1).set([5]);
    assert.equal(await draw(3, second, 1), 1);
    assert.equal(await draw(), 1);
    assert.deepEqual([...values], [42, 43, 1, 2, 3, 5]);
    assert.deepEqual(records.writes.map(w => [w.offset, w.byteLength]), [[0, 8], [8, 12], [20, 4], [20, 4]]);
    assert.equal(records.bindGroups.length, 1);
    assert.equal(records.bindGroupLayouts.length, 1);
    assert.equal(await draw(3, first, 3), 0);
    assert.match(readCString(memory, msg, 256), /invalid WebGPU frame table update/);
    assert.equal(records.draws, 3);
    bridge.pf_wg_release(handle);
    assert.equal(table.destroyed, true);
});

test("pf_wg_caps reports a rejected device request to the caller", async t => {
    let attempts = 0;
    installWebGpuGlobals(t, {
        async requestAdapter() {
            return {
                async requestDevice() {
                    attempts++;
                    throw Error("negotiated limit unsupported");
                },
            };
        },
    });
    const memory = new WebAssembly.Memory({initial: 1});
    const host = createWebGpuBridge({
        width: 8,
        height: 8,
        getMemory: () => memory,
        browserInput: false,
        fail(err) { throw err; },
    });
    for (const ptr of [512, 768]) {
        assert.equal(await host.bridge.pf_wg_caps(64, 2, ptr, 256), 2);
        assert.equal(readCString(memory, ptr, 256), "negotiated limit unsupported");
    }
    assert.equal(attempts, 1);
});

test("fragment and compute pipelines bind uniform args with 16-byte vec4f padding and support storage fallback", async t => {
    const {gpu, records} = mockWebGpu({maxStorageBuffersPerShaderStage: 12});
    installWebGpuGlobals(t, gpu);
    const memory = new WebAssembly.Memory({initial: 2});
    const host = createWebGpuBridge({
        width: 8,
        height: 4,
        getMemory: () => memory,
        browserInput: false,
        fail(err) { throw err; },
    });

    const srcPtr = 128;
    const srcLen = writeCString(memory, srcPtr, "@compute @workgroup_size(8, 8) fn collapse() {}");
    const msgPtr = 512;

    // Surface with uniform args (default): binding 0 is "uniform", binding 1 is "read-only-storage".
    const surfHandle = await host.bridge.pf_wg_link_v2(KIND_SURFACE, srcPtr, srcLen, 0, 0, 0, msgPtr, 256);
    assert.equal(surfHandle, 1);
    assert.deepEqual(records.bindGroupLayouts[0].entries, [
        {binding: 0, visibility: GPU_SHADER_STAGE.FRAGMENT, buffer: {type: "uniform"}},
        {binding: 1, visibility: GPU_SHADER_STAGE.FRAGMENT, buffer: {type: "read-only-storage"}},
    ]);

    // Render with 0 args -> minimum 16-byte UNIFORM buffer.
    assert.equal(await host.bridge.pf_wg_render_v2(surfHandle, 8, 4, 0, 0, 0, 0, msgPtr, 256), 1);
    let surfArgsBuf = records.bindGroups.at(-1).entries[0].resource.buffer;
    assert.equal(surfArgsBuf.size, 16);
    assert.equal(surfArgsBuf.usage, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST);

    // Render with 5 floats -> padded to 32 bytes (2 x vec4f) and exact floats uploaded.
    const argsPtr = 1024;
    const inputFloats = new Float32Array([1.25, -2.5, 3.75, 4.0, 5.5]);
    new Float32Array(memory.buffer, argsPtr, inputFloats.length).set(inputFloats);
    assert.equal(
        await host.bridge.pf_wg_render_v2(surfHandle, 19, 11, argsPtr, inputFloats.length, 0, 0, msgPtr, 256),
        1,
    );
    assert.deepEqual([host.canvas().width, host.canvas().height], [19, 11]);
    surfArgsBuf = records.bindGroups.at(-1).entries[0].resource.buffer;
    assert.equal(surfArgsBuf.size, 32);
    assert.equal(surfArgsBuf.usage, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST);
    assert.deepEqual(
        Array.from(new Float32Array(surfArgsBuf.data.buffer, 0, 8)),
        [1.25, -2.5, 3.75, 4.0, 5.5, 0, 0, 0],
    );

    // Compute with uniform args allows planes + 2 <= 12 (i.e. 10 planes succeeds, 11 fails).
    const compTenPlanes = await host.bridge.pf_wg_link_v2(1, srcPtr, srcLen, 0, 0, 10, msgPtr, 256);
    assert.equal(compTenPlanes, 2);
    assert.equal(records.bindGroupLayouts[1].entries[1].buffer.type, "uniform");
    const compElevenPlanes = await host.bridge.pf_wg_link_v2(1, srcPtr, srcLen, 0, 0, 11, msgPtr, 256);
    assert.equal(compElevenPlanes, 0);
    assert.match(readCString(memory, msgPtr, 256), /too many WebGPU plane bindings/);

    // Compute with storage args fallback (KIND_ARGS_STORAGE): binding 1 is read-only-storage,
    // consuming one extra storage slot (10 planes exceeds limit 12 because 10 + 3 = 13 > 12).
    const compStorageFail = await host.bridge.pf_wg_link_v2(
        1 | KIND_ARGS_STORAGE,
        srcPtr,
        srcLen,
        0,
        0,
        10,
        msgPtr,
        256,
    );
    assert.equal(compStorageFail, 0);
    const compStorageOk = await host.bridge.pf_wg_link_v2(
        1 | KIND_ARGS_STORAGE,
        srcPtr,
        srcLen,
        0,
        0,
        9,
        msgPtr,
        256,
    );
    assert.equal(compStorageOk, 3);
    assert.equal(records.bindGroupLayouts[2].entries[1].buffer.type, "read-only-storage");

    // Submit 2D dispatch on uniform compute pipeline (0 planes) and storage fallback pipeline.
    const compUniform = await host.bridge.pf_wg_link_v2(1, srcPtr, srcLen, 0, 0, 0, msgPtr, 256);
    assert.equal(compUniform, 4);
    const cmdPtr = 2048;
    const outPtr = 4096;
    const outBytes = 8 * 4 * 4;
    // [handle, cols=1, rows=1, outBytes, argsPtr, argsLen=5, inputsLen=0]
    new Uint32Array(memory.buffer, cmdPtr, 7).set([
        compUniform, 120, 17, outBytes, argsPtr, 5, 0,
    ]);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 7, outPtr, outBytes, msgPtr, 256), 1);
    const lastDispatch = records.dispatches.at(-1);
    assert.equal(lastDispatch.cols, 120);
    assert.equal(lastDispatch.rows, 17);
    const compArgsBuf = lastDispatch.group.entries[1].resource.buffer;
    assert.equal(compArgsBuf.usage, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST);
    assert.equal(compArgsBuf.size, 32);
    const readback = new Uint32Array(memory.buffer, outPtr, 8 * 4);
    assert.equal(readback[0], ((120 << 16) | 17) >>> 0);

    // Storage fallback compute pipeline uses GPUBufferUsage.STORAGE for args.
    const compStorageZeroPlanes = await host.bridge.pf_wg_link_v2(
        1 | KIND_ARGS_STORAGE,
        srcPtr,
        srcLen,
        0,
        0,
        0,
        msgPtr,
        256,
    );
    new Uint32Array(memory.buffer, cmdPtr, 7).set([
        compStorageZeroPlanes, 1, 1, outBytes, argsPtr, 5, 0,
    ]);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 7, outPtr, outBytes, msgPtr, 256), 1);
    const storageArgsBuf = records.dispatches.at(-1).group.entries[1].resource.buffer;
    assert.equal(storageArgsBuf.usage, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST);
    assert.equal(storageArgsBuf.size, 20);

    // Release destroys associated GPU buffers.
    host.bridge.pf_wg_release(compUniform);
    assert.equal(compArgsBuf.destroyed, true);
    host.bridge.pf_wg_release(surfHandle);
    host.bridge.pf_wg_release(compTenPlanes);
    host.bridge.pf_wg_release(compStorageOk);
    host.bridge.pf_wg_release(compStorageZeroPlanes);
});

test("steady-state 1080p render and submit loops have zero MAP_READ, bindGroup, and Float32Array.slice churn", async t => {
    const origSlice = Float32Array.prototype.slice;
    let sliceCalls = 0;
    Float32Array.prototype.slice = function (...args) {
        sliceCalls += 1;
        return origSlice.apply(this, args);
    };
    t.after(() => {
        Float32Array.prototype.slice = origSlice;
    });

    let generatePixels = false;
    const {gpu, records} = mockWebGpu({
        format: "bgra8unorm",
        fillTexturePixel: (x, y) => (generatePixels ? [10 + (x & 0x3f), 20 + (y & 0x3f), 200, 255] : null),
    });
    installWebGpuGlobals(t, gpu);

    // Allocate enough Wasm memory for 1080p readback (1920 * 1080 * 4 = 8,294,400 bytes) + inputs.
    const width = 1920;
    const height = 1080;
    const frameBytes = width * height * 4;
    const memory = new WebAssembly.Memory({initial: 320, maximum: 320, shared: true});
    const host = createWebGpuBridge({
        width,
        height,
        getMemory: () => memory,
        browserInput: false,
        fail(err) { throw err; },
    });

    const srcPtr = 128;
    const srcLen = writeCString(memory, srcPtr, "@compute @workgroup_size(8, 8) fn collapse() {}");
    const msgPtr = 512;
    const tablePtr = 1024;
    new Float32Array(memory.buffer, tablePtr, 8).set([1, 2, 3, 4, 5, 6, 7, 8]);
    const argsPtr = 2048;
    new Float32Array(memory.buffer, argsPtr, 4).set([0.25, 0.5, 0.75, 1.0]);
    const cmdPtr = 4096;
    const outPtr = 8192;
    const planePtr = outPtr + frameBytes + 4096;
    new Float32Array(memory.buffer, planePtr, 16).fill(3.5);

    const surfHandle = await host.bridge.pf_wg_link_v2(KIND_SURFACE, srcPtr, srcLen, tablePtr, 8, 0, msgPtr, 256);
    const compHandle = await host.bridge.pf_wg_link_v2(1, srcPtr, srcLen, tablePtr, 8, 1, msgPtr, 256);
    assert.ok(surfHandle > 0 && compHandle > 0);

    // Command: [handle, cols, rows, outBytes, argsPtr, argsLen, inputsLen=1, planePtr, planeLen]
    new Uint32Array(memory.buffer, cmdPtr, 9).set([
        compHandle, 240, 135, frameBytes, argsPtr, 4, 1, planePtr, 16,
    ]);

    // Warmup iteration for both render readback and compute submit.
    assert.equal(await host.bridge.pf_wg_render_v2(surfHandle, width, height, argsPtr, 4, outPtr, frameBytes, msgPtr, 256), 1);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 9, outPtr, frameBytes, msgPtr, 256), 1);

    const mapReadBuffers = () => records.buffers.filter(b => (b.usage & GPU_BUFFER_USAGE.MAP_READ) !== 0);
    const warmupMapReadCount = mapReadBuffers().length;
    const warmupBindGroupCount = records.bindGroups.length;
    assert.equal(warmupMapReadCount, 1);
    assert.equal(warmupBindGroupCount, 2);
    assert.equal(sliceCalls, 0);

    // 60 steady-state 1080p pulls.
    for (let i = 0; i < 60; i++) {
        assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 9, outPtr, frameBytes, msgPtr, 256), 1);
        assert.equal(await host.bridge.pf_wg_render_v2(surfHandle, width, height, argsPtr, 4, outPtr, frameBytes, msgPtr, 256), 1);
    }

    assert.equal(mapReadBuffers().length - warmupMapReadCount, 0);
    assert.equal(records.bindGroups.length - warmupBindGroupCount, 0);
    assert.equal(sliceCalls, 0);

    const staging = mapReadBuffers()[0];
    assert.equal(staging.mapped, false);
    assert.equal(staging.destroyed, false);
    assert.equal(staging.mapCount, 122);
    assert.equal(staging.unmapCount, 122);

    // Reusing the larger 1080p staging buffer for a smaller BGRA render readback maps only the exact byte range
    // and copies only rh rows with exact BGRA->RGBA swap.
    generatePixels = true;
    const smallW = 3;
    const smallH = 2;
    const smallBytes = smallW * smallH * 4;
    const smallBytesPerRow = 256;
    const smallOutPtr = outPtr;
    const sentinel = new Uint8Array(memory.buffer, smallOutPtr, smallBytes + 16);
    sentinel.fill(0xaa);
    assert.equal(
        await host.bridge.pf_wg_render_v2(surfHandle, smallW, smallH, argsPtr, 4, smallOutPtr, smallBytes, msgPtr, 256),
        1,
    );
    assert.deepEqual(staging.mappedRanges.at(-1), {offset: 0, len: smallBytesPerRow * smallH});
    // Pixel (0, 0): mock wrote BGRA [10, 20, 200, 255] -> swapped to RGBA [200, 20, 10, 255].
    assert.deepEqual(Array.from(sentinel.subarray(0, 4)), [200, 20, 10, 255]);
    // Pixel (2, 1): mock wrote BGRA [12, 21, 200, 255] -> swapped to RGBA [200, 21, 12, 255].
    assert.deepEqual(Array.from(sentinel.subarray(20, 24)), [200, 21, 12, 255]);
    // Bytes past smallBytes untouched.
    assert.deepEqual(Array.from(sentinel.subarray(smallBytes, smallBytes + 4)), [0xaa, 0xaa, 0xaa, 0xaa]);

    // Reusing the larger staging buffer for a smaller compute submit maps exact outBytes.
    const smallCompBytes = 64;
    new Uint32Array(memory.buffer, cmdPtr, 9).set([
        compHandle, 4, 2, smallCompBytes, argsPtr, 4, 1, planePtr, 16,
    ]);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 9, outPtr, smallCompBytes, msgPtr, 256), 1);
    assert.deepEqual(staging.mappedRanges.at(-1), {offset: 0, len: smallCompBytes});
    assert.equal(new Uint32Array(memory.buffer, outPtr, 1)[0], ((4 << 16) | 2) >>> 0);
    assert.equal(staging.mapped, false);

    host.bridge.pf_wg_release(surfHandle);
    host.bridge.pf_wg_release(compHandle);
});

test("bind group cache invalidates when args, input, output, or chained buffers change", async t => {
    const {gpu, records} = mockWebGpu();
    installWebGpuGlobals(t, gpu);
    const memory = new WebAssembly.Memory({initial: 2});
    const host = createWebGpuBridge({
        width: 8,
        height: 4,
        getMemory: () => memory,
        browserInput: false,
        fail(err) { throw err; },
    });

    const srcPtr = 128;
    const srcLen = writeCString(memory, srcPtr, "@compute @workgroup_size(8, 8) fn collapse() {}");
    const msgPtr = 512;
    const argsPtr = 1024;
    const planePtr = 2048;
    const cmdPtr = 4096;
    const outPtr = 8192;

    const pA = await host.bridge.pf_wg_link_v2(1, srcPtr, srcLen, 0, 0, 0, msgPtr, 256);
    const pB = await host.bridge.pf_wg_link_v2(1, srcPtr, srcLen, 0, 0, 0, msgPtr, 256);
    const pConsumer = await host.bridge.pf_wg_link_v2(1, srcPtr, srcLen, 0, 0, 1, msgPtr, 256);

    // 1. Initial submit with host plane input -> 1 bindGroup.
    new Uint32Array(memory.buffer, cmdPtr, 9).set([
        pConsumer, 1, 1, 64, argsPtr, 4, 1, planePtr, 4,
    ]);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 9, outPtr, 64, msgPtr, 256), 1);
    assert.equal(records.bindGroups.length, 1);

    // 2. Identical sizes -> cached bindGroup reused.
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 9, outPtr, 64, msgPtr, 256), 1);
    assert.equal(records.bindGroups.length, 1);

    // 3. Grow args buffer (4 floats -> 12 floats) -> bindGroup rebuilt.
    new Uint32Array(memory.buffer, cmdPtr, 9).set([
        pConsumer, 1, 1, 64, argsPtr, 12, 1, planePtr, 4,
    ]);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 9, outPtr, 64, msgPtr, 256), 1);
    assert.equal(records.bindGroups.length, 2);

    // 4. Grow input plane buffer (4 floats -> 32 floats) -> bindGroup rebuilt.
    new Uint32Array(memory.buffer, cmdPtr, 9).set([
        pConsumer, 1, 1, 64, argsPtr, 12, 1, planePtr, 32,
    ]);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 9, outPtr, 64, msgPtr, 256), 1);
    assert.equal(records.bindGroups.length, 3);

    // 5. Resize outBuffer (64 bytes -> 128 bytes) -> bindGroup rebuilt.
    new Uint32Array(memory.buffer, cmdPtr, 9).set([
        pConsumer, 1, 1, 128, argsPtr, 12, 1, planePtr, 32,
    ]);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 9, outPtr, 128, msgPtr, 256), 1);
    assert.equal(records.bindGroups.length, 4);

    // 6. Chained submission: pA (index 0), pB (index 1), pConsumer reading outputs[0].
    new Uint32Array(memory.buffer, cmdPtr, 23).set([
        pA, 1, 1, 64, argsPtr, 4, 0,
        pB, 1, 1, 64, argsPtr, 4, 0,
        pConsumer, 1, 1, 128, argsPtr, 12, 1, 0, 0,
    ]);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 23, outPtr, 128, msgPtr, 256), 1);
    const afterChain0 = records.bindGroups.length;
    assert.equal(afterChain0, 7); // pA + pB + pConsumer (switched to pA.outBuffer)

    // Repeat identical chain -> zero new bindGroups.
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 23, outPtr, 128, msgPtr, 256), 1);
    assert.equal(records.bindGroups.length, afterChain0);

    // Switch pConsumer input to outputs[1] (pB.outBuffer) -> only pConsumer rebuilds bindGroup.
    new Uint32Array(memory.buffer, cmdPtr, 23).set([
        pA, 1, 1, 64, argsPtr, 4, 0,
        pB, 1, 1, 64, argsPtr, 4, 0,
        pConsumer, 1, 1, 128, argsPtr, 12, 1, 1, 0,
    ]);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 23, outPtr, 128, msgPtr, 256), 1);
    assert.equal(records.bindGroups.length, afterChain0 + 1);

    host.bridge.pf_wg_release(pA);
    host.bridge.pf_wg_release(pB);
    host.bridge.pf_wg_release(pConsumer);
});

test("SharedArrayBuffer uploads fall back to reusable non-shared scratch when writeBuffer throws TypeError", async t => {
    const warnings = [];
    const origWarn = console.warn;
    console.warn = (...args) => {
        warnings.push(args);
    };
    t.after(() => {
        console.warn = origWarn;
    });

    const {gpu, records} = mockWebGpu({rejectSharedWriteBuffer: true});
    installWebGpuGlobals(t, gpu);
    const memory = new WebAssembly.Memory({initial: 2, maximum: 2, shared: true});
    const host = createWebGpuBridge({
        width: 8,
        height: 4,
        getMemory: () => memory,
        browserInput: false,
        fail(err) { throw err; },
    });

    const srcPtr = 128;
    const srcLen = writeCString(memory, srcPtr, "@compute @workgroup_size(8, 8) fn collapse() {}");
    const msgPtr = 512;
    const tablePtr = 1024;
    new Float32Array(memory.buffer, tablePtr, 4).set([10, 20, 30, 40]);
    const argsPtr = 2048;
    new Float32Array(memory.buffer, argsPtr, 3).set([1.5, 2.5, 3.5]);
    const planePtr = 3072;
    new Float32Array(memory.buffer, planePtr, 6).set([7, 8, 9, 10, 11, 12]);
    const cmdPtr = 4096;
    const outPtr = 8192;

    // 1. pf_wg_link_v2 table upload hits TypeError once, logs warning once, remembers fallback mode, and succeeds via scratch.
    const handle = await host.bridge.pf_wg_link_v2(1, srcPtr, srcLen, tablePtr, 4, 1, msgPtr, 256);
    assert.equal(handle, 1);
    assert.equal(records.writeAttempts.filter(w => w.shared).length, 1);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0][0], /SharedArrayBuffer/);
    assert.match(warnings[0][0], /SharedArrayBuffer view not allowed in writeBuffer/);
    assert.ok(warnings[0][1] instanceof TypeError);
    assert.equal(records.writes.length, 1);
    assert.equal(records.writes[0].shared, false);
    const firstScratchBuf = records.writes[0].data.buffer;
    assert.deepEqual(
        Array.from(new Float32Array(records.writes[0].buffer.data.buffer, 0, 4)),
        [10, 20, 30, 40],
    );

    // 2. Subsequent args (3 floats <= 4) reuses the exact same scratch ArrayBuffer without retrying shared write.
    //    Plane (6 floats > 4) grows scratch once.
    new Uint32Array(memory.buffer, cmdPtr, 9).set([
        handle, 1, 1, 32, argsPtr, 3, 1, planePtr, 6,
    ]);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 9, outPtr, 32, msgPtr, 256), 1);
    assert.equal(records.writeAttempts.filter(w => w.shared).length, 1);
    assert.equal(warnings.length, 1);
    assert.equal(records.writes.length, 3);
    assert.equal(records.writes[1].data.buffer, firstScratchBuf);
    assert.deepEqual(
        Array.from(new Float32Array(records.writes[1].buffer.data.buffer, 0, 3)),
        [1.5, 2.5, 3.5],
    );
    const grownScratchBuf = records.writes[2].data.buffer;
    assert.notEqual(grownScratchBuf, firstScratchBuf);
    assert.deepEqual(
        Array.from(new Float32Array(records.writes[2].buffer.data.buffer, 0, 6)),
        [7, 8, 9, 10, 11, 12],
    );

    // 3. Another submit reuses grownScratchBuf for both args and plane without logging again.
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 9, outPtr, 32, msgPtr, 256), 1);
    assert.equal(records.writes[3].data.buffer, grownScratchBuf);
    assert.equal(records.writes[4].data.buffer, grownScratchBuf);
    assert.equal(records.writeAttempts.filter(w => w.shared).length, 1);
    assert.equal(warnings.length, 1);

    host.bridge.pf_wg_release(handle);
});

test("staging buffer grows cleanly, preserves mapAsync errors, and cleans up on release and device.lost", async t => {
    let mapError = null;
    const lostErrors = [];
    const {gpu, records, triggerDeviceLost} = mockWebGpu({
        failMapAsync: () => mapError,
    });
    installWebGpuGlobals(t, gpu);
    const memory = new WebAssembly.Memory({initial: 2});
    const host = createWebGpuBridge({
        width: 8,
        height: 4,
        getMemory: () => memory,
        browserInput: false,
        fail(err) { lostErrors.push(err); },
    });

    const srcPtr = 128;
    const srcLen = writeCString(memory, srcPtr, "@compute @workgroup_size(8, 8) fn collapse() {}");
    const msgPtr = 512;
    const argsPtr = 1024;
    const cmdPtr = 2048;
    const outPtr = 4096;

    const h1 = await host.bridge.pf_wg_link_v2(1, srcPtr, srcLen, 0, 0, 0, msgPtr, 256);
    const h2 = await host.bridge.pf_wg_link_v2(1, srcPtr, srcLen, 0, 0, 0, msgPtr, 256);
    const mapReadBuffers = () => records.buffers.filter(b => (b.usage & GPU_BUFFER_USAGE.MAP_READ) !== 0);

    // 1. Initial 64-byte staging buffer.
    new Uint32Array(memory.buffer, cmdPtr, 7).set([h1, 1, 1, 64, argsPtr, 0, 0]);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 7, outPtr, 64, msgPtr, 256), 1);
    const firstStaging = mapReadBuffers()[0];
    assert.equal(firstStaging.size, 64);
    assert.equal(firstStaging.destroyed, false);

    // 2. Grow to 256 bytes -> destroys old staging buffer and allocates new one.
    new Uint32Array(memory.buffer, cmdPtr, 7).set([h1, 1, 1, 256, argsPtr, 0, 0]);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 7, outPtr, 256, msgPtr, 256), 1);
    assert.equal(firstStaging.destroyed, true);
    const secondStaging = mapReadBuffers()[1];
    assert.equal(secondStaging.size, 256);
    assert.equal(secondStaging.destroyed, false);
    assert.equal(secondStaging.mapped, false);

    // 3. mapAsync failure does NOT call unmap() and preserves original error message.
    const unmapsBefore = secondStaging.unmapCount;
    mapError = Error("simulated mapAsync failure");
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 7, outPtr, 256, msgPtr, 256), 0);
    assert.equal(secondStaging.unmapCount, unmapsBefore);
    assert.match(readCString(memory, msgPtr, 256), /simulated mapAsync failure/);
    mapError = null;

    // 4. Releasing h1 keeps staging buffer alive while h2 remains; releasing h2 destroys it.
    host.bridge.pf_wg_release(h1);
    assert.equal(secondStaging.destroyed, false);
    host.bridge.pf_wg_release(h2);
    assert.equal(secondStaging.destroyed, true);

    // 5. Re-linking after full release allocates a fresh staging buffer, which device.lost destroys.
    const h3 = await host.bridge.pf_wg_link_v2(1, srcPtr, srcLen, 0, 0, 0, msgPtr, 256);
    new Uint32Array(memory.buffer, cmdPtr, 7).set([h3, 1, 1, 64, argsPtr, 0, 0]);
    assert.equal(await host.bridge.pf_wg_submit(cmdPtr, 7, outPtr, 64, msgPtr, 256), 1);
    const thirdStaging = mapReadBuffers()[2];
    assert.equal(thirdStaging.destroyed, false);

    triggerDeviceLost("driver reset");
    await Promise.resolve();
    assert.equal(thirdStaging.destroyed, true);
    assert.equal(lostErrors.length, 1);
    assert.match(lostErrors[0].message, /GPU device lost: driver reset/);

    host.bridge.pf_wg_release(h3);
});

test("parallel links share pipeline state and keep independent captures after release", async t => {
    const {gpu, records} = mockWebGpu({maxStorageBuffersPerShaderStage: 12});
    installWebGpuGlobals(t, gpu);
    const memory = new WebAssembly.Memory({initial: 2});
    const {bridge} = createWebGpuBridge({
        width: 8, height: 4, getMemory: () => memory,
        browserInput: false, fail(error) { throw error; },
    });
    const len = writeCString(memory, 128, "fn pixels() {}");
    new Float32Array(memory.buffer, 64, 2).set([13, 21]);
    const link = ptr => bridge.pf_wg_link_v2(KIND_SURFACE, 128, len, ptr, 1, 0, 512, 256);
    const [first, second] = await Promise.all([link(64), link(68)]);
    assert.ok(first && second && first !== second);
    assert.equal(records.bindGroupLayouts.length, 1);
    assert.deepEqual(records.buffers.map(b => new Float32Array(b.data.buffer)[0]), [13, 21]);
    bridge.pf_wg_release(first);
    assert.equal(await bridge.pf_wg_render_v2(second, 8, 4, 0, 0, 0, 0, 512, 256), 1);
    bridge.pf_wg_release(second);
    const third = await link(64);
    assert.ok(third);
    assert.equal(records.bindGroupLayouts.length, 1);
    bridge.pf_wg_release(third);
});
