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
} = {}) {
    const adapterFeatures = new Set(features);
    const records = {
        deviceDescriptors: [],
        bindGroupLayouts: [],
        bindGroups: [],
        buffers: [],
        writes: [],
        dispatches: [],
        draws: 0,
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
            const device = {
                features: enabledFeatures,
                limits: {
                    maxStorageBuffersPerShaderStage: limit,
                    maxUniformBufferBindingSize,
                    maxStorageBufferBindingSize,
                    maxBufferSize,
                },
                lost: new Promise(() => {}),
                queue: {
                    writeBuffer(buffer, offset, data) {
                        const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
                        buffer.data.set(bytes, offset);
                        records.writes.push({buffer, offset, byteLength: bytes.byteLength});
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
                        async mapAsync() {},
                        getMappedRange(offset = 0, len = size - offset) {
                            return buf.data.buffer.slice(offset, offset + len);
                        },
                        destroy() { buf.destroyed = true; },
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
                            dst.data.set(src.data.subarray(srcOff, srcOff + size), dstOff);
                        },
                        copyTextureToBuffer() {},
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
    return {gpu, records};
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

    // Invalid pointer or insufficient output length must fail loudly (return 0) without writing.
    const sentinel = new Uint32Array(memory.buffer, 128, 2);
    sentinel.set([0xdeadbeef, 0xcafebabe]);
    assert.equal(await host.bridge.pf_wg_caps(0, 2), 0);
    assert.equal(await host.bridge.pf_wg_caps(128, 1), 0);
    assert.equal(await host.bridge.pf_wg_caps(128, 0), 0);
    assert.deepEqual(Array.from(sentinel), [0xdeadbeef, 0xcafebabe]);
});

test("pf_wg_caps returns 0 gracefully when adapter is unavailable and pf_wg_link reports diagnostic", async t => {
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
    const handle = await host.bridge.pf_wg_link(1, 128, srcLen, 0, 0, 0, 512, 256);
    assert.equal(handle, 0);
    assert.match(readCString(memory, 512, 256), /WebGPU adapter unavailable/);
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
    const surfHandle = await host.bridge.pf_wg_link(KIND_SURFACE, srcPtr, srcLen, 0, 0, 0, msgPtr, 256);
    assert.equal(surfHandle, 1);
    assert.deepEqual(records.bindGroupLayouts[0].entries, [
        {binding: 0, visibility: GPU_SHADER_STAGE.FRAGMENT, buffer: {type: "uniform"}},
        {binding: 1, visibility: GPU_SHADER_STAGE.FRAGMENT, buffer: {type: "read-only-storage"}},
    ]);

    // Render with 0 args -> minimum 16-byte UNIFORM buffer.
    assert.equal(await host.bridge.pf_wg_render(surfHandle, 8, 4, 0, 0, 0, 0, msgPtr, 256), 1);
    let surfArgsBuf = records.bindGroups.at(-1).entries[0].resource.buffer;
    assert.equal(surfArgsBuf.size, 16);
    assert.equal(surfArgsBuf.usage, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST);

    // Render with 5 floats -> padded to 32 bytes (2 x vec4f) and exact floats uploaded.
    const argsPtr = 1024;
    const inputFloats = new Float32Array([1.25, -2.5, 3.75, 4.0, 5.5]);
    new Float32Array(memory.buffer, argsPtr, inputFloats.length).set(inputFloats);
    assert.equal(
        await host.bridge.pf_wg_render(surfHandle, 8, 4, argsPtr, inputFloats.length, 0, 0, msgPtr, 256),
        1,
    );
    surfArgsBuf = records.bindGroups.at(-1).entries[0].resource.buffer;
    assert.equal(surfArgsBuf.size, 32);
    assert.equal(surfArgsBuf.usage, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST);
    assert.deepEqual(
        Array.from(new Float32Array(surfArgsBuf.data.buffer, 0, 8)),
        [1.25, -2.5, 3.75, 4.0, 5.5, 0, 0, 0],
    );

    // Compute with uniform args allows planes + 2 <= 12 (i.e. 10 planes succeeds, 11 fails).
    const compTenPlanes = await host.bridge.pf_wg_link(1, srcPtr, srcLen, 0, 0, 10, msgPtr, 256);
    assert.equal(compTenPlanes, 2);
    assert.equal(records.bindGroupLayouts[1].entries[1].buffer.type, "uniform");
    const compElevenPlanes = await host.bridge.pf_wg_link(1, srcPtr, srcLen, 0, 0, 11, msgPtr, 256);
    assert.equal(compElevenPlanes, 0);
    assert.match(readCString(memory, msgPtr, 256), /too many WebGPU plane bindings/);

    // Compute with storage args fallback (KIND_ARGS_STORAGE): binding 1 is read-only-storage,
    // consuming one extra storage slot (10 planes exceeds limit 12 because 10 + 3 = 13 > 12).
    const compStorageFail = await host.bridge.pf_wg_link(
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
    const compStorageOk = await host.bridge.pf_wg_link(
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
    const compUniform = await host.bridge.pf_wg_link(1, srcPtr, srcLen, 0, 0, 0, msgPtr, 256);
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
    const compStorageZeroPlanes = await host.bridge.pf_wg_link(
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
