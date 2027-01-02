import {followMount,installInput,replaceCanvas} from "./input.js";
import {PlatformInitPort,runShared} from "./shared.js";

export function loadBundle(request = fetch, onInstallProgress) {
    async function asset(path) {
        let response = await request(path);
        // Only a local static distribution can substitute the packaged file.
        if (path === "play.wasm" && response.status === 404 && !response.redirected) {
            response = unpackReactor(await asset("play.wasm.gz"));
        }
        if (!response.ok) throw Error(path+" HTTP "+response.status);
        if (path === "play.wasm") {
            return trackInstallation(response, await manifest, onInstallProgress);
        }
        return response;
    }
    // Distributors rewrite the reactor request to a CDN and use the in-flight
    // manifest to track download progress during streaming compilation.
    const manifest=asset("layout.json").then(response => response.json());
    return Promise.all([manifest, WebAssembly.compileStreaming(asset("play.wasm"))]);
}

// Count the decoded bytes that reach the compiler. Content-Length can describe
// the compressed transfer. Older layouts round the image up to a Wasm page.
function trackInstallation(response, {imageBytes, imagePages}, report) {
    const total = imageBytes ?? imagePages * 65536;
    if (!Number.isSafeInteger(total) || total <= 0) throw Error("Invalid Wasm image size");
    const minimum = imageBytes ?? total - 65535;
    let loaded = 0;
    let percent = 0;
    report?.(0);
    const stream = response.body.pipeThrough(new TransformStream({
        transform(chunk, controller) {
            loaded += chunk.byteLength;
            if (loaded > total) throw Error("Wasm image exceeds its layout");
            const next = Math.min(99, Math.floor(100 * loaded / total));
            if (next !== percent) {
                percent = next;
                report?.(percent);
            }
            controller.enqueue(chunk);
        },
        flush() {
            if (loaded < minimum) throw Error("Incomplete Wasm image");
            report?.(100);
        },
    }));
    return new Response(stream, {headers: response.headers});
}

function unpackReactor(packed) {
    // Fetch has already decoded any HTTP content encoding. A bare gzip file
    // still needs decompression before the browser can compile its stream.
    const encoded = packed.headers.get("Content-Encoding") ?? "";
    const body = /\bgzip\b/i.test(encoded)
        ? packed.body
        : packed.body.pipeThrough(new DecompressionStream("gzip"));
    return new Response(body, {
        headers: {"Content-Type": "application/wasm"},
    });
}

export const OPTIONAL_FEATURES = Object.freeze([
    "shader-f16",
    "subgroups",
    "bgra8unorm-storage",
]);
export const CAP_SHADER_F16 = 1 << 0;
export const CAP_SUBGROUPS = 1 << 1;
export const CAP_BGRA8UNORM_STORAGE = 1 << 2;
export const MIN_STORAGE_BUFFERS_PER_SHADER_STAGE = 8;
export const KIND_SURFACE = 0;
export const KIND_ARGS_STORAGE = 1 << 8;

export function negotiateDeviceDescriptor(adapter) {
    const requiredFeatures = OPTIONAL_FEATURES.filter(feature => adapter.features?.has?.(feature));
    const requiredLimits = {};
    const maxStorage = adapter.limits?.maxStorageBuffersPerShaderStage;
    if (Number.isInteger(maxStorage) && maxStorage > 0) {
        requiredLimits.maxStorageBuffersPerShaderStage = maxStorage;
    }
    return {requiredFeatures, requiredLimits};
}

export function readGpuCaps(device) {
    const has = feature => Boolean(device.features?.has?.(feature));
    const shaderF16 = has("shader-f16");
    const subgroups = has("subgroups");
    const bgra8unormStorage = has("bgra8unorm-storage");
    const maxStorageBuffersPerShaderStage = device.limits?.maxStorageBuffersPerShaderStage;
    if (!Number.isInteger(maxStorageBuffersPerShaderStage) ||
        maxStorageBuffersPerShaderStage < MIN_STORAGE_BUFFERS_PER_SHADER_STAGE) {
        throw Error("invalid WebGPU maxStorageBuffersPerShaderStage: " + maxStorageBuffersPerShaderStage);
    }
    const featureBits =
        (shaderF16 ? CAP_SHADER_F16 : 0) |
        (subgroups ? CAP_SUBGROUPS : 0) |
        (bgra8unormStorage ? CAP_BGRA8UNORM_STORAGE : 0);
    return {
        shaderF16,
        subgroups,
        bgra8unormStorage,
        maxStorageBuffersPerShaderStage,
        featureBits,
    };
}

export function createWebGpuBridge({width, height, getMemory, browserInput, fail}) {
    let devicePromise;
    let gpuCanvas;
    let gpuContext;
    let format;
    let caps = {
        shaderF16: false,
        subgroups: false,
        bgra8unormStorage: false,
        maxStorageBuffersPerShaderStage: MIN_STORAGE_BUFFERS_PER_SHADER_STAGE,
        featureBits: 0,
    };
    let nextHandle = 1;
    const pipelines = new Map();
    const definitions = new Map();
    let stagingBuffer = null;
    let copySharedUploads = false;
    let uploadScratch = null;

    function destroyStagingBuffer() {
        stagingBuffer?.destroy();
        stagingBuffer = null;
    }

    async function availableDevice() {
        if (!devicePromise) {
            devicePromise = (async () => {
                const adapter = await navigator.gpu?.requestAdapter();
                if (!adapter) return null;
                const device = await adapter.requestDevice(negotiateDeviceDescriptor(adapter));
                caps = readGpuCaps(device);
                device.lost.then(info => {
                    destroyStagingBuffer();
                    fail(Error("GPU device lost: " + info.message));
                });
                device.onuncapturederror = event => fail(event.error);
                format = navigator.gpu.getPreferredCanvasFormat();
                gpuCanvas = document.createElement("canvas");
                if (browserInput) {
                    gpuCanvas.style.touchAction = "none";
                    gpuCanvas.tabIndex = -1;
                }
                gpuCanvas.width = width;
                gpuCanvas.height = height;
                gpuContext = gpuCanvas.getContext("webgpu");
                gpuContext.configure({
                    device,
                    format,
                    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
                });
                return device;
            })();
        }
        return devicePromise;
    }

    async function ensureDevice() {
        const device = await availableDevice();
        if (!device) throw Error("WebGPU adapter unavailable");
        return device;
    }

    function writeDiagnostic(msgPtr, cap, text) {
        const ptr = msgPtr >>> 0;
        const limit = cap >>> 0;
        if (!ptr || !limit) return;
        const bytes = new TextEncoder().encode(String(text));
        const dest = new Uint8Array(getMemory().buffer, ptr, limit);
        const count = Math.min(bytes.length, limit - 1);
        dest.set(bytes.subarray(0, count));
        dest[count] = 0;
    }

    function createStorage(device, size, usage) {
        const limit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
        if (size > limit) throw Error("WebGPU storage exceeds device limit");
        return device.createBuffer({size: Math.max(4, size), usage});
    }

    function createUniform(device, size) {
        const limit = Math.min(device.limits.maxBufferSize, device.limits.maxUniformBufferBindingSize);
        const padded = Math.max(16, Math.ceil(size / 16) * 16);
        if (padded > limit) throw Error("WebGPU uniform exceeds device limit");
        return device.createBuffer({
            size: padded,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
    }

    function ensureStagingBuffer(device, requiredBytes) {
        const size = Math.max(4, requiredBytes);
        if (!stagingBuffer || stagingBuffer.size < size) {
            const next = device.createBuffer({
                size,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            stagingBuffer?.destroy();
            stagingBuffer = next;
        }
        return stagingBuffer;
    }

    function ensureBindGroup(device, entry, buffers) {
        const prev = entry.boundBuffers;
        if (entry.bindGroup && prev && prev.length === buffers.length) {
            let same = true;
            for (let i = 0; i < buffers.length; i++) {
                if (prev[i] !== buffers[i]) {
                    same = false;
                    break;
                }
            }
            if (same) return entry.bindGroup;
        }
        entry.bindGroup = device.createBindGroup({
            layout: entry.layout,
            entries: buffers.map((buffer, binding) => ({binding, resource: {buffer}})),
        });
        entry.boundBuffers = buffers.slice();
        return entry.bindGroup;
    }

    function writeF32Buffer(device, buffer, memory, ptr, count, byteOffset = 0) {
        if (!count) return;
        const view = new Float32Array(memory.buffer, ptr, count);
        const isShared = typeof SharedArrayBuffer !== "undefined" && memory.buffer instanceof SharedArrayBuffer;
        if (!copySharedUploads || !isShared) {
            try {
                device.queue.writeBuffer(buffer, byteOffset, view);
                return;
            } catch (error) {
                if (!isShared || !(error instanceof TypeError)) {
                    throw error;
                }
                copySharedUploads = true;
                console.warn(
                    "WebGPU queue.writeBuffer rejected SharedArrayBuffer view (" +
                        (error.message || error) +
                        "); falling back to scratch copy for this session",
                    error,
                );
            }
        }
        if (!uploadScratch || uploadScratch.length < count) {
            uploadScratch = new Float32Array(count);
        }
        const copy = uploadScratch.length === count ? uploadScratch : uploadScratch.subarray(0, count);
        copy.set(view);
        device.queue.writeBuffer(buffer, byteOffset, copy);
    }

    function upload(device, owner, memory, ptr, count) {
        const bytes = Math.max(4, count * 4);
        if (!owner.buffer || owner.buffer.size < bytes) {
            const buffer = createStorage(device, bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
            owner.buffer?.destroy();
            owner.buffer = buffer;
        }
        writeF32Buffer(device, owner.buffer, memory, ptr, count);
        return owner.buffer;
    }

    function uploadArgs(device, entry, memory, ptr, count) {
        if (entry.argsStorage) {
            return upload(device, entry.args, memory, ptr, count);
        }
        const bytes = Math.max(16, Math.ceil(count / 4) * 16);
        if (!entry.args.buffer || entry.args.buffer.size < bytes) {
            const buffer = createUniform(device, bytes);
            entry.args.buffer?.destroy();
            entry.args.buffer = buffer;
        }
        writeF32Buffer(device, entry.args.buffer, memory, ptr, count);
        return entry.args.buffer;
    }

    return {
        canvas() {
            return gpuCanvas;
        },
        caps() {
            return {...caps};
        },
        bridge: {
            async pf_wg_caps(outPtr, words, msgPtr, cap) {
                const ptr = outPtr >>> 0;
                const count = words >>> 0;
                try {
                    if (!ptr || count < 2) throw Error("invalid WebGPU capability buffer");
                    if (!await availableDevice()) return 0;
                    const dest = new Uint32Array(getMemory().buffer, ptr, 2);
                    dest[0] = caps.featureBits >>> 0;
                    dest[1] = caps.maxStorageBuffersPerShaderStage >>> 0;
                    return 1;
                } catch (error) {
                    writeDiagnostic(msgPtr, cap, error?.message ?? error);
                    return 2;
                }
            },
            async pf_wg_link_v2(kind, srcPtr, srcLen, tablesPtr, tableWords, planes, msgPtr, cap, frameWords, definition = 0) {
                let tablesBuffer;
                try {
                    const device = await ensureDevice();
                    const memory = getMemory();
                    const rawKind = kind >>> 0;
                    const baseKind = rawKind & 0xff;
                    const argsStorage = Boolean(rawKind & KIND_ARGS_STORAGE);
                    const argsBufferType = argsStorage ? "read-only-storage" : "uniform";
                    planes >>>= 0;
                    const storageBindings = baseKind === KIND_SURFACE
                        ? (argsStorage ? 2 : 1)
                        : planes + (argsStorage ? 3 : 2);
                    if (storageBindings > device.limits.maxStorageBuffersPerShaderStage) {
                        throw Error("too many WebGPU plane bindings");
                    }
                    const wordCount = tableWords >>> 0;
                    frameWords >>>= 0;
                    tablesBuffer = createStorage(
                        device,
                        (wordCount + frameWords) * 4,
                        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                    );
                    writeF32Buffer(device, tablesBuffer, memory, tablesPtr >>> 0, wordCount);
                    // Share the immutable pipeline and layout only. A pending
                    // installation is shared even across concurrent frame loans.
                    const install = async () => {
                        const code = new TextDecoder().decode(
                            new Uint8Array(memory.buffer, srcPtr >>> 0, srcLen >>> 0).slice(),
                        );
                        const module = device.createShaderModule({code});
                        const {messages} = await module.getCompilationInfo();
                        const errors = messages.filter(m => m.type === "error");
                        if (errors.length) {
                            throw Error(errors.map(m => m.lineNum + ": " + m.message).join("\n"));
                        }
                        let pipeline, layout;
                        if (baseKind === KIND_SURFACE) {
                            layout = device.createBindGroupLayout({
                                entries: [
                                    {binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: {type: argsBufferType}},
                                    {binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: {type: "read-only-storage"}},
                                ],
                            });
                            pipeline = await device.createRenderPipelineAsync({
                                layout: device.createPipelineLayout({bindGroupLayouts: [layout]}),
                                vertex: {module, entryPoint: "triangle"},
                                fragment: {module, entryPoint: "pixels", targets: [{format}]},
                            });
                        } else {
                            layout = device.createBindGroupLayout({
                                entries: [
                                    {binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: {type: "storage"}},
                                    {binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: {type: argsBufferType}},
                                    ...Array.from({length: planes + 1}, (_, i) => ({
                                        binding: i + 2,
                                        visibility: GPUShaderStage.COMPUTE,
                                        buffer: {type: "read-only-storage"},
                                    })),
                                ],
                            });
                            pipeline = await device.createComputePipelineAsync({
                                layout: device.createPipelineLayout({bindGroupLayouts: [layout]}),
                                compute: {module, entryPoint: "collapse"},
                            });
                        }
                        return {pipeline, layout};
                    };
                    let ready = definitions.get(definition);
                    if (!ready) {
                        ready = install();
                        if (definition) {
                            definitions.set(definition, ready);
                            ready.catch(() => definitions.delete(definition));
                        }
                    }
                    const {pipeline, layout} = await ready;
                    const handle = nextHandle++;
                    pipelines.set(handle, {
                        kind: baseKind,
                        argsStorage,
                        pipeline,
                        layout,
                        tablesBuffer,
                        wordCount,
                        frameWords,
                        args: {},
                        inputs: Array.from({length: planes}, () => ({})),
                        outBuffer: null,
                        bindGroup: null,
                        boundBuffers: null,
                    });
                    return handle;
                } catch (error) {
                    tablesBuffer?.destroy();
                    writeDiagnostic(msgPtr, cap, error?.message ?? error);
                    return 0;
                }
            },
            async pf_wg_render_v2(handle, w, h, argsPtr, argsLen, readbackPtr, readbackLen, msgPtr, cap,
                               updatesPtr, updateCount) {
                try {
                    const entry = pipelines.get(handle >>> 0);
                    if (!entry || entry.kind !== KIND_SURFACE) {
                        writeDiagnostic(msgPtr, cap, "invalid WebGPU surface pipeline");
                        return 0;
                    }
                    const device = await ensureDevice();
                    const memory = getMemory();
                    const args = uploadArgs(device, entry, memory, argsPtr >>> 0, argsLen >>> 0);
                    // The immutable prefix was installed once. Every update
                    // addresses words relative to the start of the frame area.
                    const updates = new Uint32Array(memory.buffer, updatesPtr >>> 0, (updateCount >>> 0) * 3);
                    for (let i = 0; i < updates.length; i += 3) {
                        const offset = updates[i], ptr = updates[i + 1], count = updates[i + 2];
                        if (!count || offset + count > entry.frameWords) {
                            throw Error("invalid WebGPU frame table update");
                        }
                        writeF32Buffer(device, entry.tablesBuffer, memory, ptr, count, (entry.wordCount + offset) * 4);
                    }
                    const group = ensureBindGroup(device, entry, [args, entry.tablesBuffer]);
                    if (gpuCanvas.width !== (w >>> 0)) gpuCanvas.width = w >>> 0;
                    if (gpuCanvas.height !== (h >>> 0)) gpuCanvas.height = h >>> 0;
                    const texture = gpuContext.getCurrentTexture();
                    const encoder = device.createCommandEncoder();
                    const pass = encoder.beginRenderPass({
                        colorAttachments: [{
                            view: texture.createView(),
                            loadOp: "clear",
                            storeOp: "store",
                            clearValue: [0, 0, 0, 1],
                        }],
                    });
                    pass.setPipeline(entry.pipeline);
                    pass.setBindGroup(0, group);
                    pass.draw(3);
                    pass.end();

                    const rw = w >>> 0;
                    const rh = h >>> 0;
                    const rLen = readbackLen >>> 0;
                    let readBuf = null;
                    const row = rw * 4;
                    const bytesPerRow = Math.ceil(row / 256) * 256;
                    const readBytes = bytesPerRow * rh;
                    if (rLen > 0) {
                        readBuf = ensureStagingBuffer(device, readBytes);
                        encoder.copyTextureToBuffer({texture}, {buffer: readBuf, bytesPerRow}, [rw, rh]);
                    }
                    device.queue.submit([encoder.finish()]);
                    if (readBuf) {
                        await readBuf.mapAsync(GPUMapMode.READ);
                        let dest;
                        try {
                            const mapped = new Uint8Array(readBuf.getMappedRange(0, readBytes));
                            dest = new Uint8Array(memory.buffer, readbackPtr >>> 0, rLen);
                            for (let y = 0; y < rh; y++) {
                                dest.set(mapped.subarray(y * bytesPerRow, y * bytesPerRow + row), y * row);
                            }
                        } finally {
                            readBuf.unmap();
                        }
                        if (format === "bgra8unorm") {
                            for (let i = 0; i < rLen; i += 4) {
                                const blue = dest[i];
                                dest[i] = dest[i + 2];
                                dest[i + 2] = blue;
                            }
                        }
                    }
                    return 1;
                } catch (error) {
                    writeDiagnostic(msgPtr, cap, error?.message ?? error);
                    return 0;
                }
            },
            async pf_wg_submit(commandsPtr, words, outPtr, outBytes, msgPtr, cap) {
                try {
                    const device = await ensureDevice();
                    const memory = getMemory();
                    const stream = new Uint32Array(memory.buffer, commandsPtr >>> 0, words >>> 0);
                    let cursor = 0;
                    function read() {
                        if (cursor >= stream.length) throw Error("truncated WebGPU dispatch");
                        return stream[cursor++];
                    }
                    const outputs = [];
                    const encoder = device.createCommandEncoder();
                    const pass = encoder.beginComputePass();
                    while (cursor < stream.length) {
                        const entry = pipelines.get(read());
                        if (!entry || entry.kind === KIND_SURFACE) throw Error("invalid WebGPU compute pipeline");
                        const cols = read(), rows = read(), bytes = read();
                        if (!entry.outBuffer || entry.outBuffer.size !== bytes) {
                            const out = createStorage(device, bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
                            entry.outBuffer?.destroy();
                            entry.outBuffer = out;
                        }
                        const args = uploadArgs(device, entry, memory, read(), read());
                        if (read() !== entry.inputs.length) throw Error("wrong WebGPU binding count");
                        const buffers = [entry.outBuffer, args, entry.tablesBuffer];
                        for (const input of entry.inputs) {
                            const source = read(), count = read();
                            // A zero length names a previous result in this submission.
                            const plane = count ? upload(device, input, memory, source, count) : outputs[source];
                            if (!plane) throw Error("missing WebGPU input plane");
                            buffers.push(plane);
                        }
                        const group = ensureBindGroup(device, entry, buffers);
                        pass.setPipeline(entry.pipeline);
                        pass.setBindGroup(0, group);
                        pass.dispatchWorkgroups(cols, rows);
                        outputs.push(entry.outBuffer);
                    }
                    pass.end();
                    const result = outputs.at(-1);
                    const bytes = outBytes >>> 0;
                    if (!result || result.size !== bytes) throw Error("invalid WebGPU result size");
                    const staging = ensureStagingBuffer(device, bytes);
                    encoder.copyBufferToBuffer(result, 0, staging, 0, bytes);
                    device.queue.submit([encoder.finish()]);
                    await staging.mapAsync(GPUMapMode.READ);
                    try {
                        const mapped = new Uint8Array(staging.getMappedRange(0, bytes));
                        new Uint8Array(memory.buffer, outPtr >>> 0, bytes).set(mapped);
                    } finally {
                        staging.unmap();
                    }
                    return 1;
                } catch (error) {
                    writeDiagnostic(msgPtr, cap, error?.message ?? error);
                    return 0;
                }
            },
            pf_wg_release(handle) {
                const entry = pipelines.get(handle >>> 0);
                if (!entry) throw Error("unknown WebGPU pipeline during release");
                entry.tablesBuffer?.destroy();
                entry.args.buffer?.destroy();
                for (const input of entry.inputs) input.buffer?.destroy();
                entry.outBuffer?.destroy();
                entry.bindGroup = null;
                entry.boundBuffers = null;
                pipelines.delete(handle >>> 0);
                if (pipelines.size === 0) {
                    destroyStagingBuffer();
                }
                return 0;
            },
        },
    };
}

// One page owns one reactor and one outstanding frame loan.
export async function openRuntime({mount,signal,fail,platformInit,browserInput=false,onRenderer=()=>{},onInstallProgress,prepareImports}) {
    const [layout,module] = await loadBundle(path => fetch(path, {signal}), onInstallProgress);
    // A WASI command tears the session down on return. Only the principal
    // initializes the reactor and invokes Rust main, once, before dispatch.
    const names = new Set(WebAssembly.Module.exports(module).map(e => e.name));
    if (!names.has("_initialize") || !names.has("__main_void") || names.has("_start")) {
        throw new TypeError("Expected a Rust WASI reactor executable with _initialize and __main_void");
    }
    const init = new PlatformInitPort();
    if (layout.platformInit !== undefined) init.send(layout.platformInit);
    if (platformInit !== undefined) init.send(platformInit);
    const {extent:[width,height]} = layout;
    const online = Promise.withResolvers();
    async function wait(promise) {
        signal.throwIfAborted();
        const interrupted=Promise.withResolvers();
        const reject=()=>interrupted.reject(signal.reason);
        signal.addEventListener("abort",reject,{once:true});
        try {
            return await Promise.race([promise,interrupted.promise]);
        } finally {
            signal.removeEventListener("abort",reject);
        }
    }
    let app, memory, pending;
    let onPresent = () => {};
    let simdCanvas, simdCtx, simdImage;
    let activeMode;
    const webgpuHost = createWebGpuBridge({
        width,
        height,
        getMemory: () => memory,
        browserInput,
        fail,
    });

    function ensureSimdRenderer(width, height) {
        if (!simdCanvas) {
            simdCanvas = document.createElement("canvas");
            if (browserInput) {
                simdCanvas.style.touchAction = "none";
                simdCanvas.tabIndex = -1;
            }
            simdCtx = simdCanvas.getContext("2d", {alpha: false});
        }
        if (!simdImage || simdCanvas.width !== width || simdCanvas.height !== height) {
            simdCanvas.width = width;
            simdCanvas.height = height;
            simdImage = simdCtx.createImageData(width, height);
        }
        return simdCanvas;
    }

    const display = {
        ready: online.resolve,
        present(address, gpu, width, height, logicalWidth, logicalHeight) {
            const mode = gpu ? "gpu" : "simd";
            const canvas = gpu ? webgpuHost.canvas() : ensureSimdRenderer(width, height);
            if (!canvas) throw Error("WebGPU surface unavailable");
            if (canvas.width !== width || canvas.height !== height) throw Error("Unexpected canvas extent");
            canvas.logicalWidth = logicalWidth;
            canvas.logicalHeight = logicalHeight;
            if (!canvas.isConnected || activeMode !== mode) {
                replaceCanvas(mount, canvas);
                activeMode = mode;
                onRenderer(mode);
            }
            if (!gpu) {
                const bytes = new Uint8ClampedArray(memory.buffer, address >>> 0, width * height * 4);
                simdImage.data.set(bytes);
                simdCtx.putImageData(simdImage, 0, 0);
            }
            if (pending) {
                pending.resolve(true);
                pending = null;
            }
            onPresent(mode, width, height);
        },
    };
    // The device links all resident entries before the worklet starts pulling.
    const entries=new Map();
    const decoder=new TextDecoder();
    // The engine opens and closes audio sinks. The page decides when it may
    // make sound, which is after the first gesture.
    const sinks=new Map();
    let activated=false;
    const kernel={
        open_sink(id,address,size) {
            const name=decoder.decode(new Uint8Array(memory.buffer,address >>> 0,size >>> 0).slice());
            const sink={id,name,device:0,closed:false,prepared:Promise.withResolvers()};
            sinks.set(id,sink);
            if (activated) openSink(sink).catch(fail);
        },
        list_audio_devices() {
            listAudioDevices().catch(fail);
        },
        close_sink(id) {
            const sink=sinks.get(id);
            sinks.delete(id);
            closeSink(sink).catch(fail);
        },
        ready(id,device) {
            const sink=sinks.get(id);
            sink.device=device >>> 0;
            sink.prepared.resolve(Array.from(entries));
            entries.clear();
        },
        prepare(id,address,size) {
            if (entries.has(id)) return;
            const bytes=new Uint8Array(memory.buffer,address >>> 0,size >>> 0).slice();
            entries.set(id,WebAssembly.compile(bytes));
        },
    };
    // Static image and tables determine the initial heap. Give the optimizer
    // up to 512 MiB of additional address space, committed as needed.
    const runtimePages=256;
    const growthPages=8192;
    const initial=runtimePages+(layout.tablePages??0)+(layout.imagePages??0);
    const principal = {display, kernel};
    const bridge = {webgpu: webgpuHost.bridge};
    if (prepareImports) {
        const imports = await prepareImports({layout, signal, memory: () => memory, mount});
        for (const [name, methods] of Object.entries(imports)) {
            if (name in principal || name in bridge ||
                ["env", "scheduler", "wasi", "wasi_snapshot_preview1", "jit"].includes(name)) {
                throw new TypeError("Reserved runtime import " + name);
            }
            principal[name] = methods.principal;
            bridge[name] = methods.worker;
        }
    }
    runShared(module,signal,{
        initial,
        growthPages,
        init,
        principal,
        bridge,
        started(exports,heap) {
            app=exports;
            memory=heap;
            const status = exports.__main_void();
            if (status !== 0) throw new Error("Rust main returned status " + status);
        },
    }).then(()=>fail(Error("Engine exited")), error => {
        online.reject(error);
        fail(error);
    });
    const startup=setTimeout(()=>fail(Error("Browser driver did not start")),15000);
    let sizing;
    try { sizing = await wait(online.promise); }
    finally { clearTimeout(startup); }

    async function draw(interval=1000/60) {
        if (pending) throw Error("Overlapping frame requests");
        const frame=Promise.withResolvers();
        pending={resolve:frame.resolve};
        const timeout=setTimeout(()=>fail(Error("No frame returned by the runtime")),15000);
        try {
            app.refresh(interval);
            return await wait(frame.promise);
        } finally {
            clearTimeout(timeout);
        }
    }
    // Tell the engine when the context's samples are heard. The audio thread
    // has no clock that it could compare to the rest of the page's.
    function measure(context,device) {
        const {contextTime,performanceTime}=context.getOutputTimestamp?.() ?? {};
        if (performanceTime) {
            app.audio_clock(device,contextTime,performanceTime-performance.now());
            return;
        }
        // Nothing has been heard yet.
        const latency=context.outputLatency || context.baseLatency || 0;
        app.audio_clock(device,context.currentTime,latency*1000);
    }
    // The browser hides ids and labels until the page may use a microphone or
    // the user has picked an output. What has no id cannot be opened by name.
    async function audioDevices() {
        if (!AudioContext.prototype.setSinkId || !navigator.mediaDevices) return [];
        const found=await navigator.mediaDevices.enumerateDevices().catch(error=>{
            console.error("The browser could not list its audio devices",error);
            return [];
        });
        return found.filter(({kind,deviceId})=>
            kind==="audiooutput" && deviceId && deviceId!=="default");
    }
    async function listAudioDevices() {
        const encoder=new TextEncoder();
        const found=await audioDevices();
        if (signal.aborted) return;
        for (const [i,{deviceId,label}] of found.entries()) {
            const name=encoder.encode(deviceId);
            const shown=encoder.encode(label || "Audio output "+(i+1));
            const address=app.audio_device_text(name.length+shown.length) >>> 0;
            const text=new Uint8Array(memory.buffer,address,name.length+shown.length);
            text.set(name);
            text.set(shown,name.length);
            app.audio_device(name.length);
        }
        app.audio_devices_listed();
    }
    async function openSink(sink) {
        const context=new AudioContext();
        sink.context=context;
        if (sink.name) {
            if (!context.setSinkId) throw Error("This browser cannot choose an audio device");
            await context.setSinkId(sink.name);
            if (sink.closed) return;
        }
        const update=await connect(context,sink);
        if (sink.closed) return;
        sink.timer=setInterval(()=>{ if (context.state==="running") update(); },1000);
    }
    async function closeSink(sink) {
        sink.closed=true;
        clearInterval(sink.timer);
        await sink.context?.close();
        // No processor can run again, so nothing else holds the device.
        if (sink.device) app.audio_close(sink.device);
    }
    // Play a waiting sink on `context`, the first one unless the caller names
    // it. Returns a function that measures the context's clock again.
    async function connect(context,sink=sinks.values().next().value) {
        if (!sink) throw Error("The engine opened no audio sink");
        await context.audioWorklet.addModule("./worklet.js");
        if (sink.closed) return;
        app.audio_open(sink.id,context.sampleRate);
        const compiling=await wait(sink.prepared.promise);
        const programs=await Promise.all(compiling.map(async ([id,code])=>[id,await code]));
        if (sink.closed) return;
        const {device}=sink;
        const update=()=>measure(context,device);
        update();
        const stack=app.audio_stack();
        const node=new AudioWorkletNode(context,"pixelflow",{
            numberOfInputs:0,outputChannelCount:[1],
            processorOptions:{module,memory,programs,device,stack},
        });
        node.onprocessorerror=e=>fail(Error("Audio worklet failed: "+e.message));
        node.connect(context.destination);
        return update;
    }
    function key(k) {
        if (k.length!==1 || k.charCodeAt(0)>127) throw Error("Expected a single ASCII key");
        app.key(k.charCodeAt(0),0);
    }
    function play(onFrame = () => {}) {
        let scheduled = false, previous, listening = false;
        function activate() {
            if (!activated) signal.addEventListener("abort", () => {
                for (const {context} of sinks.values()) {
                    if (context && context.state !== "closed") context.close().catch(console.error);
                }
            }, {once: true});
            activated = true;
            for (const sink of sinks.values()) {
                if (!sink.context) openSink(sink).catch(fail);
                else if (sink.context.state !== "running") sink.context.resume().catch(fail);
            }
        }
        function schedule() {
            if (scheduled || document.hidden || signal.aborted) return;
            scheduled = true;
            requestAnimationFrame(tick);
        }
        const resize = sizing === 1 ? followMount(mount, signal, layout.extent, app.window_resized) : null;
        function tick(time) {
            scheduled = false;
            if (document.hidden || signal.aborted) return;
            const interval = previous === undefined ? 1000 / 60 : Math.max(1, time - previous);
            previous = time;
            try {
                resize?.();
                app.refresh(interval);
            } catch (error) {
                fail(error);
                return;
            }
            schedule();
        }
        onPresent = (mode, width, height) => {
            if (browserInput && !listening) {
                installInput({mount, app, signal, fail, activate, invalidate: schedule});
                listening = true;
            }
            onFrame({mode, time: performance.now(), presented: true, width, height});
        };
        function input(k) {
            activate();
            key(k);
            schedule();
        }
        document.addEventListener("visibilitychange", () => {
            previous = undefined;
            schedule();
        }, {signal});
        schedule();
        return {input};
    }
    return {play,draw,key,connect,wait,sendInit: message => init.send(message)};
}
