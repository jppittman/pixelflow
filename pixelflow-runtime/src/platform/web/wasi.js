// Minimal valid Wasm module exercising every Relaxed SIMD opcode emitted by
// `SimdProfile::Relaxed` (`f32x4.relaxed_madd`, `f32x4.relaxed_nmadd`,
// `f32x4.relaxed_min`, `f32x4.relaxed_max`, `i32x4.relaxed_laneselect`,
// `i32x4.relaxed_trunc_f32x4_s`).
const RELAXED_SIMD_PROBE = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x08, 0x01, 0x60, 0x03, 0x7b, 0x7b, 0x7b, 0x01, 0x7b,
    0x03, 0x02, 0x01, 0x00,
    0x0a, 0x28, 0x01, 0x26, 0x00,
    0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0xfd, 0x85, 0x02,
    0x20, 0x00, 0x20, 0x01, 0xfd, 0x86, 0x02,
    0x20, 0x00, 0xfd, 0x8d, 0x02,
    0x20, 0x01, 0xfd, 0x8e, 0x02,
    0x20, 0x02, 0x20, 0x00, 0xfd, 0x8b, 0x02,
    0xfd, 0x81, 0x02,
    0x0b,
]);

// Probe whether this Wasm engine validates Relaxed SIMD without trapping.
export function probeRelaxedSimd(validate = globalThis.WebAssembly?.validate) {
    try {
        return typeof validate === "function"
            && Boolean(validate.call(globalThis.WebAssembly, RELAXED_SIMD_PROBE));
    } catch {
        return false;
    }
}

// The browser reactor has no environment or filesystem. Keep the WASI surface
// small and reject unexpected services, including blocking backoff on the UI.
export function reactorImports(memory, spawn) {
    function unsupported(name) {
        throw new Error("Unsupported browser WASI operation: " + name);
    }
    // wasi-libc yields on allocator contention, including during TLS teardown.
    // Only a dedicated worker may park. Use a private word so a yield never
    // consumes an actor notification or touches the Rust heap.
    const yieldWord = typeof DedicatedWorkerGlobalScope !== "undefined"
        && self instanceof DedicatedWorkerGlobalScope
        ? new Int32Array(new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT))
        : null;
    let yieldStarted, lastYield, relaxedSimd;
    const programs = new Map();
    return {
        jit: {
            supports_relaxed_simd() {
                relaxedSimd ??= probeRelaxedSimd();
                return relaxedSimd ? 1 : 0;
            },
            invoke(id,ptr,len,origin,pitch,tables,args,out) {
                let collapse=programs.get(id);
                if (!collapse) {
                    const bytes=new Uint8Array(memory.buffer,ptr>>>0,len>>>0).slice();
                    const module=new WebAssembly.Module(bytes);
                    collapse=new WebAssembly.Instance(module,{env:{memory}}).exports.collapse;
                    programs.set(id,collapse);
                }
                collapse(origin,pitch,tables,args,out);
            },
        },
        env: {memory},
        wasi: {"thread-spawn": spawn},
        wasi_snapshot_preview1: {
            random_get(address, length) {
                // Web Crypto requires a private view and caps each call at 64 KiB.
                const dest = new Uint8Array(memory.buffer, address >>> 0, length >>> 0);
                const limit = 65536;
                for (let i = 0; i < dest.length; i += limit) {
                    dest.set(crypto.getRandomValues(new Uint8Array(Math.min(limit, dest.length-i))), i);
                }
                return 0;
            },
            environ_sizes_get(count, size) {
                const view = new DataView(memory.buffer);
                view.setUint32(count, 0, true);
                view.setUint32(size, 0, true);
                return 0;
            },
            environ_get() { return 0; }, // zero entries
            proc_exit(code) { throw new Error("WASI exit " + code); },
            clock_time_get(id, precision, out) {
                if (id !== 0 && id !== 1) unsupported("clock " + id);
                // Workers have different time origins. Use one monotonic timeline.
                const ms = id === 0 ? Date.now() : performance.timeOrigin + performance.now();
                const ns = BigInt(Math.floor(ms))*1000000n + BigInt(Math.round((ms%1)*1e6));
                new DataView(memory.buffer).setBigUint64(out, ns, true);
                return 0;
            },
            poll_oneoff() { unsupported("poll_oneoff"); },
            sched_yield() {
                if (!yieldWord) {
                    // Only a continuous burst indicates contention. Work between
                    // separate allocator waits can occur in one JS turn.
                    const now=performance.now();
                    if (lastYield===undefined || now-lastYield>1) yieldStarted=now;
                    lastYield=now;
                    if (now-yieldStarted>100) throw Error("WASI principal stalled on contention");
                    if (typeof Atomics.pause==="function") Atomics.pause();
                    return 0;
                }
                const result = Atomics.wait(yieldWord, 0, 0, 0.1);
                if (result !== "timed-out") throw new Error("unexpected yield result " + result);
                return 0;
            },
            fd_write(fd, vectors, count, written) {
                if (fd !== 1 && fd !== 2) unsupported("write to fd " + fd);
                const view = new DataView(memory.buffer);
                let text = "", total = 0;
                for (let i = 0; i < count; i++) {
                    const start = view.getUint32(vectors + 8 * i, true);
                    const length = view.getUint32(vectors + 8 * i + 4, true);
                    text += new TextDecoder().decode(new Uint8Array(memory.buffer, start, length).slice());
                    total += length;
                }
                view.setUint32(written, total, true);
                if (fd === 2) console.error(text);
                else console.log(text);
                return 0;
            },
        },
    };
}

// Link auxiliary kernels directly to the reactor heap. Only the principal
// receives DOM-facing imports. A call from another context is a hard error.
export async function linkModules(imports, modules, principal) {
    for (const [name,module] of Object.entries(modules)) {
        const instance = await WebAssembly.instantiate(module,{env:imports.env});
        imports[name] = instance.exports;
    }
    for (const [name,methods] of Object.entries(principal)) {
        imports[name] = Object.fromEntries(methods.map(method=>[method,()=>{
            throw Error(name+"."+method+" is restricted to the browser principal");
        }]));
    }
}
