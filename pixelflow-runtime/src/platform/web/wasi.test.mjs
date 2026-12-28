import test from "node:test";
import assert from "node:assert/strict";
import {probeRelaxedSimd, reactorImports} from "./wasi.js";

test("separate allocator waits in a single turn do not accumulate", t => {
    let now=0;
    t.mock.method(performance,"now",()=>now);
    const {sched_yield:yieldCpu}=reactorImports().wasi_snapshot_preview1;
    for (now of [0,0.1,60,60.1,120,120.1]) assert.equal(yieldCpu(),0);
    assert.throws(()=>{
        for (let i=0;i<110;i++) {now+=1;yieldCpu();}
    },/stalled on contention/);
});

test("Relaxed SIMD probe validates in Node and exposes 1 via jit.supports_relaxed_simd", () => {
    let probeBytes;
    assert.equal(
        probeRelaxedSimd(bytes => {
            probeBytes = bytes;
            return WebAssembly.validate(bytes);
        }),
        true,
    );
    assert.ok(probeBytes instanceof Uint8Array);
    const contains = needle =>
        probeBytes.some((_, i) => needle.every((b, j) => probeBytes[i + j] === b));
    for (const [name, encoding] of [
        ["f32x4.relaxed_madd", [0xfd, 0x85, 0x02]],
        ["f32x4.relaxed_nmadd", [0xfd, 0x86, 0x02]],
        ["f32x4.relaxed_min", [0xfd, 0x8d, 0x02]],
        ["f32x4.relaxed_max", [0xfd, 0x8e, 0x02]],
        ["i32x4.relaxed_laneselect", [0xfd, 0x8b, 0x02]],
        ["i32x4.relaxed_trunc_f32x4_s", [0xfd, 0x81, 0x02]],
    ]) {
        assert.ok(contains(encoding), `probe missing ${name}`);
    }
    assert.ok(new WebAssembly.Module(probeBytes) instanceof WebAssembly.Module);
    assert.equal(probeRelaxedSimd(), true);
    assert.equal(reactorImports().jit.supports_relaxed_simd(), 1);
});

test("Relaxed SIMD probe falls back cleanly to false / 0 when unsupported or throwing", t => {
    assert.equal(probeRelaxedSimd(() => false), false);
    assert.equal(probeRelaxedSimd(() => { throw new Error("validation unavailable"); }), false);
    assert.equal(probeRelaxedSimd(null), false);

    const validate = t.mock.method(WebAssembly, "validate", () => false);
    const {jit} = reactorImports();
    assert.equal(jit.supports_relaxed_simd(), 0);
    assert.equal(jit.supports_relaxed_simd(), 0);
    assert.equal(validate.mock.calls.length, 1);

    t.mock.method(WebAssembly, "validate", () => { throw new Error("disabled"); });
    assert.equal(reactorImports().jit.supports_relaxed_simd(), 0);
});
