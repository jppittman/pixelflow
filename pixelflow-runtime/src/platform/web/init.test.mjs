import assert from "node:assert/strict";
import test from "node:test";
import {PlatformInitPort, runShared} from "./shared.js";

const limit = bytes => ({setMemoryLimit: {bytes}});
const page = 65536;

test("PlatformInit caps total shared memory, independent of initial size", () => {
    const port = new PlatformInitPort();
    port.send(limit(3 * page));
    assert.throws(() => port.send(limit(4 * page)), /closed/);
    const memory = port.start(2, 100);
    assert.ok(memory.buffer instanceof SharedArrayBuffer);
    assert.equal(memory.grow(1), 2);
    assert.throws(() => memory.grow(1), RangeError);
    assert.throws(() => port.send(limit(4 * page)), /closed/);
    assert.throws(() => port.start(1, 2), /already started/);
});

test("no message retains the host default and closes the init port", () => {
    const port = new PlatformInitPort();
    const memory = port.start(1, 1);
    assert.equal(memory.grow(1), 1);
    assert.throws(() => memory.grow(1), RangeError);
    assert.throws(() => port.send(limit(3 * page)), /closed/);
});

test("invalid ceilings and unsupported messages fail before allocation", () => {
    const port = new PlatformInitPort();
    for (const bytes of [0, -page, 1, 2 ** 32 + page, NaN, Infinity, "65536", null]) {
        assert.throws(() => port.send(limit(bytes)), RangeError);
    }
    for (const message of [null, {}, {unknown: 4}, {setMemoryLimit: {bytes: page, typo: 1}}]) {
        assert.throws(() => port.send(message), TypeError);
    }
    port.send(limit(page));
    assert.throws(() => port.start(2, 2), /below initial/);
});

// (import "wasi" "thread-spawn" (func $spawn (param i32) (result i32)))
// (func (export "dispatch") (result i32) (drop (call $spawn (i32.const 0))) (i32.const 0))
const spawnThenFinish = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x0a, 0x02, 0x60, 0x01, 0x7f, 0x01, 0x7f, 0x60, 0x00, 0x01, 0x7f,
    0x02, 0x15, 0x01, 0x04, ...Buffer.from("wasi"), 0x0c, ...Buffer.from("thread-spawn"), 0x00, 0x00,
    0x03, 0x02, 0x01, 0x01,
    0x07, 0x0c, 0x01, 0x08, ...Buffer.from("dispatch"), 0x00, 0x01,
    0x0a, 0x0b, 0x01, 0x09, 0x00, 0x41, 0x00, 0x10, 0x00, 0x1a, 0x41, 0x00, 0x0b,
]);

test("the engine is over when its main actor is, whatever its workers do", async t => {
    let running = 0;
    // A run queue's worker: it starts and never returns.
    globalThis.Worker = class {
        postMessage() { running++; }
        terminate() { running--; }
    };
    globalThis.crossOriginIsolated = true;
    t.after(() => {
        delete globalThis.Worker;
        delete globalThis.crossOriginIsolated;
    });
    const {workers} = await runShared(new WebAssembly.Module(spawnThenFinish));
    assert.equal(workers, 1);
    assert.equal(running, 0);
});

test("a queued worker wake after cancellation cannot reach the closed actor", async t => {
    const controller = new AbortController();
    const previous = {Worker: globalThis.Worker, isolated: globalThis.crossOriginIsolated};
    let lateWake;
    globalThis.crossOriginIsolated = true;
    globalThis.Worker = class {
        postMessage() {
            lateWake = this.onmessage.bind(this, {data: {type: "wake"}});
            controller.abort();
        }
        terminate() {}
    };
    t.after(() => {
        if (previous.Worker === undefined) delete globalThis.Worker;
        else globalThis.Worker = previous.Worker;
        if (previous.isolated === undefined) delete globalThis.crossOriginIsolated;
        else globalThis.crossOriginIsolated = previous.isolated;
    });
    t.mock.method(WebAssembly, "instantiate", async (_, imports) => ({
        exports: {dispatch() {
            imports.wasi["thread-spawn"](0);
            return 1;
        }},
    }));
    await assert.rejects(runShared({}, controller.signal, {initial: 1}), {name: "AbortError"});
    assert.doesNotThrow(lateWake);
});
