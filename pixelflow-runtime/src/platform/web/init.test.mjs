import assert from "node:assert/strict";
import test from "node:test";
import {PlatformInitPort} from "./shared.js";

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
