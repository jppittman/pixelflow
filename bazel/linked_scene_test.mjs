// Exercise the distributed reactor, including the browser's worker module cache.
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {pathToFileURL} from "node:url";
import assert from "node:assert/strict";

const dist = pathToFileURL(process.argv[2] + "/");
const {reactorImports} = await import(new URL("wasi.js", dist));
const memory = new WebAssembly.Memory({initial: 1024, maximum: 16384, shared: true});
const imports = reactorImports(memory, () => -1);
const modules = new Map();
const invoke = imports.jit.invoke;
imports.jit.invoke = (id, ptr, len, ...args) => {
    const bytes = new Uint8Array(memory.buffer, ptr, len);
    if (modules.has(id)) assert.deepEqual(bytes, modules.get(id));
    else modules.set(id, bytes.slice());
    invoke(id, ptr, len, ...args);
};
const bytes = gunzipSync(readFileSync(new URL("play.wasm.gz", dist)));
// Record the synchronous worker bridge. A missing device must reuse the SIMD
// fallback and must not retry pipeline creation on every frame.
let links = 0, releases = 0, available = true;
const frames = [];
imports.webgpu = {
    pf_wg_link(kind, ptr, len) {
        const source = new TextDecoder().decode(new Uint8Array(memory.buffer, ptr, len).slice());
        assert.match(source, /@fragment/);
        links++;
        return available ? 1 : 0;
    },
    pf_wg_render(handle, w, h, args, n) {
        assert.equal(handle, 1);
        frames.push([w, h, ...new Float32Array(memory.buffer, args, n)]);
        return 1;
    },
    pf_wg_release(handle) {
        assert.equal(handle, 1);
        releases++;
    },
};
const {instance} = await WebAssembly.instantiate(bytes, imports);
instance.exports._initialize?.();
instance.exports.link_resize_change_count_and_animate_without_compiling();
assert.ok(modules.size >= 2);
assert.equal(links, 0);
assert.equal(instance.exports.canvas_frames(), 4);
assert.equal(links, 1);
assert.equal(releases, 1);
assert.deepEqual(frames.map(f => f.slice(0, 2)), [[129,7],[129,7],[257,15],[257,15]]);
assert.notDeepEqual(frames[0], frames[1]);
available = false;
assert.equal(instance.exports.canvas_frames(), 0);
assert.equal(links, 2);
assert.equal(releases, 1);
