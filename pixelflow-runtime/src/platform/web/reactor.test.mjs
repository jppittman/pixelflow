import assert from "node:assert/strict";
import test from "node:test";
import {gzipSync} from "node:zlib";
import {loadReactor} from "./runtime.js";

const wasm = Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0);

test("direct and content-negotiated reactors take one request", async () => {
    for (const encoding of ["identity", "gzip"]) {
        const paths = [];
        const module = await loadReactor(path => {
            paths.push(path);
            return new Response(wasm, {headers: {
                "Content-Type": "application/wasm",
                "Content-Encoding": encoding,
            }});
        });
        assert.ok(module instanceof WebAssembly.Module);
        assert.deepEqual(paths, ["play.wasm"]);
    }
});

test("a static bundle streams gzip exactly once", async () => {
    for (const decoded of [false, true]) {
        const paths = [];
        const module = await loadReactor(path => {
            paths.push(path);
            if (path === "play.wasm") return new Response(null, {status: 404});
            if (decoded) return new Response(wasm, {headers: {"Content-Encoding": "gzip"}});
            return new Response(gzipSync(wasm), {headers: {"Content-Type": "application/gzip"}});
        });
        assert.ok(module instanceof WebAssembly.Module);
        assert.deepEqual(paths, ["play.wasm", "play.wasm.gz"]);
    }
});

test("only a missing reactor triggers the packaged fallback", async () => {
    const paths = [];
    await assert.rejects(loadReactor(path => {
        paths.push(path);
        return new Response(null, {status: 403});
    }), /play\.wasm HTTP 403/);
    assert.deepEqual(paths, ["play.wasm"]);
    await assert.rejects(loadReactor(() => new Response(null, {status: 404})), /play\.wasm\.gz HTTP 404/);
});
