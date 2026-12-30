import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {gzipSync} from "node:zlib";
import {loadBundle} from "./runtime.js";

const wasm = Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0);
const layout = {imagePages: 1, extent: [129, 7]};

test("direct and content-negotiated reactors take one module request", async () => {
    for (const encoding of ["identity", "gzip"]) {
        const paths = [];
        const [manifest, module] = await loadBundle(path => {
            paths.push(path);
            if (path === "layout.json") return Response.json(layout);
            return new Response(wasm, {headers: {
                "Content-Type": "application/wasm",
                "Content-Encoding": encoding,
            }});
        });
        assert.deepEqual(manifest, layout);
        assert.ok(module instanceof WebAssembly.Module);
        assert.deepEqual(paths, ["layout.json", "play.wasm"]);
    }
});

test("installation reports decoded bytes while a chunked response is still open", async () => {
    for (const encoding of ["identity", "gzip"]) {
        const progress = [];
        const halfway = Promise.withResolvers();
        let source;
        const body = new ReadableStream({start(controller) { source = controller; }});
        const bundle = loadBundle(path => path === "layout.json"
            ? Response.json({...layout, imageBytes: wasm.byteLength})
            : new Response(body, {headers: {
                "Content-Type": "application/wasm",
                "Content-Encoding": encoding,
                "Content-Length": String(encoding === "gzip" ? gzipSync(wasm).length : wasm.length),
            }}), value => {
                progress.push(value);
                if (value === 50) halfway.resolve();
            });
        source.enqueue(wasm.slice(0, 4));
        await Promise.race([halfway.promise, bundle]);
        assert.deepEqual(progress, [0, 50]);
        source.enqueue(wasm.slice(4));
        source.close();
        assert.ok((await bundle)[1] instanceof WebAssembly.Module);
        assert.deepEqual(progress, [0, 50, 99, 100]);
    }
});

test("a mismatched image never reports installation complete", async () => {
    for (const imageBytes of [wasm.length - 1, wasm.length + 1]) {
        const progress = [];
        await assert.rejects(loadBundle(path => path === "layout.json"
            ? Response.json({...layout, imageBytes})
            : new Response(wasm, {headers: {"Content-Type": "application/wasm"}}),
            value => progress.push(value)), /Wasm image/);
        assert.ok(!progress.includes(100));
        await assert.rejects(loadBundle(path => path === "layout.json"
            ? Response.json({...layout, imageBytes})
            : new Response(wasm, {headers: {"Content-Type": "application/wasm"}})), /Wasm image/);
    }
});

test("a static bundle streams gzip exactly once", async () => {
    for (const decoded of [false, true]) {
        const paths = [];
        const progress = [];
        const [, module] = await loadBundle(path => {
            paths.push(path);
            if (path === "layout.json") return Response.json(layout);
            if (path === "play.wasm") return new Response(null, {status: 404});
            if (decoded) return new Response(wasm, {headers: {"Content-Encoding": "gzip"}});
            return new Response(gzipSync(wasm), {headers: {"Content-Type": "application/gzip"}});
        }, value => progress.push(value));
        assert.deepEqual(progress, [0, 100], "old page-rounded layout");
        assert.ok(module instanceof WebAssembly.Module);
        assert.deepEqual(paths, ["layout.json", "play.wasm", "play.wasm.gz"]);
    }
});

test("only a missing reactor triggers the packaged fallback", async () => {
    const paths = [];
    await assert.rejects(loadBundle(path => {
        paths.push(path);
        if (path === "layout.json") return Response.json(layout);
        return new Response(null, {status: 403});
    }), /play\.wasm HTTP 403/);
    assert.deepEqual(paths, ["layout.json", "play.wasm"]);
    await assert.rejects(loadBundle(path => path === "layout.json" ? Response.json(layout)
        : new Response(null, {status: 404})), /play\.wasm\.gz HTTP 404/);
});

test("a distributed reactor uses the same manifest and never falls back to local files", async () => {
    const source = await readFile(new URL("./runtime.js", import.meta.url), "utf8");
    const ref = 'asset("play.wasm")';
    assert.equal(source.split(ref).length, 2);
    assert.ok(source.includes("const manifest="));
    const cdn = "https://cdn.example/releases/1/play.wasm";
    const patched = source
        .replaceAll('from "./', 'from "' + new URL("./", import.meta.url))
        .replace(ref, `download(asset("${cdn}"), manifest)`) + `
        async function download(request, manifest) {
            const [response, layout] = await Promise.all([request, manifest]);
            if (layout.imagePages !== 1) throw Error("Missing layout");
            return response;
        }`;
    const distributed = await import("data:text/javascript," + encodeURIComponent(patched));
    for (const status of [200, 404]) {
        const paths = [];
        const bundle = distributed.loadBundle(path => {
            paths.push(path);
            if (path === "layout.json") return Response.json(layout);
            return new Response(wasm, {status, headers: {"Content-Type": "application/wasm"}});
        });
        if (status === 200) assert.ok((await bundle)[1] instanceof WebAssembly.Module);
        else await assert.rejects(bundle, /play\.wasm HTTP 404/);
        assert.deepEqual(paths, ["layout.json", cdn]);
    }
});
