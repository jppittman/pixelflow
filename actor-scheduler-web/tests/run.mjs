// Run the real Wasm artifact in a fresh Chrome profile. Only test assets are served.
import {spawn} from "node:child_process";
import {once} from "node:events";
import {mkdtemp, readFile, rm} from "node:fs/promises";
import {createServer} from "node:http";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const live = process.argv[2] === "--serve";
const chrome = process.env.CHROME ?? "google-chrome";
const root = fileURLToPath(new URL("../", import.meta.url));
const assets = new Map();
for (const path of ["callback.js", "wasi.js", "shared.js", "thread.js", "tests/worker.js", "tests/probe.js", "tests/browser.js"]) {
    assets.set("/" + path, ["text/javascript", await readFile(join(root, path))]);
}
assets.set("/callback.wasm", ["application/wasm", await readFile(live ? process.argv[3] : process.argv[2])]);
assets.set("/shared.wasm", ["application/wasm", await readFile(live ? process.argv[4] : process.argv[3])]);
assets.set("/", ["text/html; charset=utf-8", await readFile(join(root, "tests/browser.html"))]);

const {promise, resolve, reject} = Promise.withResolvers();
const server = createServer((req, res) => {
    res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
    res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
    if (!live && req.url === "/result" && req.method === "POST") {
        let result = "";
        req.setEncoding("utf8");
        req.on("data", chunk => result += chunk);
        req.on("end", () => {
            res.end();
            if (result === "PASS") resolve();
            else reject(new Error(result));
        });
        return;
    }
    const asset = assets.get(req.url === "/?test" ? "/" : req.url);
    if (!asset) return res.writeHead(404).end();
    res.writeHead(200, {"Content-Type": asset[0]}).end(asset[1]);
});
server.listen(live ? 8769 : 0, "127.0.0.1");
await once(server, "listening");
if (live) {
    console.log("Actor scheduler running at http://127.0.0.1:8769/");
} else {
    await testBrowser();
}

async function testBrowser() {
    const profile = await mkdtemp(join(tmpdir(), "actor-browser-"));
    const child = spawn(chrome, [
        "--headless", "--no-first-run", "--disable-background-networking",
        "--user-data-dir=" + profile, "http://127.0.0.1:" + server.address().port + "/?test",
    ], {stdio: "inherit"});
    child.on("error", reject);
    child.on("exit", code => reject(new Error("browser exited early: " + code)));
    const timeout = setTimeout(() => reject(new Error("actor callback timed out")), 60000);
    try {
        await promise;
        console.log("PASS: callback probes and 64 × 1024 shared SPSC round trips through two workers");
    } finally {
        clearTimeout(timeout);
        server.close();
        server.closeAllConnections();
        if (child.pid && child.exitCode === null && child.signalCode === null) {
            const exited = once(child, "exit");
            child.kill();
            await exited;
        }
        await rm(profile, {recursive: true, maxRetries: 3});
    }
}
