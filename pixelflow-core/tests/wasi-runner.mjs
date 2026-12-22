// From the workspace root, run the ordinary Rust integration test on 32-bit WASI.
// CARGO_TARGET_WASM32_WASIP1_THREADS_RUNNER="node $PWD/pixelflow-core/tests/wasi-runner.mjs" cargo test --release -p pixelflow-core --target wasm32-wasip1-threads --test periodic
import {readFile} from "node:fs/promises";
import {WASI} from "node:wasi";
import {reactorImports} from "../../pixelflow-runtime/src/platform/web/wasi.js";

const [path, ...args] = process.argv.slice(2);
// A standalone example accepts its own arguments after the separator.
const argv = args[0] === "--" ? args.slice(1) : ["--test-threads=1", ...args];
const wasi = new WASI({version:"preview1", args:[path, ...argv], returnOnExit:true});
const memory = new WebAssembly.Memory({initial:512, maximum:16384, shared:true});
const imports = reactorImports(memory, () => { throw Error("unexpected test thread"); });
const {instance} = await WebAssembly.instantiate(await readFile(path), {
    ...imports,
    ...wasi.getImportObject(),
});
process.exitCode = wasi.start(instance);
