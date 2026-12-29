// Execute the target compiler with only its declared output directory mounted.
import {readFileSync} from "node:fs";
import {dirname, resolve} from "node:path";
import {WASI} from "node:wasi";
import {reactorImports} from "../pixelflow-runtime/src/platform/web/wasi.js";

const [, , binary, source] = process.argv;
const wasi = new WASI({
    version: "preview1",
    args: ["scene", "/out/scene.rs"],
    preopens: {"/out": dirname(resolve(source))},
});
const memory = new WebAssembly.Memory({initial: 1024, maximum: 16384, shared: true});
const imports = reactorImports(memory, () => -1);
imports.webgpu = {pf_wg_release() { throw Error("build requested a live GPU"); }};
// Never specialize a distribution for the build machine's optional SIMD.
imports.jit.supports_relaxed_simd = () => 0;
const {instance} = await WebAssembly.instantiate(readFileSync(binary), {
    ...imports, ...wasi.getImportObject(),
});
process.exitCode = wasi.start(instance);
