// Execute the target compiler with only its declared output directory mounted.
import {readFileSync} from "node:fs";
import {dirname, resolve} from "node:path";
import {WASI} from "node:wasi";
import {reactorImports} from "../pixelflow-runtime/src/platform/web/wasi.js";

const [, , binary, source, ...entries] = process.argv;
const wasi = new WASI({
    version: "preview1",
    args: ["scene", "/out/scene.rs", ...entries],
    preopens: {"/out": dirname(resolve(source))},
});
// An application may embed more than the default heap's worth of assets.
// Use the target compiler's actual import, including its sharing contract.
const module = await WebAssembly.compile(readFileSync(binary));
const {minimum, maximum, shared} = WebAssembly.Module.imports(module)
    .find(i => i.kind === "memory" && i.module === "env" && i.name === "memory").type;
const memory = new WebAssembly.Memory({initial: minimum, maximum, shared});
const imports = reactorImports(memory, () => -1);
// An exporter can share the application's crate. Its linked runtime retains
// browser callbacks even though building a field never invokes them.
for (const {module: ns, name, kind} of WebAssembly.Module.imports(module)) {
    if (kind === "function" && ["display", "kernel", "scheduler", "webgpu"].includes(ns)) {
        (imports[ns] ??= {})[name] = () => { throw Error(`scene build requested ${ns}.${name}`); };
    }
}
// Never specialize a distribution for the build machine's optional SIMD.
imports.jit.supports_relaxed_simd = () => 0;
const instance = await WebAssembly.instantiate(module, {
    ...imports, ...wasi.getImportObject(),
});
process.exitCode = wasi.start(instance);
