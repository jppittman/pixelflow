// Driver for platform::export::compute. The compiler has already chosen
// every dispatch, edge and binding. A pull supplies only the new snapshots.
import {shader} from "./gpu.js";

async function read(path) {
    const response = await fetch(path);
    if (!response.ok) throw Error(path + " HTTP " + response.status);
    return response;
}

function count(n) {
    if (!Number.isSafeInteger(n) || n < 1) throw Error("Invalid WebGPU extent " + n);
    return n;
}
function words(shape) {
    if (!Array.isArray(shape) || shape.length !== 2) throw Error("Invalid WebGPU shape");
    return count(count(shape[0]) * count(shape[1]));
}

// Keep scopes paired even when several pulls share a device.
async function checked(device, encode) {
    device.pushErrorScope("internal");
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    let value;
    try {
        value = encode();
    } finally {
        const errors = (await Promise.all([device.popErrorScope(), device.popErrorScope(), device.popErrorScope()])).filter(Boolean);
        if (errors.length) throw Error(errors.map(e => e.message).join("\n"));
    }
    return value;
}

export async function prepareCompute(device, directory) {
    const path = name => new URL(name, directory);
    const [{parameters, tables, steps}, bytes] = await Promise.all([
        read(path("compute.json")).then(r => r.json()),
        read(path("compute.bin")).then(r => r.arrayBuffer()),
    ]);
    count(steps.length);
    const pipelines = await Promise.all(steps.map(async ({inputs}, i) => {
        if (inputs.length + 2 > device.limits.maxStorageBuffersPerShaderStage)
            throw Error("Too many storage bindings in compute stage " + i);
        const module = await shader(device, path("compute-" + i + ".wgsl"));
        const entries = Array.from({length: inputs.length + 2}, (_, binding) => ({
            binding, visibility: GPUShaderStage.COMPUTE,
            buffer: {type: binding === 1 ? "storage" : "read-only-storage"},
        }));
        const layout = await checked(device, () => {
            const group = device.createBindGroupLayout({entries});
            return device.createPipelineLayout({bindGroupLayouts: [group]});
        });
        return device.createComputePipelineAsync({layout, compute: {module, entryPoint: "collapse"}});
    }));

    let offset = 0;
    const allocated = [];
    function storage(n, initial, usage) {
        const size = count(count(n) * Float32Array.BYTES_PER_ELEMENT);
        if (initial && offset + size > bytes.byteLength)
            throw Error("Truncated compute bindings");
        if (size > device.limits.maxStorageBufferBindingSize || size > device.limits.maxBufferSize)
            throw Error("Compute plane exceeds device limits");
        const b = device.createBuffer({size, usage: GPUBufferUsage.STORAGE | usage, mappedAtCreation: initial});
        allocated.push(b);
        if (initial) {
            new Uint8Array(b.getMappedRange()).set(new Uint8Array(bytes, offset, size));
            b.unmap();
            offset += size;
        }
        return b;
    }

    let closed = false;
    function close() {
        for (const b of allocated) b.destroy();
        closed = true;
    }

    const slots = [];
    const groups = [];
    try {
        await checked(device, () => {
            for (const extent of parameters) slots.push(storage(words(extent), false, GPUBufferUsage.COPY_DST));
            for (const n of tables) slots.push(storage(n, true, 0));
            steps.forEach(({inputs, extent, groups: [x,y], args}, i) => {
                if (Math.max(count(x), count(y)) > device.limits.maxComputeWorkgroupsPerDimension)
                    throw Error("Compute dispatch exceeds device limits");
                const tables = inputs.map(slot => {
                    if (!Number.isInteger(slot) || !slots[slot]) throw Error("Unbound input at stage " + i);
                    return slots[slot];
                });
                const params = args === 0 ? storage(1, false, 0) : storage(args, true, 0);
                const out = storage(words(extent), false, GPUBufferUsage.COPY_SRC);
                slots.push(out);
                groups.push(device.createBindGroup({
                    layout: pipelines[i].getBindGroupLayout(0),
                    entries: [params, out, ...tables].map((buffer, binding) => ({binding, resource: {buffer}})),
                }));
            });
            if (offset !== bytes.byteLength) throw Error("Unexpected data after compute bindings");
        });
    } catch (error) {
        close();
        throw error;
    }

    async function pull(values) {
        if (closed) throw Error("Closed compute program");
        if (values.length !== parameters.length) throw Error("Wrong number of compute inputs");
        for (let i = 0; i < parameters.length; ++i) {
            if (!(values[i] instanceof Float32Array) || values[i].byteLength !== slots[i].size)
                throw Error("Wrong type or length for compute input " + i);
        }
        const output = slots.at(-1);
        let copy;
        try {
            // Each submission snapshots its arguments, consumes all prior
            // planes on the device and publishes only its own final copy.
            await checked(device, () => {
                values.forEach((value, i) => device.queue.writeBuffer(slots[i], 0, value));
                const encoder = device.createCommandEncoder();
                const pass = encoder.beginComputePass();
                steps.forEach(({groups: [x,y]}, i) => {
                    pass.setPipeline(pipelines[i]);
                    pass.setBindGroup(0, groups[i]);
                    pass.dispatchWorkgroups(x,y);
                });
                pass.end();
                copy = device.createBuffer({size: output.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
                encoder.copyBufferToBuffer(output, 0, copy, 0, output.size);
                device.queue.submit([encoder.finish()]);
            });
            await copy.mapAsync(GPUMapMode.READ);
            return new Float32Array(copy.getMappedRange().slice(0));
        } finally {
            copy?.destroy();
        }
    }
    return {pull, close, extent: steps.at(-1).extent};
}
