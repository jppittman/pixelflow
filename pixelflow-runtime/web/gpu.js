export async function shader(device, path) {
    const source = await fetch(path);
    if (!source.ok) throw Error(path + " HTTP " + source.status);
    const module = device.createShaderModule({code: await source.text()});
    const {messages} = await module.getCompilationInfo();
    if (messages.length) throw Error(messages.map(m => m.lineNum + ": " + m.message).join("\n"));
    return module;
}

export async function webgpu(canvas, args, tableBytes, fail) {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw Error("WebGPU adapter unavailable. Try WASM SIMD.");
    const device = await adapter.requestDevice();
    device.lost.then(info => fail(Error("GPU device lost: " + info.message)));
    device.onuncapturederror = event => fail(event.error);
    const module = await shader(device, "pixels.wgsl");
    const format = navigator.gpu.getPreferredCanvasFormat();
    // Auto layout drops unused bindings for constant and table-free fields.
    const layout=device.createBindGroupLayout({entries:[0,1].map(binding=>({
        binding,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"read-only-storage"},
    }))});
    const pipeline = await device.createRenderPipelineAsync({
        layout:device.createPipelineLayout({bindGroupLayouts:[layout]}),
        vertex: {module, entryPoint:"triangle"},
        fragment: {module, entryPoint:"pixels", targets:[{format}]},
    });
    const context = canvas.getContext("webgpu");
    context.configure({device,format,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
    const storage = size => device.createBuffer({size:Math.max(4,size),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    const params = storage(args.byteLength);
    const data = storage(tableBytes);
    let uploaded=false;
    const group = device.createBindGroup({layout,
        entries:[params,data].map((buffer,binding)=>({binding,resource:{buffer}}))});
    const {width,height} = canvas;
    return async function draw(readback, tables) {
        // The first frame loan publishes the completed immutable tables.
        if (!uploaded) {
            if (tables.byteLength!==tableBytes) throw Error("Unexpected scene table size");
            if (tableBytes) device.queue.writeBuffer(data,0,tables.slice());
            uploaded=true;
        }
        if (args.length) device.queue.writeBuffer(params,0,args);
        const texture = context.getCurrentTexture();
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginRenderPass({colorAttachments:[{
            view:texture.createView(), loadOp:"clear", storeOp:"store", clearValue:[0,0,0,1],
        }]});
        pass.setPipeline(pipeline);
        pass.setBindGroup(0,group);
        pass.draw(3);
        pass.end();
        const row = width*4;
        const bytesPerRow = Math.ceil(row/256)*256;
        const buffer = readback && device.createBuffer({
            size:bytesPerRow*height,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        if (readback) encoder.copyTextureToBuffer({texture},{buffer,bytesPerRow},[width,height]);
        device.queue.submit([encoder.finish()]);
        if (!readback) return;
        await buffer.mapAsync(GPUMapMode.READ);
        const mapped = new Uint8Array(buffer.getMappedRange());
        const bytes = new Uint8Array(row*height);
        for (let y=0; y<height; y++) {
            bytes.set(mapped.subarray(y*bytesPerRow,y*bytesPerRow+row),y*row);
        }
        buffer.destroy();
        // Only parity readback needs native reference byte order.
        if (format === "bgra8unorm") {
            for (let i=0; i<bytes.length; i+=4) {
                const blue = bytes[i];
                bytes[i] = bytes[i+2];
                bytes[i+2] = blue;
            }
        }
        return bytes;
    };
}
