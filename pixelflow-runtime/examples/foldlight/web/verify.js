export async function verify(draw,key,connect,rate) {
    const results=[];
    const context=new OfflineAudioContext(1,rate,rate);
    await connect(context);
    key("a");
    await draw("simd");
    if (await draw("simd")!==false) throw Error("Idle scene presented twice");
    const first=context.suspend(0.1);
    const second=context.suspend(0.4);
    const rendered=context.startRendering();
    await first;
    const start=Math.round(context.currentTime*rate);
    key("d");
    await draw("simd");
    await context.resume();
    await second;
    key("d"); // already in flight
    await draw("simd");
    key("r");
    await draw("simd");
    await context.resume();
    const samples=(await rendered).getChannelData(0);
    let peak=0, error=0;
    for (let i=0;i<samples.length;i++) {
        const u=(i-start)/(rate*0.16);
        const sample=samples[i];
        if (!Number.isFinite(sample)) throw Error("Nonfinite audio at "+i);
        if (u<0 || u>=1) {
            if (sample!==0) throw Error("Unexpected audio at "+i);
            continue;
        }
        const lift=Math.sin(u*(185+u*(460-155*u)));
        const puff=Math.sin(u*690+Math.sin(u*924)*2.5);
        const expected=Math.min(u*32,1)*(1-u)**2*(0.32*lift+0.12*Math.max(1-8*u,0)*puff);
        error=Math.max(error,Math.abs(sample-expected));
        peak=Math.max(peak,Math.abs(sample));
    }
    if (peak<0.2 || error>0.0001) throw Error("Invalid takeoff peak "+peak+" error "+error);
    results.push("AudioWorklet "+rate+" Hz peak "+peak+" max error "+error);
    for(const mode of ["simd","gpu"]) {
        for (const room of [0,1,2]) {
            const response=await fetch("room"+room+".rgba");
            if (!response.ok) throw Error("Reference frame HTTP "+response.status);
            const ref=new Uint8Array(await response.arrayBuffer());
            const actual=await draw(mode,room+1);
            if (actual.length!==ref.length) throw Error("Invalid reference length");
            let max=0,total=0,worst=0;
            for (let i=0;i<actual.length;i++) {
                const diff=Math.abs(actual[i]-ref[i]);
                if (diff>max) {max=diff;worst=i;}
                total+=diff;
            }
            const result=mode+" room "+room+" max "+max+" mean "+total/ref.length;
            results.push(result);
            if (max>1) throw Error(result+" at byte "+worst);
        }
    }
    // Restoring live output after previews and switching while idle each
    // require exactly one presentation, even with unchanged application inputs.
    for (const mode of ["gpu","simd"]) {
        if (await draw(mode)!==true) throw Error("Expected live scene on "+mode);
        if (await draw(mode)!==false) throw Error("Expected idle after switching to "+mode);
    }
    return results.join("\n");
}
