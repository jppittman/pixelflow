export async function verify(draw,key,connect,rate) {
    const results=[];
    const cycle=16*rate;
    const context=new OfflineAudioContext(1,2*cycle+rate,rate);
    await connect(context);
    const assets=performance.getEntriesByType("resource").map(entry=>new URL(entry.name).pathname.split("/").pop());
    if (assets.some(name=>name==="rows.wasm" || /^audio_.*\.wasm$/.test(name))) {
        throw Error("Unexpected standalone audio program");
    }
    key("a");
    await draw();
    const first=context.suspend(0.1);
    const second=context.suspend(0.4);
    const mute=context.suspend(32.25);
    const restart=context.suspend(32.5);
    const rendered=context.startRendering();
    await first;
    const start=Math.round(context.currentTime*rate);
    key("d");
    await draw();
    await context.resume();
    await second;
    key("d"); // already in flight
    await draw();
    key("r");
    await draw();
    await context.resume();
    await mute;
    const silentAt=Math.round(context.currentTime*rate);
    key("m");
    await draw();
    await context.resume();
    await restart;
    const restartAt=Math.round(context.currentTime*rate);
    key("m");
    await draw();
    await context.resume();
    const samples=(await rendered).getChannelData(0);
    for (let i=silentAt;i<restartAt;i++) {
        if (samples[i]!==0) throw Error("Audio window did not go silent at "+i);
    }
    for (let i=restartAt;i<samples.length;i++) {
        if (samples[i]!==samples[cycle+i-restartAt]) throw Error("Music restart mismatch at "+i);
    }
    results.push("Music window silence and restart passed");
    // Only the first cycle contains a jump. Subtract the unaccompanied
    // repeat to test the jump independently of the mix.
    let peak=0, musicPeak=0, error=0;
    for (let i=0;i<cycle;i++) {
        const music=samples[cycle+i];
        musicPeak=Math.max(musicPeak,Math.abs(music));
        const u=(i-start)/(rate*0.16);
        const sample=samples[i]-music;
        if (!Number.isFinite(sample)) throw Error("Nonfinite audio at "+i);
        if (u<0 || u>=1) {
            if (sample!==0) throw Error("Cycle mismatch outside jump at "+i);
            continue;
        }
        const lift=Math.sin(u*(185+u*(460-155*u)));
        const puff=Math.sin(u*690+Math.sin(u*924)*2.5);
        const expected=Math.min(u*32,1)*(1-u)**2*(0.32*lift+0.12*Math.max(1-8*u,0)*puff);
        error=Math.max(error,Math.abs(sample-expected));
        peak=Math.max(peak,Math.abs(sample));
    }
    if (musicPeak<0.05 || musicPeak>0.13) throw Error("Invalid music peak "+musicPeak);
    results.push("Periodic field "+cycle+" samples, music peak "+musicPeak);
    if (peak<0.2 || error>0.0001) throw Error("Invalid takeoff peak "+peak+" error "+error);
    results.push("AudioWorklet "+rate+" Hz peak "+peak+" max error "+error);
    return results.join("\n");
}
