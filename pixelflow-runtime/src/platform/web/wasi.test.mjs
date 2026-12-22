import test from "node:test";
import assert from "node:assert/strict";
import {reactorImports} from "./wasi.js";

test("separate allocator waits in a single turn do not accumulate", t => {
    let now=0;
    t.mock.method(performance,"now",()=>now);
    const {sched_yield:yieldCpu}=reactorImports().wasi_snapshot_preview1;
    for (now of [0,0.1,60,60.1,120,120.1]) assert.equal(yieldCpu(),0);
    assert.throws(()=>{
        for (let i=0;i<110;i++) {now+=1;yieldCpu();}
    },/stalled on contention/);
});
