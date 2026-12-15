import {startActor} from "../callback.js";

export async function probe(module) {
    const values = [];
    const batches = [];
    const actor = await startActor(module, {
        probe: {
            address: () => 0,
            observed(value) {
                values.push(value);
            },
            turn() {
                batches.push(values.length);
                // Inject another wake before returning from the final short burst.
                if (values.length === 5) actor.exports.enqueue(6);
                if (values.length === 6) actor.exports.shutdown();
            },
        },
    });
    for (let n = 1; n <= 5; n++) actor.exports.enqueue(n);
    if (values.length) throw new Error("synchronous dispatch");
    await actor.finished;
    if (values.join() !== "1,2,3,4,5,6" || batches.join() !== "2,4,5,6") {
        throw new Error(`unexpected delivery: values=${values}, batches=${batches}`);
    }
    return values;
}

// Wait for both startup turns before sending. Each subsequent turn needs a
// real remote wake, with no application messages in either local mailbox.
export async function connected(module, address, port, ready) {
    const other = 1 - address;
    let turns = 0;
    const actor = await startActor(module, {
        probe: {
            address: () => address,
            observed() { throw new Error("unexpected application message"); },
            turn() {
                turns++;
                if (turns === 1) return ready(actor.exports);
                if (turns !== 2) throw new Error("unexpected extra wake");
                if (address === 0) actor.exports.notify(other);
                actor.exports.shutdown();
            },
        },
    }, {address, peers: new Map([[other, port]])});
    await actor.finished;
    if (turns !== 2) throw new Error("missing remote wake");
}
