//! The engine's mesh, as `docs/runtime/2026-12-24-one-run-queue.md` draws it under "Cycles": the
//! edges that can fill form a DAG, and every edge that closes a cycle has a bound.
//!
//! No actor runs here. `Topology` needs only names and edges, so a change to the wiring, to that
//! page or to this file without the others is a diff somebody has to notice.

use actor_scheduler::mealy::Topology;

#[test]
fn the_engine_mesh_is_a_dag() {
    let mut topo = Topology::new();
    let driver = topo.actor("driver");
    let events = topo.actor("engine: events");
    let commands = topo.actor("engine: commands");
    let app = topo.actor("app");
    let coordinator = topo.actor("coordinator");
    let renderer = topo.actor("renderer");

    topo.blocking_edge(events, app); // input, window changes, frame requests
    topo.blocking_edge(events, coordinator); // grants, resizes, ticks
    topo.blocking_edge(events, driver); // pacing credit, when the application is inline
    topo.blocking_edge(app, commands); // scenes and window commands
    topo.blocking_edge(commands, coordinator); // scenes
    topo.blocking_edge(commands, driver); // window commands, pacing credit
    topo.blocking_edge(coordinator, renderer); // one frame at a time
    topo.blocking_edge(coordinator, driver); // presents and window requests

    // These two close cycles, so neither is a blocking edge.
    //
    // driver -> events: the driver never waits. It keeps what does not fit, stops reading OS
    // events, and goes on draining its own lanes.
    //
    // renderer -> coordinator: `Credit(1)` keeps at most one frame on the way, and the ring
    // holds more than that.

    let order = topo.validate().expect("an edge above closes a cycle");
    assert_eq!(order.len(), 6);
}

/// With one mailbox for both directions, the engine could wait for an application that is waiting
/// for the engine. Input and commands are both unbounded, so nothing but the split prevents it.
#[test]
fn an_engine_in_one_mailbox_is_cyclic() {
    let mut topo = Topology::new();
    let engine = topo.actor("engine");
    let app = topo.actor("app");

    topo.blocking_edge(engine, app); // input events
    topo.blocking_edge(app, engine); // commands

    assert!(topo.validate().is_err());
}

/// Treating "exactly one window
/// circulates" as license to make the hand-off synchronous in both directions. It doesn't
/// matter that "hand me a window" and "here's your rendered frame" are logically distinct
/// conversations — two blocking edges between the same pair is a cycle regardless.
#[test]
fn regressed_render_pipeline_framing_is_cyclic() {
    let mut topo = Topology::new();
    let driver = topo.actor("driver");
    let rasterizer = topo.actor("rasterizer");

    topo.blocking_edge(driver, rasterizer); // "hand off the window synchronously"
    topo.blocking_edge(rasterizer, driver); // "and block until it's presented"

    let cycle = topo
        .validate()
        .expect_err("two blocking edges between the same pair must be rejected");
    assert!(cycle.actors.contains(&"driver") && cycle.actors.contains(&"rasterizer"));
}

/// Declaring *both* directions between driver and engine Blocking —
/// even for logically unrelated message flows — is a real cycle, not a false positive from an
/// overly strict checker.
#[test]
fn regressed_aggregate_framing_is_cyclic() {
    let mut topo = Topology::new();
    let driver = topo.actor("driver");
    let engine = topo.actor("engine");

    topo.blocking_edge(driver, engine); // input events
    topo.blocking_edge(engine, driver); // "display commands", undifferentiated

    let cycle = topo
        .validate()
        .expect_err("two blocking edges between the same pair must be rejected");
    assert!(cycle.actors.contains(&"driver") && cycle.actors.contains(&"engine"));
}
