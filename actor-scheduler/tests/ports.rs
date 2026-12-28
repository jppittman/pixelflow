//! `ports!` codegen: the output word and its wiring.
//!
//! These run from outside the crate because the generated code uses `::actor_scheduler::`
//! paths, which only resolve for a dependent crate.

use actor_scheduler::mealy::{Flush, Node, Step, Transducer, Wiring};
use actor_scheduler::spsc::spsc_channel;
use actor_scheduler::{HandlerError, ports};

// ────────────────────────────────────────────────────────────────────────────
// Fan-out to two differently-typed targets — the terminal's echo-and-draw shape
// ────────────────────────────────────────────────────────────────────────────

#[derive(Debug, PartialEq, Eq)]
struct Render(u8);
#[derive(Debug, PartialEq, Eq)]
struct Echo(u8);

ports! {
    App {
        engine: Render,
        write: Echo,
    }
}

struct App {
    seen: u32,
}

impl Transducer for App {
    type Input = u8;
    type Output = AppOut;
    fn step(&mut self, byte: u8) -> Result<AppOut, HandlerError> {
        self.seen += 1;
        if byte == 0 {
            return Ok(AppOut::default()); // the silent transition
        }
        Ok(AppOut {
            engine: Some(Render(byte)),
            write: Some(Echo(byte)),
        })
    }
}

#[test]
fn generated_ports_carry_their_own_types() {
    let (tx_in, rx_in) = spsc_channel::<u8>(8);
    let (tx_engine, mut rx_engine) = spsc_channel::<Render>(8);
    let (tx_write, mut rx_write) = spsc_channel::<Echo>(8);

    let mut node = Node::new(
        App { seen: 0 },
        rx_in,
        AppWiring {
            engine: tx_engine,
            write: tx_write,
        },
    );

    tx_in.try_send(b'q').unwrap();
    assert_eq!(node.poll(), Step::Ran);

    assert_eq!(rx_engine.try_recv().unwrap(), Render(b'q'));
    assert_eq!(rx_write.try_recv().unwrap(), Echo(b'q'));
}

#[test]
fn a_default_output_word_delivers_nothing() {
    let mut out = AppOut::default();
    assert!(out.engine.is_none() && out.write.is_none());

    let (tx_engine, mut rx_engine) = spsc_channel::<Render>(4);
    let (tx_write, mut rx_write) = spsc_channel::<Echo>(4);
    let mut wiring = AppWiring {
        engine: tx_engine,
        write: tx_write,
    };

    assert_eq!(wiring.flush(&mut out), Flush::Done);
    assert!(rx_engine.try_recv().is_err() && rx_write.try_recv().is_err());
}

#[test]
fn generated_flush_parks_on_a_full_target_and_keeps_the_message() {
    // The property that is easy to get wrong by hand: a blocked port must be left set, not
    // dropped, so the node can retry it.
    let (tx_engine, mut rx_engine) = spsc_channel::<Render>(1);
    let (tx_write, _rx_write) = spsc_channel::<Echo>(64);
    let mut wiring = AppWiring {
        engine: tx_engine,
        write: tx_write,
    };

    // Fill the engine ring.
    let mut blocked_at = None;
    for byte in 0..64u8 {
        let mut out = AppOut {
            engine: Some(Render(byte)),
            write: Some(Echo(byte)),
        };
        if wiring.flush(&mut out) == Flush::Blocked {
            assert_eq!(
                out.engine,
                Some(Render(byte)),
                "a blocked port must keep its message for the retry"
            );
            assert!(out.write.is_none(), "the port that fit was still delivered");
            blocked_at = Some(byte);
            break;
        }
    }
    assert!(blocked_at.is_some(), "the engine ring should have filled");

    // Draining the target unblocks the same wiring.
    while rx_engine.try_recv().is_ok() {}
    let mut out = AppOut {
        engine: Some(Render(9)),
        write: Some(Echo(9)),
    };
    assert_eq!(wiring.flush(&mut out), Flush::Done);
}

// ────────────────────────────────────────────────────────────────────────────
// Generic port types pass through
// ────────────────────────────────────────────────────────────────────────────

ports! {
    Batcher {
        out: Vec<u8>,
    }
}

struct Batcher;

impl Transducer for Batcher {
    type Input = u8;
    type Output = BatcherOut;
    fn step(&mut self, byte: u8) -> Result<BatcherOut, HandlerError> {
        Ok(BatcherOut {
            out: Some(vec![byte; 3]),
        })
    }
}

#[test]
fn a_generic_port_type_survives_codegen() {
    let (tx_in, rx_in) = spsc_channel::<u8>(4);
    let (tx_out, mut rx_out) = spsc_channel::<Vec<u8>>(4);

    let mut node = Node::new(Batcher, rx_in, BatcherWiring { out: tx_out });
    tx_in.try_send(7).unwrap();
    assert_eq!(node.poll(), Step::Ran);
    assert_eq!(rx_out.try_recv().unwrap(), vec![7, 7, 7]);
}

#[test]
fn a_disconnected_inbox_halts_a_generated_node() {
    let (tx_in, rx_in) = spsc_channel::<u8>(4);
    let (tx_out, _rx_out) = spsc_channel::<Vec<u8>>(4);

    let mut node = Node::new(Batcher, rx_in, BatcherWiring { out: tx_out });
    drop(tx_in);
    assert_eq!(node.poll(), Step::Halted);
}
