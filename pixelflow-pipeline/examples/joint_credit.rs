//! Train a joint distribution over the compiler's labeled decision matrix.
//! Run with [first|second|attention|collect-matched] OUTPUT_DIRECTORY SEED EPOCHS CASES_PER_ROW ROUNDS.
//! Replay an epoch's interventions with mixed-at BASE PROPOSAL PLAN OUTPUT.
//! No held-out shader, instruction-count reward or pixel-equality filter.
mod joint;
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [cmd, mode, dir] = args.as_slice()
        && cmd == "preunion"
    {
        return joint::preunion(mode, dir.as_ref());
    }
    if let [cmd, path] = args.as_slice()
        && cmd == "local-trials"
    {
        return joint::serve(path.as_ref());
    }
    if let [cmd, path, row, seed] = args.as_slice()
        && cmd == "ablate-frame-policy"
    {
        return joint::ablate(path.as_ref(), row, seed.parse().expect("bad seed"));
    }
    if let [cmd, path] = args.as_slice()
        && cmd == "verify-frame-policy"
    {
        return joint::verify_policy(path.as_ref());
    }
    if let [cmd, src, dest] = args.as_slice()
        && cmd == "fit-heads"
    {
        return joint::learn(src.as_ref(), dest.as_ref());
    }
    if let [cmd, src, dest] = args.as_slice()
        && cmd == "resume-verified"
    {
        return joint::resume(src.as_ref(), dest.as_ref());
    }
    if let [cmd, table, plan, output] = args.as_slice() {
        assert_eq!(cmd, "mixed", "expected mixed TABLE PLAN OUTPUT");
        return joint::scan(None, table.as_ref(), plan.as_ref(), output.as_ref());
    }
    if let [cmd, base, alt, plan, output] = args.as_slice()
        && cmd == "mixed-at"
    {
        return joint::scan(
            Some(base.as_ref()),
            alt.as_ref(),
            plan.as_ref(),
            output.as_ref(),
        );
    }
    let (mode, fit) = match args.as_slice() {
        [cmd, tail @ ..]
            if cmd == "first"
                || cmd == "second"
                || cmd == "attention"
                || cmd == "collect-matched" =>
        {
            (cmd.as_str(), tail)
        }
        args => ("legacy", args),
    };
    let (fit, directions) = match fit {
        [prefix @ .., flag, path] if flag == "--directions" => (prefix, Some(path.as_ref())),
        _ => (fit, None),
    };
    let [dir, seed, epochs, cases, rounds] = fit else {
        panic!("expected OUTPUT_DIRECTORY SEED EPOCHS CASES_PER_ROW ROUNDS")
    };
    joint::run(
        dir.as_ref(),
        joint::Setup {
            mode,
            seed: seed.parse().expect("bad seed"),
            epochs: epochs.parse().expect("bad epoch count"),
            cases: cases.parse().expect("bad number of contexts"),
            rounds: rounds.parse().expect("bad rounds"),
            directions,
        },
    );
}
