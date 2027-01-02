# pipeline tools

**Is.** The measurement and research commands, each a module run by name from the
one `pipeline` binary.

## Owns

- [The dispatcher](mod.rs): the list of tool names, and the refusal of an unknown
  name or of arguments a tool does not read.
- One module per tool, with its own arguments and report.

## Never

- Never adds a second public entry point or a binary per tool.

## Contract

- `pipeline <tool> [args]`, built with `--features pipeline`. `egraph_profile`
  also needs `--features profiling`.

## Enforced by

- The tools' own tests, run with `--features pipeline`.

## Behind

- Several default paths still name the removed `pixelflow-pipeline/` directory.

## Decided in

[Audit](../../../../docs/results/2027-01-01-pipeline-visibility-audit.md)

[Pipeline](../intent.md) · [Module index](../../../../docs/MODULES.md)
