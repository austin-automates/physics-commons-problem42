# Discovery trace (pc-trace/1)

`session.jsonl` and `manifest.json` follow the pc-trace/1 format described at https://openrsi.foundation/openrsi-physics/trace/TRACE_FORMAT.md.

## What this is

A chronological record of the discovery milestones for the 2,199-operation `n = 6` program: the rounds that improved the count, the attempts that were ruled out, the internal audits, and the official checker run with its output.

## What this is not

It is not an export of the original agent sessions. Those sessions were not kept in an exportable form, so the events here were reconstructed from:

- the research log of the `n = 6` work,
- the internal audit reports,
- the modification times of the artifact files.

Times are UTC. Milestone times are artifact modification times and are approximate. A few entries are marked "placeholder time": their order relative to the neighbouring milestones is known, but the logs do not record their clock time. Individual tool calls and intermediate experiments are not included, except for the official checker run.

`python3 pc_trace.py check trace` reports `OK`, with notes that the problem label is not of the form `PC-<n>` (Problem 42 is an OpenPhysics-Bench / frontier problem), that no model is listed, and that the record is a work log rather than a session record.
