# Formal Proof Catalog (`formal/`)

This directory indexes formal mathematical statements referenced by Tensvode's math infrastructure (`B06`).

## Strict Runtime & Evidence Boundaries

- **Zero runtime proof-assistant dependency**: No Rust crate in the workspace depends on Lean, Mathlib, or PaperLib. Formal artifacts live strictly in development and offline verification workflows.
- **Explicit provenance separation** in `proof-index.json`:
  1. `local_lean_prototype_replayable`: Three self-contained Lean 4 model files under `formal/tv/` (`CPPartition.lean`, `TVMass.lean`, `TVRoutePolicy.lean`) covering 15 algebraic/discrete model invariants.
  2. `paperlib_leanchecker_replayed`: Exactly two upstream PaperLib targets (`M10` `CompGraph.lean` and `M23` `Adam.lean`) compiled and replayed against pinned commit `6fbdced1be1cb1154052f19f5ca64052e32dc819` (standard Lean axioms only).
  3. `source_checked_only`: The remaining 28 upstream declarations across pinned Mathlib (`fc4f59e577feb1a4956671bc04ac18aaaf8cd842`) and PaperLib (`6fbdced1be1cb1154052f19f5ca64052e32dc819`) commits. Source lines and Git blob digests were checked, but their axiom closures have not been replayed in this repository.
- **Unproven premises never certify implementation**: Every entry records `certifies_implementation: false` together with explicit applicability criteria, field parameter mappings to Tensvode symbols, and boundary caveats (such as machine integer overflow, floating-point rounding, FMA/FTZ hardware behavior, or cross-view aliasing).
