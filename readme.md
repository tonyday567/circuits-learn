# circuits-learn

Optimiser kernels and learning-step vocabulary for the circuits family.

- `Circuit.Learn.Adam` — EWMA and Adam as recurrent `Moore` channels, with
  direct list recurrences and reference oracles.
- `Circuit.Learn.Ephemeral` — `Task`, `Experience`, `Progress`, `Learn`,
  `learn`, `improve`, and `sgd`.
- `Circuit.Learn.Para` — read-only parameterised morphisms.

The fixed 1→2→1 toy network fit lives beside the other executable examples
in the sibling `circuits-examples` package.

Verify with:

```bash
cabal run circuits-learn-axioma
```
