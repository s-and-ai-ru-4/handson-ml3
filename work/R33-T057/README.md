# R33-T057 check evidence

These artifacts record synthetic pipeline verification for the Chapter 13
configuration lab.

- [Inputs](inputs.json) contains the exact configuration and six fixture records,
  their source file hashes, and the changes applied for four rejection checks.
- [Expected results](expected-results.json) lists the expected record IDs, labels,
  classifier parameters and error cases. The black and white-diagonal training
  images differ by 255 at each diagonal coordinate, giving a midpoint of 255/2.
  Seed 42 selects the third tied coordinate in the configured order.
- [Actual results](actual-results.json) records the reconstructed splits and
  predictions before saving and after reloading. It also records the actual
  exceptions for an unknown field, an unsupported schema version, a group
  assigned to two splits, and an incompatible image shape.
- [Test runs](test-runs.log) captures the exact command and exit status for the
  baseline, deliberate failure and restored suite. An audit hook blocked Python
  socket operations in all three runs. Bytecode writes were disabled and the
  cache prefix was empty so each run read the current test source.
- [Tool versions](tool-versions.txt) records the environment used to run the checks.

[Lab methodology and reproduction commands](../../course-labs/r33-t057/README.md)
