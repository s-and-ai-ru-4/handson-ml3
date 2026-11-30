# R33-T058 check evidence

These artifacts record synthetic pipeline verification for the Chapter 1
regression error-analysis lab.

- [Inputs](inputs.json) records the six fixture rows, split assignments, source
  hash, fault flags and changes used for two rejection checks.
- [Expected results](expected-results.json) records the values derived from
  `2 * x1 + 1` and the added unit on `r6`. It also specifies the expected
  report, rejection messages and test exit statuses.
- [Actual results](actual-results.json) records all predictions with and without
  the fault and the actual responses to invalid inputs.
- [Error report](error-report.json) contains the detailed mismatch from fault
  mode and the aggregate counts calculated from it.
- [Test runs](test-runs.log) captures the exact command and exit status for the
  baseline, deliberate failure and restored suite. All three runs blocked
  Python socket operations. Bytecode writes were disabled and the cache prefix
  was empty so each run read the current test source.
- [Tool versions](tool-versions.txt) records the environment used for the checks.

[Lab methodology and reproduction commands](../../course-labs/r33-t058/README.md)
