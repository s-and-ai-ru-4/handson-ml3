# R33-T059 check evidence

These artifacts record synthetic pipeline verification for the Chapter 13
record-order lab.

- [Inputs](inputs.json) records the six images, group assignments, source hash,
  shuffle seed and input sequences. It also records four malformed inputs.
- [Expected results](expected-results.json) lists the expected label and split
  for each ID, the permutation count, rejection messages and exit statuses.
- [Actual results](actual-results.json) preserves the output order for both
  runs, the ID-aligned equality result, the number of verified permutations,
  and actual rejection messages.
- [Test runs](test-runs.log) captures the exact command and exit status for the
  baseline, deliberate failure and restored suite. All three runs blocked
  Python socket operations. Bytecode writes were disabled and the cache prefix
  was empty so each run read the current test source.
- [Tool versions](tool-versions.txt) records the environment used for the checks.

[Lab methodology and reproduction commands](../../course-labs/r33-t059/README.md)
