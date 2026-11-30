# R33-T060 check evidence

These artifacts record synthetic pipeline verification for the Chapter 19
Float32 preprocessing lab.

- [Inputs](inputs.json) records the six images, declared splits, source hash,
  precision and statelessness probes, and malformed inputs.
- [Expected results](expected-results.json) lists the normalized values,
  buffer metadata, known binary32 bit patterns, rejection messages and
  expected exit statuses.
- [Actual results](actual-results.json) records outputs for every image,
  the probe bit patterns, bitwise equality across held-out calls and the
  number of transforms attempted before contamination was rejected.
- [Test runs](test-runs.log) captures the exact command and exit status for
  the baseline, deliberate failure and restored suite. All three runs
  blocked Python socket operations. Bytecode writes were disabled and
  the cache prefix was empty so each run read the current test source.
- [Tool versions](tool-versions.txt) records the environment used for the checks.

[Lab methodology and reproduction commands](../../course-labs/r33-t060/README.md)
