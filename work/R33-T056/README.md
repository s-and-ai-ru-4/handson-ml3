# R33-T056 check evidence

These files record pipeline verification on the same six synthetic images in
the lab fixture.

- [Inputs](inputs.json) records each request, its record and group IDs, its split
  and the SHA-256 hashes of the source fixture and checked-in model.
- [Expected results](expected-results.json) records the independently calculated
  labels, distance margins and expected exit statuses. The two class patterns
  differ in four of sixteen normalized pixels, giving a distance margin of
  magnitude 0.25 for each fixture image.
- [Actual results](actual-results.json) records predictions from the fitted
  model before saving, the freshly reloaded JSON, and the checked-in artifact.
  The regenerated JSON matched the checked-in file byte for byte.
- [Test log](test-runs.log) captures the exact assignment command and exit
  status for the baseline, deliberate failure and restored test. Changing the
  expected label for black images to 1 caused an assertion failure in each
  split. All three runs used an empty bytecode cache prefix with bytecode
  writes disabled, so the deliberate edit and restoration were each read from
  source.
- [Tool versions](tool-versions.txt) records the Python runtime and Git version.

[Lab documentation and reproduction commands](../../course-labs/r33-t056/README.md)
