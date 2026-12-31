# Shared residual provenance threshold

The residual investigation reports station candidates rather than explaining their physical cause. Compute residual speeds, their median and the median absolute deviation as before. The robust score determines the flagged index set F. Reported uncertainty is the square root of the mean of each station's two covariance diagonal entries. The provenance label compares that value to twice the population median uncertainty; the reference population is all supplied stations, not only the flagged subset.

That reference statistic is invariant across F. Evaluate it once if F is nonempty; then make each label comparison independently, preserving duration notes and descending robust-score ordering. If no observations qualify, no uncertainty median is needed. This does not change the estimator, the classification threshold, or the interpretation of a residual.

With n observations and f flagged rows, the former implementation called a full-vector median f times for uncertainty alone, on top of the two residual reductions. The new implementation calls it once, or zero times for an empty flagged set. For a linear selection implementation the repeated uncertainty work scales as O(fn) versus O(n+f); sorting reported candidates remains O(f log f). This is a count of reductions, not a time or production-performance claim.

The synthetic regression in python/tests/test_outliers.py captures actual full-vector median calls, independently checks each note using the fixture's uncertainty and duration, verifies score ordering and includes a zero-flag control. It does not establish physical causation or field-data accuracy.
