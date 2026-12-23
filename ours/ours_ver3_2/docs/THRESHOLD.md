# Threshold calibration

The primary threshold is calibrated only on Normal-Calibration.  For each
episode, the six relation scores are fused by sample-wise max-T.  A sample is
active only after five consecutive exceedances; accepted event onsets are then
separated by a one-second refractory period.

For exposure `H`, the event limit is `floor(3 H)`.  Here
`H = 3.999666666673618 h`, so the limit is 11.  A 48-iteration binary search
returns the smallest high endpoint whose accepted count is no greater than the
limit.  With the ver3.1 P5 reference the result is
`h_b = 10.044581940145083`, 10 events, or 2.500208350691546 events/h.

Normal-Test never participates in calibration.
