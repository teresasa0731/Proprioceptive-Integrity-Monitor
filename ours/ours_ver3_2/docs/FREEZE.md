# ver3.1 freeze

ver3.1 changes only P5: momentum state is reset on HSMM-MAP touchdown, held
while loaded, and suppressed for 0.1 s around contact transitions.  P5's
Normal-Train soft normalization and empirical tail were rebuilt using the
registered procedure.  P1--P4 and P6 numerical parameters are unchanged.

The authoritative artifact hashes are stored in
`checks/frozen_hashes.json`.  The primary threshold is
`10.044581940145083`; the common alarm is max-T, 5/5 persistence, and a
one-second refractory interval.
