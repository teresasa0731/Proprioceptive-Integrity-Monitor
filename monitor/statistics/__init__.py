"""Statistical evaluation layer (residual bank -> continuous score).

normalization  P1 motion-dependent and P6 mode-mixture uncertainty scaling
fusion         mode-conditional robust location/scale, per-relation quadratic
               evidence, posterior-weighted EWMA (P3-P5, half-life 0.25 s),
               empirical upper-tail score per relation, max-T over relations
fit            Normal-Train-only fitting of all of the above
"""
