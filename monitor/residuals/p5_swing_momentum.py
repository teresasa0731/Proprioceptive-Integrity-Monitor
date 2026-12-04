"""P5: generalized swing-leg momentum-observer norm.

Window: accumulated only during the inferred swing event; reset at HSMM-MAP
touchdown, held while loaded, and excluded for 0.1 s after a transition.  Mode:
left or right single support for the opposite swing leg.  Components: left and
right.  Thesis: Appendix A, P5 generalized momentum consistency.
"""
from __future__ import annotations


def residual(robot,observation,touchdown,hold,hypothesis_loaded):
    return robot.momentum(observation,touchdown,hold,hypothesis_loaded)
