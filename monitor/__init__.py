"""Physics-relation gait monitor, version 3.1 (sensor-fault / attack detection for
humanoid walking).

Layers (one sub-package each):

  io/          data entry: what the monitor may read from an episode
  residuals/   P1-P6 physical relation residuals
  contact/     contact phase: causal (online) HSMM filter + offline fitting
  statistics/  mode-conditional normalization, EWMA, empirical tail, max-T
  alarm/       5-of-5 persistence, 1 s refractory, event-budget threshold
  output/      score caches, alarm events, summaries

``monitor.pipeline.Monitor`` chains them for one episode.
"""
__version__ = "3.1.0"
