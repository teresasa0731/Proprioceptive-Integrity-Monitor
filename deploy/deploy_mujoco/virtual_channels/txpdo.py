from .common import ChannelValue, identity_value


class TxPDOChannel:
    """Virtual transmit-PDO channel for joint feedback."""

    def __init__(self, injector):
        self.injector = injector
        self.q = None
        self.dq = None
        self.tau = None

    def update(self, q, dq, tau, timestamp):
        self.q = self._process("q", q, timestamp)
        self.dq = self._process("dq", dq, timestamp)
        self.tau = self._process("tau", tau, timestamp)
        if hasattr(self.injector, "process_coherent_packet"):
            post = self.injector.process_coherent_packet(
                "txpdo", timestamp, (self.q.post, self.dq.post, self.tau.post))
            self.q = ChannelValue(self.q.pre, post[0], self.q.timestamp, True)
            self.dq = ChannelValue(self.dq.pre, post[1], self.dq.timestamp, True)
            self.tau = ChannelValue(self.tau.pre, post[2], self.tau.timestamp, True)
        return self

    def _process(self, signal, value, timestamp):
        sample = identity_value(value, timestamp)
        post = self.injector.process("txpdo", signal, timestamp, sample.post)
        return ChannelValue(sample.pre, post, sample.timestamp, True)
