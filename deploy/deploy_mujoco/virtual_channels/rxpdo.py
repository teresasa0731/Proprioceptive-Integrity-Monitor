from .common import identity_value


class RxPDOChannel:
    """Virtual receive-PDO channel. Baseline behavior is identity and hold."""

    def __init__(self, initial_target, injector):
        self.injector = injector
        self.sample = identity_value(initial_target, 0.0)

    def update(self, target, timestamp):
        sample = identity_value(target, timestamp)
        post = self.injector.process("rxpdo", "target_position", timestamp, sample.post)
        self.sample = type(sample)(sample.pre, post, sample.timestamp, True)
        return self.sample

    def hold(self):
        return self.sample
