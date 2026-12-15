from collections import deque

from .common import ChannelValue, identity_value


class CanBusChannel:
    """Virtual IMU CAN channel with an independent sample rate and timestamp."""

    def __init__(self, physics_hz, imu_hz, injector):
        if imu_hz <= 0 or imu_hz > physics_hz:
            raise ValueError("imu_hz must be positive and no greater than physics_hz")
        self.physics_hz = int(physics_hz)
        self.imu_hz = int(imu_hz)
        # Preserve the historical modulo schedule exactly for integer divisors.
        # Otherwise use a deterministic rational accumulator (e.g. 400 Hz at
        # 1 kHz alternates 2/3-step gaps without time drift).
        self.update_interval = (self.physics_hz // self.imu_hz
                                if self.physics_hz % self.imu_hz == 0 else None)
        self.injector = injector
        self.gyro = None
        self.accel = None
        self.quaternion = None
        self.pending = deque()
        self.transport_delay = (injector.transport_delay("can")
                                if hasattr(injector, "transport_delay") else 0.0)

    def update(self, step, timestamp, gyro, accel, quaternion):
        if self.update_interval is not None:
            scheduled = step % self.update_interval == 0
        else:
            scheduled = (step * self.imu_hz // self.physics_hz !=
                         (step - 1) * self.imu_hz // self.physics_hz)
        should_update = self.gyro is None or scheduled
        delivered = False
        if should_update:
            samples = (self._process("gyro", gyro, timestamp),
                       self._process("specific_force", accel, timestamp),
                       self._process("quaternion", quaternion, timestamp))
            if hasattr(self.injector, "process_coherent_packet"):
                post = self.injector.process_coherent_packet(
                    "can", timestamp, tuple(sample.post for sample in samples))
                samples = tuple(ChannelValue(sample.pre, value, sample.timestamp, True)
                                for sample, value in zip(samples, post))
            if self.gyro is None or self.transport_delay <= 0:
                self.gyro, self.accel, self.quaternion = samples; delivered = True
            else:
                self.pending.append((float(timestamp) + self.transport_delay, samples))
        # A single pending slot was sufficient when the delay was shorter than
        # the sample period.  A FIFO is required at 400 Hz with 2 ms delay so a
        # newly sampled packet cannot overwrite the packet due for delivery.
        while self.pending and timestamp >= self.pending[0][0] - 1e-12:
            _, samples = self.pending.popleft()
            self.gyro, self.accel, self.quaternion = samples
            delivered = True
        if not delivered:
            self.gyro = self._held(self.gyro)
            self.accel = self._held(self.accel)
            self.quaternion = self._held(self.quaternion)
        return delivered

    def _process(self, signal, value, timestamp):
        sample = identity_value(value, timestamp)
        post = self.injector.process("can", signal, timestamp, sample.post)
        return ChannelValue(sample.pre, post, sample.timestamp, True)

    @staticmethod
    def _held(sample):
        return ChannelValue(sample.pre, sample.post, sample.timestamp, False)
