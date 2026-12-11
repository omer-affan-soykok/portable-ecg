"""Experimental causal peak tracking; not the offline classifier/detector."""

from collections import deque
import math

import numpy as np


class StreamingBeatTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.session = self.fs = self.expected = None
        self.baseline = self.smoothed = None
        self.history = deque()
        self.neighbors = deque(maxlen=3)
        self.beats = deque(maxlen=128)  # (sample index, original amplitude)
        self.intervals = deque(maxlen=5)
        self.count = 0
        self.threshold = float("inf")
        self.reason = "warming up"

    def process(self, packet):
        if (packet.session_id != self.session or packet.sample_rate_hz != self.fs
                or (self.expected is not None and packet.first_sample != self.expected)):
            self.reset()
        if packet.lead_off:
            self.reset()
            self.reason = "lead off"
            return
        if self.fs is None:
            self.fs, self.session = packet.sample_rate_hz, packet.session_id
            self.history = deque(maxlen=2 * self.fs)
        smooth_alpha = 1 - math.exp(-1 / (self.fs * 0.008))
        baseline_alpha = 1 - math.exp(-1 / (self.fs * 0.600))
        for sample, raw in enumerate(packet.samples, packet.first_sample):
            if self.smoothed is None:
                self.smoothed = self.baseline = float(raw)
            self.smoothed += smooth_alpha * (raw - self.smoothed)
            self.baseline += baseline_alpha * (self.smoothed - self.baseline)
            amplitude = abs(self.smoothed - self.baseline)
            self.history.append(amplitude)
            self.neighbors.append((sample, amplitude, raw))
            self.count += 1
            if self.count < 2 * self.fs:
                continue
            if self.count % 10 == 0:
                self.threshold = max(1e-8, 0.60 * float(np.percentile(self.history, 99)))
            self.reason = "waiting for intervals"
            left, middle, right = self.neighbors
            if (middle[1] > left[1] and middle[1] >= right[1]
                    and middle[1] > self.threshold
                    and (not self.beats or middle[0] - self.beats[-1][0] >= math.ceil(0.250 * self.fs))):
                if self.beats:
                    interval = (middle[0] - self.beats[-1][0]) / self.fs
                    # After a long pause, require fresh intervals rather than averaging across it.
                    if interval > 3:
                        self.intervals.clear()
                    else:
                        self.intervals.append(interval)
                self.beats.append((middle[0], middle[2]))
        self.expected = packet.first_sample + len(packet.samples)

    def estimate(self):
        if self.reason == "lead off":
            return None, "lead off"
        if self.fs is None or self.count < 2 * self.fs:
            return None, "warming up (2 s)"
        if not self.beats or (self.expected - 1 - self.beats[-1][0]) / self.fs > 3:
            return None, "no recent candidate"
        if len(self.intervals) < 3:
            return None, "waiting for 3 intervals"
        return 60 / float(np.median(self.intervals)), "median of up to 5 detected intervals"
