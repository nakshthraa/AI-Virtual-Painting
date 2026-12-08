
import math
import time


class OneEuroFilter:

    def __init__(self, min_cutoff=1.5, beta=0.08, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        self.previous_time = None
        self.previous_value = None
        self.previous_derivative = 0.0

    def smoothing_factor(self, dt, cutoff):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def low_pass(self, current, previous, alpha):
        return alpha * current + (1.0 - alpha) * previous

    def update(self, value):

        now = time.perf_counter()

        if self.previous_time is None:
            self.previous_time = now
            self.previous_value = value
            return value

        dt = max(now - self.previous_time, 1e-6)

        derivative = (value - self.previous_value) / dt

        derivative_alpha = self.smoothing_factor(
            dt, self.d_cutoff
        )

        filtered_derivative = self.low_pass(
            derivative,
            self.previous_derivative,
            derivative_alpha
        )

        cutoff = (
            self.min_cutoff
            + self.beta * abs(filtered_derivative)
        )

        alpha = self.smoothing_factor(dt, cutoff)

        filtered_value = self.low_pass(
            value,
            self.previous_value,
            alpha
        )

        self.previous_time = now
        self.previous_value = filtered_value
        self.previous_derivative = filtered_derivative

        return filtered_value

    def reset(self):
        self.previous_time = None
        self.previous_value = None
        self.previous_derivative = 0.0
