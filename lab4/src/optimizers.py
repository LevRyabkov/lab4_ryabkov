from dataclasses import dataclass, field

import numpy as np


@dataclass
class MiniBatchSGD:
    learning_rate: float = 0.01
    momentum: float = 0.0
    velocity: dict = field(default_factory=dict)

    def update(self, params, grads):
        for name, grad in grads.items():
            v_prev = self.velocity.setdefault(name, np.zeros_like(grad))
            v_new = self.momentum * v_prev - self.learning_rate * grad
            self.velocity[name] = v_new
            params[name] += -self.momentum * v_prev + (1.0 + self.momentum) * v_new


@dataclass
class AdamModified:
    learning_rate: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    t: int = 0
    m: dict = field(default_factory=dict)
    v: dict = field(default_factory=dict)

    def update(self, params, grads):
        self.t += 1
        for name, grad in grads.items():
            self.m.setdefault(name, np.zeros_like(grad))
            self.v.setdefault(name, np.zeros_like(grad))
            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * grad
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (grad * grad)
            m_nesterov = self.beta1 * self.m[name] + (1.0 - self.beta1) * grad
            m_hat = m_nesterov / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[name] / (1.0 - self.beta2 ** self.t)
            params[name] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
