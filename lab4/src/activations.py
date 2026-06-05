import numpy as np


def sigmoid(z):
    z = np.asarray(z)
    positive = z >= 0
    negative = ~positive
    result = np.empty_like(z, dtype=float)
    result[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[negative])
    result[negative] = exp_z / (1.0 + exp_z)
    return result


def relu(z):
    return np.maximum(0.0, z)


def relu_derivative(z):
    return (z > 0.0).astype(float)


def brelu(z):
    return np.clip(z, 0.0, 1.0)


def brelu_derivative(z):
    return ((z > 0.0) & (z < 1.0)).astype(float)
