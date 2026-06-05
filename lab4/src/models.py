from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .activations import brelu, brelu_derivative, relu, relu_derivative, sigmoid
from .metrics import accuracy, binary_cross_entropy


@dataclass
class History:
    train_loss: list
    val_loss: list
    train_accuracy: list
    val_accuracy: list
    best_epoch: int


class OneHiddenLayerNetwork:
    def __init__(self, input_dim, hidden_dim, activation, activation_derivative, seed=42):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.activation = activation
        self.activation_derivative = activation_derivative
        self.rng = np.random.default_rng(seed)
        self.params = self.init_params()

    def init_params(self):
        limit1 = np.sqrt(6.0 / (self.input_dim + self.hidden_dim))
        limit2 = np.sqrt(6.0 / (self.hidden_dim + 1))
        return {
            "W1": self.rng.uniform(-limit1, limit1, size=(self.input_dim, self.hidden_dim)),
            "b1": np.full((1, self.hidden_dim), 0.1),
            "W2": self.rng.uniform(-limit2, limit2, size=(self.hidden_dim, 1)),
            "b2": np.zeros((1, 1)),
        }

    def forward(self, X):
        z1 = X @ self.params["W1"] + self.params["b1"]
        a1 = self.activation(z1)
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = sigmoid(z2)
        return {"z1": z1, "a1": a1, "z2": z2, "a2": a2}

    def predict_proba(self, X):
        return self.forward(X)["a2"]

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def loss(self, X, y):
        y_hat = self.predict_proba(X)
        return binary_cross_entropy(y, y_hat)

    def gradients(self, X, y):
        m = X.shape[0]
        cache = self.forward(X)
        a1 = cache["a1"]
        z1 = cache["z1"]
        y_hat = cache["a2"]
        dz2 = (y_hat - y) / m
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)
        da1 = dz2 @ self.params["W2"].T
        dz1 = da1 * self.activation_derivative(z1)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def fit(self, X_train, y_train, X_val, y_val, optimizer, epochs=1000, batch_size=32, patience=200, min_delta=1e-5, seed=42):
        rng = np.random.default_rng(seed)
        n = X_train.shape[0]
        history = History([], [], [], [], 0)
        best_val_loss = float("inf")
        best_params = deepcopy(self.params)
        bad_epochs = 0
        for epoch in range(epochs):
            indices = rng.permutation(n)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            for start in range(0, n, batch_size):
                end = start + batch_size
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                grads = self.gradients(X_batch, y_batch)
                optimizer.update(self.params, grads)
            train_prob = self.predict_proba(X_train)
            val_prob = self.predict_proba(X_val)
            train_loss = self.loss(X_train, y_train)
            val_loss = self.loss(X_val, y_val)
            train_acc = accuracy(y_train, train_prob)
            val_acc = accuracy(y_val, val_prob)
            history.train_loss.append(train_loss)
            history.val_loss.append(val_loss)
            history.train_accuracy.append(train_acc)
            history.val_accuracy.append(val_acc)
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                best_params = deepcopy(self.params)
                history.best_epoch = epoch + 1
                bad_epochs = 0
            else:
                bad_epochs += 1
            if bad_epochs >= patience:
                break
        self.params = best_params
        return history


class BReLUSigmoidNetwork(OneHiddenLayerNetwork):
    def __init__(self, input_dim, hidden_dim, seed=42):
        super().__init__(input_dim, hidden_dim, brelu, brelu_derivative, seed)


class OneHiddenLayerPerceptron(OneHiddenLayerNetwork):
    def __init__(self, input_dim, hidden_dim, seed=42):
        super().__init__(input_dim, hidden_dim, relu, relu_derivative, seed)
