import numpy as np


def binary_cross_entropy(y_true, y_pred, eps=1e-12):
    y_pred = np.clip(y_pred, eps, 1.0 - eps)
    value = y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred)
    return float(-np.mean(value))


def accuracy(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(float)
    return float(np.mean(y_pred == y_true))


def confusion_matrix_binary(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int).reshape(-1)
    y_true = y_true.astype(int).reshape(-1)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return [[tn, fp], [fn, tp]]
