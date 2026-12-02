"""Reverse-mode differentiation for a graph of NumPy and CUDA operations."""
import numpy as np

from backend import cuda


class Tensor:
    def __init__(self, data, requires_grad=False, parents=(), pullback=None):
        self.data = data
        self.requires_grad = requires_grad
        self.parents = parents
        self.pullback = pullback
        self.grad = None

    def backward(self):
        if not self.requires_grad or not isinstance(self.data, np.ndarray) or self.data.ndim != 0:
            raise ValueError("backward expects a differentiable scalar loss")
        order = []
        seen = set()

        def visit(node):
            if node in seen:
                return
            seen.add(node)
            for parent in node.parents:
                if parent.requires_grad:
                    visit(parent)
            order.append(node)

        visit(self)
        gradients = {self: np.ones_like(self.data)}
        for node in reversed(order):
            grad = gradients.pop(node)
            if node.pullback is None:
                node.grad = add_gradient(node.grad, grad)
                continue
            for parent, term in zip(node.parents, node.pullback(grad), strict=True):
                if parent.requires_grad:
                    gradients[parent] = add_gradient(gradients.get(parent), term)


def add_gradient(left, right):
    if left is None:
        return right
    if isinstance(left, cuda.DeviceArray):
        return cuda.add(left, right)
    return left + right


def apply(data, parents, pullback, record):
    if record and any(parent.requires_grad for parent in parents):
        return Tensor(data, True, parents, pullback)
    return Tensor(data)


def pool_relu(x, record):
    data, mask = cuda.pool_relu(x.data)
    return apply(data, (x,), lambda dy: (cuda.pool_relu_backward(mask, dy),), record)


def flatten_to_host(x, record):
    shape = x.data.shape
    data = x.data.numpy().reshape(shape[0], -1)
    return apply(data, (x,), lambda dy: (cuda.DeviceArray.from_numpy(dy.reshape(shape)),), record)


def linear(x, weight, bias, record):
    data = x.data @ weight.data + bias.data

    def pullback(dy):
        return dy @ weight.data.T, x.data.T @ dy, dy.sum(axis=0)

    return apply(data, (x, weight, bias), pullback, record)


def loss_terms(logits, labels, smoothing):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    normalizer = exp_values.sum(axis=1, keepdims=True)
    indices = np.arange(len(labels))
    correct_scores = shifted[indices, labels]
    target_score = (1 - smoothing) * correct_scores + smoothing * shifted.mean(axis=1)
    losses = np.log(normalizer[:, 0]) - target_score
    return losses, exp_values, normalizer


def cross_entropy(logits, labels, smoothing=0.0):
    losses, exp_values, normalizer = loss_terms(logits.data, labels, smoothing)

    def pullback(dloss):
        dy = exp_values / normalizer
        dy -= smoothing / dy.shape[1]
        dy[np.arange(len(labels)), labels] -= 1 - smoothing
        return (dy * (dloss / len(labels)),)

    return apply(np.asarray(losses.mean()), (logits,), pullback, record=True)
