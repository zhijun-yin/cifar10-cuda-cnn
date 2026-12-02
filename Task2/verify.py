"""Cross-check CUDA results against direct float64 NumPy calculations."""
import json

import numpy as np

from autodiff import Tensor, apply, cross_entropy, loss_terms
from backend import cuda
from data import MEAN, STD, batches
from model import AdamW, Parameter


rng = np.random.default_rng(37)
errors = {}


def check(name, actual, expected, tolerance=2e-3):
    actual, expected = np.asarray(actual), np.asarray(expected)
    error = float(np.max(np.abs(actual - expected)))
    scaled = error / max(1., float(np.max(np.abs(expected))))
    if scaled > tolerance:
        raise AssertionError(f"{name}: error={error}, scaled_error={scaled}")
    errors[name] = dict(max_abs=error, scaled=scaled)


def gpu(value):
    return cuda.DeviceArray.from_numpy(value)


for tag, (n, h, w, ci, co, kernel, stride) in [
    ("rect", (2, 5, 7, 3, 5, 3, 1)),
    ("whitening", (2, 7, 8, 3, 24, 2, 1)),
    ("strided", (3, 7, 8, 24, 48, 3, 2)),
    ("stage2", (3, 8, 8, 80, 80, 3, 1)),
    ("stage3", (2, 4, 4, 128, 128, 3, 1)),
]:
    pad = int(kernel == 3)
    oh = (h + 2 * pad - kernel) // stride + 1
    ow = (w + 2 * pad - kernel) // stride + 1
    x = (rng.standard_normal((n, h, w, ci)) * .25).astype(np.float32)
    weight = (rng.standard_normal((kernel, kernel, ci, co)) * .15).astype(np.float32)
    bias = (rng.standard_normal(co) * .1).astype(np.float32)
    dy = (rng.standard_normal((n, oh, ow, co)) * .17).astype(np.float32)
    x64 = np.pad(x.astype(np.float64), ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    w64 = weight.astype(np.float64)
    dy64 = dy.astype(np.float64)
    y = np.broadcast_to(bias, (n, oh, ow, co)).astype(np.float64).copy()
    dx_pad = np.zeros_like(x64)
    dw = np.zeros_like(w64)
    for ky in range(kernel):
        for kx in range(kernel):
            rows = slice(ky, ky + oh * stride, stride)
            cols = slice(kx, kx + ow * stride, stride)
            region = x64[:, rows, cols, :]
            y += region @ w64[ky, kx]
            dx_pad[:, rows, cols, :] += dy64 @ w64[ky, kx].T
            dw[ky, kx] = region.reshape(-1, ci).T @ dy64.reshape(-1, co)
    dx = dx_pad[:, pad:pad + h, pad:pad + w, :]
    db = dy64.sum(axis=(0, 1, 2))
    conv = cuda.Conv2D(ci, co, kernel, stride)
    gx, gw, gb, gdy = gpu(x), gpu(weight.reshape(-1, co)), gpu(bias), gpu(dy)
    check(f"{tag}.y", conv.forward(gx, gw, gb).numpy(), y)
    raw_grads = conv.backward(gx, gw, gdy)
    check(f"{tag}.dw", raw_grads[0].numpy().reshape(weight.shape), dw)
    check(f"{tag}.db", raw_grads[1].numpy(), db)
    check(f"{tag}.dx", raw_grads[2].numpy(), dx)
    short_grads = conv.backward(gx, gw, gdy, False)
    assert len(short_grads) == 2
    check(f"{tag}.dw_without_dx", short_grads[0].numpy().reshape(weight.shape), dw)

x = np.array([[[[-2.], [-1.], [2.], [2.], [0.], [-1.]],
               [[-3.], [-4.], [1.], [2.], [0.], [0.]]]], dtype=np.float32)
dy = np.array([[[[5.], [7.], [9.]]]], dtype=np.float32)
y, mask = cuda.pool_relu(gpu(x))
check("pool.y", y.numpy().ravel(), [0, 2, 0], 0)
check("pool.mask", mask.numpy().ravel(), [-1, 0, -1], 0)
expected = np.zeros_like(x)
expected[0, 0, 2, 0] = 7
check("pool.dx", cuda.pool_relu_backward(mask, gpu(dy)).numpy(), expected, 0)


def gelu_ref(x):
    return .5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + .044715 * x ** 3)))


def norm_ref(x, scale, offset):
    mean = np.mean(x, axis=(0, 1, 2))
    var = np.var(x, axis=(0, 1, 2))
    xhat = (x - mean) / np.sqrt(var + 1e-5)
    return gelu_ref(scale * xhat + offset)


def numerical_grad(function, parameters, arg):
    source = parameters[arg]
    result = np.empty_like(source)
    for index in np.ndindex(source.shape):
        delta = np.zeros_like(source)
        delta[index] = 1e-5
        plus, minus = list(parameters), list(parameters)
        plus[arg], minus[arg] = source + delta, source - delta
        result[index] = (function(*plus) - function(*minus)) / (2e-5)
    return result


x = rng.standard_normal((2, 3, 4, 5)).astype(np.float32).astype(np.float64)
scale = rng.uniform(.7, 1.3, size=5).astype(np.float32).astype(np.float64)
offset = rng.uniform(-.2, .2, size=5).astype(np.float32).astype(np.float64)
dy = rng.standard_normal(x.shape).astype(np.float32).astype(np.float64)
g_x, g_scale, g_offset = gpu(x), gpu(scale), gpu(offset)
g_mean = cuda.zeros([5])
g_var = gpu(np.ones(5))
y, xhat, inv = cuda.norm_gelu(g_x, g_scale, g_offset, g_mean, g_var, True)
check("norm.y", y.numpy(), norm_ref(x, scale, offset), 2e-6)
for i, (name, grad) in enumerate(zip(
        ("dx", "dscale", "doffset"), cuda.norm_gelu_backward(gpu(dy), xhat, inv, g_scale, g_offset))):
    reference = numerical_grad(lambda *args: np.sum(norm_ref(*args) * dy), (x, scale, offset), i)
    check(f"norm.{name}", grad.numpy(), reference, 2e-6)
mean = .1 * x.mean(axis=(0, 1, 2))
var = .9 + .1 * x.var(axis=(0, 1, 2))
check("norm.running_mean", g_mean.numpy(), mean, 2e-6)
check("norm.running_var", g_var.numpy(), var, 2e-6)
inference, = cuda.norm_gelu(g_x, g_scale, g_offset, g_mean, g_var, False)
check("norm.inference", inference.numpy(), gelu_ref((x - mean) * scale / np.sqrt(var + 1e-5) + offset),
      2e-6)

x = Tensor(np.array([1., 2., 3.]), requires_grad=True)
a = apply(x.data * 2, (x,), lambda dy: (2 * dy,), True)
b = apply(x.data ** 2, (x,), lambda dy: (2 * dy * x.data,), True)
z = apply(np.asarray((a.data + b.data).sum()), (a, b),
          lambda d: (d * np.ones(3), d * np.ones(3)), True)
z.backward()
check("shared_leaf", x.grad, [4, 6, 8], 0)

logits = Tensor(rng.standard_normal((4, 5)), requires_grad=True)
labels = np.array([1, 0, 3, 2])
smoothing = .05
cross_entropy(logits, labels, smoothing).backward()
numerical = np.empty_like(logits.data)
eps = 1e-5
for index in np.ndindex(logits.data.shape):
    plus, minus = logits.data.copy(), logits.data.copy()
    plus[index] += eps
    minus[index] -= eps
    numerical[index] = (loss_terms(plus, labels, smoothing)[0].mean()
                        - loss_terms(minus, labels, smoothing)[0].mean()) / (2 * eps)
check("smoothed_cross_entropy", logits.grad, numerical, 1e-8)

parameter = Parameter.create(np.array([2.], dtype=np.float32), device=True, decay=True)
opt = AdamW([parameter], weight_decay=.02)
expected_weight, m, v = 2., 0., 0.
for step, gradient in enumerate([.4, -.2], start=1):
    parameter.tensor.grad = gpu(np.array([gradient], dtype=np.float32))
    opt.step(.003)
    m = .9 * m + .1 * gradient
    v = .999 * v + .001 * gradient ** 2
    expected_weight *= 1 - .003 * .02
    expected_weight -= .003 * (m / (1 - .9 ** step)) / (np.sqrt(v / (1 - .999 ** step)) + 1e-8)
    check(f"adamw.{step}", parameter.tensor.data.numpy(), [expected_weight], 2e-7)
    assert parameter.tensor.grad is None

average = gpu(np.array([2., -4.], dtype=np.float32))
cuda.ema_update(average, gpu(np.array([4., 1.], dtype=np.float32)), .92)
check("ema", average.numpy(), [2.16, -3.60], 1e-7)

images = rng.integers(0, 256, size=(7, 32, 32, 3), dtype=np.uint8)
labels = np.arange(len(images))
ids = np.array([6, 2, 0, 5, 1, 4, 3])
store = cuda.CifarImages(images, MEAN, STD)
for cutout in (0, 8, 32):
    host = batches(images, labels, ids, 4, rng=np.random.default_rng(18), cutout=cutout)
    device = batches(images, labels, ids, 4, rng=np.random.default_rng(18), cutout=cutout,
                     device_images=store)
    for index, ((cpu_image, cpu_label), (gpu_image, gpu_label)) in enumerate(
            zip(host, device, strict=True)):
        check(f"augmentation.{cutout}.{index}", gpu_image.numpy(), cpu_image, 0.0)
        np.testing.assert_array_equal(gpu_label, cpu_label)

print(json.dumps(errors, indent=2))
