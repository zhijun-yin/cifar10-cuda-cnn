"""CIFAR-10 CNN with a fixed whitening stem and six trainable convolutions."""
from dataclasses import dataclass

import numpy as np

from autodiff import Tensor, apply, flatten_to_host, linear, pool_relu
from backend import cuda
from data import MEAN, STD


def he_init(rng, fan_in, fan_out):
    weights = rng.standard_normal((fan_in, fan_out), dtype=np.float32)
    return weights * np.float32(np.sqrt(2.0 / fan_in))


def whiten_training_patches(images, indices):
    """Fit a signed 2-by-2 filter bank using only the training split."""
    sample_ids = indices[:3000]
    sample = images[sample_ids].astype(np.float32) / np.float32(255)
    sample = (sample - MEAN) / STD
    patches = np.stack([sample[:, y:y + 29:4, x:x + 29:4, :]
                        for y in range(2) for x in range(2)], axis=-2).reshape(-1, 12)
    covariance = np.cov(patches, rowvar=False)
    variances, axes = np.linalg.eigh(covariance)
    whiten = axes / np.sqrt(variances + .01)
    return np.concatenate((whiten, -whiten), axis=1).astype(np.float32)


@dataclass
class Parameter:
    tensor: Tensor
    decay: bool

    @classmethod
    def create(cls, value, *, device=False, decay=False):
        data = cuda.DeviceArray.from_numpy(value) if device else value
        return cls(Tensor(data, requires_grad=True), decay)


class ConvNorm:
    def __init__(self, rng, in_channels, out_channels, stride=1):
        self.conv = cuda.Conv2D(in_channels, out_channels, stride=stride)
        self.weight = Parameter.create(he_init(rng, 9 * in_channels, out_channels),
                                       device=True, decay=True)
        self.bias = cuda.zeros([out_channels])
        self.scale = Parameter.create(np.ones(out_channels, dtype=np.float32), device=True)
        self.offset = Parameter.create(np.zeros(out_channels, dtype=np.float32), device=True)
        self.running_mean = cuda.zeros([out_channels])
        self.running_var = cuda.DeviceArray.from_numpy(np.ones(out_channels, dtype=np.float32))

    def __call__(self, x, record):
        w, scale, offset = self.weight.tensor, self.scale.tensor, self.offset.tensor
        conv_result = self.conv.forward(x.data, w.data, self.bias)

        def conv_pullback(dy):
            grads = self.conv.backward(x.data, w.data, dy, x.requires_grad)
            return grads[2] if x.requires_grad else None, grads[0]

        conv_node = apply(conv_result, (x, w), conv_pullback, record)
        outputs = cuda.norm_gelu(conv_result, scale.data, offset.data, self.running_mean,
                                 self.running_var, record)
        if not record:
            return Tensor(outputs[0])
        out, xhat, inv = outputs

        def norm_pullback(dy):
            return cuda.norm_gelu_backward(dy, xhat, inv, scale.data, offset.data)

        return apply(out, (conv_node, scale, offset), norm_pullback, record)


def residual(base, update, record):
    data = cuda.add(base.data, update.data)
    return apply(data, (base, update), lambda dy: (dy, dy), record)


class Classifier:
    widths = (48, 80, 128)

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.whitening = cuda.Conv2D(3, 24, kernel=2)
        self.whitening_weight = cuda.zeros([12, 24])
        self.whitening_bias = cuda.zeros([24])
        self.blocks = []
        in_channels = 24
        for width in self.widths:
            self.blocks.append((ConvNorm(rng, in_channels, width, stride=2),
                                ConvNorm(rng, width, width)))
            in_channels = width
        self.weight = Parameter.create(he_init(rng, in_channels, 10), decay=True)
        self.bias = Parameter.create(np.zeros(10, dtype=np.float32))
        self.parameters = {}
        self.buffers = {"whitening.weight": self.whitening_weight}
        for stage, block in enumerate(self.blocks, start=1):
            for layer, conv in enumerate(block, start=1):
                prefix = f"stage{stage}.conv{layer}"
                for name in ("weight", "scale", "offset"):
                    self.parameters[f"{prefix}.{name}"] = getattr(conv, name)
                for name in ("running_mean", "running_var"):
                    self.buffers[f"{prefix}.{name}"] = getattr(conv, name)
        self.parameters.update({"linear.weight": self.weight, "linear.bias": self.bias})

    def fit_whitening(self, images, train_ids):
        self.whitening_weight.copy_from(whiten_training_patches(images, train_ids))

    def __call__(self, images, *, record=False):
        x = images if isinstance(images, cuda.DeviceArray) else cuda.DeviceArray.from_numpy(images)
        features = self.whitening.forward(x, self.whitening_weight, self.whitening_bias)
        node = Tensor(cuda.gelu(features))
        for downsample, refine in self.blocks:
            base = downsample(node, record)
            node = residual(base, refine(base, record), record)
        # Two 2-by-2 pools reduce the 4-by-4 map to one value per channel.
        node = pool_relu(pool_relu(node, record), record)
        return linear(flatten_to_host(node, record), self.weight.tensor, self.bias.tensor, record)

    def state(self):
        return {**{name: p.tensor.data for name, p in self.parameters.items()}, **self.buffers}

    def save(self, destination):
        arrays = {name: data.numpy() if isinstance(data, cuda.DeviceArray) else data
                  for name, data in self.state().items()}
        np.savez_compressed(destination, **arrays)

    def load(self, source):
        with np.load(source, allow_pickle=False) as checkpoint:
            for name, target in self.state().items():
                if tuple(target.shape) != checkpoint[name].shape:
                    raise ValueError(f"invalid checkpoint shape for {name}")
                if isinstance(target, cuda.DeviceArray):
                    target.copy_from(checkpoint[name])
                else:
                    target[...] = checkpoint[name]

    def parameter_count(self):
        return sum(int(np.prod(p.tensor.data.shape)) for p in self.parameters.values())

    def track_average(self, model, decay):
        current_state = model.state()
        for name, average in self.state().items():
            current = current_state[name]
            if isinstance(average, cuda.DeviceArray):
                cuda.ema_update(average, current, decay)
            else:
                average *= decay
                average += (1 - decay) * current

class AdamW:
    """Python tracks optimizer steps and coefficients for both CPU and CUDA tensors."""
    def __init__(self, parameters, weight_decay=.02):
        self.parameters = list(parameters)
        self.moments = []
        for param in self.parameters:
            value = param.tensor.data
            if isinstance(value, cuda.DeviceArray):
                state = cuda.zeros(value.shape), cuda.zeros(value.shape)
            else:
                state = np.zeros_like(value), np.zeros_like(value)
            self.moments.append(state)
        self.weight_decay = weight_decay
        self.steps = 0

    def step(self, lr):
        self.steps += 1
        first_correction = 1 - .9 ** self.steps
        second_correction = 1 - .999 ** self.steps
        for param, (first, second) in zip(self.parameters, self.moments, strict=True):
            value, gradient = param.tensor.data, param.tensor.grad
            decay = self.weight_decay if param.decay else 0
            if isinstance(value, cuda.DeviceArray):
                cuda.adamw_update(value, first, second, gradient, lr, first_correction,
                                  second_correction, decay)
            else:
                first *= .9
                first += .1 * gradient
                second *= .999
                second += .001 * np.square(gradient)
                value *= 1 - lr * decay
                value -= (lr / first_correction) * first / (
                    np.sqrt(second / second_correction) + 1e-8)
            param.tensor.grad = None
