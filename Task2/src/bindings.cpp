#include "cuda_ops.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <limits>

namespace py = pybind11;
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

namespace {
std::vector<int> shape_of(const FloatArray& array) {
    std::vector<int> shape;
    for (py::ssize_t axis = 0; axis < array.ndim(); ++axis) {
        const auto dim = array.shape(axis);
        if (dim < 1 || dim > std::numeric_limits<int>::max()) {
            throw py::value_error("invalid array dimension");
        }
        shape.push_back(static_cast<int>(dim));
    }
    return shape;
}

DeviceArray from_numpy(const FloatArray& array) {
    DeviceArray result(shape_of(array));
    result.upload(array.data());
    return result;
}

py::array_t<float> to_numpy(const DeviceArray& array) {
    std::vector<py::ssize_t> shape(array.shape().begin(), array.shape().end());
    py::array_t<float> result(shape);
    array.download(result.mutable_data());
    return result;
}
}  // namespace

PYBIND11_MODULE(cifar_cuda, module) {
    module.doc() = "Single-GPU CUDA operators for CIFAR-10";
    py::class_<DeviceArray>(module, "DeviceArray")
        .def_static("from_numpy", &from_numpy)
        .def("numpy", &to_numpy)
        .def_property_readonly("shape", &DeviceArray::shape)
        .def("copy_from", [](DeviceArray& target, const FloatArray& source) {
            if (target.shape() != shape_of(source)) throw py::value_error("shape mismatch");
            target.upload(source.data());
        });
    py::class_<CifarImages>(module, "CifarImages")
        .def(py::init([](const py::array_t<unsigned char, py::array::c_style>& images,
                         std::array<float, 3> mean, std::array<float, 3> stddev) {
            if (images.ndim() != 4 || images.shape(1) != 32 || images.shape(2) != 32 ||
                images.shape(3) != 3 || images.shape(0) > std::numeric_limits<int>::max()) {
                throw py::value_error("CIFAR-10 images must have shape (N, 32, 32, 3)");
            }
            return CifarImages(images.data(), static_cast<int>(images.shape(0)), mean, stddev);
        }))
        .def("batch", [](const CifarImages& images, const FloatArray& selections, int cutout) {
            auto shape = shape_of(selections);
            if (shape.size() != 2 || shape[1] != 6) {
                throw py::value_error("augmentation parameters must have shape (N, 6)");
            }
            return images.batch(selections.data(), shape[0], cutout);
        });
    py::class_<Conv2D>(module, "Conv2D")
        .def(py::init<int, int, int, int>(), py::arg("in_channels"), py::arg("out_channels"),
             py::arg("kernel") = 3, py::arg("stride") = 1)
        .def("forward", &Conv2D::forward)
        .def("backward", &Conv2D::backward, py::arg("x"), py::arg("weight"),
             py::arg("dy"), py::arg("need_dx") = true);
    module.def("pool_relu", &pool_relu);
    module.def("pool_relu_backward", &pool_relu_backward);
    module.def("add", &add);
    module.def("gelu", &gelu);
    module.def("zeros", &zeros);
    module.def("norm_gelu", &norm_gelu);
    module.def("norm_gelu_backward", &norm_gelu_backward);
    module.def("adamw_update", &adamw_update);
    module.def("ema_update", &ema_update);
    module.def("synchronize", &synchronize);
    module.def("device_name", &device_name);
}
