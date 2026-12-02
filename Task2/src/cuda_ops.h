#pragma once
#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

class DeviceArray {
public:
    explicit DeviceArray(std::vector<int> shape);
    const std::vector<int>& shape() const { return shape_; }
    int size() const { return size_; }
    float* data() { return data_.get(); }
    const float* data() const { return data_.get(); }
    void upload(const float* source);
    void download(float* destination) const;

private:
    std::vector<int> shape_;
    int size_ = 1;
    std::shared_ptr<float> data_;
};

class CifarImages {
public:
    CifarImages(const unsigned char* source, int count,
                std::array<float, 3> mean, std::array<float, 3> stddev);
    DeviceArray batch(const float* selections, int batch_size, int cutout) const;

private:
    int count_;
    std::array<float, 3> mean_;
    std::array<float, 3> stddev_;
    std::shared_ptr<unsigned char> images_;
};

class Conv2D {
public:
    Conv2D(int in_channels, int out_channels, int kernel = 3, int stride = 1);
    DeviceArray forward(const DeviceArray& x, const DeviceArray& weight,
                        const DeviceArray& bias) const;
    std::vector<DeviceArray> backward(const DeviceArray& x, const DeviceArray& weight,
                                      const DeviceArray& dy, bool need_dx) const;

private:
    void validate(const DeviceArray& x, const DeviceArray& weight) const;
    int in_channels_;
    int out_channels_;
    int kernel_;
    int stride_;
    int pad_;
    int output_dim(int input) const;
};

std::pair<DeviceArray, DeviceArray> pool_relu(const DeviceArray& x);
DeviceArray pool_relu_backward(const DeviceArray& mask, const DeviceArray& dy);
DeviceArray add(const DeviceArray& left, const DeviceArray& right);
DeviceArray gelu(const DeviceArray& input);
DeviceArray zeros(std::vector<int> shape);
std::vector<DeviceArray> norm_gelu(const DeviceArray& x, const DeviceArray& scale,
                                   const DeviceArray& offset, DeviceArray& running_mean,
                                   DeviceArray& running_var, bool training);
std::vector<DeviceArray> norm_gelu_backward(const DeviceArray& dy, const DeviceArray& xhat,
                                            const DeviceArray& inv, const DeviceArray& scale,
                                            const DeviceArray& offset);
void adamw_update(DeviceArray& weight, DeviceArray& first, DeviceArray& second,
                  const DeviceArray& gradient, float lr, float first_correction,
                  float second_correction, float decay);
void ema_update(DeviceArray& average, const DeviceArray& value, float decay);
void synchronize();
std::string device_name();
