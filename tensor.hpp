#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

class Tensor{
public:
    Tensor(std::vector<std::size_t> shape, std::vector<float> values)
        : values_(std::move(values)) {
        reshape(std::move(shape));
    }

    void reshape(std::vector<std::size_t> shape) {
        if (shape.empty()) {
            throw std::invalid_argument("Tensor shape must have at least one axis");
        }

        std::size_t count = 1;
        const std::size_t max_size = std::numeric_limits<std::size_t>::max();

        for (std::size_t dim : shape) {
            if (dim == 0) {
                throw std::invalid_argument("Tensor axis length must be positive");
            }
            if (count > max_size / dim) {
                throw std::invalid_argument("Tensor shape product overflows");
            }
            count *= dim;
        }

        if (count != values_.size()) {
            throw std::invalid_argument("Tensor shape does not match element count");
        }
        shape_ = std::move(shape);
    }

    const std::vector<std::size_t>& shape() const {
        return shape_;
    }

    std::size_t numel() const {
        return values_.size();
    }

    const float* data() const {
        return values_.data();
    }

    float at(const std::vector<std::size_t>& indices) const {
        if (indices.size() != shape_.size()) {
            throw std::invalid_argument("Tensor index count does not match rank");
        }

        std::size_t offset = 0;
        for (std::size_t axis = 0; axis < shape_.size(); ++axis) {
            if (indices[axis] >= shape_[axis]) {
                throw std::out_of_range("Tensor index is out of bounds");
            }
            offset = offset * shape_[axis] + indices[axis];
        }

        return values_.at(offset);
    }

private:
    std::vector<std::size_t> shape_;
    std::vector<float> values_;
};
