#pragma once

#include <algorithm>
#include <vector>
#include <cstddef>
#include <numeric>
#include <stdexcept>

#include "Matrix.h"

template<typename T>
class Tensor {
private:
    std::size_t rows_;
    std::size_t cols_;
    std::size_t depth_;
    std::vector<T> data_;

public:
    Tensor(std::size_t rows, std::size_t cols, std::size_t depth, T default_value=T{})
        : rows_(rows), cols_(cols), depth_(depth),
          data_(rows * cols * depth, default_value) {}

    Tensor(std::size_t rows, std::size_t cols, std::size_t depth,
           const std::vector<T>& data)
        : rows_(rows), cols_(cols), depth_(depth), data_(data) {

        if (data.size() != rows * cols * depth) {
            throw std::invalid_argument(
                "Tensor data size does not match dimensions"
            );
        }
    }

    class Row {
    private:
        T* ptr_;

    public:
        explicit Row(T* ptr) : ptr_(ptr) {}

        T& operator[](std::size_t col) {
            return ptr_[col];
        }
    };

    class ConstRow {
    private:
        const T* ptr_;

    public:
        explicit ConstRow(const T* ptr) : ptr_(ptr) {}

        const T& operator[](std::size_t col) const {
            return ptr_[col];
        }
    };

    class Layer {
    private:
        T* ptr_;
        std::size_t cols_;

    public:
        Layer(T* ptr, std::size_t cols)
            : ptr_(ptr), cols_(cols) {}

        Row operator[](std::size_t row) {
            return Row(ptr_ + row * cols_);
        }
    };

    class ConstLayer {
    private:
        const T* ptr_;
        std::size_t cols_;

    public:
        ConstLayer(const T* ptr, std::size_t cols)
            : ptr_(ptr), cols_(cols) {}

        ConstRow operator[](std::size_t row) const {
            return ConstRow(ptr_ + row * cols_);
        }
    };

    Layer operator[](std::size_t depth) {
        return Layer(
            data_.data() + depth * rows_ * cols_, cols_
        );
    }

    ConstLayer operator[](std::size_t depth) const {
        return ConstLayer(
            data_.data() + depth * rows_ * cols_, cols_
        );
    }

    T& operator()(std::size_t depth, std::size_t row,
                  std::size_t col) {
        return data_[depth * rows_ * cols_ + row * cols_ + col];
    }

    const T& operator()(std::size_t depth, std::size_t row,
                        std::size_t col) const {
        return data_[depth * rows_ * cols_ + row * cols_ + col];
    }

    [[nodiscard]] std::size_t rows() const {
        return rows_;
    }

    [[nodiscard]] std::size_t cols() const {
        return cols_;
    }

    [[nodiscard]] std::size_t depth() const {
        return depth_;
    }

    [[nodiscard]] std::size_t size() const {
        return data_.size();
    }

    // Element-wise arithmetic
    Tensor operator+(const Tensor& other) const {
        return Tensor(*this) += other;
    };
    Tensor operator-(const Tensor& other) const {
        return Tensor(*this) -= other;
    };

    Tensor operator*(const Tensor<T>& other) const {
        return hadamard(other);
    }


    // Scalar arithmetic
    Tensor operator+(T scalar) const {
        return Tensor(*this) += scalar;
    }
    Tensor operator-(T scalar) const {
        return Tensor(*this) -= scalar;
    };
    Tensor operator*(T scalar) const {
        return Tensor(*this) *= scalar;
    }
    Tensor operator/(T scalar) const {
        if (scalar == T{}) {
            throw std::invalid_argument("Division by zero");
        }
        return Tensor(*this) /= scalar;
    }

    Tensor operator*=(const Tensor<T>& other) {
        return hadamard_inplace(other);
    }
    // Compound assignment
    Tensor& operator+=(const Tensor& other) {
        if (!same_shape(other)) {
            throw std::invalid_argument("Shape mismatch between two Tensors");
        }
        for (std::size_t dep = 0; dep < depth_; dep++) {
            for (std::size_t row = 0; row < rows_; row++) {
                for (std::size_t col = 0; col < cols_; col++) {
                    this[dep][row][col] += other[dep][row][col];
                }
            }
        }
        return *this;

    }
    Tensor& operator-=(const Tensor& other) {
        for (std::size_t dep = 0; dep < depth_; dep++) {
            for (std::size_t row = 0; row < rows_; row++) {
                for (std::size_t col = 0; col < cols_; col++) {
                    this[dep][row][col] += other[dep][row][col];
                }
            }
        }
        return *this;
    };
    Tensor& operator+=(T scalar) {
        for (auto &element: data_) {
            element -= scalar;
        }
        return *this;
    }
    Tensor& operator-=(T scalar) {
        for (auto &element: data_) {
            element -= scalar;
        }
        return *this;
    };
    Tensor& operator*=(T scalar) {
        for (auto &element: data_) {
            element *= scalar;
        }
        return *this;
    }
    Tensor& operator/=(T scalar) {
        if (scalar == T{}) {
            throw std::invalid_argument("Division by zero");
        }
        for (auto &element: data_) {
            element /= scalar;
        }
        return *this;
    }

    // Comparison
    bool operator==(const Tensor& other) const {
        return rows_ == other.rows_ && cols_ == other.cols_ && depth_ == other.depth_ && data_ == other.data_;
    }
    bool operator!=(const Tensor& other) const {
        return !(*this == other);
    }

    // Tensor operations
    Tensor<T> hadamard(const Tensor& other) const;
    Tensor<T>hadamard_inplace(const Tensor<T>& other);
    // Initialization
    void fill(T value) {
        for (std::size_t dep = 0; depth_ < rows_; dep++) {
            for (std::size_t row = 0; row < cols_; row++) {
                for (std::size_t col = 0; col < cols_; col++) {
                    this[dep][row][col] = value;
                }
            }
        }
    }
    void zeros() {
        this->fill(T{});
    }
    void ones() {
        this->fill(1);
    }
    void random_uniform(T min, T max);
    void random_normal(T mean, T stddev);
    void xavier_initialization(std::size_t fan_in, std::size_t fan_out);
    void he_initialization(std::size_t fan_in);

    // Reduction
    T sum() const {
        T sum = T{};
        for (auto &element: data_) {
            sum += element;
        }
        return sum;
    }

    T mean() const { return std::accumulate(data_.begin(), data_.end(), T{}) / data_.size(); }
    T min() const { return std::min_element(data_.begin(), data_.end()); }
    T max() const { return std::max_element(data_.begin(), data_.end()); }
    std::size_t argmax() const {
        T maxVal = std::max_element(data_.begin(), data_.end());
        return std::distance(data_.begin(), maxVal);
    }
    std::size_t argmin() const {
        T minVal = std::min_element(data_.begin(), data_.end());
        return std::distance(data_.begin(), minVal);
    }

    // Transformation
    void reshape(std::size_t rows, std::size_t cols,
                 std::size_t depth);

    Matrix<T> flatten() const;
    Matrix<T> get_layer(std::size_t depth) const;
    void set_layer(std::size_t depth, const Matrix<T>& matrix);

    // CNN-related utility
    Tensor pad(std::size_t padding, T value = T{}) const;


    // Utility
    bool same_shape(const Tensor& other) const {
        return (rows_== other.rows_ && cols_ == other.cols_ && depth_ == other.depth_);
    }
    T* data() {
        return data_.data();
    }

    const T* data() const {
        return data_.data();
    }



};
