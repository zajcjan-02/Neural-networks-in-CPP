//
// Created by firep on 29/11/2026.
//

#include "Tensor.h"
#include <random>
#include <cmath>
#include <type_traits>
#include <stdexcept>
#include "Matrix.h"
#include <algorithm>


template<typename T>

void Tensor<T>::random_uniform(T min, T max) {
	static_assert(std::is_floating_point_v<T>,
		"Uniform initialization requires floating-point values");

	if (!std::isfinite(min) || !std::isfinite(max) || min > max) {
		throw std::invalid_argument("Invalid uniform distribution range");
	}

	static thread_local std::mt19937 gen(std::random_device{}());
	std::uniform_real_distribution<T> dist(min, max);

	for (auto& element : data_) {
		element = dist(gen);
	}
}

template<typename T>
void Tensor<T>::random_normal(T mean, T stddev) {
	static_assert(std::is_floating_point_v<T>,
		"Normal initialization requires floating-point values");

	if (!std::isfinite(mean) || !std::isfinite(stddev) || stddev <= T{}) {
		throw std::invalid_argument("Invalid normal distribution parameters");
	}

	static thread_local std::mt19937 gen(std::random_device{}());
	std::normal_distribution<T> dist(mean, stddev);

	for (auto& element : data_) {
		element = dist(gen);
	}
}


template<typename T>
void Tensor<T>::xavier_initialization(std::size_t fan_in, std::size_t fan_out) {
	if (fan_in == 0 || fan_out == 0) {
		throw std::invalid_argument("fan_in and fan_out must be positive");
	}

	const T limit = std::sqrt(
		static_cast<T>(6) /
		(static_cast<T>(fan_in) + static_cast<T>(fan_out))
	);

	random_uniform(-limit, limit);
}

template<typename T>
void Tensor<T>::he_initialization(std::size_t fan_in) {
	if (fan_in == 0) {
		throw std::invalid_argument("fan_in must be positive");
	}

	const T stddev = std::sqrt(
		static_cast<T>(2) / static_cast<T>(fan_in)
	);

	random_normal(T{}, stddev);
}

template<typename T>
Tensor<T> Tensor<T>::pad(std::size_t padding, T value) const {
	size_t rows = rows_ + padding * 2;
	size_t cols = cols_ + padding * 2;
	size_t depths = depth_ + padding * 2;

	Tensor result(rows, cols, depths, value);

	for (std::size_t dep = 0; dep < depths; dep++) {
		if (dep < padding || dep > depth_ + padding) {
			continue;
		}

		for (std::size_t row = 0; row < rows_; row++) {
			if (row < padding || row > rows_ + padding) {
				continue;
			}
			for (std::size_t col = 0; col < cols_; col++) {
				if (col < padding || col > cols_ + padding) {
					continue;
				}
				result[dep][row][col] += this[dep-padding][row-padding][col-padding];
			}
		}
	}

	return result;
}

template<typename T>
void Tensor<T>::reshape(std::size_t rows, std::size_t cols,
						std::size_t depth) {
	if (rows * cols * depth != data_.size()) {
		throw std::invalid_argument("Invalid reshape dimensions");
	}

	rows_ = rows;
	cols_ = cols;
	depth_ = depth;
}

template<typename T>
Matrix<T> Tensor<T>::flatten() const {
	return Matrix<T>(1, data_.size(), data_);
}

template<typename T>
Matrix<T> Tensor<T>::get_layer(std::size_t depth) const {
	if (depth >= depth_) {
		throw std::out_of_range("Tensor depth index out of bounds");
	}

	const std::size_t layer_size = rows_ * cols_;
	const std::size_t offset = depth * layer_size;

	std::vector<T> layer_data(
		data_.begin() + offset,
		data_.begin() + offset + layer_size
	);

	return Matrix<T>(rows_, cols_, layer_data);
}

template<typename T>
void Tensor<T>::set_layer(std::size_t depth,
						  const Matrix<T>& matrix) {
	if (depth >= depth_) {
		throw std::out_of_range("Tensor depth index out of bounds");
	}

	if (matrix.rows() != rows_ || matrix.cols() != cols_) {
		throw std::invalid_argument("Matrix dimensions do not match layer");
	}

	const std::size_t offset = depth * rows_ * cols_;

	std::copy_n(
		matrix.data(),
		rows_ * cols_,
		data_.begin() + offset
	);
}

template<typename T>
Tensor<T> Tensor<T>::hadamard(const Tensor<T>& other) const {
	if (!same_shape(other)) {
		throw std::invalid_argument("Tensor shape mismatch");
	}

	Tensor<T> result(rows_, cols_, depth_);

	for (std::size_t i = 0; i < data_.size(); ++i) {
		result.data_[i] = data_[i] * other.data_[i];
	}
	return result;
}

template<typename T>
Tensor<T> Tensor<T>::hadamard_inplace(const Tensor<T> &other) {
	if (!same_shape(other)) {
		throw std::invalid_argument("Tensor shape mismatch");
	}

	for (std::size_t i = 0; i < data_.size(); ++i) {
		data_[i] *= other.data_[i];
	}

	return *this;
}