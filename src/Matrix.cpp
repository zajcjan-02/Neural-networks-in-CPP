#include "Matrix.h"







template<typename T>

void Matrix<T>::random_uniform(T min, T max) {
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
void Matrix<T>::random_normal(T mean, T stddev) {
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
void Matrix<T>::he_initialization() {
	if (cols_ == 0) {
		throw std::invalid_argument("fan_in must be positive");
	}

	const T stddev = std::sqrt(
		static_cast<T>(2) / static_cast<T>(cols_)
	);

	random_normal(T{}, stddev);
}

template<typename T>
Matrix<T> Matrix<T>::matmul(const Matrix<T>& other) const {
	if (cols_ != other.rows_) {
		throw std::invalid_argument("Invalid matrix multiplication dimensions");
	}

	Matrix<T> result(rows_, other.cols_);

	for (std::size_t i = 0; i < rows_; ++i) {
		for (std::size_t k = 0; k < cols_; ++k) {
			const T value = (*this)(i, k);

			for (std::size_t j = 0; j < other.cols_; ++j) {
				result(i, j) += value * other(k, j);
			}
		}
	}

	return result;
}

template<typename T>
Matrix<T> Matrix<T>::transpose() const {
	Matrix<T> result(cols_, rows_);

	for (std::size_t i = 0; i < rows_; ++i) {
		for (std::size_t j = 0; j < cols_; ++j) {
			result(j, i) = (*this)(i, j);
		}
	}

	return result;
}

template<typename T>
Matrix<T> Matrix<T>::hadamard(const Matrix<T>& other) const {
	if (!same_shape(other)) {
		throw std::invalid_argument("Matrix shape mismatch");
	}

	Matrix<T> result(rows_, cols_);

	for (std::size_t i = 0; i < data_.size(); ++i) {
		result.data_[i] = data_[i] * other.data_[i];
	}

	return result;
}