#pragma once

#include <algorithm>
#include <vector>
#include <cmath>
#include <random>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <numeric>

template<typename T>
class Matrix {
	private:
		std::size_t rows_;
		std::size_t cols_;
		std::vector<T> data_;

	public:
		Matrix(std::size_t rows, std::size_t cols, T value=T{}): rows_(rows), cols_(cols), data_(rows * cols, value) {}
		Matrix(std::size_t rows, std::size_t cols, const std::vector<T>& data): rows_(rows), cols_(cols), data_(data) {
			if (data.size() != rows * cols) {
				throw std::invalid_argument("Matrix data size does not match dimensions");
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

		Row operator[](std::size_t row) {
			return Row(data_.data() + row * cols_);
		}

		ConstRow operator[](std::size_t row) const {
			return ConstRow(data_.data() + row * cols_);
		}

		[[nodiscard]] std::size_t rows() const {
			return rows_;
		}

		[[nodiscard]] std::size_t cols() const {
			return cols_;
		}

		[[nodiscard]] std::size_t size() const {
			return data_.size();
		}

		T& operator()(std::size_t row, std::size_t col) {
			return data_[row * cols_ + col];
		}

		const T& operator()(std::size_t row, std::size_t col) const {
			return data_[row * cols_ + col];
		}

		void xavier_initialization() {
			static_assert(std::is_floating_point_v<T>,
				"Xavier initialization requires a floating-point Matrix");

			const T limit = std::sqrt(
				static_cast<T>(6) /
				static_cast<T>(rows_ + cols_)
			);

			static std::random_device rd;
			static std::mt19937 gen(rd());

			std::uniform_real_distribution<T> dist(-limit, limit);

			for (T& w : data_) {
				w = dist(gen);
			}
		}

	// Element-wise arithmetic
	Matrix operator+(const Matrix& other) const {
			return Matrix(*this) += other;
	};
	Matrix operator-(const Matrix& other) const {
		return Matrix(*this) -= other;
	};
	Matrix operator-() const {
		return Matrix(*this) *= T(-1);
	};

	// Scalar arithmetic
	Matrix operator+(T scalar) const {
		return Matrix(*this) += scalar;
	}

	Matrix operator-(T scalar) const {
		return Matrix(*this) -= scalar;
	}

	Matrix operator*(T scalar) const {
		return Matrix(*this) *= scalar;
	}

	Matrix operator/(T scalar) const {
		return Matrix(*this)/= scalar;
	}

	// Compound assignment
	Matrix& operator+=(const Matrix& other) {
		*this = *this + other;
		return *this;
	}
	Matrix& operator-=(const Matrix& other) {
		*this = *this - other;
		return *this;
	}
	Matrix& operator+=(T scalar) {
		for (T& w : data_) {
			w += scalar;
		}
		return *this;
	}
	Matrix& operator-=(T scalar) {
		for (T& w : data_) {
			w -= scalar;
		}
		return *this;
	}
	Matrix& operator*=(T scalar) {
		for (T& w : data_) {
			w *= scalar;
		}
		return *this;
	}
	Matrix& operator/=(T scalar) {
		if (scalar == T(0)) {
			throw std::invalid_argument("Division by zero");
		}
		for (T&w : data_) {
			w /= scalar;
		}
	};

	// Comparison
	bool operator==(const Matrix& other) const {
        return rows_ == other.rows_ && cols_ == other.cols_ && data_ == other.data_;

	}
	bool operator!=(const Matrix& other) const {
		return !(*this == other);
	}

	// Matrix operations
	Matrix matmul(const Matrix& other) const;
	Matrix hadamard(const Matrix& other) const;
	Matrix transpose() const;

	// Initialization
	void fill(T value) {
		for (auto& element : data_) {
			element = value;
		}
	}
	void zeros() {
		this->fill(T{});
	}
	void ones() {
		this->fill(T{1});
	};

	void random_uniform(T min, T max);
	void random_normal(T mean, T stddev);
	void he_initialization();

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
	[[nodiscard]] std::size_t argmax() const {
		T maxVal = std::max_element(data_.begin(), data_.end());
		return std::distance(data_.begin(), maxVal);
	}
	[[nodiscard]] std::size_t argmin() const {
		T minVal = std::min_element(data_.begin(), data_.end());
		return std::distance(data_.begin(), minVal);
	}

	// Transformation
	void reshape(std::size_t rows, std::size_t cols);
	void flatten();

	// Utility
	bool same_shape(const Matrix& other) const {return rows_ == other.rows_ && cols_ == other.cols_;}
	T* data(){ return data_.data(); };
	const T* data() const { return data_.data(); };
};