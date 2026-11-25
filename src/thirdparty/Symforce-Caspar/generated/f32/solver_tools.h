/* ----------------------------------------------------------------------------
 * SymForce - Copyright 2025, Skydio, Inc.
 * This source code is under the Apache 2.0 license found in the LICENSE file.
 * ---------------------------------------------------------------------------- */

#pragma once

namespace caspar {

template <typename T>
void Zero(T* start, T* end);

template <typename T>
void Copy(const T* start, const T* end, T* target);

template <typename T>
void AlphaFromNumDenom(const T* alpha_numerator, const T* alpha_denominator, T* alpha,
                       T* neg_alpha);

// beta = beta_num / beta_denum, then beta_denum = beta_num: the next iteration divides by this one's r.z.
template <typename T>
void BetaFromNumDenom(const T* beta_num, T* beta_denum, T* beta);

template <typename T>
T Sum(const T* start, const T* end, T* target_ptr, T* scratch_ptr, bool copy_to_host = true);

template <typename T>
T ReadCuMem(const T* const data);

// x[i] *= a over [start, end).
template <typename T>
void Scale(T* start, T* end, T a);

// out[i] = a[i] - b[i] over [a_start, a_end); out may alias b.
template <typename T>
void Subtract(const T* a_start, const T* a_end, const T* b, T* out);

// Explicit instantiations
extern template void Zero<float>(float* start, float* end);
extern template void Zero<double>(double* start, double* end);

extern template void Copy<float>(const float* start, const float* end, float* target);
extern template void Copy<double>(const double* start, const double* end, double* target);

extern template void AlphaFromNumDenom<float>(const float* alpha_numerator,
                                              const float* alpha_denominator, float* alpha,
                                              float* neg_alpha);
extern template void AlphaFromNumDenom<double>(const double* alpha_numerator,
                                               const double* alpha_denominator, double* alpha,
                                               double* neg_alpha);

extern template void BetaFromNumDenom<float>(const float* beta_num, float* beta_denum, float* beta);
extern template void BetaFromNumDenom<double>(const double* beta_num, double* beta_denum, double* beta);

extern template float Sum<float>(const float* start, const float* end, float* target_ptr,
                                 float* scratch_ptr, bool copy_to_host);
extern template double Sum<double>(const double* start, const double* end, double* target_ptr,
                                   double* scratch_ptr, bool copy_to_host);

extern template float ReadCuMem<float>(const float* const data);
extern template double ReadCuMem<double>(const double* const data);
extern template void Scale<float>(float* start, float* end, float a);
extern template void Scale<double>(double* start, double* end, double a);
extern template void Subtract<float>(const float* a_start, const float* a_end, const float* b, float* out);
extern template void Subtract<double>(const double* a_start, const double* a_end, const double* b, double* out);

}  // namespace caspar
