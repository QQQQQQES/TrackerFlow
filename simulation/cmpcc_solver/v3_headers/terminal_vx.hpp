// V3 retry path: soften only the reference-derived terminal x-speed band.
#pragma once
#include <algorithm>
#include <cmath>
#include <Eigen/Sparse>

namespace v3 {
struct Interval { double lo, hi; };

inline Interval reachableVelocity(double velocity, double acceleration, double dt, int steps,
                                  Interval jerk, Interval accelerationBox, Interval velocityBox) {
    // The CMPCC model uses forward Euler: today's jerk affects the next acceleration,
    // and first affects velocity on the following step.
    Interval a{acceleration, acceleration};
    Interval v{velocity, velocity};
    for (int k = 0; k < steps; ++k) {
        v.lo += dt*a.lo;
        v.hi += dt*a.hi;
        a.lo = std::max(accelerationBox.lo, a.lo + dt*jerk.lo);
        a.hi = std::min(accelerationBox.hi, a.hi + dt*jerk.hi);
    }
    return {std::max(velocityBox.lo, v.lo), std::min(velocityBox.hi, v.hi)};
}

inline void softenTerminalX(Eigen::SparseMatrix<double>& Q, Eigen::SparseMatrix<double>& cost,
                            Eigen::SparseMatrix<double>& C, Eigen::SparseMatrix<double>& lower,
                            Eigen::SparseMatrix<double>& upper, int row, double freeVelocity,
                            Interval reachable) {
    const int n = C.cols(), m = C.rows();
    const double preferredLo = lower.coeff(row,0), preferredHi = upper.coeff(row,0);
    // |v_N| <= |v_ref| + slack. The original state/input/corridor rows remain hard.
    C.conservativeResize(m+3,n+1);
    for (int j=0; j<n; ++j) {
        const double b = C.coeff(row,j);
        if (b != 0.) {
            C.coeffRef(m,j) = b;
            C.coeffRef(m+1,j) = b;
        }
    }
    C.coeffRef(m,n) = -1.;
    C.coeffRef(m+1,n) = 1.;
    C.coeffRef(m+2,n) = 1.;
    lower.conservativeResize(m+3,1);
    upper.conservativeResize(m+3,1);
    lower.coeffRef(row,0) = reachable.lo - freeVelocity;
    upper.coeffRef(row,0) = reachable.hi - freeVelocity;
    lower.coeffRef(m,0) = -1.e10;
    upper.coeffRef(m,0) = preferredHi;
    lower.coeffRef(m+1,0) = preferredLo;
    upper.coeffRef(m+1,0) = 1.e10;
    lower.coeffRef(m+2,0) = 0.;
    upper.coeffRef(m+2,0) = 1.e10;
    Q.conservativeResize(n+1,n+1);
    Q.coeffRef(n,n) = 200.; // OSQP uses 1/2 x'Qx: penalty = 100 * slack^2.
    cost.conservativeResize(n+1,1);
}
}
