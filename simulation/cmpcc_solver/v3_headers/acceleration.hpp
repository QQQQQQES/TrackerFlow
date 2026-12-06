#pragma once
#include <cmath>
#include <Eigen/Sparse>

namespace v3 {
// 13 antipodal normal pairs: axes, face diagonals and body diagonals.
// In the ordered octant, for unit support the farthest vertex is
// (1, sqrt(2)-1, sqrt(3)-sqrt(2)). Scale all slabs so its norm is 6.3 m/s^2.
inline void constrainAcceleration(Eigen::SparseMatrix<double>& C, Eigen::SparseMatrix<double>& lower,
        Eigen::SparseMatrix<double>& upper, const Eigen::SparseMatrix<double>& BB,
        const Eigen::VectorXd& free, int horizon, int nx) {
    const double edge = std::sqrt(2.)-1., corner=std::sqrt(3.)-std::sqrt(2.);
    const double support = 6.3/std::sqrt(1.+edge*edge+corner*corner);
    int row=C.rows();
    C.conservativeResize(row+13*horizon,C.cols());
    lower.conservativeResize(row+13*horizon,1);
    upper.conservativeResize(row+13*horizon,1);
    for (int k=0;k<horizon;++k) {
        const int ax=k*nx+2, ay=ax+3, az=ax+6;
        for (int x=0;x<=1;++x) for (int y=-1;y<=1;++y) for (int z=-1;z<=1;++z) {
            if (x==0 && (y<0 || (y==0 && z<=0))) continue;
            const double length=std::sqrt(x*x+y*y+z*z);
            const double rhs=support*length, bias=x*free[ax]+y*free[ay]+z*free[az];
            lower.coeffRef(row,0)=-rhs-bias;
            upper.coeffRef(row,0)= rhs-bias;
            for (int j=0;j<BB.cols();++j) {
                const double value=x*BB.coeff(ax,j)+y*BB.coeff(ay,j)+z*BB.coeff(az,j);
                if (value!=0.) C.coeffRef(row,j)=value;
            }
            ++row;
        }
    }
}
}
