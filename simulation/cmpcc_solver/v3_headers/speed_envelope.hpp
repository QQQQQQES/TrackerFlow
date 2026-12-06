#pragma once
#include <cmath>
#include <Eigen/Sparse>

namespace v3 {
// Inscribed 32-sided planar speed envelope at each predicted knot. Original state,
// corridor and actuator limits and the reconstruction/execution norm checks remain active.
inline void constrainSpeed(Eigen::SparseMatrix<double>& C,Eigen::SparseMatrix<double>& lo,
                           Eigen::SparseMatrix<double>& hi,const Eigen::SparseMatrix<double>& BB,
                           const Eigen::VectorXd& free,int horizon,int nx) {
    constexpr int pairs=16;
    const double pi=std::acos(-1.), support=5.0*std::cos(pi/(2*pairs));
    int r=C.rows();
    C.conservativeResize(r+horizon*pairs,C.cols());
    lo.conservativeResize(r+horizon*pairs,1); hi.conservativeResize(r+horizon*pairs,1);
    for(int k=0;k<horizon;++k){
        const int vx=nx*k+1,vy=vx+3;
        for(int i=0;i<pairs;++i,++r){
            const double a=std::cos(i*pi/pairs),b=std::sin(i*pi/pairs);
            const double offset=a*free[vx]+b*free[vy];
            lo.coeffRef(r,0)=-support-offset; hi.coeffRef(r,0)=support-offset;
            for(int j=0;j<BB.cols();++j){
                const double c=a*BB.coeff(vx,j)+b*BB.coeff(vy,j);
                if(c!=0.) C.coeffRef(r,j)=c;
            }
        }
    }
}
}
