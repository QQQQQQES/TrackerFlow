#include "mpc_solver.h"
#include <ros/time.h>
#include <fstream>
#include <iomanip>
int main(int argc,char** argv) {
    if(argc!=5) return 2;
    ros::Time::init();
    ft::MpcSolver solver;
    const double start=0.50;
    Eigen::Vector3d p,v,a;
    solver.map.getGlobalCommand(start,p,v,a);
    Eigen::SparseMatrix<double> state(12,1);
    if(std::string(argv[2])=="start") {
        for(int k=0;k<3;k++){
            state.coeffRef(3*k,0)=p[k]; state.coeffRef(3*k+1,0)=v[k]; state.coeffRef(3*k+2,0)=a[k];
        }
        state.coeffRef(9,0)=start;state.coeffRef(10,0)=1;
    } else {
        std::ifstream in(argv[2]);
        for(int k=0;k<12;k++){double val;if(!(in>>val))return 4;state.coeffRef(k,0)=val;}
    }
    // Warm-start linearization at this snapshot's station.
    solver.initStatus=false;
    std::ofstream out(argv[1]);out<<std::setprecision(17);
    for(int step=0;step<=std::stoi(argv[3]);step++){
        for(int k=0;k<12;k++)out<<state.coeff(k,0)<<(k==11?'\n':' ');
        if(step==std::stoi(argv[3]))break;
        if(solver.solveMpcQp(state)!=0){std::cerr<<"Unsatisfied QP at step "<<step<<std::endl;return 3;}
        if(step==std::stoi(argv[3])-std::stoi(argv[4])) {
            const int remaining=std::stoi(argv[4]);
            if(remaining>solver.horizon || remaining<1)return 5;
            for(int j=0;j<remaining;j++){
                for(int k=0;k<12;k++)out<<solver.statePredict.coeff(k,j)<<(k==11?'\n':' ');
            }
            return 0;
        }
        state=solver.statePredict.col(0);
    }
}
