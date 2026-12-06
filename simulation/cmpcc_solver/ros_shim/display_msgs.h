#pragma once
#include <Eigen/Sparse>
#include "map.h"

namespace ft {
class DisplayMsgs {
public:
    DisplayMsgs(Map&, int) {}
    void displayRefTraj() {}
    void displayCorridors() {}
    void displayOneTunnel(int, double) {}
    void displayDrone(Eigen::SparseMatrix<double>&) {}
    void displayTheta(Eigen::SparseMatrix<double>&) {}
    void displayPredict(Eigen::SparseMatrix<double>&) {}
};
}  // namespace ft
