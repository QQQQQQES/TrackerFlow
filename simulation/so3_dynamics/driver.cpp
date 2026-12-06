#include <iostream>
#include <iomanip>
#include <Eigen/Geometry>
#include <quadrotor_simulator/Quadrotor.h>
#include <so3_control/SO3Control.h>
#include "motor.inc"
using Eigen::Vector3d;
int main(){
 QuadrotorSimulator::Quadrotor quad;
 quad.setExternalMoment(Vector3d::Zero()); quad.setExternalForce(Vector3d::Zero()); SO3Control ctrl; ctrl.setMass(quad.getMass());
 auto state=quad.getState();
 for(int i=0;i<3;++i) std::cin>>state.x[i];
 for(int i=0;i<3;++i) std::cin>>state.v[i];
 double initial_yaw; std::cin >> initial_yaw; state.R=Eigen::AngleAxisd(initial_yaw,Vector3d::UnitZ()).toRotationMatrix();
 state.motor_rpm.setConstant(std::sqrt(quad.getMass()*9.81/(4*quad.getPropellerThrustCoefficient())));
 quad.setState(state);
 Vector3d p,v,a; double yaw;
 while(std::cin>>p.x()>>p.y()>>p.z()>>v.x()>>v.y()>>v.z()>>a.x()>>a.y()>>a.z()>>yaw){
  state=quad.getState(); ctrl.setPosition(state.x);ctrl.setVelocity(state.v);ctrl.setAcc(Vector3d::Zero());
  // Counter the quadratic drag in Quadrotor.cpp through acceleration
  // feedforward. Leave the simulated force model and planner reference intact.
  const double drag_per_mass = 0.1 * 3.14159265 *
      quad.getArmLength() * quad.getArmLength() / quad.getMass();
  const Vector3d drag_compensation = drag_per_mass * state.v.norm() * state.v;
  ctrl.calculateControl(p,v,a+drag_compensation,yaw,0.,Vector3d(5.7,5.7,6.2),Vector3d(3.4,3.4,4.));
  Command cmd{};auto q=ctrl.getComputedOrientation();cmd.qx=q.x();cmd.qy=q.y();cmd.qz=q.z();cmd.qw=q.w();
  for(int i=0;i<3;i++){cmd.force[i]=ctrl.getComputedForce()[i];cmd.kR[i]=i==2?1:1.5;cmd.kOm[i]=i==2?.1:.13;}
  for(int i=0;i<10;i++){auto u=getControl(quad,cmd);quad.setInput(u.rpm[0],u.rpm[1],u.rpm[2],u.rpm[3]);quad.step(.001);}
  state=quad.getState();std::cout<<std::setprecision(15)<<state.x.transpose()<<" "<<state.v.transpose()<<" "<<quad.getAcc().transpose()<<" "<<Eigen::Quaterniond(state.R).coeffs().transpose()<<std::endl;
 }
}
