#include <Eigen/Core>

#include <boost/core/ref.hpp>
#include <boost/fusion/algorithm.hpp>
#include <boost/fusion/functional.hpp>
#include <boost/variant.hpp>

#include <iostream>
#include <string>

#include "pinocchio/algorithm/aba-derivatives.hpp"
#include "pinocchio/algorithm/check.hpp"
#include "pinocchio/algorithm/joint-configuration.hpp"
#include "pinocchio/eigen-common.hpp"
#include "pinocchio/math.hpp"
#include "pinocchio/multibody.hpp"
#include "pinocchio/multibody/joint.hpp"
#include "pinocchio/parsers/urdf.hpp"
#include "pinocchio/spatial.hpp"
#include "pinocchio/utils/check.hpp"
#include "pinocchio/parsers/mjcf.hpp"

// EXAMPLE_ROBOT_DATA_MODEL_DIR is defined by the CMake but you can define your own directory here.
#ifndef EXAMPLE_ROBOT_DATA_MODEL_DIR
  #define EXAMPLE_ROBOT_DATA_MODEL_DIR "/home/scpv57/work/Doog_cfr/robot"
#endif

int main(int argc, char ** argv)
{
  using namespace pinocchio;

  // You should change here to set up your own URDF file or just pass it as an argument of this
  // example.
  const std::string mjcf_filename =
    (argc <= 1) ? EXAMPLE_ROBOT_DATA_MODEL_DIR + std::string("/DOOG-1.SLDASM/output.xml")
                : argv[1];

  // Load the URDF model
  Model mjcfmodel;
  pinocchio::mjcf::buildModel(mjcf_filename, mjcfmodel);

  // Build a data related to model
  Data data(mjcfmodel);

  // Sample a random joint configuration as well as random joint velocity and torque
  Eigen::VectorXd q = randomConfiguration(mjcfmodel);
  Eigen::VectorXd v = Eigen::VectorXd::Zero(mjcfmodel.nv);
  Eigen::VectorXd tau = Eigen::VectorXd::Zero(mjcfmodel.nv);

  // Allocate result container
  Eigen::MatrixXd djoint_acc_dq = Eigen::MatrixXd::Zero(mjcfmodel.nv, mjcfmodel.nv);
  Eigen::MatrixXd djoint_acc_dv = Eigen::MatrixXd::Zero(mjcfmodel.nv, mjcfmodel.nv);
  Eigen::MatrixXd djoint_acc_dtau = Eigen::MatrixXd::Zero(mjcfmodel.nv, mjcfmodel.nv);

  // Computes the forward dynamics (ABA) derivatives for all the joints of the robot
  computeABADerivatives(mjcfmodel, data, q, v, tau, djoint_acc_dq, djoint_acc_dv, djoint_acc_dtau);

  // Get access to the joint acceleration
  std::cout << "Joint acceleration: " << data.ddq.transpose() << std::endl;

  for (pinocchio::JointIndex i = 1; i < mjcfmodel.njoints; ++i ) {
    std::cout << "ID " << i << '\n';
    std::cout << "Name " << mjcfmodel.names[i] << '\n';
    std::cout << "Parent ID " << mjcfmodel.parents[i] << '\n';
  }
}
