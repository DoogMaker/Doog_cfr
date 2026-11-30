// use core::ffi;
use cxx_build;

fn main() {
    cxx_build::bridges([
        "src/ffi/mujoco.rs",
        "src/ffi/pinocchio.rs",
    ])
    .include("cpp/mujoco/include")
    .include("cpp/pinocchio/include")
    .include("cpp/pinocchio/build/include")
    .include("/usr/include/eigen3")
    .std("c++20")
    .compile("Doog_cfr");
}