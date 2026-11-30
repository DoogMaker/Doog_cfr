use core::ffi;

use cxx_build;

fn main() {
    cxx_build::bridges([
        "src/ffi/mujoco.rs",
        "src/ffi/pinocchio.rs",
    ])
    .include("cpp/mujoco/include")
    .include("cpp/pinocchio/include")
    .std("c++20")
    .compile("Doog_cfr");
}