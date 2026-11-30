// use core::ffi;
use cxx_build;

fn main() {
    cxx_build::bridges([
        "src/exlibs/ffi/mujoco.rs",
        "src/exlibs/ffi/pinocchio.rs",
    ])
    .include("cpp/mujoco/include")
    .include("cpp/pinocchio/include")
    .include("cpp/pinocchio/build/include")
    .include("cpp/pinocchio/include/pinocchio/deprecated")
    .include("/usr/include/eigen3")
    .include("cpp/casadi")
    .include("cpp/casadi/build")
    .include("cpp/coal/build/include")
    .include("cpp/coal/include")
    .include("cpp/CppADCodeGen/build/include")
    .include("cpp/CppADCodeGen/include")
    .include("/usr/include/gz/sdformat14")
    .include("/usr/include/gz/math7")
    .include("/usr/include/gz/utils2")

    .define("BOOST_FUSION_INVOKE_MAX_ARITY", Some("12"))
    .define("BOOST_MPL_CFG_NO_PREPROCESSED_HEADERS", None)
    .define("BOOST_MPL_LIMIT_LIST_SIZE", Some("30"))
    .define("BOOST_MPL_LIMIT_VECTOR_SIZE", Some("30"))
    .define("PINOCCHIO_DISABLE_UNSUPPORTED_WARNINGS", None)
    .define("PINOCCHIO_ENABLE_TEMPLATE_INSTANTIATION", None)
    .define("PINOCCHIO_WITH_COLLISION", None)
    .define("PINOCCHIO_WITH_HPP_FCL", None)
    .define("PINOCCHIO_WITH_URDFDOM", None)
    .define("PINOCCHIO_URDFDOM_HEADERS_MAJOR_VERSION", Some("1"))
    .define("PINOCCHIO_URDFDOM_HEADERS_MINOR_VERSION", Some("0"))
    .define("PINOCCHIO_URDFDOM_HEADERS_PATCH_VERSION", Some("5"))

    .std("c++20")
    .warnings(false)
    .compile("Doog_cfr");

    println!("cargo:rustc-link-lib=sdformat14");
    println!("cargo:rustc-link-lib=mpfr");
    println!("cargo:rustc-link-lib=gmp");

}