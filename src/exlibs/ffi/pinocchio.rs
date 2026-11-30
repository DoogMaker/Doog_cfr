#[cxx::bridge]
pub mod ffi_pinocchio {
    unsafe extern "C++" {
        include!("cppad/cg/cppadcg.hpp");
        include!("pinocchio/pinocchio.hpp");
    }

    // add fun
    // example:
    //     pub fn add(a: f64, b: f64) -> f64;
    //     type Class1;
}