#[cxx::bridge]
pub mod ffi_mujoco {
    unsafe extern "C++" {
        include!("mujoco/mujoco.h");
    }

    // add fun
    // example:
    //     pub fn add(a: f64, b: f64) -> f64;
    //     type Class1;
}