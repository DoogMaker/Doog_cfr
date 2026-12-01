use std::process::Command;

use pyo3::prelude::*;

const PYTHONPATH: &str="/home/scpv57/work/Doog_cfr/py/src/py:/home/scpv57/work/duck/myduck/microduck_rl/.venv/lib/python3.12/site-packages";


pub fn view() {
    Command::new("uv")
        .args(["run", "./py/src/py/mujoco_view.py"])
        .spawn()
        .expect("Faild to run python");
}

pub fn view_pyo3(xml_path: &str) -> PyResult<()> {
    unsafe {
        std::env::set_var("PYTHONPATH", PYTHONPATH);
    }
    Python::attach(|py| {
        let module = py.import("mujoco_view")?;

        module.getattr("viewer")?.call1((xml_path,))?;

        // let value: i32 = result.extract()?;
        // print!("{value}");
        Ok(())
    })
}