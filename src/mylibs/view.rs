use mujoco_rs::{self, viewer::MjViewer, wrappers::MjModel};

pub fn view(path: &str) {
    let model: MjModel = MjModel::from_xml(path)
    .expect("failed to load model");

    let mut data: mujoco_rs::prelude::MjData<&MjModel> = mujoco_rs::prelude::MjData::new(&model);

    let mut viewer: MjViewer = MjViewer::launch_passive(&model, 0)
    .expect("failed to launch viewer");

    while viewer.running() {
        data.step();
        viewer.sync_data(&mut data);
        viewer.render().unwrap();
    }
}