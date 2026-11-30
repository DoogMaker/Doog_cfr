use Doog_cfr::mylibs::view::view;


fn main() {
    let robot_path="cpp/mujoco/model/humanoid/humanoid.xml";
    let arm_path = "robot/agilex_piper_mujoco/models/agilex_piper/piper";
    view(arm_path);
}