import mujoco.viewer
import mujoco
import numpy as np

def viewer(rads: np.ndarray, robot_path: str, scene_path: str = "") -> None:
    """
    rads:
        [lf0 lf1 lf2 rf0 rf1 rf2 lh0 lh1 lh2 rh0 rh1 rh2]
        [
        -0.524 - 0.524, -0.031 - 1.324, -1.396 - 0.0,
        -0.524 - 0.524, -1.324 - 0.031, 0.0    - 1.396,
        -0.524 - 0.524, -0.031 - 1.324, -1.396 - 0.0,
        -0.524 - 0.524, -1.324 - 0.031, 0.0    - 1.396]
    """
    if scene_path == "":
        mujoco.viewer.launch_from_path(robot_path)
    else:
        scene = mujoco.MjSpec.from_file(scene_path)
        robot = mujoco.MjSpec.from_file(robot_path)
        scene.copy_during_attach = True
        mount=scene.worldbody.add_site(name="robot_mount", pos=[0, 0, 0.05])
        scene.attach(robot, site=mount, prefix="robot", suffix="")
        model = scene.compile()
        data=mujoco.MjData(model)

        for i in range (1, 4, 2):
            for j in range (1, 3):
                rads[i, j] = -rads[i, j]

        real_rads = rads.flatten().tolist()

        for i in range(0, 12, 1):
            data.ctrl[i] = real_rads[i]

        mujoco.viewer.launch(model, data)

if __name__ == "__main__":
    scene_path: str = "/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/scene.xml"
    robot_path: str = "/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/output.xml"
    rads = np.array([
        [0.0, 1.0, -0.5],
        [0.0, 1.0, -0.5],
        [0.0, 1.0, -0.5],
        [0.0, 1.0, -0.5],
        ])
    viewer(rads, robot_path, scene_path)