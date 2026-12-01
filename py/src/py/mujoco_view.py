import mujoco.viewer
import mujoco

def viewer(robot_path: str, scene_path: str = "") -> None:
    if scene_path == "":
        mujoco.viewer.launch_from_path(robot_path)
    else:
        scene = mujoco.MjSpec.from_file(scene_path)
        robot = mujoco.MjSpec.from_file(robot_path)
        scene.copy_during_attach = True
        mount=scene.worldbody.add_site(name="robot_mount", pos=[0, 0, 1])
        scene.attach(robot, site=mount, prefix="robot", suffix="")
        model = scene.compile()
        data=mujoco.MjData(model)
        mujoco.viewer.launch(model, data)

if __name__ == "__main__":
    scene_path: str = "/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/scene.xml"
    robot_path: str = "/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/output.xml"
    viewer(robot_path, scene_path)