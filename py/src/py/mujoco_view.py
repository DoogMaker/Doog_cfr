import mujoco.viewer

def viewer(xml_path: str) -> None:
    mujoco.viewer.launch_from_path(xml_path)

if __name__ == "__main__":
    viewer("/home/scpv57/learning/example_unitree/unitree_mujoco/unitree_robots/a2/a2.xml")