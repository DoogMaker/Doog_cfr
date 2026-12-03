import mujoco
import mujoco.viewer
import numpy as np
import threading
import time
import queue

class viewer_threading(threading.Thread):
    def __init__(self, name: str, robot_path: str, scene_path: str, delay: float = 1/60):
        """
        rads:
            [lf0 lf1 lf2 rf0 rf1 rf2 lh0 lh1 lh2 rh0 rh1 rh2]
            [
            -0.524 - 0.524, -0.031 - 1.324, -1.396 - 0.0,
            -0.524 - 0.524, -1.324 - 0.031, 0.0    - 1.396,
            -0.524 - 0.524, -0.031 - 1.324, -1.396 - 0.0,
            -0.524 - 0.524, -1.324 - 0.031, 0.0    - 1.396
            ]
        """
        threading.Thread.__init__(self)
        self.name = name
        self.delay = delay
        self.run_flag: bool = False
        self.get_rads_queue: queue.Queue[np.ndarray] = queue.Queue()
        self.q_mj: np.ndarray = np.zeros((1, 12))

        self.robot_path = robot_path
        self.scene_path = scene_path
        self.foot_frame = np.zeros((4, 3))
        self.center: np.ndarray = np.zeros(3)

    def run(self):
        print("Starting Viewing")
        self.viewer(self.robot_path, self.scene_path)
        print("Exiting Viewing")

    def reflect_rad(self, rads: np.ndarray) -> list[float]:
        for i in range (1, 4, 2):
            for j in range (1, 3):
                rads[i, j] = -rads[i, j]

        return rads.flatten().tolist()

    def _get_foot_frame(self, model, data):
        foot_id=["dooglf_foot", "doogrf_foot", "dooglb_foot", "doogrb_foot"]
        site_id = [ mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name) for name in foot_id ]
        # print(site_id)
        return data.site_xpos[site_id]
    
    def viewer(self, robot_path: str, scene_path: str) -> None:
        scene = mujoco.MjSpec.from_file(scene_path)
        robot = mujoco.MjSpec.from_file(robot_path)
        scene.copy_during_attach = True
        mount=scene.worldbody.add_site(name="robot_mount", pos=[0, 0, 0.05])
        scene.attach(robot, site=mount, prefix="doog", suffix="")
        model = scene.compile()
        data=mujoco.MjData(model)
        viewer = mujoco.viewer.launch_passive(model, data)

        try:
            self.run_flag = True
            real_rads: list[float] = [
                0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                0.0, 0.0, 0.0
            ]
            now_rads: np.ndarray = np.zeros((4, 3))
            root_body_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, "doogtrunk_bash"
            )

            while self.run_flag:
                while True:
                    try:
                        now_rads = self.get_rads_queue.get_nowait()
                    except queue.Empty:
                        break

                real_rads = now_rads.copy().flatten().tolist()
                data.ctrl[:] = real_rads

                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(self.delay)

                self.q_mj = data.qpos.copy()
                self.foot_frame = self._get_foot_frame(model, data)
                self.center = data.subtree_com[root_body_id].copy()

        except Exception as e:
            print(f"Viewer Exception: {e}")
        finally:
            self.run_flag = False
            viewer.close()

if __name__ == "__main__":
    scene_path: str = "/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/scene.xml"
    robot_path: str = "/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/output.xml"

    my_threading = viewer_threading("viewer1", robot_path, scene_path)
    my_threading.start()

    target_rads = np.array([
    [0.0, 1.0, -1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, 1.0],
    ])

    try:
        for i in range(50):
            middle_rad = target_rads / 50 * (i + 1)
            my_threading.get_rads_queue.put(middle_rad.copy())
            time.sleep(0.1)

        print(my_threading.q_mj)
        print(my_threading.foot_frame)

        my_threading.run_flag = False
        
    except Exception as e:
        print(f"Main Exception: {e}")
    