import numpy as np
import pinocchio as pin
from numpy.linalg import norm, solve


def mjcf_model_init(model_path: str):
    model = pin.buildModelFromMJCF(model_path)
    data = model.createData()
    return model, data

def ik_allfoot(model, data, tar_frame_state, q_init=None, verbose=False):
    """对所有脚做 position-only 逆运动学求解。

    从q_init位配置出发，迭代求解使四只脚到达目标位置的 12 维关节角（弧度）。

    Args:
        model: Pinocchio 模型。
        data: Pinocchio data。
        tar_frame_state: 目标位置 [[x1, y1, z1], [x2, y2, z2], [x3, y3, z3], [x4, y4, z4]]
            （世界系，单位 m）。
        q_init:
        verbose: 是否打印收敛状态，默认 False。

    Returns:
        (q, err): q 为 12 维关节角（弧度）；err 为四脚最终位置误差 (12,)。
    """
    foot_names = ["lf_foot", "rf_foot", "lb_foot", "rb_foot"]
    FRAME_IDs = [model.getFrameId(n) for n in foot_names]

    target_pos = np.array(tar_frame_state).reshape(4, 3)

    oMdes_list = [pin.SE3(np.eye(3), p) for p in target_pos]

    q = pin.neutral(model) if q_init is None else q_init.copy()
    eps = 1e-4
    IT_MAX = 1000
    DT = 1e-1
    damp = 1e-4

    i = 0
    success = False

    while True:
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        errs, Js = [], []
        for FRAME_ID, oMdes in zip(FRAME_IDs, oMdes_list):
            iMd = data.oMf[FRAME_ID].actInv(oMdes)
            J = pin.computeFrameJacobian(model, data, q, FRAME_ID)
            J = -np.dot(pin.Jlog6(iMd.inverse()), J)
            J = J[:3, 6:]
            Js.append(J)
            errs.append(iMd.translation)

        err = np.concatenate(errs)
        if norm(err.reshape(4, 3), axis=1).max() < eps:
            success = True
            break
        if i >= IT_MAX:
            break

        J = np.vstack(Js)
        v = -J.T@ solve(J.dot(J.T) + damp * np.eye(12), err)
        dq = np.zeros(model.nv)
        dq[6:] = v*DT
        q = pin.integrate(model, q, dq)
        i += 1

    if verbose:
        if success:
            print("Convergence achieved!")
        else:
            print(
                "Warning: the iterative algorithm has not reached convergence "
                "to the desired precision"
            )

    return q, err

def straight_path(
    pos: np.ndarray,
    target_status: np.ndarray,
    max_vel: float = 0.05,
    max_acc: float = 0.10,
    dt: float = 1 / 60,
) -> np.ndarray:
    """直线轨迹，使用梯形速度规划。

    Args:
        pos: 起点，形状 (4, 3) 或长度 12。
        target_status: 终点，形状 (4, 3) 或长度 12。
        max_vel: 最大线速度，单位 m/s。
        max_acc: 最大加速度，单位 m/s^2。
        dt: 采样时间，单位 s。

    Returns:
        形状为 (N, 12) 的位置轨迹。
    """
    start = np.asarray(pos, dtype=float).reshape(-1)
    target = np.asarray(target_status, dtype=float).reshape(-1)

    if start.shape != target.shape:
        raise ValueError("pos 和 target_status 展平后长度必须相同")

    delta = target - start
    distance = float(np.linalg.norm(delta))

    if distance < 1e-12 or max_vel <= 0.0 or max_acc <= 0.0 or dt <= 0.0:
        return start.reshape(1, -1).copy()

    # 三角形速度曲线：达不到最大速度
    if distance <= max_vel * max_vel / max_acc:
        t_acc = np.sqrt(distance / max_acc)
        t_flat = 0.0
        v_peak = max_acc * t_acc
    else:
        # 梯形速度曲线：加速、匀速、减速
        t_acc = max_vel / max_acc
        t_flat = (distance - max_vel * max_vel / max_acc) / max_vel
        v_peak = max_vel

    total_time = 2.0 * t_acc + t_flat

    num_steps = max(1, int(np.ceil(total_time / dt)))
    times = np.arange(num_steps + 1, dtype=float) * dt
    times[-1] = total_time
    times = np.clip(times, 0.0, total_time)

    trajectory = np.empty((times.size, start.size), dtype=float)
    direction = delta / distance

    for i, t in enumerate(times):
        if t <= t_acc:
            s = 0.5 * max_acc * t * t
        elif t <= t_acc + t_flat:
            s = 0.5 * max_acc * t_acc * t_acc + v_peak * (t - t_acc)
        else:
            t_remain = max(0.0, total_time - t)
            s = distance - 0.5 * max_acc * t_remain * t_remain

        trajectory[i] = start + direction * min(s, distance)

    trajectory[0] = start
    trajectory[-1] = target
    return trajectory

def translate_q(q_mj: np.ndarray) -> np.ndarray:
    q_mj = np.asarray(q_mj).flatten()
    return np.concatenate([
        q_mj[0:3],
        q_mj[4:7],
        q_mj[3:4],
        q_mj[7:],
    ])

def get_now_status(model, data, q_pin: np.ndarray) -> np.ndarray:
    pin.forwardKinematics(model, data, q_pin)
    pin.updateFramePlacements(model, data)
    foot_names = ["lf_foot", "rf_foot", "lb_foot", "rb_foot"]
    return np.array([data.oMf[model.getFrameId(n)].translation for n in foot_names])

if __name__ == "__main__":
    import time

    from doog_cfr.mujoco_main_view import viewer_threading

    scene_path: str = "/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/scene.xml"
    robot_path: str = "/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/output.xml"
    model, data = mjcf_model_init("/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/output.xml")
    viewthreading = viewer_threading("viewer1", robot_path, scene_path)
    viewthreading.start()
    time.sleep(2)

    def change_center(
            viewthreading,
            s: int,
            val: float,
            model, data,
            steps: int = 300,
            dt: float = 0.02,
            q_target: np.ndarray | None = None) -> None:
        """
            s: 0-x, 1-y, 2-z
            val: 目标值
            steps: 步数
            dt: 步长
        """
        if q_target is None:
            q_pin = translate_q(viewthreading.q_mj)             # q_pin: 当前姿态+关节角度 pin格式
            q_seed = q_pin.copy()                               # 更新当前关节角度
            q_base = q_pin[s]
            for i in range(steps):
                dz = val / steps
                q_seed[s] = q_base + dz*i

                target_status = get_now_status(model, data, q_pin)  # 脚保持在当前世界位置
                q_cmd, _err = ik_allfoot(                            # 计算下一步的关节角度
                    model, data, target_status, q_seed
                )

                viewthreading.get_rads_queue.put(
                    q_cmd[-12:].reshape(4, 3)
                    )
                time.sleep(dt)
        else:
            q_pin = translate_q(viewthreading.q_mj)             # q_pin: 当前姿态+关节角度 pin格式
            q_seed = q_pin.copy()                               # 更新当前关节角度
            q_base = q_pin.copy()
            dz = (q_target - q_seed)/steps
            for i in range(steps):
                target_status = get_now_status(model, data, q_pin)
                q_seed = q_base + dz*i
                q_cmd, _err = ik_allfoot(                            # 计算下一步的关节角度
                    model, data, target_status, q_seed
                )
                viewthreading.get_rads_queue.put(
                    q_cmd[-12:].reshape(4, 3)
                    )
                time.sleep(dt)

        print(viewthreading.center)

    def change_rotation(
            viewthreading,
            s: int,
            val: float,
            model, data,
            steps: int = 300,
            dt: float = 0.02) -> None:
        """
            s: 0=x, 1=y, 2=z（世界坐标系旋转轴）
            val: 旋转角度，单位度
            steps: 步数
            dt: 步长
        """
        if s not in (0, 1, 2):
            raise ValueError("s 必须是 0、1 或 2，分别表示 x、y、z 轴")
        if steps <= 0:
            raise ValueError("steps 必须大于 0")

        q_start = translate_q(viewthreading.q_mj)
        foot_target = get_now_status(model, data, q_start)
        q_start_rot = q_start[3:7].copy()
        angle = np.deg2rad(val)

        def multiply_quaternions_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
            x1, y1, z1, w1 = q1
            x2, y2, z2, w2 = q2
            return np.array([
                w1*x2 + x1*w2 + y1*z2 - z1*y2,
                w1*y2 - x1*z2 + y1*w2 + z1*x2,
                w1*z2 + x1*y2 - y1*x2 + z1*w2,
                w1*w2 - x1*x2 - y1*y2 - z1*z2,
            ])

        for i in range(steps + 1):
            alpha = i / steps
            half_angle = angle * alpha / 2.0
            delta_q = np.zeros(4)
            delta_q[s] = np.sin(half_angle)
            delta_q[3] = np.cos(half_angle)

            q_seed = q_start.copy()
            q_seed[3:7] = multiply_quaternions_xyzw(delta_q, q_start_rot)
            q_seed[3:7] /= np.linalg.norm(q_seed[3:7])

            q_cmd, _err = ik_allfoot(
                model, data, foot_target, q_init=q_seed
            )
            viewthreading.get_rads_queue.put(
                q_cmd[-12:].reshape(4, 3)
            )
            time.sleep(dt)

        print("Finished Rotation........")
        print(viewthreading.center)

    def change_foot_state(
            viewthreading,
            foot: int,
            s: int,
            val: float,
            model, data,
            steps: int = 300,
            dt: float = 0.02,
            q_zero: np.ndarray | None = None) -> None:
        """
            foot: 0=LF, 1=RF, 2=LB, 3=RB
            s: x=0, y=1, z=2
        """
        if q_zero is None:
            q_pin = translate_q(viewthreading.q_mj)                 # q_pin: 当前姿态+关节角度 pin格式
            q_seed = q_pin.copy()
            pos = get_now_status(model, data, q_pin)            # pos: 四足的坐标(世界坐标系)
            target_pos = pos.copy()
            target_pos[foot, s] += val
            base_pos = pos
            for i in range(steps):
                mid_status = (target_pos - pos)/steps*(i+1) + base_pos
                q_cmd, _err = ik_allfoot(model, data, mid_status, q_seed)

                viewthreading.get_rads_queue.put(
                    q_cmd[-12:].reshape(4, 3)
                )
                time.sleep(dt)

        else:
            q_pin = q_zero.copy()
            q_seed = q_pin.copy()
            pos_0 = get_now_status(model, data, q_pin)            # pos: 四足的坐标(世界坐标系)
            q_now = translate_q(viewthreading.q_mj.copy())
            pos = get_now_status(model, data, q_now.copy())
            target_pos = pos_0.copy()
            target_pos[foot, s] += val
            base_pos = pos.copy()
            for i in range(steps):
                mid_status = (target_pos - pos)/steps*(i+1) + base_pos
                q_seed[:7] = (q_pin[:7] - q_now[:7])/steps*(i+1) + q_now[:7]
                q_cmd, _err = ik_allfoot(model, data, mid_status, q_seed)

                viewthreading.get_rads_queue.put(
                    q_cmd[-12:].reshape(4, 3)
                )
                time.sleep(dt)
        print(viewthreading.center)

    try:
        dt = 0.04
        steps1 = 250
        steps2 = 125
        q_pin_zero = translate_q(viewthreading.q_mj.copy())
        print(q_pin_zero)
        change_center(viewthreading, 2, 0.2, model, data, steps1, dt)
        change_center(viewthreading, 0, -44.78/1000, model, data, steps1, dt)
        q_pin_zero = translate_q(viewthreading.q_mj.copy())
        print(q_pin_zero)

        # 抬左前腿
        change_center(viewthreading, 0, -0.05, model, data, steps1, dt)
        change_center(viewthreading, 1, -0.05, model, data, steps1, dt)
        change_foot_state(viewthreading, 0, 2, 0.1, model, data, steps1, dt)
        # 左前腿往前移
        change_foot_state(viewthreading, 0, 0, 0.1, model, data, steps1, dt)
        # 左前腿往下移
        change_foot_state(viewthreading, 0, 0, 0.1, model, data, steps1, dt, q_zero=q_pin_zero)
        q_pin_zero = translate_q(viewthreading.q_mj.copy())

#         # 抬右后腿
#         change_center(viewthreading, 0, 0.05, model, data, steps1, dt)
#         change_center(viewthreading, 1, 0.05, model, data, steps1, dt)
#         change_foot_state(viewthreading, 3, 2, 0.1, model, data, steps1, dt)
#         # 右后腿往前移
#         change_foot_state(viewthreading, 3, 0, 0.1, model, data, steps1, dt)
#         # 右后腿往下移
#         change_foot_state(viewthreading, 3, 0, 0.1, model, data, steps1, dt, q_zero=q_pin_zero)
#         q_pin_zero = translate_q(viewthreading.q_mj.copy())
#
#         # 重心前移
#         change_center(viewthreading, 0, 0.1, model, data, steps1, dt)
#
#         # 抬右前腿
#         change_center(viewthreading, 1, 0.05, model, data, steps1, dt)
#         change_center(viewthreading, 0, -0.05, model, data, steps1, dt)
#         change_foot_state(viewthreading, 1, 2, 0.1, model, data, steps1, dt)
#         # 右前腿往前移
#         change_foot_state(viewthreading, 1, 0, 0.1, model, data, steps1, dt)
#         # 右前腿往下移
#         change_foot_state(viewthreading, 1, 0, 0.1, model, data, steps1, dt, q_zero=q_pin_zero)
#         q_pin_zero = translate_q(viewthreading.q_mj.copy())
#
#         # 抬左后腿
#         change_center(viewthreading, 1, -0.05, model, data, steps1, dt)
#         change_center(viewthreading, 0, 0.05, model, data, steps1, dt)
#         change_foot_state(viewthreading, 2, 2, 0.1, model, data, steps1, dt)
#         # 左后腿往前移
#         change_foot_state(viewthreading, 2, 0, 0.1, model, data, steps1, dt)
#         # 左后腿往下移
#         change_foot_state(viewthreading, 2, 0, 0.1, model, data, steps1, dt, q_zero=q_pin_zero)
#         q_pin_zero = translate_q(viewthreading.q_mj.copy())


        time.sleep(5)
        viewthreading.run_flag = False
        viewthreading.join()

    except Exception as e:  # noqa: BLE001
        print(f"Main Exception: {e}")

    finally:
        viewthreading.run_flag = False
        viewthreading.join()
