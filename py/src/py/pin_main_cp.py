import pinocchio as pin
import numpy as np
from numpy.linalg import norm
from numpy.linalg import solve

def mjcf_model_init(model_path: str):
    model = pin.buildModelFromMJCF(model_path)
    data = model.createData()
    return model, data

def ik_allfoot(model, data, tar_frame_state, q_init=None, verbose=False):
    """对所有脚做 position-only 逆运动学求解。

    从零位配置出发，迭代求解使四只脚到达目标位置的 12 维关节角（弧度）。

    Args:
        model: Pinocchio 模型。
        data: Pinocchio data。
        tar_frame_state: 目标位置 [[x1, y1, z1], [x2, y2, z2], [x3, y3, z3], [x4, y4, z4]]
            （世界系，单位 m）。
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
    from py.mujoco_main_view import viewer_threading
    import time

    scene_path: str = "/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/scene.xml"
    robot_path: str = "/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/output.xml"

    model, data = mjcf_model_init("/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/output.xml")

    target_status: np.ndarray = np.array([
        [ 2.35050932e-01,  2.13643812e-01,  6.31983119e-03 - 0.05],
        [ 2.33214587e-01, -2.13996315e-01, -4.30613851e-05 - 0.05],
        [-3.67849595e-01,  2.13318636e-01, -7.01469738e-05 - 0.05],
        [-3.67897632e-01, -2.13053824e-01, -5.19711446e-05 - 0.05],
    ])

    viewthreading = viewer_threading("viewer1", robot_path, scene_path)
    viewthreading.start()
    time.sleep(5)

    try:
        q_pin = translate_q(viewthreading.q_mj)
        pos = get_now_status(model, data, q_pin)

        dt = 0.02
        time_rads = straight_path(
            pos,
            target_status,
            max_vel=0.05,
            max_acc=0.10,
            dt=dt,
        )

        for i in range(time_rads.shape[0]):
            q_now = translate_q(viewthreading.q_mj)
            q_now[-12:] = q_pin[-12:]

            q_pin, err = ik_allfoot(
                model,
                data,
                time_rads[i],
                q_init=q_now
            )

            viewthreading.get_rads_queue.put(
                q_pin[-12:].reshape(4, 3)
            )
            time.sleep(dt)

        while 1:
            time.sleep(1)


    except Exception as e:
        print(f"Main Exception: {e}")

    finally:
        viewthreading.run_flag = False
        viewthreading.join()

