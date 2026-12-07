import time

import numpy as np
import pinocchio as pin
from numpy.linalg import norm, solve
from numpy.typing import NDArray


def mjcf_model_init(model_path: str) -> tuple[pin.Model, pin.Data]:
    """
    Init mjcf model and data
    Input:
        model_path: str
    Return:
        model: pinocchio model
        data: pinocchio data
    """
    model = pin.buildModelFromMJCF(model_path)
    data = model.createData()
    return model, data

def ik_position(
        model: pin.Model,
        data: pin.Data,
        tar_frame_state: np.ndarray,
        q_pin: np.ndarray | None =None) -> tuple[np.ndarray, np.ndarray]:
    """
    IK solver
    Input:
        model: pinocchio model
        data: pinocchio data
        tar_frame_state: target frame state(12,)
        q_pin: pin's q(19,)

    Returns:
        rads: np.ndarray(12,)
        err: np.ndarray(12,)
    """
    foot_names = ["lf_foot", "rf_foot", "lb_foot", "rb_foot"]
    FRAME_IDs = [model.getFrameId(n) for n in foot_names]

    target_pos = np.array(tar_frame_state).reshape(4, 3)

    oMdes_list = [pin.SE3(np.eye(3), p) for p in target_pos]

    rads = pin.neutral(model) if q_pin is None else q_pin.copy()
    eps = 1e-4
    IT_MAX = 1000
    DT = 1e-1
    damp = 1e-4
    i = 0

    while True:
        pin.forwardKinematics(model, data, rads)
        pin.updateFramePlacements(model, data)
        errs: list[NDArray[np.float64]] = []
        Js: list[NDArray[np.float64]] = []
        for FRAME_ID, oMdes in zip(FRAME_IDs, oMdes_list):
            iMd = data.oMf[FRAME_ID].actInv(oMdes)
            j = pin.computeFrameJacobian(model, data, rads, FRAME_ID)
            j = -np.dot(pin.Jlog6(iMd.inverse()), j)
            j = j[:3, 6:]

            Js.append(j)
            errs.append(iMd.translation)

        err = np.concatenate(errs)
        if norm(err.reshape(4, 3), axis=1).max() < eps:
            break
        if i >= IT_MAX:
            break

        j = np.vstack(Js)
        v: NDArray[np.float64] = -j.T@ solve(j.dot(j.T) + damp * np.eye(12), err) # type: ignore
        dq = np.zeros(model.nv)
        dq[6:] = v*DT
        rads = pin.integrate(model, rads, dq)
        i += 1
    return rads, err

def translate_q(q_mj: np.ndarray) -> np.ndarray:
    """
    Translate q_mj -> q_pin
    Input:
        q_mj: np.ndarray(19,)
    Return:
        q_pin: np.ndarray(19,)
    """
    q_mj = np.asarray(q_mj).flatten()
    return np.concatenate([
        q_mj[0:3],
        q_mj[4:7],
        q_mj[3:4],
        q_mj[7:],
    ])

def get_now_status(
        model: pin.Model,
        data: pin.Data,
        q_pin: np.ndarray) -> np.ndarray:
    """
    Forward kinematics give the end-effector position
    Input:
        model: pinocchio model
        data: pinocchio data
        q_pin: pin's np.array(19,)
    Return:
        foot_pos: np.ndarray(4, 3)
    """
    pin.forwardKinematics(model, data, q_pin)
    pin.updateFramePlacements(model, data)
    foot_names = ["lf_foot", "rf_foot", "lb_foot", "rb_foot"]
    return np.array([data.oMf[model.getFrameId(n)].translation for n in foot_names])

def multiply_quaternions_xyzw(
    q1: np.ndarray,
    q2: np.ndarray) -> np.ndarray:
    """
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ])

def change_status(
        model: pin.Model,
        data: pin.Data,
        q_now: np.ndarray,
        q_stable: np.ndarray | None,
        foot_id: int,
        axis: int,
        distance: float,
        steps: int=100,
        run_time: float=5.0) -> None:
    """
    Change foot's position and body position
    Input:
        model: pinocchio model
        data: pinocchio data
        q_now: pin's np.array(19,)
        q_stable: pin's np.array(19,) | None
        axis: int 0-2
            [X: 0 Y: 1 Z: 2]
        foot_id: int, 0-3
            [LF: 0 RF: 1
            LB: 2 RB: 3]
        distance: float, distance to move(meter)
        steps: int, steps to move
        run_time: float, run_time to move(second)
    Return:
        None
    """
    dt = run_time / steps

    q_real = q_now.copy()
    # 实际的q
    q_seed = q_now.copy()
    # 中间点q初始化
    if q_stable is not None:
        q_target = q_stable.copy()
    else:
        q_target = q_now.copy()
    # 目标点起点q


    pos_real = get_now_status(model, data, q_real)
    # 实际的pos
    pos_target = get_now_status(model, data, q_target)
    # 目标终点pos初始化
    pos_target[foot_id, axis] += distance
    # 目标终点pos

    for i in range(steps):
        q_seed[:7] = (q_target[:7] - q_real[:7])/steps*(i+1) + q_real[:7]
        pos_seed = (pos_target - pos_real)/steps*(i+1) + pos_real
        q_cmd, _ = ik_position(model, data, pos_seed, q_seed)
        time.sleep(dt)

    pass  # 添加角度发送给bus的功能

def move_center(
        model: pin.Model,
        data: pin.Data,
        q_now: np.ndarray,
        q_stable: np.ndarray | None,
        axis: int,
        distance: float,
        steps: int=100,
        run_time: float=5.0) -> None:
    """
    model: pinocchio model
    data: pinocchio data
    q_now: pin's np.ndarray(19,)
    q_stable: pin's np.ndarray(19,) | None
    axis: int 0-2
        [X: 0 Y: 1 Z: 2]
    distance: float, distance to move(meter)
    steps: int steps to move
    run_time: float run_time to move(second)
    """
    dt = run_time / steps
    q_real = q_now.copy()
    if q_stable is None:
        q_target = q_now.copy()
    else:
        q_target = q_stable.copy()
        # 目标q初始化

    foot_pos = get_now_status(model, data, q_real).flatten()

    q_target[axis] += distance
    for i in range(steps):
        q_seed = (q_target - q_real)/steps*(i+1) + q_real
        q_cmd, _ = ik_position(model, data, foot_pos, q_seed)

        # 添加发送角度功能
        time.sleep(dt)

def roation_center(
        model: pin.Model,
        data: pin.Data,
        q_now: np.ndarray,
        q_target: np.ndarray | None,
        axis: int,
        degree: float,
        steps: int=100,
        run_time: float=5.0) -> None:
    """
    model: pinocchio model
    data: pinocchio data
    q_now: pin's np.ndarray(19,)
    q_target: pin's np.ndarray(19,) | None
    axis: int 0-2
        [X: 0 Y: 1 Z: 2]
    degree: float, degree to rotate(degree)
    steps: int steps to rotate
    run_time: float run_time to rotate(second)
    """
    dt = run_time / steps
    q_real = q_now.copy()
    q_seed = q_now.copy()
    if q_target is None:
        q_target = q_now.copy()
    else:
        q_target = q_target.copy()

    foot_pos = get_now_status(model, data, q_real).flatten()

    q_rot_start = q_real[3:7].copy()
    angle = np.deg2rad(degree)

    for i in range(steps):
        half_angle = angle/steps*(i+1)/2.0
        delta_q = np.zeros(4)
        delta_q[axis] = np.sin(half_angle)
        delta_q[3] = np.cos(half_angle)

        q_seed[3:7] = multiply_quaternions_xyzw(delta_q, q_rot_start)
        q_seed[3:7] /= np.linalg.norm(q_seed[3:7])

        q_cmd, _ = ik_position(model, data, foot_pos, q_seed)
        # 发送角度
        time.sleep(dt)
