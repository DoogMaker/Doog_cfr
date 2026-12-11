import time

import doog_can as dc
import numpy as np
import pinocchio as pin
from numpy.linalg import norm, solve
from numpy.typing import NDArray

def calculate_phi(psi: float) -> float:
    """
    输入电机角度，计算关节角度。

    Parameters:
        psi: 电机相对零点角度 (rad)

    Returns:
        关节相对零点角度 (rad)
    """
    L1 = 25.0
    L2 = 205.0
    L3 = 20.0
    L4 = 220.0
    THETA0 = np.deg2rad(4.4128)
    PHI0 = np.deg2rad(62.2309)
    theta = THETA0 + psi
    L = np.sqrt(
        L4**2 + L1**2 - 2 * L1 * L4 * np.cos(theta)
    )
    gamma = np.arctan2(
        L1 * np.sin(theta),
        L1 * np.cos(theta) - L4
    )
    cos_delta = (L**2 + L3**2 - L2**2) / (2 * L3 * L)
    if not -1.0 <= cos_delta <= 1.0:
        raise ValueError("主动杆角度超出机构可动范围")
    delta = np.arccos(cos_delta)
    phi = gamma - delta
    return phi - PHI0

def calculate_psi(phi: float) -> float:
    """
    输入从动杆角度，计算主动杆角度。

    Parameters:
        phi: 从动杆相对零点角度 (rad)

    Returns:
        主动杆相对零点角度 (rad)
    """
    L1 = 25.0
    L2 = 205.0
    L3 = 20.0
    L4 = 220.0
    limit_rad = 80*3.14/180
    THETA0 = np.deg2rad(4.4128)
    PHI0 = np.deg2rad(62.5)
    left_flag = True
    if phi < 0:
        phi = -phi
        left_flag = False
    phi_abs = PHI0 + phi
    bx = L4 + L3 * np.cos(phi_abs)
    by = L3 * np.sin(phi_abs)
    r = np.hypot(bx, by)
    x = (L1**2 - L2**2 + r**2) / (2 * r)
    h2 = L1**2 - x**2
    if h2 < -1e-9:
        print("从动杆角度超出机构可动范围")
        if not left_flag:
            phi = -phi
        return phi
    h = np.sqrt(max(0.0, h2))
    ex = bx / r
    ey = by / r
    ax = x * ex - h * ey
    ay = x * ey + h * ex
    theta = np.arctan2(ay, ax)
    output = theta - THETA0
    if limit_rad - abs(output) < 1e-9:
       print(f"超限{output*180/3.14}")
       if not left_flag:
           phi = -phi
       return phi
    if not left_flag:
        output = -output
    return output


def fault_check(motor: dc.Motor) -> None:
    fault_code = motor.check_motors()
    if fault_code is not None:
        print(f"fault_code: {fault_code.fault_code}")

def send_motors_rads(
        rads: np.ndarray,
        motors: list[dc.Motor]) -> None:
    """
    send rads to robot
    Input:
        rads: np.ndarray (1,n)
        motors: list[dc.Motor] [n]
    Return:
        None
    """
    with open("rads.txt", "a") as f:
        np.savetxt(f, rads)
    for i in range(rads.shape[1]):
        j = 11 - i
        if j in [2, 5, 8, 11]:
            motors[j].send_target_state_cmd(calculate_psi(-rads[0][j]))
        else:
            motors[j].send_target_state_cmd(rads[0][j])
        time.sleep(0.005)


def get_rads(motors: list[dc.Motor]) -> np.ndarray:
    """
    Get motor's rads
    Input:
        motors: list[dc.Motor] [n]
    Return:
        rads: np.ndarray((1,n))
    """
    rad = np.zeros((1, len(motors)))
    for i in range(len(motors)):
        result = motors[i].get_rad()
        if result is not None:
            rad, _ = result
            rads[0][i] = rad
    return rads

def write_rad_and_current(motors: list[dc.Motor]) -> None:
    """
    """
    rads = np.zeros((1, len(motors)))
    currents = np.zeros((1, len(motors)))
    for i, motor in enumerate(motors):
        result = motor.get_rad(timeout=0.1)
        if result is not None:
            rad, current = result
            rads[0,i] = rad
            currents[0, i] = current

    with open("rads_and_currents.txt", "a") as f:
        np.savetxt(f, np.vstack([rads, currents]), fmt="%.6f")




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
    Multiply_quaternions
    Input:
        q1: np.ndarray
        q2: np,ndarray
    Rerurn:
        np.array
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
        motors: list[dc.Motor],
        steps: int=100,
        run_time: float=5.0) -> np.ndarray:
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
        send_motors_rads(q_cmd[-12:].reshape(1,12), motors)  # pyright: ignore[reportPossiblyUnboundVariable]
        time.sleep(dt)
    return q_cmd  # pyright: ignore[reportPossiblyUnboundVariable]


def move_center(
        model: pin.Model,
        data: pin.Data,
        q_now: np.ndarray,
        q_stable: np.ndarray | None,
        axis: int,
        distance: float,
        motors: list[dc.Motor],
        steps: int=100,
        run_time: float=5.0) -> np.ndarray:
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
    q_seed = q_real.copy()
    q_cmd = q_real.copy()
    q_target[axis] += distance
    for i in range(steps):
        q_seed[:7] = (q_target[:7] - q_real[:7])/steps*(i+1) + q_real[:7]
        q_seed[7:] = q_cmd[7:]
        q_cmd, err = ik_position(model, data, foot_pos, q_seed)

        if np.linalg.norm(err) > 1e-3:
            print(f"step {i}: IK 未收敛 err={np.linalg.norm(err):.4f}")
        if np.abs(q_cmd[-12:]).max() > 1.396:
            print(f"step {i}: joint 超限 {np.abs(q_cmd[-12:]).max():.3f}")
        send_motors_rads(q_cmd[-12:].reshape(1,12), motors)
        write_rad_and_current(motors)
        if i%10 == 0:
            for motor in motors:
                fault_check(motor)
        time.sleep(dt)
    return q_cmd


def roation_center(
        model: pin.Model,
        data: pin.Data,
        q_now: np.ndarray,
        q_target: np.ndarray | None,
        axis: int,
        degree: float,
        motors: list[dc.Motor],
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
        send_motors_rads(q_cmd[-12:].reshape(1,12), motors)  # pyright: ignore[reportPossiblyUnboundVariable]
        time.sleep(dt)

def print_motor(
    motor: dc.Motor,
    code: dc.StatusReport | dc.FaultReport | dc.ParameterResponse | None) -> None:

    if isinstance(code, dc.StatusReport):
        print(f"ID: {motor.node_id} rad: {code.now_rad} current: {code.current} mode: {code.mode.name} speed: {code.speed} status: {code.status.name}")
    elif isinstance(code, dc.FaultReport):
        print(f"ID: {motor.node_id}\ncode: {code.fault_code.name if hasattr(code.fault_code, 'name') else code.fault_code}\nin_back_off: {code.in_backoff}\nvalid: {code.valid_status}\nmask: {code.mask.name}\nSTATUS1: {code.STATUS1.name}\nSTATUS2: {code.STATUS2.name}") # type: ignore
    elif isinstance(code, dc.ParameterResponse):
        print(f"ID: {motor.node_id}\nopcode: {code.opcode}\nerror: {code.error_code}\nparam: {code.param_id}\nvalue: {code.value}")
    else:
        print("msg not received.........")

if __name__ == "__main__":
    import time

    bus1 = dc.can_init("can0")
    send1 = dc.Transmit_Threading(bus1)
    recv1 = dc.Receive_Threading(bus1)
    send1.my_start()
    recv1.my_start()

    bus2 = dc.can_init("can1")
    send2 = dc.Transmit_Threading(bus2)
    recv2 = dc.Receive_Threading(bus2)
    send2.my_start()
    recv2.my_start()
    print("简单初始化成功")

    try:
        motors: list[dc.Motor] = []
        for i in range(1,7,1):
            motor = dc.Motor(send1.messages, recv1.msg_dict, recv1.fault_msg_dict, i, recv1.param_resp_dict)
            motors.append(motor)
        ka1 = dc.KeepAlive(1, 6, send1)
        ka1.start()


        for i in range(7,13,1):
            motor = dc.Motor(send2.messages, recv2.msg_dict, recv2.fault_msg_dict, i, recv2.param_resp_dict)
            motors.append(motor)
        ka2 = dc.KeepAlive(7, 12, send2)
        ka2.start()

        for i in range(12):
            motors[i].send_switch_mode_cmd(dc.SwitchMode.CLOSED_POSITION)
        time.sleep(0.5)

        print("挂载电机成功")

        q_lie_zero: np.ndarray = np.array([
         -4.81178051e-05, -1.21556107e-07,  3.27352870e-02,
          6.79088465e-07, -1.71446766e-05, -1.36214459e-07,  1.00000000e+00,
          5.0e-05,  8.9e-05,  5.8e-04,
         -5.0e-05, -8.9e-05, -5.8e-04,
         -5.0e-05,  1.3e-04,  5.8e-04,
          5.0e-05, -1.3e-04, -5.8e-04
        ])

        q_stend_zero: np.ndarray = np.array([
          -4.58934163e-02, -1.85077733e-04,  1.79110292e-01,
           5.03014648e-04,  1.52949063e-04,  3.14108401e-04,  9.99999812e-01,
           7.0e-03,  0.9,  0.6,
          -7.0e-03, -0.9, -0.6,
          -7.0e-03,  0.9,  0.6,
           7.0e-03, -0.9-0.03, -0.6-0.03,
        ])

        # q_lie_joints_deg   = np.array([
        #      0.002,  0.005,  0.032,
        #     -0.003, -0.005, -0.033,
        #     -0.003,  0.008,  0.034,
        #      0.003, -0.008, -0.035])
        #
        # q_stend_joints_deg = np.array([
        #     -0.460, 62.521, -50.125,
        #      0.412, -61.225, 50.428,
        #      0.332, 61.258, -50.598,
        #     -0.379, -61.242, 50.503])

        q_now: np.ndarray = q_lie_zero
        model, data= mjcf_model_init("/home/cat/Doog_cfr/robot/DOOG-1.SLDASM/output.xml")
        print("初始化完全成功")
        # 初始化所有

        # 起身1
        print("正在起身1...")
        q_now = move_center(
           model=model,
           data=data,
           q_now=q_lie_zero,
           q_stable=q_stend_zero,
           axis=0,
           distance=0.00,
           motors=motors,
           steps=50,
           run_time=3.0)
        print("正在起身....")

        print("休眠5s")
        time.sleep(1)

        for i in range(12):
            msg = motors[i].recv_fault(timeout=0.5)
            if msg is not None:
                print_motor(motors[i],msg)
            else:
                print(f"id: {i+1} is none err")
#
#         # 调节重心后移
#         move_center(
#            model=model,
#            data=data,
#            q_now=q_now,
#            q_stable=None,
#            axis=0,
#            distance=-44.78/1000,
#            motors=motors,
#            steps=100,
#            run_time=5.0)
#
#         q_now[0] += -44.78/1000
#
#         # 调节后移
#         move_center(
#            model=model,
#            data=data,
#            q_now=q_now,
#            q_stable=None,
#            axis=0,
#            distance=-0.05,
#            motors=motors,
#            steps=100,
#            run_time=2.5)
#
#         q_now[0] += -0.05
#
#         # 调节右移
#         move_center(
#            model=model,
#            data=data,
#            q_now=q_now,
#            q_stable=None,
#            axis=1,
#            distance=-0.05,
#            motors=motors,
#            steps=100,
#            run_time=2.5)
#
#         q_now[0] += -0.05
#
#         # 抬腿
#         rads = change_status(
#             model=model,
#             data=data,
#             q_now=q_now,
#             q_stable=None,
#             foot_id=0,
#             axis=2,
#             distance=0.1,
#             motors=motors,
#             steps=100,
#             run_time=5,
#         )
#
#         q_now[-12:] = rads.reshape(1,12)
#
#         # 前移
#         rads = change_status(
#             model=model,
#             data=data,
#             q_now=q_now,
#             q_stable=None,
#             foot_id=0,
#             axis=0,
#             distance=0.1,
#             motors=motors,
#             steps=100,
#             run_time=5,
#         )
#
#         q_now[-12:] = rads.reshape(1,12)
#
#
#         # 放下
#         change_status(
#             model=model,
#             data=data,
#             q_now=q_now,
#             q_stable=q_stend_zero,
#             foot_id=0,
#             axis=0,
#             distance=0.1,
#             motors=motors,
#             steps=100,
#             run_time=5,
#         )
#
#         q_now[-12:] = rads.reshape(1,12)

        # 趴下
        print("正在趴下....")
        q_now = move_center(
            model=model,
            data=data,
            q_now=q_now,
            q_stable=q_lie_zero,
            axis=0,
            distance=-0.0,
            motors=motors,
            steps=50,
            run_time=3.0)

        for i in range(12):
            print_motor(motors[i],motors[i].recv_status(timeout=1.0))

        print("关闭线程...")
        ka1.stop()
        ka2.stop()
        send1.my_stop()
        send2.my_stop()
        bus1.shutdown()
        bus2.shutdown()

    except Exception as e:  # noqa: BLE001
        print(f"Main Expection: {e}")

    finally:
        ka1.stop()
        ka2.stop()
        send1.my_stop()
        send2.my_stop()
        bus1.shutdown()
        bus2.shutdown()
