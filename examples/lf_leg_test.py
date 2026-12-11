import time

import doog_can as dc
import numpy as np
import pinocchio as pin
from numpy.linalg import norm, solve
from numpy.typing import NDArray

from doog_cfr.pin_controller_test import (
    get_rads,
    ik_position,
    mjcf_model_init,
    send_motors_rads,
    translate_q,
    get_now_status,
    multiply_quaternions_xyzw,
    change_status,
    move_center,
    roation_center,
    print_motor)

if __name__ == "__main__":
    import time

    bus1 = dc.can_init("can0")
    send1 = dc.Transmit_Threading(bus1)
    recv1 = dc.Receive_Threading(bus1)
    send1.my_start()
    recv1.my_start()
    print("简单初始化成功")

    try:
        motors: list[dc.Motor] = []
        for i in range(1,4,1):
            motor = dc.Motor(send1.messages, recv1.msg_dict, recv1.fault_msg_dict, i, recv1.param_resp_dict)
            motors.append(motor)
        ka1 = dc.KeepAlive(1, 3, send1)
        ka1.start()


        for i in range(3):
            motors[i].send_switch_mode_cmd(dc.SwitchMode.CLOSED_POSITION)
        time.sleep(0.5)

        print("挂载电机成功")

        model, data= mjcf_model_init("/home/cat/Doog_cfr/robot/DOOG-1.SLDASM/output.xml")
        print("初始化完全成功")
        # 初始化所有

        q_tar: list[float] = [8.02435679e-03, 1.09119811e+00, 8.74849925e-01,]

        for i in range(3):
            motors[i].send_switch_mode_cmd(dc.SwitchMode.CLOSED_POSITION)
            time.sleep(0.1)
        print("电机切换模式成功 请脱手")
        time.sleep(5)

        rad = np.array([[0, 0.8, 0.8]])
        for i in range(1,3):
            send_motors_rads(rad, motors)
            time.sleep(0.1)
        print("伸长")
        time.sleep(5)

        time.sleep(0.2)
        for i in range(1,3):
            print(f"{motors[i].get_rad()}")
        time.sleep(0.2)

        rad = np.array([[0, 0, 0]])
        for i in range(1,3):
            send_motors_rads(rad, motors)
            time.sleep(0.1)
        print("收缩")

        time.sleep(2)
        for i in range(1,3):
            print(f"{motors[i].get_rad()}")
        time.sleep(2)
        for i in range(1,3):
            fault_code = motors[i].recv_fault()
            if fault_code is not None:
                print("FAULT CODE...")
                print(f"id: {i} 1: {fault_code.fault_code}\n2: {fault_code.in_backoff}\n3: {fault_code.valid_status}")
            else:
                print(f"{i} NO FAULT CODE...")

        print("关闭线程...")
        ka1.stop()
        send1.my_stop()
        bus1.shutdown()

    except Exception as e:  # noqa: BLE001
        print(f"Main Expection: {e}")

    finally:
        ka1.stop()
        send1.my_stop()
        bus1.shutdown()
