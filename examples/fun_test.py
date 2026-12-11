from gc import callbacks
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
    print_motor,
    calculate_psi,)

if __name__ ==  "__main__":
    rad = -0.0
    or_rad = calculate_psi(rad) * 180/3.14
    print(f"从动杆角度为:{rad} 主动杆角度为: {or_rad}")
