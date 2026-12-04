"""Type stubs for the ``pinocchio.rpy`` submodule."""

from typing import Any, overload

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]
Matrix = NDArray[np.float64]


@overload
def rpyToMatrix(roll: float, pitch: float, yaw: float) -> Matrix: ...
@overload
def rpyToMatrix(rpy: Vector) -> Matrix: ...
def matrixToRpy(R: Matrix) -> Vector: ...
def rotate(axis: str, angle: float) -> Matrix: ...
def computeRpyJacobian(rpy: Vector, reference_frame: int = ...) -> Matrix: ...
def computeRpyJacobianInverse(rpy: Vector, reference_frame: int = ...) -> Matrix: ...
def computeRpyJacobianTimeDerivative(
    rpy: Vector,
    rpy_dot: Vector,
    reference_frame: int = ...,
) -> Matrix: ...


def __getattr__(name: str) -> Any: ...
