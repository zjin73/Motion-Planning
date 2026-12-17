"""Simulator adapters. Importing the package never opens a GUI."""


def simulator(backend, config):
    if backend == 'pybullet':
        from .bullet import BulletSimulator
        return BulletSimulator(config)
    if backend == 'mujoco':
        from .mujoco import MuJoCoSimulator
        return MuJoCoSimulator(config)
    raise ValueError("backend must be 'pybullet' or 'mujoco'")
