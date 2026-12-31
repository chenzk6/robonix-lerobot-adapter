"""Quadruped component: `robonix/primitive/quadruped` (odom + twist_in + rpc).

The interface catalog gives quadruped the same motion data plane as chassis
(`odom` nav_msgs/Odometry + `twist_in` geometry_msgs/Twist), plus optional rpc
contracts: `quadruped/move` (one-shot bounded motion, exposed as `move()`) and
`quadruped/posture` (named body posture, exposed as `set_posture(name)`).
LeRobot action keys match the base-velocity convention (`x.vel`, `y.vel`,
`theta.vel`).

Note: some quadruped providers (e.g. the Deep Robotics Lite3 hardware driver on
the Orin) implement the *chassis* namespace contracts instead; for those use
`ChassisComponent` and configure `chassis/posture` + `chassis/get_posture` in
the profile (the posture/move rpc methods are shared via BaseVelocityComponent).
"""

from __future__ import annotations

from .velocity import BaseVelocityComponent


class QuadrupedComponent(BaseVelocityComponent):
    kind = "quadruped"
