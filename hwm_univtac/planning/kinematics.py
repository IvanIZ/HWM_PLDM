"""Batched Franka kinematics for searching end-effector displacements, as the paper's Franka planner does.

The frame is the gripper centre (the hand frame moved 0.131 m along its z axis, UniVTAC's ``gripper_offset``). A
displacement is six numbers in that frame: a translation and a rotation vector. In it the demonstrations are simple:
turning the key is a rotation about z alone and pulling it a translation along z alone, where in joint space each is
a coordinated motion of all seven joints that changes with the arm's configuration.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

GRIPPER_OFFSET_M = 0.131
ARM = 7


def exp_so3(rotvec: torch.Tensor) -> torch.Tensor:
    """Rotation vectors [..., 3] -> matrices [..., 3, 3] (Rodrigues)."""
    angle = rotvec.norm(dim=-1, keepdim=True)
    small = angle < 1e-6
    safe = torch.where(small, torch.ones_like(angle), angle)
    a = torch.where(small, 1.0 - angle ** 2 / 6.0, torch.sin(safe) / safe)[..., None]
    b = torch.where(small, 0.5 - angle ** 2 / 24.0, (1.0 - torch.cos(safe)) / safe ** 2)[..., None]
    x, y, z = rotvec.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*rotvec.shape[:-1], 3, 3)
    return torch.eye(3, dtype=rotvec.dtype, device=rotvec.device) + a * skew + b * skew @ skew


def log_so3(rotation: torch.Tensor) -> torch.Tensor:
    """Rotation matrices [..., 3, 3] -> rotation vectors [..., 3] (angles below pi)."""
    vee = 0.5 * torch.stack((rotation[..., 2, 1] - rotation[..., 1, 2], rotation[..., 0, 2] - rotation[..., 2, 0],
                             rotation[..., 1, 0] - rotation[..., 0, 1]), dim=-1)
    sine = vee.norm(dim=-1, keepdim=True)
    cosine = (0.5 * (rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0)).clamp(-1.0, 1.0)[..., None]
    angle = torch.atan2(sine, cosine)
    return vee * torch.where(sine < 1e-6, 1.0 + angle ** 2 / 6.0, angle / sine.clamp_min(1e-12))


class PandaKinematics:
    def __init__(self, urdf_path: str | Path, device: torch.device, dtype: torch.dtype = torch.float64):
        joints = {joint.find("child").attrib["link"]: joint for joint in ET.parse(urdf_path).getroot().findall("joint")}
        chain, link = [], "panda_hand"
        while link != "panda_link0":
            chain.append(joints[link])
            link = joints[link].find("parent").attrib["link"]
        self.chain = []
        for joint in reversed(chain):
            origin = joint.find("origin")
            xyz, rpy = (np.fromstring(origin.attrib.get(key, "0 0 0"), sep=" ") for key in ("xyz", "rpy"))
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            transform[:3, 3] = xyz
            axis = None if joint.attrib["type"] == "fixed" else np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
            self.chain.append((torch.as_tensor(transform, dtype=dtype, device=device),
                               None if axis is None else torch.as_tensor(axis, dtype=dtype, device=device)))
        if sum(axis is not None for _, axis in self.chain) != ARM:
            raise ValueError("expected seven revolute joints between panda_link0 and panda_hand")
        self.device, self.dtype = device, dtype

    def forward(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Joints [..., 7] -> gripper-centre position [..., 3], rotation [..., 3, 3] and geometric Jacobian [..., 6, 7]
        (linear over angular velocity, base frame)."""
        q = q.to(self.dtype)
        batch = q.shape[:-1]
        rotation = torch.eye(3, dtype=self.dtype, device=self.device).expand(*batch, 3, 3)
        position = torch.zeros(*batch, 3, dtype=self.dtype, device=self.device)
        axes, origins, index = [], [], 0
        for transform, axis in self.chain:
            position = position + (rotation @ transform[:3, 3])
            rotation = rotation @ transform[:3, :3]
            if axis is not None:
                axes.append(rotation @ axis)
                origins.append(position)
                rotation = rotation @ exp_so3(axis * q[..., index:index + 1])
                index += 1
        position = position + rotation[..., :, 2] * GRIPPER_OFFSET_M
        axes, origins = torch.stack(axes, dim=-1), torch.stack(origins, dim=-1)          # [..., 3, 7]
        linear = torch.cross(axes, position[..., None] - origins, dim=-2)
        return position, rotation, torch.cat((linear, axes), dim=-2)

    def displacement(self, q_from: torch.Tensor, q_to: torch.Tensor) -> torch.Tensor:
        """The gripper-centre displacement [..., 6] between two joint configurations, in the first one's frame."""
        p0, r0, _ = self.forward(q_from)
        p1, r1, _ = self.forward(q_to)
        frame = r0.transpose(-1, -2)
        return torch.cat(((frame @ (p1 - p0)[..., None])[..., 0], log_so3(frame @ r1)), dim=-1)

    def _null(self, jacobian: torch.Tensor) -> torch.Tensor:
        columns = torch.arange(ARM, device=self.device)
        minors = torch.stack([torch.linalg.det(jacobian[..., :, columns != index]) * (-1.0) ** index for index in range(ARM)], dim=-1)
        return minors / minors.norm(dim=-1, keepdim=True)

    def null_direction(self, q: torch.Tensor) -> torch.Tensor:
        """Unit joint motion [..., 7] that leaves the gripper centre where it is (the arm has one such direction): the
        generalized cross product of the Jacobian's rows, which is continuous in ``q`` and so has a consistent sign."""
        return self._null(self.forward(q)[2])

    def step(self, q: torch.Tensor, displacement: torch.Tensor, null: torch.Tensor | None = None, iterations: int = 3,
             damping: float = 1e-8) -> torch.Tensor:
        """Joints after moving the gripper centre by ``displacement`` [..., 6] (its own frame) and the arm by ``null``
        [...] along its null direction: the null motion first, then damped least-squares inverse kinematics to the
        exact target pose. With ``null`` zero or absent this is the smallest joint motion that reaches the pose."""
        q = q.to(self.dtype)
        displacement = displacement.to(self.dtype)
        position, rotation, jacobian = self.forward(q)
        target_position = position + (rotation @ displacement[..., :3, None])[..., 0]
        target_rotation = rotation @ exp_so3(displacement[..., 3:])
        if null is not None:
            q = q + self._null(jacobian) * null.to(self.dtype)[..., None]
        eye = damping * torch.eye(6, dtype=self.dtype, device=self.device)
        for _ in range(iterations):
            position, rotation, jacobian = self.forward(q)
            error = torch.cat((target_position - position, log_so3(target_rotation @ rotation.transpose(-1, -2))), dim=-1)
            solved = torch.linalg.solve(jacobian @ jacobian.transpose(-1, -2) + eye, error[..., None])
            q = q + (jacobian.transpose(-1, -2) @ solved)[..., 0]
        return q

    def coordinates(self, q_from: torch.Tensor, q_to: torch.Tensor) -> torch.Tensor:
        """A joint step in task coordinates [..., 7]: the gripper-centre displacement (6) and the null-space motion
        (1), such that ``step(q_from, c[..., :6], c[..., 6])`` returns ``q_to`` up to second order."""
        displacement = self.displacement(q_from, q_to)
        residual = q_to.to(self.dtype) - self.step(q_from, displacement)
        null = (self.null_direction(q_from) * residual).sum(-1, keepdim=True)
        return torch.cat((displacement, null), dim=-1)
