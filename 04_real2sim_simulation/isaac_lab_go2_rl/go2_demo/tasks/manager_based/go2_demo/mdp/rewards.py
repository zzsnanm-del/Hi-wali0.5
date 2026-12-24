# Copyright (c) 2022-2025, The Isaac Lab Project Developers (IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Isaac Lab Go2 速度跟踪强化学习（PPO）自定义奖励项定义。

包含 4 个核心塑形项：
  1. joint_pos_target_l2 : 惩罚关节偏离目标默认姿态的平方误差；
  2. energy_new_actual   : 按机身实际线速度/角速度归一化的机械功率能耗奖励；
  3. feet_slip           : 惩罚足端触地（接触力 > 1 N）时的水平滑动速度；
  4. action_smoothness_2 : 动作二阶差分平滑惩罚（复位前两步自动预热，避免跨回合误罚）。
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)

def energy_new_actual(env, asset_cfg=SceneEntityCfg("robot"),sigma_lin=1000.0,sigma_ang=500.0,clip_lin=0.2,clip_ang=0.2):
    asset =  env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel
    joint_torque = asset.data.applied_torque
    energy = torch.sum(torch.abs(joint_vel * joint_torque),dim=1)
    base_lin_vel_x = asset.data.root_lin_vel_b[:, 0]
    base_ang_vel_z = asset.data.root_ang_vel_b[:, 2]

    denom = (
        sigma_lin * torch.clamp(torch.abs(base_lin_vel_x),min=clip_lin)
        +sigma_ang * torch.clamp(torch.abs(base_ang_vel_z),min=clip_ang)
    )
    return torch.exp(-energy / denom)

def feet_slip(env,sensor_cfg,asset_cfg= SceneEntityCfg("robot")):
    """Penalize foot horizontal velocity while the foot is in contact."""
    contact_sensor= env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    feet_vel_xy = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    return torch.sum(contacts * torch.sum(torch.square(feet_vel_xy), dim=-1), dim=1)

class action_smoothness_2(ManagerTermBase):
    """Squared second difference of actions, with episode-local history.

    The first two samples after a reset warm up history without penalizing
    actions from a previous episode.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._last_action = torch.zeros_like(env.action_manager.action)
        self._second_last_action = torch.zeros_like(self._last_action)
        self._history_length = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._last_action[ids] = 0.0
        self._second_last_action[ids] = 0.0
        self._history_length[ids] = 0

    def __call__(self, env):
        action = env.action_manager.action
        second_difference = action - 2.0 * self._last_action + self._second_last_action
        penalty = torch.sum(torch.square(second_difference), dim=1)
        penalty = torch.where(self._history_length >= 2, penalty, torch.zeros_like(penalty))
        self._second_last_action.copy_(self._last_action)
        self._last_action.copy_(action)
        self._history_length.clamp_(max=1).add_(1)
        return penalty
