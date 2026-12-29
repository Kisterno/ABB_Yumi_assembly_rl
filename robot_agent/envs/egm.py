"""Simulation de la boucle d'asservissement EGM du contrôleur ABB IRC5.

Appelé par envs/arm_order.py à chaque pas de physique (4 ms). Ce module n'est actif qu'en simulation.

La boucle reproduit le modèle identifié sur le robot réel (retard pur, gain proportionnel
de position, précommande vitesse speedRef et filtre passe-bas vitesse).
"""

import torch
from isaaclab.utils import DelayBuffer

from configs.yumi import (
    EGM_DELAY_STEPS_NOMINAL,
    EGM_DELAY_STEPS_RANGE,
    EGM_INTER_ARM_OFFSET_STEPS,
    EGM_K_FF_NOMINAL,
    EGM_K_FF_RANGE,
    EGM_KP_NOMINAL,
    EGM_KP_RANGE,
    EGM_TAU_V_NOMINAL_S,
    EGM_TAU_V_RANGE_S,
)
from envs.trajectory import COMMAND_PERIOD_S


class EgmController:
    """Boucle EGM d'un bras, filtrant les consignes de `JointCommand` avant PhysX."""

    def __init__(
        self,
        initial_positions: torch.Tensor,
        position_limits: torch.Tensor,
        velocity_limits: torch.Tensor,
        dt: float = COMMAND_PERIOD_S,
        randomize: bool = True,
    ):
        """Initialise l'état interne et le tampon de retard sur la posture de départ.

        Args:
            initial_positions: Angles initiaux en rad, forme (num_envs, num_dofs).
            position_limits: Butées angulaires [min, max] en rad, forme (num_envs, num_dofs, 2).
            velocity_limits: Vitesses max en rad/s, forme (num_envs, num_dofs).
            dt: Pas de physique en secondes.
            randomize: Choisi aléatoirement les paramètres EGM dans les intervalles de `configs/yumi.py` à chaque reset.
        """
        self.device = initial_positions.device
        self.dtype = initial_positions.dtype
        self.num_envs, self.num_dofs = initial_positions.shape
        self.dt = float(dt)
        self.randomize = randomize

        self._pos_min = position_limits[..., 0].to(device=self.device, dtype=self.dtype)
        self._pos_max = position_limits[..., 1].to(device=self.device, dtype=self.dtype)
        self._vel_limits = velocity_limits.to(device=self.device, dtype=self.dtype)

        self._max_delay = EGM_DELAY_STEPS_RANGE[1] + EGM_INTER_ARM_OFFSET_STEPS
        self._delay = DelayBuffer(history_length=self._max_delay, batch_size=self.num_envs, device=str(self.device))

        self.positions = torch.zeros_like(initial_positions)
        self.velocities = torch.zeros_like(initial_positions)
        self.kp = torch.full((self.num_envs, 1), EGM_KP_NOMINAL, device=self.device, dtype=self.dtype)
        self.tau_v = torch.full((self.num_envs, 1), EGM_TAU_V_NOMINAL_S, device=self.device, dtype=self.dtype)
        self.k_ff = torch.full((self.num_envs, 1), EGM_K_FF_NOMINAL, device=self.device, dtype=self.dtype)
        self._alpha = 1.0 - torch.exp(-self.dt / self.tau_v)

        self.reset(torch.arange(self.num_envs, device=self.device), initial_positions)

    @property
    def delay_steps(self) -> torch.Tensor:
        """Retard pur actif par environnement en pas de physique, forme (num_envs,)."""
        return self._delay.time_lags

    def reset(
        self,
        env_ids: torch.Tensor,
        initial_positions: torch.Tensor,
        base_delay_steps: torch.Tensor | None = None,
    ) -> None:
        """Remet les environnements choisis à l'état initial et randomize de nouveaux paramètres EGM.

        Si `base_delay_steps` est fourni, ajoute un décalage inter-bras borné par `EGM_INTER_ARM_OFFSET_STEPS`.
        """
        if env_ids.numel() == 0:
            return
        ids = env_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        count = ids.shape[0]

        self.positions[ids] = initial_positions.to(device=self.device, dtype=self.dtype)
        self.velocities[ids] = 0.0
        self._delay.reset(ids)

        if not self.randomize:
            self._delay.set_time_lag(EGM_DELAY_STEPS_NOMINAL, batch_ids=ids)
            self.kp[ids] = EGM_KP_NOMINAL
            self.tau_v[ids] = EGM_TAU_V_NOMINAL_S
            self.k_ff[ids] = EGM_K_FF_NOMINAL
        else:
            if base_delay_steps is None:
                delay = torch.randint(EGM_DELAY_STEPS_RANGE[0], EGM_DELAY_STEPS_RANGE[1] + 1, (count,), device=self.device)
            else:
                offset = torch.randint(
                    -EGM_INTER_ARM_OFFSET_STEPS, EGM_INTER_ARM_OFFSET_STEPS + 1, (count,), device=self.device
                )
                delay = (base_delay_steps.to(device=self.device, dtype=torch.long).reshape(-1) + offset).clamp(
                    0, self._max_delay
                )
            self._delay.set_time_lag(delay, batch_ids=ids)
            self.kp[ids] = torch.empty((count, 1), device=self.device, dtype=self.dtype).uniform_(*EGM_KP_RANGE)
            self.tau_v[ids] = torch.empty((count, 1), device=self.device, dtype=self.dtype).uniform_(*EGM_TAU_V_RANGE_S)
            self.k_ff[ids] = torch.empty((count, 1), device=self.device, dtype=self.dtype).uniform_(*EGM_K_FF_RANGE)
        self._alpha[ids] = 1.0 - torch.exp(-self.dt / self.tau_v[ids])

    def sync(
        self,
        env_ids: torch.Tensor,
        measured_positions: torch.Tensor,
        measured_velocities: torch.Tensor,
    ) -> None:
        """Synchronise l'EGM avec la mesure après un contact et vide son tampon de retard.

        Évite que d'anciennes consignes encore en attente dans le tampon forcent dans l'obstacle.
        """
        if env_ids.numel() == 0:
            return
        ids = env_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        self.positions[ids] = measured_positions.to(device=self.device, dtype=self.dtype)
        self.velocities[ids] = measured_velocities.to(device=self.device, dtype=self.dtype)
        self._delay.reset(ids)

    def step(self, q_cmd: torch.Tensor, dq_cmd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Avance la boucle EGM d'un pas de physique et renvoie `(q_egm, v_egm)` pour PhysX."""
        delayed = self._delay.compute(torch.cat((q_cmd, dq_cmd), dim=-1))
        q_delayed, dq_delayed = delayed[:, : self.num_dofs], delayed[:, self.num_dofs :]

        v_raw = self.kp * (q_delayed - self.positions) + self.k_ff * dq_delayed
        v_next = (self.velocities + self._alpha * (v_raw - self.velocities)).clamp(-self._vel_limits, self._vel_limits)
        q_next = (self.positions + 0.5 * self.dt * (self.velocities + v_next)).clamp(self._pos_min, self._pos_max)
        self.positions = q_next
        self.velocities = v_next
        return self.positions, self.velocities
