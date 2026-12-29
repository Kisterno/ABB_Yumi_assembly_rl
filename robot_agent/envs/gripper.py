"""Simulation d'une pince ABB SmartGripper.

Appelé par envs/arm_order.py à chaque décision (10 Hz) et à chaque pas de physique (4 ms).
Reproduit les comportements mesurés sur le robot réel : zone morte de 0,2 mm, dépassement directionnel
sur les grands déplacements, vitesse bornée autour de 25 mm/s, et retour d'observation à 5 Hz quantifié à 0,1 mm.
"""

import torch
from isaaclab.utils import DelayBuffer

from configs.yumi import (
    GRIPPER_BIAS_FULL_MOVE_M,
    GRIPPER_BIAS_NOMINAL_M,
    GRIPPER_BIAS_RANGE_M,
    GRIPPER_CMD_DELAY_STEPS_NOMINAL,
    GRIPPER_CMD_DELAY_STEPS_RANGE,
    GRIPPER_FEEDBACK_RES_M,
    GRIPPER_MIN_MOVE_M,
    GRIPPER_OBS_PERIOD_STEPS_NOMINAL,
    GRIPPER_OBS_PERIOD_STEPS_RANGE,
    GRIPPER_SPEED_M_S,
    GRIPPER_SPEED_RANGE_M_S,
    GRIPPER_STROKE_M,
)
from envs.trajectory import COMMAND_PERIOD_S


class GripperCommand:
    """Modèle vectorisé d'une pince SmartGripper, une instance par bras."""

    def __init__(self, initial_opening: torch.Tensor, dt: float = COMMAND_PERIOD_S, randomize: bool = True):
        """Initialise la pince à l'arrêt sur son ouverture de départ.

        Args:
            initial_opening: Ouverture initiale d'un doigt en mètres, forme (num_envs,).
            dt: Pas de physique en secondes.
            randomize: Choisi aléatoirement latence, biais, vitesse et période de retour à chaque reset.
        """
        self.device = initial_opening.device
        self.dtype = initial_opening.dtype
        self.num_envs = initial_opening.shape[0]
        self.dt = float(dt)
        self.randomize = randomize

        self._delay = DelayBuffer(
            history_length=GRIPPER_CMD_DELAY_STEPS_RANGE[1], batch_size=self.num_envs, device=str(self.device)
        )
        self._requested_goal = torch.zeros(self.num_envs, device=self.device, dtype=self.dtype)
        self._effective_goal = torch.zeros(self.num_envs, device=self.device, dtype=self.dtype)
        self._opening = torch.zeros(self.num_envs, device=self.device, dtype=self.dtype)

        self.bias_m = torch.full((self.num_envs,), GRIPPER_BIAS_NOMINAL_M, device=self.device, dtype=self.dtype)
        self.speed_m_s = torch.full((self.num_envs,), GRIPPER_SPEED_M_S, device=self.device, dtype=self.dtype)
        self.obs_period_steps = torch.full(
            (self.num_envs,), GRIPPER_OBS_PERIOD_STEPS_NOMINAL, device=self.device, dtype=torch.long
        )
        self._obs_opening = torch.zeros(self.num_envs, device=self.device, dtype=self.dtype)
        self._obs_timer = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        self.reset(torch.arange(self.num_envs, device=self.device), initial_opening)

    @property
    def cmd_delay_steps(self) -> torch.Tensor:
        """Latence de commande active par environnement en pas de physique, forme (num_envs,)."""
        return self._delay.time_lags

    @property
    def observed_opening(self) -> torch.Tensor:
        """Ouverture renvoyée à l'agent (à 5 Hz, pas de 0,1 mm), forme (num_envs, 1)."""
        return self._obs_opening.unsqueeze(-1)

    def reset(self, env_ids: torch.Tensor, initial_opening: torch.Tensor) -> None:
        """Reinitialise les pinces selectionnées sur leur ouverture initiale et randomize de nouveaux paramètres."""
        if env_ids.numel() == 0:
            return
        ids = env_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        opening = initial_opening.to(device=self.device, dtype=self.dtype).clamp(0.0, GRIPPER_STROKE_M)
        count = ids.shape[0]

        self._requested_goal[ids] = opening
        self._effective_goal[ids] = opening
        self._opening[ids] = opening
        self._delay.reset(ids)

        if not self.randomize:
            self._delay.set_time_lag(GRIPPER_CMD_DELAY_STEPS_NOMINAL, batch_ids=ids)
            self.bias_m[ids] = GRIPPER_BIAS_NOMINAL_M
            self.speed_m_s[ids] = GRIPPER_SPEED_M_S
            self.obs_period_steps[ids] = GRIPPER_OBS_PERIOD_STEPS_NOMINAL
            self._obs_timer[ids] = 0
        else:
            delay = torch.randint(
                GRIPPER_CMD_DELAY_STEPS_RANGE[0], GRIPPER_CMD_DELAY_STEPS_RANGE[1] + 1, (count,), device=self.device
            )
            self._delay.set_time_lag(delay, batch_ids=ids)
            self.bias_m[ids] = torch.empty(count, device=self.device, dtype=self.dtype).uniform_(*GRIPPER_BIAS_RANGE_M)
            self.speed_m_s[ids] = torch.empty(count, device=self.device, dtype=self.dtype).uniform_(*GRIPPER_SPEED_RANGE_M_S)
            period = torch.randint(GRIPPER_OBS_PERIOD_STEPS_RANGE[0], GRIPPER_OBS_PERIOD_STEPS_RANGE[1] + 1, (count,), device=self.device)
            self.obs_period_steps[ids] = period
            self._obs_timer[ids] = (torch.rand(count, device=self.device) * period.to(self.dtype)).to(torch.long)

        self._obs_opening[ids] = _quantize(opening)

    def set_target(self, requested_opening: torch.Tensor) -> None:
        """Enregistre la consigne à 10 Hz en appliquant zone morte (0,2 mm) et dépassement directionnel."""
        requested = requested_opening.to(device=self.device, dtype=self.dtype).clamp(0.0, GRIPPER_STROKE_M)
        delta = requested - self._requested_goal
        accepted = delta.abs() >= GRIPPER_MIN_MOVE_M

        scale = (delta.abs() / GRIPPER_BIAS_FULL_MOVE_M).clamp(0.0, 1.0)
        biased = (requested + delta.sign() * self.bias_m * scale).clamp(0.0, GRIPPER_STROKE_M)
        self._requested_goal = torch.where(accepted, requested, self._requested_goal)
        self._effective_goal = torch.where(accepted, biased, self._effective_goal)

    def step(self, measured_opening: torch.Tensor) -> torch.Tensor:
        """Avance la pince de 4 ms et renvoie la course cible en mètres pour les deux doigts.

        La reprise sur la mesure lors d'un changement de sens a lieu après le retard de commande
        pour ne pas relâcher l'effort de serrage avant l'arrivée réelle de l'ordre d'ouverture.
        """
        measured = measured_opening.to(device=self.device, dtype=self.dtype)

        self._obs_timer += 1
        refresh = self._obs_timer >= self.obs_period_steps
        self._obs_opening = torch.where(refresh, _quantize(measured), self._obs_opening)
        self._obs_timer = torch.where(refresh, torch.zeros_like(self._obs_timer), self._obs_timer)

        active_goal = self._delay.compute(self._effective_goal)
        crossing = (self._opening - measured) * (active_goal - measured) < 0.0
        self._opening = torch.where(crossing, measured, self._opening)

        max_step = self.speed_m_s * self.dt
        self._opening = self._opening + (active_goal - self._opening).clamp(-max_step, max_step)
        return self._opening


def _quantize(opening_m: torch.Tensor) -> torch.Tensor:
    """Arrondit une ouverture en mètres au pas de 0,1 mm du retour SmartGripper."""
    return torch.round(opening_m / GRIPPER_FEEDBACK_RES_M) * GRIPPER_FEEDBACK_RES_M
