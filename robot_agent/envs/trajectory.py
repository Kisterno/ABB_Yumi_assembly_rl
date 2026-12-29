"""Découpe les trajectoires en segments de 4 ms pour être compatible avec la fréquence de commande des moteurs d'ABB Yumi.

L'agent donne une posture cible environ toutes les 100 ms, mais l'EGM (Externally Guided Motion) de l'ABB YuMi demande 
une commande moteurs toutes les 4 ms (250 Hz). Ce fichier calcule les angles intermédiaires à envoyer
avec un polynôme de degré 5 par axe. Le même calcul est réécrit en C++ sur la Jetson.

Elle reprend la position, la vitesse et l'accélération du mouvement en cours, à la fin de sa courbe, elle est à l'arrêt.
Elle peut changer de direction à tout moment sans avoir besoin de s'arrêter.

Pour éviter de dépasser la vitesse max de chaque axe, on calcule plusieurs durées possibles 
et on prend la plus courte ayant un pic de vitesse sous la vitesse max.


Si les angles mesurés s'écartent de la position attendue (contact, obstacle),
la courbe suivante repart de ces angles mesurés au lieu de la courbe théorique.
"""

import math

import torch

from configs.yumi import MAX_JOINT_ACCEL_RAD_S2

# Découpage des trajectoires en segments de 4 ms (250 Hz).
COMMAND_RATE_HZ = 250.0
COMMAND_PERIOD_S = 1.0 / COMMAND_RATE_HZ

# Évite qu'une erreur d'arrondi fasse lire le pas précédent quand l'instant tombe juste sur un pas.
TICK_GUARD = 1e-6

# Sous ces seuils, tous les axes sont considérés à l'arrêt (vitesse en rad/s, accélération en rad/s^2).
REST_SPEED = 1e-5
REST_ACCELERATION = 1e-4

# Si le bras est initialement à l'arrêt, le pic de vitesse vaut 15/8 * |delta| / T
# et le pic d'accélération vaut (10 / sqrt(3)) * |delta| / T^2.
REST_PEAK_FACTOR = 15.0 / 8.0
REST_ACCEL_FACTOR = 10.0 / math.sqrt(3.0)
# Écart d'angle, en radians, au-delà duquel le bras mesuré a quitté la consigne déjà envoyée aux moteurs.
SYNC_POSITION_TOLERANCE_RAD = 0.05
# Si le bras est déjà en mouvement, la formule exacte ne s'applique plus.
# On essaie DURATION_COUNT durées, de la plus courte demandée jusqu'à DURATION_CAP_S,
# on calcule la vitesse de chaque articulation à VELOCITY_COUNT instants, et on garde la plus courte dont le pic de vitesse reste légal.
DURATION_CAP_S = 30.0
DURATION_COUNT = 32
VELOCITY_COUNT = 32
# Le pic doit rester sous 99 % de la vitesse max de l'axe.
SPEED_MARGIN = 0.99
# Vitesse cartésienne minimale acceptée, en m/s. Évite une division par zéro si l'agent demande 0.
MIN_CARTESIAN_SPEED = 1e-3


class JointCommand:
    """Courbes des angles moteurs d'un bras, une courbe par environnement.

    Chaque courbe est un polynôme de degré 5 par axe. `update_target` en crée une
    nouvelle quand un ordre arrive, et `command_at` donne l'angle et la vitesse à envoyer
    au contrôleur EGM (ou à `EgmController` en simulation).
    """

    def __init__(
        self,
        initial_positions: torch.Tensor,
        velocity_limits: torch.Tensor,
    ):
        """Crée les courbes, toutes à l'arrêt sur la posture de départ.

        Args:
            initial_positions: Angles de départ en rad, forme (environnements, axes).
            velocity_limits: Vitesse max de chaque axe en rad/s, forme (environnements, axes).
        """
        self.device = initial_positions.device
        self.dtype = initial_positions.dtype
        self.num_envs = initial_positions.shape[0]
        self.num_dofs = initial_positions.shape[1]

        limits = velocity_limits.to(device=self.device, dtype=self.dtype)
        if limits.shape != (self.num_envs, self.num_dofs):
            raise ValueError("Les vitesses max doivent avoir une valeur par axe et par environnement.")
        self.limits = limits

        # Courbe en cours : instant de départ, posture visée, durée, et six coefficients par axe.
        self.start_time = torch.zeros((self.num_envs, 1), device=self.device, dtype=self.dtype)
        self.target_pos = torch.zeros_like(initial_positions)
        self.duration = torch.zeros((self.num_envs, 1), device=self.device, dtype=self.dtype)
        self.coeffs = torch.zeros((self.num_envs, 6, self.num_dofs), device=self.device, dtype=self.dtype)
        self._hold(torch.arange(self.num_envs, device=self.device), initial_positions)

    def update_target(
        self,
        current_time: float | torch.Tensor,
        target_positions: torch.Tensor,
        cartesian_distance: torch.Tensor,
        cartesian_speed: torch.Tensor,
        env_ids: torch.Tensor | None = None,
        actual_positions: torch.Tensor | None = None,
        actual_velocities: torch.Tensor | None = None,
        expected_positions: torch.Tensor | None = None,
    ):
        """Crée la courbe vers la prochaine posture, en repartant de la vitesse et de l'accélération en cours.

        La durée est choisie par `_fit_duration`. Si `actual_positions` est donné et qu'un axe
        s'est écarté de la position attendue (`expected_positions`, ou la courbe si absent),
        le départ reprend cet état mesuré.

        Args:
            current_time: Instant de l'ordre en secondes. Un nombre, ou une colonne avec une valeur par environnement.
            target_positions: Posture visée en rad, une ligne par environnement choisi.
            cartesian_distance: Distance en m entre le centre de la pince et la cible. Avec la vitesse, elle donne la durée minimale.
            cartesian_speed: Vitesse demandée par l'agent, en m/s.
            env_ids: Environnements qui reçoivent l'ordre. Tous si absent.
            actual_positions: Angles mesurés en rad, une ligne par environnement. Absents, la courbe reste théorique.
            actual_velocities: Vitesses mesurées en rad/s, même forme. Absentes, un écart remet la vitesse à zéro.
            expected_positions: Position attendue côté contrôleur EGM en rad, même forme.

        Raises:
            ValueError: Si le nombre de lignes de la cible, de la distance, de la vitesse ou de l'état mesuré ne correspond pas.
        """
        ids = self._ids(env_ids)
        if ids.numel() == 0:
            return

        target = target_positions.to(device=self.device, dtype=self.dtype)
        if target.shape != (ids.shape[0], self.num_dofs):
            raise ValueError("La cible doit avoir une posture par environnement choisi.")

        # État de la courbe en cours à cet instant.
        now = torch.as_tensor(current_time, device=self.device, dtype=self.dtype)
        pos, vel, acc = self._evaluate(now, ids)
        if actual_positions is not None:
            pos, vel, acc = self._follow_measured(
                now, ids, pos, vel, acc, actual_positions, actual_velocities, expected_positions
            )

        # Une valeur par environnement, en colonne, pour calculer la durée minimale.
        count = ids.shape[0]
        distance = cartesian_distance.to(device=self.device, dtype=self.dtype).reshape(-1)
        speed = cartesian_speed.to(device=self.device, dtype=self.dtype).reshape(-1)
        distance = distance.abs().reshape(count, 1)
        speed = speed.abs().clamp_min(MIN_CARTESIAN_SPEED).reshape(count, 1)

        limits = self.limits[ids]
        duration = self._fit_duration(pos, vel, acc, target, distance / speed, limits)

        self.start_time[ids] = now
        self.target_pos[ids] = target
        self.duration[ids] = duration
        self.coeffs[ids] = self._coefficients(pos, vel, acc, target, duration).squeeze(1)

    def reset(self, env_ids: torch.Tensor, initial_positions: torch.Tensor):
        """Efface la courbe des environnements relancés.

        Chaque bras tient sa posture de départ, à l'arrêt.

        Args:
            env_ids: Environnements relancés.
            initial_positions: Postures de départ en rad, une ligne par environnement relancé.

        Raises:
            ValueError: Si le nombre de lignes ne correspond pas.
        """
        ids = self._ids(env_ids)
        if ids.numel() == 0:
            return
        positions = initial_positions.to(device=self.device, dtype=self.dtype)
        if positions.shape != (ids.shape[0], self.num_dofs):
            raise ValueError("La posture de départ doit avoir une ligne par environnement relancé.")
        self._hold(ids, positions)

    def command_at(self, current_time: float | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Angle et vitesse de la courbe au dernier pas de 4 ms atteint.

        La vitesse sert de précommande `speedRef` envoyée à l'EGM (réel ou simulé).

        Args:
            current_time: Instant en secondes, un nombre ou une colonne avec une valeur par environnement.

        Returns:
            Angles en rad et vitesses en rad/s, forme (environnements, axes).
        """
        pos, vel, _ = self._evaluate(self._tick_time(current_time), self._ids(None))
        return pos, vel

    def state_at(self, current_time: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """TEST : position, vitesse et accélération de la courbe à cet instant.

        C'est ce que reprend un nouvel ordre. Seul le script de contrôle
        scripts/tempo/aller_a_un_point.py l'appelle, pour le comparer à la courbe créée ensuite.
        """
        now = torch.as_tensor(current_time, device=self.device, dtype=self.dtype)
        return self._evaluate(now, self._ids(None))

    def sample(self, current_time: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """TEST : position, vitesse et accélération du polynôme en cours.

        Contrairement à `_evaluate`, ne s'arrête pas à la fin de la courbe : le polynôme continue.
        Seul le script de contrôle scripts/tempo/aller_a_un_point.py l'appelle, pour vérifier le polynôme lui-même.
        """
        elapsed = torch.as_tensor(current_time, device=self.device, dtype=self.dtype) - self.start_time
        t1 = elapsed
        t2 = t1 * t1
        t3 = t2 * t1
        t4 = t3 * t1
        t5 = t4 * t1
        pos = (
            self.coeffs[:, 0]
            + self.coeffs[:, 1] * t1
            + self.coeffs[:, 2] * t2
            + self.coeffs[:, 3] * t3
            + self.coeffs[:, 4] * t4
            + self.coeffs[:, 5] * t5
        )
        vel = (
            self.coeffs[:, 1]
            + 2.0 * self.coeffs[:, 2] * t1
            + 3.0 * self.coeffs[:, 3] * t2
            + 4.0 * self.coeffs[:, 4] * t3
            + 5.0 * self.coeffs[:, 5] * t4
        )
        acc = (
            2.0 * self.coeffs[:, 2]
            + 6.0 * self.coeffs[:, 3] * t1
            + 12.0 * self.coeffs[:, 4] * t2
            + 20.0 * self.coeffs[:, 5] * t3
        )
        return pos, vel, acc

    def _tick_time(self, current_time: float | torch.Tensor) -> torch.Tensor:
        """Dernier pas de 4 ms atteint.

        Le calcul se fait en float64 pour que l'arrondi ne fasse pas sauter un pas.
        """
        now = torch.as_tensor(current_time, device=self.device, dtype=torch.float64)
        index = torch.floor(now * COMMAND_RATE_HZ + TICK_GUARD)
        return (index / COMMAND_RATE_HZ).to(dtype=self.dtype)

    def _hold(self, ids: torch.Tensor, positions: torch.Tensor):
        """Fige les environnements choisis sur ces angles : courbe constante, à l'arrêt.

        Args:
            ids: Environnements concernés.
            positions: Angles à maintenir en rad, une ligne par environnement concerné.
        """
        self.start_time[ids] = 0
        self.target_pos[ids] = positions
        self.duration[ids] = COMMAND_PERIOD_S
        self.coeffs[ids] = 0
        self.coeffs[ids, 0, :] = positions

    def off_command(
        self,
        current_time: float | torch.Tensor,
        measured_positions: torch.Tensor,
        expected_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Vrai si le bras mesuré a quitté la position attendue (contact, obstacle).

        En simulation, l'appelant fournit la position produite par `EgmController` : le retard
        normal de l'EGM ne déclenche ainsi jamais de fausse détection.

        Args:
            current_time: Instant en secondes, un nombre ou une colonne par environnement.
            measured_positions: Angles mesurés en rad, forme (environnements, axes).
            expected_positions: Position attendue en rad, forme (environnements, axes).

        Returns:
            Masque booléen, un booléen par environnement.

        Raises:
            ValueError: Si le nombre de lignes ou d'axes ne correspond pas.
        """
        measured = measured_positions.to(device=self.device, dtype=self.dtype)
        if measured.shape != (self.num_envs, self.num_dofs):
            raise ValueError("Les angles mesurés doivent avoir une ligne par environnement.")
        if expected_positions is None:
            expected, _, _ = self._evaluate(self._tick_time(current_time), self._ids(None))
        else:
            expected = expected_positions.to(device=self.device, dtype=self.dtype)
            if expected.shape != (self.num_envs, self.num_dofs):
                raise ValueError("La position attendue doit avoir une ligne par environnement.")
        return (measured - expected).abs().amax(dim=-1) > SYNC_POSITION_TOLERANCE_RAD

    def _follow_measured(
        self,
        now: torch.Tensor,
        ids: torch.Tensor,
        pos: torch.Tensor,
        vel: torch.Tensor,
        acc: torch.Tensor,
        actual_positions: torch.Tensor,
        actual_velocities: torch.Tensor | None,
        expected_positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """En cas d'écart entre la position attendue et les angles mesurés, remplace l'état de départ par la mesure.

        On ne peut pas mesurer l'accélération fidèlement, donc un écart la remet à zéro.
        Sans écart, la position, la vitesse et l'accélération de la courbe sont conservées.

        Args:
            now: Instant de l'ordre, un nombre ou une colonne par environnement.
            ids: Environnements concernés.
            pos: Angles actuels de la courbe, en rad.
            vel: Vitesses actuelles de la courbe, en rad/s.
            acc: Accélérations actuelles de la courbe, en rad/s^2.
            actual_positions: Angles mesurés, en rad.
            actual_velocities: Vitesses mesurées, en rad/s. Absentes, un écart remet la vitesse à zéro.
            expected_positions: Position attendue côté contrôleur EGM en rad, même forme, ou None.

        Returns:
            Position, vitesse et accélération de départ, forme (environnements, axes).

        Raises:
            ValueError: Si la mesure n'a pas une ligne par environnement concerné.
        """
        measured_pos = actual_positions.to(device=self.device, dtype=self.dtype)
        if measured_pos.shape != pos.shape:
            raise ValueError("Les angles mesurés doivent avoir une ligne par environnement choisi.")
        if expected_positions is None:
            expected, _, _ = self._evaluate(self._tick_time(now), ids)
        else:
            expected = expected_positions.to(device=self.device, dtype=self.dtype)
            if expected.shape != pos.shape:
                raise ValueError("La position attendue doit avoir une ligne par environnement choisi.")
        left = (measured_pos - expected).abs().amax(dim=-1, keepdim=True) > SYNC_POSITION_TOLERANCE_RAD
        pos = torch.where(left, measured_pos, pos)
        if actual_velocities is None:
            vel = torch.where(left, torch.zeros_like(vel), vel)
        else:
            measured_vel = actual_velocities.to(device=self.device, dtype=self.dtype)
            if measured_vel.shape != vel.shape:
                raise ValueError("Les vitesses mesurées doivent avoir une ligne par environnement choisi.")
            vel = torch.where(left, measured_vel, vel)
        acc = torch.where(left, torch.zeros_like(acc), acc)
        return pos, vel, acc

    def _ids(self, env_ids: torch.Tensor | None) -> torch.Tensor:
        """Environnements concernés : ceux demandés, ou tous si rien n'est demandé."""
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        return env_ids.to(device=self.device, dtype=torch.long)

    def _fit_duration(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        acc: torch.Tensor,
        target: torch.Tensor,
        cart_time: torch.Tensor,
        limits: torch.Tensor,
    ) -> torch.Tensor:
        """Choisit la durée de la courbe : la plus courte ayant un pic de vitesse inférieur à la vitesse max.

        La durée est au moins un pas de 4 ms, au moins `cart_time` (distance divisée par la
        vitesse demandée par l'agent), et le pic de vitesse de chaque axe reste sous sa limite.

        Si le bras est à l'arrêt, le pic vaut exactement 15/8 du déplacement divisé par la durée.
        La durée minimale se calcule alors directement (`joint_time`).
        Si le bras bouge déjà, il n'existe pas de formule exacte. On essaie 32 durées, de la plus
        courte demandée jusqu'à 30 s, de plus en plus espacées, et on prend la plus courte dont le
        pic reste sous 99 % de la limite. Si aucune ne convient, on prend celle dont le pic
        dépasse le moins la limite.

        Args:
            pos: Angles actuels en rad, forme (environnements, axes).
            vel: Vitesses actuelles en rad/s.
            acc: Accélérations actuelles en rad/s^2.
            target: Angles visés en rad.
            cart_time: Durée minimale en s demandée par l'agent, forme (environnements, 1).
            limits: Vitesse max de chaque axe en rad/s.

        Returns:
            Durée de la courbe en s, forme (environnements, 1).
        """
        floor = cart_time.clamp_min(COMMAND_PERIOD_S)
        delta_abs = (target - pos).abs()
        joint_time = (REST_PEAK_FACTOR * delta_abs / limits).amax(dim=-1, keepdim=True)
        accel_time = (REST_ACCEL_FACTOR * delta_abs / MAX_JOINT_ACCEL_RAD_S2).sqrt().amax(dim=-1, keepdim=True)
        at_rest = (vel.abs().amax(dim=-1, keepdim=True) <= REST_SPEED) & (
            acc.abs().amax(dim=-1, keepdim=True) <= REST_ACCELERATION
        )

        # La liste des durées testées commence à la durée minimale `floor` pour chaque environnement,
        # et s'étend jusqu'à un plafond maximal, ici 30 s. Elles sont réparties de façon exponentielle,
        # donc il y a plus d'essais près du minimum, ce qui affine le choix autour des durées courtes.
        upper = torch.maximum(floor, floor.new_tensor(DURATION_CAP_S))
        steps = torch.linspace(0, 1, DURATION_COUNT, device=self.device, dtype=self.dtype).view(1, -1)
        durations = floor * (upper / floor).clamp_min(1).pow(steps)
        peak_speed, peak_accel = _peak_motion(self._coefficients(pos, vel, acc, target, durations), durations)
        # Quand la vitesse ou l'accélération initiale dépasse déjà la limite d'un axe, on accepte ce pic.
        vel_cap = torch.maximum(limits * SPEED_MARGIN, vel.abs())
        acc_cap = torch.maximum(limits.new_tensor(MAX_JOINT_ACCEL_RAD_S2 * SPEED_MARGIN), acc.abs())
        legal = (peak_speed <= vel_cap.unsqueeze(1)).all(dim=-1) & (peak_accel <= acc_cap.unsqueeze(1)).all(dim=-1)
        shortest = torch.where(legal, durations, torch.inf).amin(dim=-1, keepdim=True)
        # Quand aucune durée n'est légale : on prend celle qui dépasse le moins les limites.
        ratio = torch.maximum(
            (peak_speed / limits.unsqueeze(1)).amax(dim=-1),
            (peak_accel / MAX_JOINT_ACCEL_RAD_S2).amax(dim=-1),
        )
        fallback = durations.gather(1, ratio.argmin(dim=-1, keepdim=True))
        chosen = torch.where(torch.isfinite(shortest), shortest, fallback)
        return torch.where(at_rest, torch.maximum(torch.maximum(floor, joint_time), accel_time), chosen)

    def _coefficients(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        acc: torch.Tensor,
        target: torch.Tensor,
        duration: torch.Tensor,
    ) -> torch.Tensor:
        """Six coefficients c0 à c5 du polynôme de degré 5 de chaque axe.

        Le polynôme vaut c0 + c1*t + c2*t^2 + c3*t^3 + c4*t^4 + c5*t^5.
        Il part de la position, de la vitesse et de l'accélération actuelles,
        et arrive sur la cible avec une vitesse et une accélération nulles.

        Args:
            pos: Angles actuels en rad, forme (environnements, axes).
            vel: Vitesses actuelles en rad/s.
            acc: Accélérations actuelles en rad/s^2.
            target: Angles visés en rad.
            duration: Durées en s, forme (environnements, durées essayées).

        Returns:
            Coefficients, forme (environnements, durées essayées, 6, axes).
        """
        d1 = duration.unsqueeze(-1)
        d2 = d1 * d1
        d3 = d2 * d1
        d4 = d3 * d1
        d5 = d4 * d1
        delta = target.unsqueeze(1) - pos.unsqueeze(1)
        v0 = vel.unsqueeze(1)
        a0 = acc.unsqueeze(1)
        zeros = d1 * 0
        c0 = pos.unsqueeze(1) + zeros
        c1 = v0 + zeros
        c2 = 0.5 * a0 + zeros
        c3 = (20.0 * delta - 12.0 * v0 * d1 - 3.0 * a0 * d2) / (2.0 * d3)
        c4 = (-30.0 * delta + 16.0 * v0 * d1 + 3.0 * a0 * d2) / (2.0 * d4)
        c5 = (12.0 * delta - 6.0 * v0 * d1 - a0 * d2) / (2.0 * d5)
        return torch.stack((c0, c1, c2, c3, c4, c5), dim=2)

    def _evaluate(
        self, query: torch.Tensor, ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Position, vitesse et accélération à l'instant demandé.

        Après la fin d'une courbe, on reste sur sa cible, à l'arrêt.

        Args:
            query: Instant en s, un nombre ou une colonne avec une valeur par environnement.
            ids: Environnements lus.

        Returns:
            Position en rad, vitesse en rad/s et accélération en rad/s^2, forme (environnements lus, axes).
        """
        coeffs = self.coeffs[ids]
        segment_start = self.start_time[ids]
        duration = self.duration[ids]
        target = self.target_pos[ids]

        elapsed = (query - segment_start).clamp_min(0)
        done = elapsed >= duration
        t1 = torch.minimum(elapsed, duration)
        t2 = t1 * t1
        t3 = t2 * t1
        t4 = t3 * t1
        t5 = t4 * t1
        pos = (
            coeffs[:, 0]
            + coeffs[:, 1] * t1
            + coeffs[:, 2] * t2
            + coeffs[:, 3] * t3
            + coeffs[:, 4] * t4
            + coeffs[:, 5] * t5
        )
        vel = (
            coeffs[:, 1]
            + 2.0 * coeffs[:, 2] * t1
            + 3.0 * coeffs[:, 3] * t2
            + 4.0 * coeffs[:, 4] * t3
            + 5.0 * coeffs[:, 5] * t4
        )
        acc = 2.0 * coeffs[:, 2] + 6.0 * coeffs[:, 3] * t1 + 12.0 * coeffs[:, 4] * t2 + 20.0 * coeffs[:, 5] * t3
        # Lorsque la courbe est terminée, on maintient la cible à l'arrêt.
        pos = torch.where(done, target, pos)
        vel = torch.where(done, torch.zeros_like(vel), vel)
        acc = torch.where(done, torch.zeros_like(acc), acc)
        return pos, vel, acc


def _peak_motion(coeffs: torch.Tensor, durations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pics de vitesse (rad/s) et d'accélération (rad/s^2) de chaque axe, pour chaque durée essayée.

    Évalués sur VELOCITY_COUNT instants réguliers entre 0 et la durée.
    SUPPOSITION : le vrai pic peut être légèrement plus élevé entre deux instants, la marge de 1 % couvre cet écart.

    Args:
        coeffs: Coefficients du polynôme, forme (environnements, durées essayées, 6, axes).
        durations: Durées essayées en s, forme (environnements, durées essayées).

    Returns:
        Tuple (vitesse max en rad/s, accélération max en rad/s^2), forme (environnements, durées essayées, axes).
    """
    fractions = torch.linspace(0, 1, VELOCITY_COUNT, device=coeffs.device, dtype=coeffs.dtype)
    time = (durations.unsqueeze(-1) * fractions.view(1, 1, -1)).unsqueeze(-1)
    c1 = coeffs[:, :, 1].unsqueeze(2)
    c2 = coeffs[:, :, 2].unsqueeze(2)
    c3 = coeffs[:, :, 3].unsqueeze(2)
    c4 = coeffs[:, :, 4].unsqueeze(2)
    c5 = coeffs[:, :, 5].unsqueeze(2)
    t2 = time * time
    t3 = t2 * time
    t4 = t3 * time
    speed = c1 + 2.0 * c2 * time + 3.0 * c3 * t2 + 4.0 * c4 * t3 + 5.0 * c5 * t4
    accel = 2.0 * c2 + 6.0 * c3 * time + 12.0 * c4 * t2 + 20.0 * c5 * t3
    return speed.abs().amax(dim=2), accel.abs().amax(dim=2)
