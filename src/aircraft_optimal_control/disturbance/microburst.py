import casadi as ca

from aircraft_optimal_control.config.loader import WindConfig
from aircraft_optimal_control.disturbance.base import WindField


class MicroburstWindField(WindField):
    """
    Simplified stationary analytical microburst model.

    Combines:
      - A Gaussian central downdraft.
      - A horizontally divergent outflow near the ground.
    """

    def __init__(self, config: WindConfig):
        self.config = config

    def velocity(self, s, h, t):
        cfg = self.config

        dx = s - cfg.s_center
        dh = h - cfg.h_center

        # Central Gaussian downdraft
        downdraft_exponent = (
            -0.5 * (dx / cfg.sigma_s) ** 2
            -0.5 * (dh / cfg.sigma_h) ** 2
        )

        w_h = (
            cfg.vertical_wind_sign
            * cfg.max_vertical_wind
            * ca.exp(downdraft_exponent)
        )

        # Horizontal outflow, reversing direction across the centre
        outflow_dh = h - cfg.outflow_center_altitude

        outflow_exponent = (
            -(dx / cfg.horizontal_extent) ** 2
            -(outflow_dh / cfg.outflow_vertical_extent) ** 2
        )

        w_s = (
            cfg.max_horizontal_wind
            * ca.tanh(dx / cfg.horizontal_length_scale)
            * ca.exp(outflow_exponent)
        )

        return ca.vertcat(w_s, w_h)

    def material_acceleration(self, s, h, ground_velocity, t):
        cfg = self.config

        dx = s - cfg.s_center
        dh = h - cfg.h_center
        outflow_dh = h - cfg.outflow_center_altitude

        # Downdraft and its spatial derivatives
        wind = self.velocity(s, h, t)
        w_s = wind[0]
        w_h = wind[1]

        dw_h_ds = (
            -dx / cfg.sigma_s**2
        ) * w_h

        dw_h_dh = (
            -dh / cfg.sigma_h**2
        ) * w_h

        # Horizontal outflow and its spatial derivatives
        exp_outflow = ca.exp(
            -(dx / cfg.horizontal_extent) ** 2
            -(outflow_dh / cfg.outflow_vertical_extent) ** 2
        )

        tanh_term = ca.tanh(
            dx / cfg.horizontal_length_scale
        )

        sech_squared = 1.0 - tanh_term**2

        dw_s_ds = cfg.max_horizontal_wind * exp_outflow * (
            sech_squared / cfg.horizontal_length_scale
            - 2.0 * dx / cfg.horizontal_extent**2 * tanh_term
        )

        dw_s_dh = (
            -2.0 * outflow_dh / cfg.outflow_vertical_extent**2
        ) * w_s

        # Material acceleration: (grad W) @ ground_velocity
        a_w_s = (
            dw_s_ds * ground_velocity[0]
            + dw_s_dh * ground_velocity[1]
        )

        a_w_h = (
            dw_h_ds * ground_velocity[0]
            + dw_h_dh * ground_velocity[1]
        )

        return ca.vertcat(a_w_s, a_w_h)