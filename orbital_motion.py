import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize._numdiff import approx_derivative

# Phsyical Constants
mu = 3.986004e14  # m^3/s^2
R_earth = 6.3781363e6  # m
Isp = 1000  # s
g0 = 9.81  # m/s^2
Thrust = 20e-3  # N
dry_mass = 150  # kg
Cd = 2.2
rho_60 = 1e-4  # kg/m^3
H = 8.4e3  # scale height in m
h_60 = 60e3  # ref altitude in m
S = 2  # m^2
c = Isp * g0
mdot = Thrust / c

# Integration params
max_dt_step_s = 600  # s


def equations_of_motion(t, y, thrust):
    """
    Application of Gauss Variational Equations, a simplified atmospheric
    drag model, and simple low-thrus prop system model. Used by ode solver
    to solve for orbital motion and prop mass depletion

    Args:
        t (float): integration time
        y (numpy.ndarray): array of orbit elements and mass being integrated
        thurst (float): thrust to be applied at the current time step

    Returns:
        (numpy.ndarray) time derivatives of orbital elements and
                        propellant mass
    """
    a, e, i, Omega, argp0, nu, mprop = y

    # Calc orbit params and mass
    p = a * (1 - e**2)
    r = p / (1 + e * np.cos(nu))
    h = np.sqrt(mu * p)
    theta = argp0 + nu
    alt = a - R_earth
    total_mass = mprop + dry_mass
    if mprop < 0:
        mprop = 0

    # Calc drag
    V = np.sqrt(mu * (2/r - 1/a))
    rho = rho_60 * np.exp(-(alt-h_60)/H)
    a_D = -1 / 2 * rho * V**2 * Cd * S / total_mass

    # Get thrust
    F = thrust(t, a, mprop)

    a_R = 0  # assume no radial perturbations
    a_N = 0  # assume no normal perturbations
    a_T = -F / total_mass  # constrain thrust to -T direction
    a_Tbar = a_T + a_D

    # Calc derivatives
    da_dt = 2 * a**2 * ((e * np.sin(nu) * a_R) + (p / r) * a_Tbar) / h
    de_dt = p / h * (np.sin(nu) * a_R + (np.cos(nu) + (e + np.cos(nu))/(1 + e * np.cos(nu))) * a_Tbar)  # noqa
    di_dt = (r / h) * a_N * np.cos(theta)
    dOmega_dt = (r / h) * a_N * np.sin(theta) / np.sin(i)
    dargp_dt = 1 / (h * e) * (-p * np.cos(nu) * a_R + (p + r) * np.sin(nu) * a_Tbar) - dOmega_dt * np.cos(i)  # noqa
    dnu_dt = h / r**2 - dargp_dt - dOmega_dt * np.cos(i)
    dmprop_dt = -F / c

    return [da_dt, de_dt, di_dt, dOmega_dt, dargp_dt, dnu_dt, dmprop_dt]


class LowThrustOptimization:
    """
    Class for a single satellite's optimization problem

    """
    def __init__(self, sat_id, initial_conditions, target_sma, def_sim_duration):
        """
        Constructor

        Args:
            initial_conditions (List): initial conditions to be integrated
            target_sma (float): target semi-major axis to be reached
            def_sim_duration (float): max propagation time to limit ode solver
        """
        self.sat_id = sat_id
        self.initial_conditions = initial_conditions
        self.target_sma = target_sma
        self.max_sim_duration_s = def_sim_duration

    def integrate_gve_and_mass(self, burn_start_time):
        """
        Wrapper function to conduct solving the equations of motion

        Args:
            burn_start_time (float): start time of burn in seconds from t0

        Returns:
            final_sma (numpy.float64): Final SMA reached by the simulation when
                                       it terminated
            final_mprop (numpy.float64): Final propellant mass
            sol(scipy.integrate._ivp.ivp.OdeResult): solution object from the
                                                     solver
        """

        def get_thrust(t, a, mprop):
            """
            Apply thrust only from burn start time and up to when the target
            is reached

            Args:
                t (float): current time
                a (float): current semi-major axis
                mprop (float): current propellant mass

            Returns:
                (float): thrust value
            """
            if t < burn_start_time or a <= self.target_sma or mprop <= 0:
                return 0
            else:
                return Thrust

        def eom_wrapper(t, y):
            """
            Wrapper for ODE solver
            """
            dydt = equations_of_motion(t, y, get_thrust)
            return dydt

        # Set up ODE solver input
        y0 = self.initial_conditions
        t_bounds = [0, self.max_sim_duration_s]

        # Set up termination events
        def altitude_event(t, y):
            return y[0] - self.target_sma
        altitude_event.terminal = True
        altitude_event.direction = -1

        def tank_empty_event(t, y):
            return y[-1]
        tank_empty_event.terminal = False
        tank_empty_event.direction = -1
        events = [altitude_event, tank_empty_event]

        # Solve equations of motion
        sol = solve_ivp(
            eom_wrapper,
            t_bounds,
            y0,
            events=events,
            method="RK45",
            max_step=max_dt_step_s,
            rtol=1e-8,
            atol=1e-10,
        )
        final_sma = sol.y[0, -1]
        final_mprop = sol.y[-1, -1]
        return final_sma, final_mprop, sol

    def objective(self, burn_start_time):
        """
        Minimize the time between running out of propellant and reaching
        target altitude

        Args:
            burn_start_time (numpy.ndarray): Non-dimensional scaled burn start
                                             time

        Returns:
            (float): Time, in seconds, between propellant depletion and
                     reaching the target de-orbit altitude
        """
        final_sma, final_mprop, sol = self.integrate_gve_and_mass(
            burn_start_time[0] * self.max_sim_duration_s
        )

        # Event times
        tgt_sma_reached_t = sol.t_events[0]
        tank_depleted_t = sol.t_events[1]

        # Deal with remaining mprop > 0 case
        if sol.t_events[1].size == 0:
            tgt_sma_reached_t = tgt_sma_reached_t.item()
            tank_depleted_t = tgt_sma_reached_t + final_mprop / mdot
        else:
            tgt_sma_reached_t = tgt_sma_reached_t.item()
            tank_depleted_t = tank_depleted_t.item()

        time_between_events = abs(tgt_sma_reached_t - tank_depleted_t)
        return time_between_events

    def gradient(self, burn_start_time):
        """
        Compute the gradient of the objective function

        Args:
            burn_start_time (numpy.ndarray): Non-dimensional scaled burn start
                                             time

        Returns:
            (numpy.ndarray): gradient approximation
        """
        return approx_derivative(
            lambda t: np.array([self.objective(t)]),
            burn_start_time
        ).flatten()
