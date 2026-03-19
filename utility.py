import numpy as np
import click
import logging as log
import shutil
import json
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from datetime import (
    timedelta,
    datetime as dt,
)
from plotly.subplots import make_subplots
from orbital_motion import (
    R_earth
)

# Conversion constants
ISO8601Z = "%Y-%m-%dT%H:%M:%SZ"
S2DAY = 1 / 86400
DAY2S = 1 / S2DAY
M2KM = 1e-3
KM2M = 1e3

# Initial condition limitations for uniform distributions
NUM_SATS_MAX = 6
a_min_m = 200 * KM2M + R_earth
a_max_m = 210 * KM2M + R_earth
e_min = 0.0001
e_max = 0.001
i_min_rad = np.radians(-90)
i_max_rad = np.radians(90)
Omega_min_rad = np.radians(0)
Omega_max_rad = np.radians(360)
argp_min_rad = np.radians(0)
argp_max_rad = np.radians(360)
nu_min_rad = np.radians(0)
nu_max_rad = np.radians(360)
m_prop_min_kg = 0.1
m_prop_max_kg = 0.5

# Optimizer Constraints
DEF_SIM_DUR_S = 4e8  # Maximum propagation time allowed
FINAL_PROP_TOL = 1e-5  # Final propellant mass tolerance
SOLVER_TOL_S = 1.0
SOLVER_ACC_N_ITER = 6

# Constant initial conditions
t_epoch = "2026-01-01T00:00:00Z"

# Default input file
init_conds_example_fn = "fleet_initial_conditions.json"


class TestPropagationFailed(Exception):
    """
    Custom exception for when the first test propagation fails.
    This indicates problems with your initial conditions or
    problem set up
    """
    pass


class FailedOptimization(Exception):
    """
    Custom exception for when optimizer runs, thinks it's found an
    optimal solution, but propellant mass at target orbit is
    greater than allowable tolerance
    """
    pass


class BadInput(Exception):
    """
    Custom exception when the CLI recieves bad input
    """
    pass


def ensure_directory_exists(directory):
    """
    Handle data directory setting interactively to prevent accidental data
    deletion

    Args:
        directory (Path): Path object
    """
    if not directory.exists():
        directory.mkdir(parents=True)
    elif any(directory.iterdir()):
        log.warning(f"Directory {directory} is not empty!")
        if click.confirm(
            "Continuing will delete all data in this directory."
            "Do you want to proceed?"
        ):
            shutil.rmtree(directory)
            directory.mkdir(parents=True)
        else:
            click.echo("Program aborted.")
            exit(1)


def validate_num_sats(ctx, param, value):
    if value is None:
        return None

    try:
        value = int(value)
    except ValueError:
        raise click.BadParameter("Must be an integer or 'none'")

    if value > NUM_SATS_MAX:
        raise click.BadParameter(
            f"num_sats must not exceed {NUM_SATS_MAX}. You provided {value}."
        )

    if value <= 0:
        raise click.BadParameter("Must be a positive integer")

    return value


def parse_input_file(input_json):
    """
    Loads and converts initial conditions from json input.
    Json should be of the format:
    [{
        "sat_1":
            {
                "a_km": 6578.1363,
                "e": 1e-4,
                "i_deg": 97.5,
                "raan_deg": 100,
                "argp_deg": 200,
                "true_anom_deg": 50,
                "m_prop_kg": 1
            }
    }]
    """
    with input_json.open('r') as file:
        data = json.load(file)

    parsed_input = {}
    for sat_id, entry in data.items():
        init_cond = np.array([
            entry['a_km'] * KM2M,
            entry['e'],
            np.radians(entry['i_deg']),
            np.radians(entry['raan_deg']),
            np.radians(entry['argp_deg']),
            np.radians(entry['true_anom_deg']),
            entry['m_prop_kg']
            ])
        parsed_input[sat_id] = init_cond

    return parsed_input


def create_random_init_conds(num_sats):
    """
    Randomly sample initial conditions from uniform distributions

    Args:
        num_sats (int): number of sats

    Returns:
        (numpy.ndarray): matrix of initial conditions
    """
    a0 = np.random.uniform(a_min_m, a_max_m, num_sats)
    e0 = np.random.uniform(e_min, e_max, num_sats)
    i0 = np.random.uniform(i_min_rad, i_max_rad, num_sats)
    Omega0 = np.random.uniform(Omega_min_rad, Omega_max_rad, num_sats)
    argp0 = np.random.uniform(argp_min_rad, argp_max_rad, num_sats)
    nu0 = np.random.uniform(nu_min_rad, nu_max_rad, num_sats)
    m_prop0 = np.random.uniform(m_prop_min_kg, m_prop_max_kg, num_sats)

    return np.column_stack([a0, e0, i0, Omega0, argp0, nu0, m_prop0])


def plot_results_plotly(problem, sol, output_dir):
    """
    Plots time history of SMA and propellant mass for a given
    data set

    Args:
        problem (LowThrustOptimization): optimzation problem object,
        sol: sol(scipy.integrate._ivp.ivp.OdeResult): solution object from the
                                                      ode solver
    """
    m_prop0 = problem.initial_conditions[-1]
    a_hist = sol.y[0] * 1e-3  # km
    mprop_hist = sol.y[-1]
    tvec = [dt.strptime(t_epoch, ISO8601Z) + timedelta(seconds=t)
            for t in sol.t]
    fig = go.Figure()
    fig = make_subplots(rows=2,
                        cols=1,
                        subplot_titles=(
                            "Semi-major Axis (km)",
                            "Propellant Mass (kg)"
                        ))
    fig.add_trace(
        go.Scatter(
            x=tvec,
            y=a_hist,
            mode='lines',
            name='sma (km)',
            showlegend=False
        ), row=1, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=tvec,
            y=mprop_hist,
            mode='lines',
            name='sma (km)',
            showlegend=False
        ), row=2, col=1
    )
    fig.update_yaxes(range=[0, m_prop0], row=2, col=1)

    # Save file
    html_fn = \
        output_dir / f"{problem.sat_id}_profile.html"
    fig.write_html(str(html_fn))
    log.info(f"plot files saved to {str(output_dir)}")


def plot_results_matplotlib(problem, sol, output_dir):
    """
    Plots time history of SMA and propellant mass using matplotlib
    and saves as PNG

    rgs:
        problem (LowThrustOptimization): optimzation problem object,
        sol: sol(scipy.integrate._ivp.ivp.OdeResult): solution object from the
                                                      ode solver
    """
    m_prop0 = problem.initial_conditions[-1]
    a_hist = sol.y[0] * 1e-3  # km
    mprop_hist = sol.y[-1]

    tvec = [
        dt.strptime(t_epoch, ISO8601Z) + timedelta(seconds=t)
        for t in sol.t
    ]

    # Create subplots
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # SMA plot
    axes[0].plot(tvec, a_hist)
    axes[0].set_title("Semi-major Axis (km)")
    axes[0].set_ylabel("km")
    axes[0].grid(True)

    # Propellant mass plot
    axes[1].plot(tvec, mprop_hist)
    axes[1].set_title("Propellant Mass (kg)")
    axes[1].set_ylabel("kg")
    axes[1].set_ylim(0, m_prop0)
    axes[1].grid(True)

    # Formatting
    axes[1].set_xlabel("Time")
    fig.autofmt_xdate()

    # Save file
    png_fn = output_dir / f"{problem.sat_id}_profile.png"
    plt.tight_layout()
    plt.savefig(png_fn, dpi=150)
    plt.close(fig)
    log.info(f"plot file saved to {str(png_fn)}")
