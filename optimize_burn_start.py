#!/usr/bin/env python
"""
@file optimize_burn_start.py
@brief This script uses CyIPOPT to optimize the burn start time for a
       low-thrust maneuver on N de-orbiting satellites such that the
       propellant is depleted at the instant a target altitude
       is reached, if possible.
@author Joel Mueting
@email joel.r.mueting@gmail.com
"""
import click
import cyipopt
import logging as log
import numpy as np
from pathlib import Path
from datetime import (
    timedelta,
    datetime as dt,
)

from utility import (
    DAY2S,
    S2DAY,
    ISO8601Z,
    create_random_init_conds,
    validate_num_sats,
    ensure_directory_exists,
    parse_input_file,
    TestPropagationFailed,
    FailedOptimization,
    t_epoch,
    plot_results_plotly,
    plot_results_matplotlib,
    DEF_SIM_DUR_S,
    FINAL_PROP_TOL,
    SOLVER_TOL_S,
    SOLVER_ACC_N_ITER,
    init_conds_example_fn,
)
from orbital_motion import (
    R_earth,
    LowThrustOptimization,
)

# Logging set up
log.basicConfig(
    level=log.DEBUG,
    format='%(asctime)s %(levelname)s: %(message)s',
    datefmt='%H:%M:%S'
)
log.getLogger("matplotlib").setLevel(log.WARNING)

# Target conditions
a_target = R_earth + (100 * 1e3)  # m

# Optimization parameters
burn_start_time_guess_s = 5.0 * DAY2S
sma_target_tol = 50  # m
sma_target_lb = a_target - sma_target_tol
sma_target_ub = a_target + sma_target_tol


def run_optimization(problem, output_dir):
    """
    Optimization wrapper function that tests for non-optimizable cases,
    tunes optimzation input params, runs IPOPT for cases that are optimizable,
    tests that the optimizer truly found a solution that meets the desired
    condition: propellant depletion at the point that the target sma is
    reached, and finally simulates and plots the optimal case.

    Args:
        problem (LowThrustOptimization): optimzation problem object,
        output_dir (Path): Path object for output directory
    """
    m_prop0 = problem.initial_conditions[-1]

    # Determing max propagation time from no-thrust case
    log.info("Determining max propgation time to set...")
    final_sma, final_mprop, sol = problem.integrate_gve_and_mass(DEF_SIM_DUR_S)
    target_reached = sma_target_lb < final_sma and final_sma <= sma_target_ub
    if not target_reached:
        log.error("Target SMA not reached. Check model propagation")
        raise TestPropagationFailed
    elif final_mprop != m_prop0:
        log.error("Thrust applied in no-thrust case. Check sim")
        raise TestPropagationFailed
    t_to_tgt_s = sol.t_events[0].item()
    problem.max_sim_duration_s = t_to_tgt_s + 1/S2DAY
    log.info(
        f"Target SMA reached in {round(t_to_tgt_s * S2DAY, 1)} days "
        "in no-thrust case. Setting max propagation time to "
        f"{round(problem.max_sim_duration_s * S2DAY, 1)} days"
    )

    # Apply scaling to decision variable bounds and guess
    burn_start_time_guess = \
        burn_start_time_guess_s / problem.max_sim_duration_s
    burn_start_lb = 0
    burn_start_ub = 1

    # Test initial conditions to see if you have a trivial case
    trivial_case = False
    final_sma, final_mprop, final_sol = problem.integrate_gve_and_mass(0.0)
    target_reached = sma_target_lb < final_sma and final_sma <= sma_target_ub
    if not target_reached:
        log.error("Target sma not reached. Check model propagation")
        raise
    elif abs(final_mprop) > FINAL_PROP_TOL:
        t_tgt_reached_s = final_sol.t_events[0].item()
        t_tgt_reached_ISO = dt.strftime(
            dt.strptime(t_epoch, ISO8601Z) +
            timedelta(seconds=t_tgt_reached_s),
            ISO8601Z
        )
        log.info("Problem is trivial - Skipping optimization.")
        log.info(f"Simulation start epoch: {t_epoch}")
        log.info(f"Target SMA reached at {t_tgt_reached_ISO}")
        log.info("Propellant remaining at target SMA: "
                 f"{round(final_mprop, 4)} kg")
        log.info("Burn start time: 0 sec after t0")
        trivial_case = True

    if not trivial_case:
        log.info("Problem is optimizable - Running optimization...")
        opt = cyipopt.Problem(
            n=1,
            m=0,
            problem_obj=problem,
            lb=[burn_start_lb],
            ub=[burn_start_ub],
        )
        opt.add_option('tol', SOLVER_TOL_S)
        opt.add_option('acceptable_tol', SOLVER_TOL_S)
        opt.add_option('acceptable_iter', SOLVER_ACC_N_ITER)

        # Initial guess for burn start time
        # 0.0 can cause issues with gradient calc
        if burn_start_time_guess == 0:
            burn_start_time_guess = 1e-3
        initial_guess = np.array([burn_start_time_guess])

        # Solve the optimization problem
        solution = opt.solve(initial_guess)
        opt_burn_start_s = solution[0].item() * problem.max_sim_duration_s
        opt_burn_start_min = opt_burn_start_s / 60

        # Propagate optimal solution
        final_sma, final_mprop, final_sol = \
            problem.integrate_gve_and_mass(opt_burn_start_s)
        t_at_tgt_sma = sol.t_events[0].item()
        if final_sol.t_events[1].size == 0 and abs(final_mprop) <= FINAL_PROP_TOL:  # noqa
            t_tank_empty = t_at_tgt_sma
        elif final_sol.t_events[1].size == 0 and abs(final_mprop) > FINAL_PROP_TOL:  # noqa
            log.error(
                "Final prop mass after optimization is above tolerance: "
                f"{abs(final_mprop)} > {FINAL_PROP_TOL}"
            )
            raise FailedOptimization
        else:
            t_tank_empty = final_sol.t_events[1].item()

        # Log result
        t_burn_start_ISO = dt.strftime(
            dt.strptime(t_epoch, ISO8601Z) +
            timedelta(seconds=opt_burn_start_s),
            ISO8601Z
        )
        t_at_tgt_sma_ISO = dt.strftime(
            dt.strptime(t_epoch, ISO8601Z) +
            timedelta(seconds=t_at_tgt_sma),
            ISO8601Z
        )
        burn_duration_min = (t_tank_empty - opt_burn_start_s) / 60
        log.info(f"Simulation start epoch: {t_epoch}")
        log.info(f"Optimal burn start time: {t_burn_start_ISO}")
        log.info("Optimal burn start time after t0: "
                 f"{round(opt_burn_start_min, 1)} minutes")
        log.info(f"Target SMA reached at {t_at_tgt_sma_ISO}")
        log.info(f"Propellant mass at target SMA: {round(final_mprop, 4)} kg")
        log.info(f"Burn duration: {round(burn_duration_min, 1)} minutes")

    # Plot results
    plot_results_plotly(problem, final_sol, output_dir)  # HTML
    plot_results_matplotlib(problem, final_sol, output_dir)  # PNG


@click.command()
@click.option(
    '--input_json',
    '--input-json',
    type=click.STRING,
    required=False,
    default=None,
)
@click.option(
    '--output_dir',
    '--output-dir',
    type=click.STRING,
    help="Specify path to working directory",
    default="results",
    required=False
)
@click.option(
    '--num_sats',
    '--num-sats',
    type=click.STRING,
    callback=validate_num_sats,
    help="Number of sats to simulate with randomly sampled initial conditions",
    default=None,
    required=False
)
def main(input_json, output_dir, num_sats):
    # Set up working dir to save results
    output_dir_p = Path(output_dir)
    ensure_directory_exists(output_dir_p)

    no_inputs_given = (not input_json) and (not num_sats)

    if input_json or no_inputs_given:
        if no_inputs_given:
            log.warning("No inputs given, using example input file: "
                        f"{init_conds_example_fn}")
            input_json = init_conds_example_fn

        # Ensure file exists
        input_json_p = Path(input_json)
        if not input_json_p.exists() or not input_json_p.is_file():
            raise FileNotFoundError(f"File not found: {input_json_p}")

        # Convert initial conditions from json
        init_conds = parse_input_file(input_json_p)

        # Instantiate optimal control problems
        opt_problems = []
        for sat_id, init_cond in init_conds.items():
            p = LowThrustOptimization(sat_id, init_cond, a_target,
                                      DEF_SIM_DUR_S)
            opt_problems.append(p)

    else:
        # Get initial conditions from random uniform distributions
        init_conds = create_random_init_conds(num_sats)

        # Instantiate optimal control problems
        opt_problems = []
        for i in range(num_sats):
            init_cond = init_conds[i]
            sat_id = f"sat_{i+1}"
            p = LowThrustOptimization(sat_id, init_cond, a_target,
                                      DEF_SIM_DUR_S)
            opt_problems.append(p)

    # Attempt to solve each problem:
    for ind, problem in enumerate(opt_problems):
        try:
            log.info(
                f"Solving sat number {problem.sat_id} "
                f"with initial conditions: {problem.initial_conditions}"
            )
            run_optimization(problem, output_dir_p)
        except (TestPropagationFailed, FailedOptimization) as e:
            log.error("Optimization problem failed with the following "
                      f"exception {e}")
            continue


if __name__ == "__main__":
    main()
