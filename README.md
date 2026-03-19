# Low-thrust Optimization Problem

This is a self-contained direct method low-thrust planning demo for the simple case of deorbiting a satellite. The program will find the optimal burn start time such that the propellant mass is depleted by the time the target de-orbit altitude of 100 km is reached. This is a toy problem meant to demonstrate how to set this problem up such that the nonlinear optimization solver IPOPT can be used to solve for the optimal burn start time that satisfies the given constraints. 

The program will solve this low-thrust problem for a set of N satellites with initial orbit conditions defined either in an input json or the initial conditions can be randomly chosen. The dynamics are modeled using Gauss Variational Equations, a simplified atmospheric drag model, and simple low-thrust prop system model. Due to the model's simplicity, the randomized initial conditions are constrained to allow the solver to find an interesting solution. Satellites that start at too high of an altitude above the target de-orbit altitude of 100 km will cause the program to run for too long and satellites that have too large of propellant mass will result in the trivial solution in which it is impossible to expend all of the propellant by the time the target altitude is reached. If using the json input method, it is recommended to keep the following parameters roughly within these constraints:

```
200 km <= altitude <= 210 km
0.001 <= ecc <= 0.01
0.1 kg <= propellant mass <= 0.5 kg
```

Below is a description of the included files and instructions for building and running the optimization.

---

## File Overview

- **`optimze_burn_start.py`**  
  Entry point to the optimization program.
  
- **`orbital_motion.py`**  
  Contains the equations of motion and formulates the optimal control problem.

- **`utility.py`**  
  Supplemental utility functions and global optimizer settings

- **`Dockerfile`**  
  Used to set up the Docker container.

- **`README`**  
  This file.

- **`environment.yml`**  
  Used during Docker image creation to specify environment dependencies.

- **`fleet_initial_conditions.json`**  
  Example input file used by `optimze_burn_start.py`.

---

## Building the Docker Image and Running the Container

To build the Docker image, use the following command:

```
docker build -t low-thrust-image .
```
The image is just over 2.0 Gb due to the optimizer CyIPOPT. Build should only take a few minutes.

To run the container, navigate to the `low_thrust_planner` directory and run the following command:

```
docker run --rm -it -v "$(pwd)":/app low-thrust-image
```
This will bind mount your current dir to the container so you can make code changes and test them live as well as more easily access the `results` dir where output plots will be saved.

## Running the Program

You can easily run optimze_burn_start.py via its CLI. The format is

```
python optimize_burn_start.py <input file> <options>
```

You can either supply an input file as an argument or select options that will run the program for N number of sats with randomized initial conditions. Run `python optimize_burn_start.py --help` for more information on the options

To run the program straight out of the box using the example input file, simply run the following command. 

```
python optimize_burn_start.py
```
This should run using the example input json provided as long as the filename wasn't changed. Else you can run the the program with the input json explicitly with:
```
python optimize_burn_start.py fleet_initial_conditions.json
```

To run the program using random initial orbit conditions, run
```
python optimize_burn_start.py --num_sats <INTEGER NUMBER OF SATELLITES>
```

The program will print the optimization results to the screen and save plots of each satellites propellant mass and semi-major axis time histories in the `results` directory.


The example file `fleet_initial_conditions.json` contains the initial conditions for three satellites.
You can create your own input file using that file's format. Below is an example of a single entry. Please note the suggestd constraints on the values `a_km`, `e`, and `m_prop_kg` given above.
```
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
```