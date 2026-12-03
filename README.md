# Partial post-selection of quantum jumps

This package simulates an open chain of monitored free fermions. It measures the conditional mutual information (CMI) of individual quantum trajectories and estimates its mean in an ensemble where a record with `N` clicks has relative weight `ζᴺ`. The [data directory](data/README.md) contains the population means and supplementary measurements.

## Run one population

With Python 3.10 or later, run the following from the directory containing `pyproject.toml`.

```sh
python -m pip install .
python -m pps_qj.simulate --size 8 --coupling 0.30 --zeta 0.60 \
    --clones 16 --time 8 --observation-interval 2 --seed 123 --output example-run
```

This example evolves 16 clones of an eight-site chain to time 8. Use a new output directory for each run. Changing the seed gives an independent population at the same parameters.

| Argument | Meaning |
| --- | --- |
| `--size` | Number of sites, a positive multiple of four. The initial state is the alternating Néel product state. |
| `--coupling` | Bond-monitoring strength λ, between 0 and 1. In the chosen time units the monitoring coefficient is α = λ and the hopping amplitude is w = 1 − λ. |
| `--zeta` | Record weight per click, 0 < ζ ≤ 1. At ζ = 1 the trajectories follow the physical jump process. |
| `--clones` | Number of trajectories in one population. |
| `--time` | Final evolution time T. |
| `--observation-interval` | Spacing between requested measurements, default 8. The final time is always included. Each target must fall in a distinct cloning window. |
| `--seed`, `--output` | Nonnegative integer seed and directory for the run's files. |

## How a measurement is formed

1. **Evolve each clone.** The guide multiplies the physical click rate by ζ. Between clicks, the state evolves under the physical no-click generator. The simulator samples the waiting time from the survival probability and chooses the bond in proportion to its instantaneous click rate. See [Gaussian evolution](pps_qj/gaussian_backend.py).
2. **Weight the clones at the window boundary.** If ΔΛ is the integral of a clone's physical click rate over this window, its weight is exp[−(1−ζ)ΔΛ]. At an observation time, the simulator computes the CMI of each state and averages those values with the normalized weights. See [population evolution](pps_qj/population.py).
3. **Select the next population.** For ζ < 1, systematic resampling draws parents according to those weights. Offspring start the next window with equal weights and independent random streams. At ζ = 1 all weights are equal and each trajectory continues independently.

To compute CMI, divide the chain from left to right into equal quarters A, B, C and D. The observable is **I(A:C|B) = S(AB) + S(BC) − S(B) − S(ABC)**. Each entropy is evaluated in bits from the trajectory's restricted Majorana covariance matrix. See [measurement code](pps_qj/measurements.py).

## Read the output

- `parameters.json` records the inputs for the population.
- `checkpoints.csv` records each requested `target_time` and the actual observation `time`, the end of the first cloning window at or after the target. `pre_CMI` is the weighted mean used for the reported observable. `post_CMI` is the mean after the parent draw. `log_normalizer` is the cumulative sum of the logarithm of each window's mean unnormalized weight.
- `summary.json` contains the inputs and three time averages of `pre_CMI`. The full, early and late intervals are (T/2, T], (T/2, 3T/4] and (3T/4, T], respectively. Each checkpoint is assigned by its target time. An interval with no observation has value `null`.
