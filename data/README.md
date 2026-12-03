# Measurement data

## Population CMI

Each of the 2,501 rows in `populations.csv` represents one independently seeded population evolved to T = 512. The measurements cover fourteen values of ζ from 0.10 to 1. All CMI values are in bits.

| Column | Meaning |
| --- | --- |
| `arm` | `survey` is the main coupling scan (1,889 populations). `refinement` is the denser scan at ζ = 0.10 (396). `nc_check` varies the number of clones (216). Use this column to distinguish measurements made under different protocols. |
| `zeta`, `lam` | Per-click record weight ζ and bond-monitoring strength λ. |
| `L`, `N_c` | Number of physical sites and number of clones in this population. |
| `T`, `seed` | Final evolution time and independent population seed. Read the seed as an integer or text to preserve every digit. |
| `CMI_full` | Mean weighted pre-selection CMI over 256 < t ≤ 512. |
| `CMI_early`, `CMI_late` | Means from the same population over 256 < t ≤ 384 and 384 < t ≤ 512, respectively. |

For a mean at a given strength, coupling, size and protocol, give each independent population equal weight. The early and late columns of one row are paired observations.

## Supplementary measurements

- `acceptance.csv` gives the log of the estimated record-acceptance probability (`ln_Z_hat`) at two times for each of eight populations. The `seed` links to the corresponding CMI row. `target_time` is the requested observation time, `time` is the actual time and `window` counts completed cloning windows.
- `commuting_cmi_replicates.csv` gives endpoint CMI estimates for an eight-site chain with w = 0, α = 1, ζ = 0.40 and T = 2. Each column has 1,200 independent population estimates. `born_terminal` uses 326 trajectories weighted at the endpoint. `matched_guided` uses 128 clones and four selection windows. The two columns use independent random draws.
