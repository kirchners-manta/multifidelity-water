# mfwater
---

[![CI](https://github.com/kirchners-manta/multifidelity-water/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/kirchners-manta/multifidelity-water/actions/workflows/ci.yaml)
[![codecov](https://codecov.io/gh/kirchners-manta/multifidelity-water/branch/main/graph/badge.svg)](https://codecov.io/gh/kirchners-manta/multifidelity-water)
[![Paper I](https://img.shields.io/badge/Paper%20I-J.%20Chem.%20Phys.%202026-informational.svg)](https://doi.org/10.1063/5.0308381)
[![Paper II](https://img.shields.io/badge/Paper%20II-in%20preparation-lightgrey.svg)](#reference)
![Python versions](https://img.shields.io/badge/python-3.12%20|%203.13%20|%203.14-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-2a6db2.svg)](https://mypy-lang.org/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)

A program to perform multifidelity Monte Carlo (MFMC) molecular dynamics (MD) simulations of the diffusion coefficient of water.
The MFMC scheme is based on the work of [Peherstorfer *et al.*](https://doi.org/10.1137/15M1046472)

## Installation
The tool can be installed using `pip`:
```bash
git clone git@github.com:kirchners-manta/multifidelity-water.git
cd multifidelity-water
pip install .
```
The package metadata, dependencies and tool settings are all in `pyproject.toml`.
For development, install the conda environment with `conda env create -f environment.yaml` (conda-forge only) and then `pip install -e .`.

## Usage
The tool can be used from the command line:
```bash
mfwater -h
```
will show the help message including the available commands and options.
The main option of the program is the algorithm to be executed, which can be selected using the `-a` option.
As of now, the available algorithms are:
- `build`: Build an `.hdf5` file containing the models and their parameters as requested by the user through the command line (using default values if not specified).
- `chemmod-prep`: Preparations for the chemical model (i.e., generating input files for [LAMMPS](https://www.lammps.org/), currently only for the [OPC3](https://doi.org/10.1063/1.4960175) force field).
- `chemmod-post`: Postprocessing of the chemical model (i.e., calculating the MSD and the diffusion coefficient)
- `mfmc-prep`: Calculating the correlations between the models.
- `model-select`: Selects optimal models for the MFMC algorithm based on their correlations and costs.
- `eval-estimator`: Estimates the optimal number of evaluations for the selected models.
*Note*: After the `eval-estimator` step, the `chemmodel-prep` and `chemmod-post` steps need to be repeated with the selected models.
After that, the `mfmc` step can be executed.
- `mfmc`: Computes the MFMC estimator.
- `markov-chain`: Multifidelity delayed acceptance MCMC (MFDA) for calibrating force field parameters, see [markov-chain](#markov-chain).
- `mfmc-run`: The whole paper-I forward workflow (calibration, selection, allocation, evaluation, MFMC estimator) in resumable, multi-job SLURM runs, see [mfmc-run](#mfmc-run). `mfmc-jobscript` writes its job script.
- `mfda-smoke`: Runs a single forward evaluation (no MCMC), to test the external programs.
- `mfda-ncpu`: Prints the number of CPUs needed for the chosen number of chains.

For a detailed description of the algorithms, see the [Algorithms](#algorithms) section below.

As the number of options is large, all options can also be given in a [TOML](https://toml.io/en/) configuration file, which is read with `-c`/`--config`:
```bash
mfwater -c my_config.toml
```
The keys are the long option names without the leading dashes (`molecules`, `mcchainlength`, `forward-model`, ...; `-` and `_` are interchangeable), or the short options' names `algorithm`, `input` and `output`. Lists are TOML arrays, flags are booleans:
```toml
algorithm     = "markov-chain"
forward-model = "md"
models        = 3
molecules     = [1000, 500, 100]
mcchainlength = 1000
mcburnin      = 100
params        = "lj"
orthoboxy     = false
seed          = 1
```
**Note:** Options in the configuration file override options given on the command line (and the defaults). Values are checked like on the command line, and unknown keys are rejected. A `false` flag does not switch off a flag given on the command line.
The file overrides the command line on purpose: it is the record of what was run (a copy is stored in the `--workdir` of `markov-chain`).
The algorithm is the one exception, because a silent override could start a long run instead of the command you meant. If `-a` and the key `algorithm` name different algorithms, the program stops with an error before anything runs. The same algorithm in both places is fine, and so is either place alone.
The options `--forward-model` and `--workdir` have no fixed default for all commands. `--forward-model` has none, and the commands that use it (`markov-chain`, `mfmc-run`, `mfda-smoke`) or prepare such a run (`mfda-jobscript`, `mfmc-jobscript`) stop with an error if it is missing; the other commands, including `mfda-ncpu`, work without it. The default of `--workdir` depends on the command: `./mfda_run` for `markov-chain` and its helpers, and the current directory `.` for `mfmc-run` and `mfmc-jobscript`. The manifest of a run stores the resolved values.
A helper command may be combined with the TOML file of the run it belongs to, and then the helper runs: `mfda-jobscript` and `mfda-ncpu` with a file that names `markov-chain`, and `mfmc-jobscript` with a file that names `mfmc-run`. `mfda-smoke` is not a helper in this sense, because it writes into the `smoke` directory inside the `--workdir` of the run.

The program operates on HDF5 files containing information on the models, which can for example be inspected using the `h5dump` command, e.g., like:
```bash
h5dump -n 1 somefile.hdf5
```

## Algorithms

### build
This algorithm builds the input file for the entire procedure.
The number of models, molecules and evaluations can be specified using the `--models`, `--molecules` and `--evals` options, respectively, where the latter two expect a list of integers of the same length as the number of models.
`-o` specifies the output file name (suffix `.hdf5` is recommended).
```bash
mfwater -a build --models 3 --molecules 128 64 32 --evals 50 50 50 -o blub.hdf5
```
will produce a file `blub.hdf5` with 3 models, 128 molecules for the first model, 64 for the second and 32 for the third, each with 50 evaluations and the following output:
```
Input file 'blub.hdf5' created with the following settings:
Model        Mols         Evals
-------------------------------
model_1       128            50
model_2        64            50
model_3        32            50
```
After the `build` step, the input file will have the following structure (inspecting it with `h5dump -n 1 blub.hdf5`):
```
HDF5 "blub.hdf5" {
FILE_CONTENTS {
 group      /
 attribute  /last_algo
 group      /models
 attribute  /models/n_models
 group      /models/model_1
 attribute  /models/model_1/n_evals
 attribute  /models/model_1/n_molecules
 group      /models/model_2
 attribute  /models/model_2/n_evals
 attribute  /models/model_2/n_molecules
 group      /models/model_3
 attribute  /models/model_3/n_evals
 attribute  /models/model_3/n_molecules
 }
}
```
where `models` and `model_{n}` are groups and `n_models` is an attribute of the `models` group.
Every `model_{n}` group has attributes `n_molecules` and `n_evals` (the number of molecules and evaluations for the model).
Additionally, the `last_algo` attribute is added to the root group, which stores the name of the last executed algorithm and checks whether a new algorithm can be executed on the input file.

The `build` algorithm can be executed several times. If the output file already exists, the user is asked whether to overwrite it, but only in an interactive session; in a batch job, a pipe or any other session without a terminal, `build` refuses and leaves the file untouched.

### chemmod-prep
This algorithm generates the directories and input files for the MD simualtion using LAMMPS for each model and evaluation.
To do so, it uses template input files available [here](./src//mfwater//algo_chemical_model/data/), modifies them accordingly, and uses [fftool](https://github.com/paduagroup/fftool) and [packmol](https://m3g.github.io/packmol/) to create the LAMMPS data files.
Specifically, the program draws random Lennard-Jones (LJ) parameters from a Gaussian distribution centered at the original values of the OPC3 force field with a standard deviation of 1/300 of the original value for $\epsilon$ and $\sigma$ (`--params lj`), or draws the oxygen partial charge with a standard deviation of 1/50 of its value and sets $q_\text{H} = -q_\text{O}/2$ (`--params q`).
The option `--params lj-q` perturbs both; paper I never perturbs both at once.
Additionally, random seeds are generated for the LAMMPS velocity command and the PACKMOL input file.
The random number generator is seeded with `--seed` (a random seed is drawn, printed and stored if the option is omitted); the seed is stored as attribute `seed` of the `models` group, so the sampled parameters and seeds can be reproduced.

It is important to note that the program will draw $n_\text{max}$ random LJ parameters where $n_\text{max}$ is the maximum number of evaluations of all models.
These parameters (and the random seeds) are stored as datasets of the `models` group in the input file.
Models with $n < n_\text{max}$ evaluations will use the first $n$ parameters for their evaluations.

The algorithm can be executed with the following command:
```bash
mfwater -a chemmodel-prep -i blub.hdf5
```
where `blub.hdf5` is the input file created in the `build` step.
The file structure will be modified to include the LJ parameters and the random seeds as datasets in the `models` group.
```
HDF5 "blub.hdf5" {
FILE_CONTENTS {
 group      /
 attribute  /last_algo
 group      /models
 attribute  /models/n_models
 dataset    /models/lj_params
 group      /models/model_1
 attribute  /models/model_1/n_evals
 attribute  /models/model_1/n_molecules
 group      /models/model_2
 ...
 dataset    /models/seeds
 }
}
```
A directory `models` will be created in the current working directory, containing subdirectories for each model and evaluation.
In each evaluattion subdirectory, a simulation input folder `siminp` will be created, containing the LAMMPS input files and a runscript for the [Marvin cluster](https://www.hpc.uni-bonn.de/en/systems/marvin) at University of Bonn.

Optionally, instead of cubic simulation boxes (which is the default), the user can request tetragonal boxes in the [OrthoBoXY](https://doi.org/10.1021/acs.jpcb.3c04492) style by specifying the `--orthoboxy` option.

After executing the `chemmod-prep` algorithm, the user can run the simulations in parallel on the cluster (not included in this code).
When completed, the mean squared displacement (MSD) and the diffusion coefficient can be calculated using [TRAVIS](http://www.travis-analyzer.de/) and [msdiff](https://github.com/kirchners-manta/msdiff) (not included in this code).
Please note that when specifying the `--orthoboxy` option, the TRAVIS and msdiff analyses have to be adjusted accordingly, as the simulation box is not cubic anymore.

The evaluations are created below `--models-dir` (default `models`).
The `chemmodel-prep` algorithm cannot be executed several times on the same input file, as it would draw new random parameters.
It also refuses to run if the `siminp`, `simout` or `msd` directory of one of its evaluations already exists (for example from the calibration phase), and nothing is deleted or overwritten. Use a new `--models-dir` for every phase, and pass the same directory to `chemmodel-post`. `fftool` and `packmol` are called without a shell.

### chemmod-post
This algorithm postprocesses the results of the MD simulations.
```bash
mfwater -a chemmodel-post -i big_oms.hdf5 --models-dir models
```
It looks for the output files of LAMMPS and msdiff in the `simout/log.lammps` and `msd/msdiff_out.csv` folders/files of the models and evaluations directories, to extract the computation time and the diffusion coefficient, respectively.
For each model, the dataset `diffusion_coeff` is added to the model group, containing the diffusion coefficient (in $10^{-12}\,\text{m}^2\,\text{s}^{-1}$) for each evaluation.
Additionally, each model will be given an attibute `computation_time` with the averaged cost of the evaluations in core-seconds: the LAMMPS `Total wall time` multiplied by the number of MPI ranks, read from the log of that evaluation only. An unfinished log (no `Total wall time` line) is an error.
The LJ parameters and partial charges printed in each LAMMPS log must agree with the stored ones, otherwise the algorithm stops with the model and evaluation number. (Files in the old format without partial charges skip the charge check with a warning.)
The expected file structure after executing the `chemmod-post` algorithm is:
```
HDF5 "blub.hdf5" {
FILE_CONTENTS {
 group      /
 attribute  /last_algo
 group      /models
 attribute  /models/n_models
 dataset    /models/lj_params
 group      /models/model_1
 attribute  /models/model_1/computation_time
 attribute  /models/model_1/n_evals
 attribute  /models/model_1/n_molecules
 dataset    /models/model_1/diffusion_coeff
 group      /models/model_2
 ...
 dataset    /models/seeds
 }
}
```
The `chemmodel-post` algorithm can be executed several times on the same input file, but it will overwrite the existing datasets and attributes.

### mfmc-prep
This algorithm calculates the mean and standard deviation of the diffusion coefficients for each model and stores them as attributes `mean` and `std` in the respective model group.
Based on that, the correlations between the models are calculated and stored as attribute `correlation` in the respective model group.

The models are ordered by decreasing number of molecules (the first one is the high-fidelity model), never by the alphabetical order of the HDF5 group names, so ten or more models work.
The statistics are computed by `mfwater.mfmc_core` (standard deviation and correlation with `ddof = 0`).

The algorithm can be executed with the following command (using a difrerent input file with six models):
```bash
mfwater -a mfmc-prep -i big.hdf5
```
and will yield something like this:
```
MFMC preparation:
Model        Mols         Evals          Mean           Std   Correlation
-------------------------------------------------------------------------
model_1      1024          1000   2281.568604    666.583191      1.000000
model_2       512          1000   2217.837891    648.927795      0.995251
model_3       256          1000   2133.094727    624.330750      0.992927
model_4       128          1000   2036.662231    601.401062      0.986987
model_5        64          1000   1900.939941    575.116638      0.981722
model_6        32          1000   1772.538452    507.623077      0.964130
```
The file structure after executing the `mfmc-prep` algorithm will be:
```
HDF5 "big.hdf5" {
FILE_CONTENTS {
 group      /
 attribute  /last_algo
 group      /models
 attribute  /models/n_models
 dataset    /models/lj_params
 group      /models/model_1
 attribute  /models/model_1/computation_time
 attribute  /models/model_1/correlation
 attribute  /models/model_1/mean
 attribute  /models/model_1/n_evals
 attribute  /models/model_1/n_molecules
 attribute  /models/model_1/std
 dataset    /models/model_1/diffusion_coeff
 group      /models/model_2
 ...
 dataset    /models/seeds
 }
}
```
The `mfmc-prep` algorithm can be executed several times on the same input file, but it will overwrite the existing attributes.

### model-select
This algorithm selects the optimal models for the MFMC algorithm based on their correlations and costs (computation time).
It will create a new input file with the selected models and their parameters (remaining models will be removed).
For example,
```bash
mfwater -a model-select -i big.hdf5 -o selected_models.hdf5
```
could yield the following output:
```
Optimal models selected and saved to 'big_test.hdf5':
Model        Mols         Evals          Mean           Std
-----------------------------------------------------------
model_1      1024          1000   2281.568604    666.583191
model_2        64          1000   1900.939941    575.116638
model_3        32          1000   1772.538452    507.623077
```
saying that of the previous six models, three (numbers 1, 5, and 6) were selected for the MFMC algorithm, with the latter two being renamed to `model_2` and `model_3`, respectively.

The selected models are renamed `model_1`, `model_2`, ... in the order of decreasing squared correlation, which is the order the following algorithms use.
The output file must not exist: `model-select` refuses to overwrite an existing file (choose another one with `-o`). The input file is not changed.

### eval-estimator
This algorithm estimates the optimal number of evaluations for the selected models.
Based on a computational budget in s, specified by the `--budget` option, it will update the number of evaluations as an attribute `n_evals` to the model group and prepare the input file to be operated by the `chemmod-prep` algorithm.
Therefore, several all old attributes and datasets will be renamed with an `_initial` suffix.
```bash
mfwater -a eval-estimator -i selected_models.hdf5 --budget 1000000
```
could yield the following output:
```
Estimated optimal number of evaluations:
Model        Mols  Evals(init.)   Mean(init.)    Std(init.)   Evals(opt.)
-------------------------------------------------------------------------
model_1      1024          1000   2281.568604    666.583191             7
model_2        64          1000   1900.939941    575.116638            36
model_3        32          1000   1772.538452    507.623077           278
```
The file structure after executing the `eval-estimator` algorithm will be:
```
HDF5 "selected_models.hdf5" {
FILE_CONTENTS {
 group      /
 attribute  /last_algo
 group      /models
 attribute  /models/budget
 attribute  /models/n_models
 dataset    /models/lj_params_initial
 group      /models/model_1
 attribute  /models/model_1/alpha
 attribute  /models/model_1/computation_time_initial
 attribute  /models/model_1/correlation
 attribute  /models/model_1/mean_initial
 attribute  /models/model_1/n_evals
 attribute  /models/model_1/n_evals_initial
 attribute  /models/model_1/n_molecules
 attribute  /models/model_1/std_initial
 dataset    /models/model_1/diffusion_coeff_initial
 group      /models/model_2
 ...
 dataset    /models/seeds_initial
 }
}
```
The `eval-estimator` algorithm cannot be executed several times on the same input file, because some attributes and datasets were renamed with an `_initial` suffix.

After completing the `eval-estimator` step, the `chemmodel-prep` and `chemmod-post` steps need to be repeated with the selected models.

### mfmc
This algorithm computes the MFMC estimator based on the selected models and their results obtained with optimal number of evaluations.
The MFMC estimator, its error and `gamma` are added as attributes `mfmc_estimator`, `mfmc_error` and `gamma` to the input file.
```bash
mfwater -a mfmc -i selected_models.hdf5
```
An exemplary output could be:
```
Calculation of the MFMC estimator:
Model        Mols  Evals(init.)   Mean(init.)    Std(init.)   Evals(opt.)    Mean(opt.)
---------------------------------------------------------------------------------------
model_1      1024          1000   2281.568604    666.583191             7   2325.117920
model_2        64          1000   1900.939941    575.116638            36   1736.157715
model_3        32          1000   1772.538452    507.623077           278   1653.460938
---------------------------------------------------------------------------------------
MFMC Estimator                                                              2194.473635
```
where (`init`) and (`opt`) refer to the initial and optimal values, respectively.
The file structure after executing the `mfmc` algorithm will be:
```
HDF5 "selected_models.hdf5" {
FILE_CONTENTS {
 group      /
 attribute  /last_algo
 group      /models
 attribute  /models/budget
 attribute  /models/gamma
 attribute  /models/mfmc_error
 attribute  /models/mfmc_error_performance_cost
 attribute  /models/mfmc_estimator
 attribute  /models/n_models
 attribute  /models/rmse_cost
 dataset    /models/lj_params
 dataset    /models/lj_params_initial
 group      /models/model_1
 attribute  /models/model_1/alpha
 attribute  /models/model_1/computation_time_initial
 attribute  /models/model_1/correlation
 attribute  /models/model_1/mean
 attribute  /models/model_1/mean_initial
 attribute  /models/model_1/n_evals
 attribute  /models/model_1/n_evals_initial
 attribute  /models/model_1/n_molecules
 attribute  /models/model_1/std_initial
 dataset    /models/model_1/diffusion_coeff
 dataset    /models/model_1/diffusion_coeff_initial
 group      /models/model_2
 ...
 dataset    /models/seeds
 dataset    /models/seeds_initial
 }
}
```
The RMSE `mfmc_error` (Eq. 20 of paper I) and the ratio `gamma` (Eq. 22; MSE of the MFMC estimator relative to the high-fidelity Monte Carlo estimator, `gamma < 1` means a saving) are computed with the costs selected by `--rmse-cost`:
- `performance` (default): the costs `computation_time` measured in the evaluation run; this reproduces the `mfmc_error` stored in the paper-I files.
- `calibration`: the costs `computation_time_initial` of the calibration run, i.e. the costs the allocation was based on.

`mfmc_error_performance_cost` and `mfmc_error_calibration_cost` hold the RMSE of each basis (if its costs are stored in the file), `gamma` belongs to the selected basis, and `rmse_cost` records which one was selected.

The `mfmc` algorithm can be executed several times on the same input file, but it will overwrite the existing attributes.

### markov-chain
Multifidelity delayed acceptance MCMC (MFDA, after [Lykkegaard et al.](https://arxiv.org/abs/2202.03876)) for the parameters `(epsilon_OO, sigma_OO, q_O)` of OPC3.
Level 1 is the finest (largest `N`), the last level the coarsest.
Which module implements which part of the algorithm is described in [Code structure of markov-chain](#code-structure-of-markov-chain).
```bash
mfwater -a markov-chain --forward-model md --workdir ./mfda_run --chains 4 \
    --molecules 1000 500 100 --mcchainlength 1000 --mcsubchainlength 10 \
    --mcburnin 100 --params lj --seed 1 \
    --likelihood-widths <t_1> <t_2> <t_3> --fs-correction yeh-hummer
```
Arguments (defaults in brackets):
- `--forward-model {dummy,md}` (required, no default): the MD pipeline (fftool, packmol, LAMMPS, TRAVIS, msdiff) or `dummy`, a cheap stand-in for tests that returns numbers that look like results. There is no default, because a forgotten option would silently run the stand-in. Without the option (on the command line or as `forward-model` in the TOML file) the program stops with an error before anything is written. The same holds for `mfmc-run` and `mfda-smoke`, which run a forward model, and for `mfda-jobscript` and `mfmc-jobscript`, which check the settings of such a run before they write the job script.
- `--workdir` [`./mfda_run`]: run directory, see below. `mfmc-run` and `mfmc-jobscript` use the current directory `.` if the option is omitted.
- `--chains` [1]: independent chains, run concurrently as separate processes. Chain `c` uses `np.random.default_rng([seed, c])` and its own cache.
- `--molecules`: molecules per level (strictly descending); the number of levels is `len(--molecules)`. `--models` is ignored by `markov-chain`.
- `--mcchainlength` [1000]: steps `M_1` on the finest level that are kept. `--mcburnin` [100]: burn-in steps `B`, run in addition (`B + M_1` fine steps in total); everything produced on all levels during the first `B` steps is discarded, so the finest level keeps exactly `M_1` samples. `B = 0` is allowed but prints a warning.
- `--mcsubchainlength` [10]: subchain lengths for levels `2..eta`; one value is used for all levels, otherwise `len(--molecules) - 1` values.
- `--likelihood-widths` (required, no default): likelihood width `t_k` of the likelihood per level, level 1 first, in 1e-9 m^2/s; exactly `len(--molecules)` values (an error otherwise), each `>= 0`. This is the width *added* to the likelihood, a setting of the sampler and not a measured MD noise. Recommended: `t_1 = 0` on the finest level and `t_k` equal to twice the standard deviation of the MD noise of one run on the coarse levels, that is 0, 0.17, 0.30 for `N` = 1024, 128, 32 (MD noise 0.085 and 0.15 from 1 ns runs). The widths on the coarse levels change only the efficiency, not the posterior sampled on the finest level.
- `--fs-correction {yeh-hummer,none}` (required, no default): finite-size correction `C_k`, added to the simulated `D` on **every** level (also the finest). `yeh-hummer`: `C_k = xi k_B T / (6 pi eta L_k)` with `xi = 2.837297`, `T = 298.15 K`, `eta = 0.89e-3 Pa s` (constants, the values of the msdiff call of paper I) and `L_k` the cubic box length of level `k`, so `C_k` depends on `N_k` but not on the force field parameters; `0` for `--orthoboxy` (OrthoBoXY corrects the finite-size effect itself). `none`: `C_k = 0`.
- `--replicas` [1 on every level]: number of replicas `M_k` per forward evaluation on each level, level 1 first; exactly `len(--molecules)` integers, each `>= 1` (an error otherwise; a single value is not repeated for all levels). A replica is an independent MD run of the same parameter set with other seeds; the chain uses the mean `D` of the replicas, see **Replicas** below.
- `--params {lj,q,lj-q}` [`lj`]: calibrated parameters, the others stay at the OPC3 value.
- `--seed` [random, printed and stored in the manifest], `--orthoboxy` (tetragonal OrthoBoXY boxes, see below), `--lammps-cmd` [`mpirun -np {ncpu} lmp -i {input}`], `--print-level {0,1}` [0] (0 = silent, 1 = debug output of the MFDA chains; also settable as `print_level = 1` in the TOML file).
- `-o` [`default.hdf5`]: name of the combined summary file inside `--workdir` (an absolute path is used as is).

Likelihood of level `k` for the cached diffusion coefficient `D` (terms independent of `D` are dropped, only differences matter):
`log L_k(D) = -(Dbar_exp - (D + C_k))^2 / (2 (sigma_exp^2 + t_k^2))`,
with `Dbar_exp` the mean and `sigma_exp` the standard deviation (`ddof=0`) of the `alpha` = 24 reference values (`constants.TARGET_DIFFUSION_COEFFICIENT`). The standard deviation, not the standard error `sigma_exp / sqrt(alpha)`, is the uncertainty of the mean because the 24 values come from different studies (21 from Table I of Pruppacher 1972, 3 from the 25 °C row of Table 1 of Holz et al. 2000) and differ systematically between studies, so their errors do not average out as for independent measurements of one true value. The delayed-acceptance ratio of level `i` uses the `t_k`, `C_k` of level `i` for the fine and of level `i+1` for the coarse factors. `D` is cached as before; `t_k` and `C_k` are applied afterwards. The options, the resolved `C_k` (`fs_corrections`) and `algorithm_version` 5 are stored in the manifest and compared strictly on a restart. Also usable in the TOML file: `likelihood-widths = [...]`, `fs-correction = "yeh-hummer"`; `mfda-jobscript` validates both.

**Replicas.** The diffusion coefficient `D` from one MD run is noisy, and the chain stores one such value per parameter set and level.
To reduce this noise, `--replicas M_1 ... M_eta` (TOML: `replicas = [4, 1, 1]`) replaces the single MD run of a forward evaluation on level `k` by `M_k` independent MD runs of the same parameter set, called replicas, which differ only in the seeds of packmol (initial positions) and of the LAMMPS velocities.
The chain receives the mean of their `D` values. For independent runs with equal variance, the standard deviation of this mean is smaller than that of a single run by the factor `sqrt(M_k)`.
The likelihood above is unchanged and is applied to the mean; `--replicas` and `--likelihood-widths` are independent settings, and neither is derived from data.

The replicas of one evaluation run at the same time: the chain's process starts one thread per replica, and each thread runs its own LAMMPS, TRAVIS and msdiff.
Replicas therefore multiply the core-hours spent on level `k` by `M_k`, whereas the wall time of an evaluation stays that of its slowest replica, provided the job has enough cores.
A chain evaluates one level at a time, so the number of cores a run needs at its peak is `chains * max_k(M_k * calc_cpus(N_k))`.
For example, `--molecules 1024 128 32 --replicas 4 1 1 --chains 3` needs `3 * max(4 * 8, 1 * 2, 1 * 1) = 96` cores, which is exactly one node of Marvin (96 cores).
`mfda-ncpu` prints this number. A run that needs more cores than one node has is spread over several nodes by `mfda-jobscript`, see **Cluster job**.
On one node, each replica starts its own `mpirun` in the allocation, as each chain does.
This was tested on Marvin in Slurm job 29557607 (2026-12-08, code version a96b9d0, cubic boxes): 3 chains with 3 replicas each, for `N` = 128 with 2 ranks and `N` = 32 with 1 rank per MD run, started `mpirun --bind-to none` concurrently in one allocation of 18 tasks. All runs ended with exit code 0, and their wall times were those of single runs (23 to 29 min for `N` = 128, 9 to 11 min for `N` = 32). The diffusion coefficients of 30 runs were identical to those of the same runs started through `srun` in the multi-node test of 2026-12-07 (jobs 29544309 and 29544310, 2 nodes each). Runs with 8 ranks and replicas have not been tested with concurrent `mpirun`.

Every replica is an ordinary cache entry with its own directory, its own `result.json` (`D`, seeds, wall time and CPU time of this replica) and its own MD attempts. The mean is not stored; it is formed from the entries whenever the chain asks for the value.
Replica 0 is the evaluation of a run without replicas, with the same directory name and the same seeds. Replica `r >= 1` uses seeds derived from the SHA-256 hash of the evaluation key and `r`; its directory name is the hash of the key extended by these seeds.
With one replica on every level, which is the default, a run uses the same cache directories and seeds and gives the same results as before the option existed.
The numbers of cached and computed evaluations that are printed per chain count cache entries, so every replica counts once.

Run directory:
```
manifest.json                 arguments, seed, algorithm and package version, git hash
cache/chain_000/N{n}/{key_hash}/result.json
cache/chain_000/N{n}/{key_hash}/attempt_{k}/{siminp,simout,msd}/
                              one {key_hash} directory per replica of a parameter set
chain_000.hdf5, ...           samples/proposals per level (post-burn-in), estimator; attributes
                              n_burnin (B), chain_length (M_1), n_steps_total (B + M_1)
default.hdf5                  per-chain estimators, mean, between-chain standard deviation
config.toml                   copy of the `-c` file (if used); changed content on a restart is
                              kept as config_1.toml, ... (nothing is overwritten)
```
Nothing is overwritten or deleted. Existing result files are refused.

**Restart.** Rerun the same command (on Marvin: resubmit the same job script).
Chains with an existing `chain_{c:03d}.hdf5` are skipped; the others are replayed from the start with the same seed, and every evaluation with a `result.json` in the cache returns instantly (the number of cached/computed evaluations is printed per chain).
The arguments and an internal `algorithm_version` (bumped when a code change alters the results of a replay) are compared with `manifest.json`; on a mismatch the run aborts (use a new `--workdir`). A manifest without `algorithm_version` counts as version 1 and is refused.
`replicas` is one of the compared arguments: a restart with other values aborts. A manifest written before `--replicas` existed has no such entry and counts as one replica on every level.
If a run was interrupted while only some replicas of an evaluation had finished, the restart reads the finished replicas from the cache and computes only the missing ones.
A different git hash, uncommitted changes (`git_dirty`) or a different package version only print a `Warning:`; you are responsible for the change not affecting results. `--lammps-cmd` and the print level are stored but not compared (e.g. `mpirun` -> `srun` between restarts).
An interrupted MD evaluation leaves its `attempt_{k}` directory in place (never modified). The MFDA LAMMPS input `src/mfwater/md/data/input_mfda.lmp` is the paper-I protocol plus `restart 100000 restart.*` (a restart file every 100 ps, named by timestep, so none is overwritten) and `run ... upto` (absolute timesteps 250 000 and 1 250 000: 0.25 ns equilibration and 1 ns production at 1 fs).
If the newest attempt of an evaluation has no finished analysis but has restart files, the next attempt `attempt_{k+1}` resumes from the newest one instead of starting over: it reads `siminp/input_resume.lmp` (generated; `read_restart`, then the settings a restart file does not store, same `fTHERMO` fix ID), and records the source in `attempt_{k+1}/resume_from.txt`.
Several interruptions in a row are followed back through `resume_from.txt`. A restart file is used only if its size equals that of the next-older one (all restart files of an evaluation have the same size); a smaller, probably truncated newest file (e.g. job killed while writing) is skipped with a `Warning:` and never modified or deleted, and without any valid restart file the evaluation starts fresh in a new attempt. This size check is a heuristic (see `select_restart_file`). Without any restart file the evaluation starts fresh in a new attempt, as before.
For a resumed evaluation the production trajectory is spread over several attempts; TRAVIS reads the new file `msd/prod_combined.lammpstrj` (frames of the earlier attempts below the restart step plus all frames of the resumed run, 1001 frames, spacing 1000 steps; the build fails if there is a gap).
`result.json` lists all attempts used in `attempt_dirs` (`attempt_dir` is the last one).
A resumed trajectory is not bitwise identical to an uninterrupted one (neighbor lists, PPPM, MPI layout); this is acceptable because every (N, theta), and with replicas every replica of it, is evaluated once.
A run whose summary file exists is complete and is refused.

**Smoke test.** `mfwater -a mfda-smoke --forward-model md --molecules 32 --workdir ./smoke_run` runs one MD evaluation at the OPC3 parameters and prints D.
With `--replicas M` (one value) the evaluation consists of `M` concurrent replicas and the printed `D` is their mean, which tests that the allocation can run `M` LAMMPS instances side by side.

**Cluster job.** Put all run settings in a run TOML (`run.toml`) and generate the job script:
```
mfwater -a mfda-jobscript --cluster marvin -c run.toml [--jobscript run.sh]
```
The settings are validated (as in `markov-chain`), `--ntasks = chains * max_k(M_k * calc_cpus(N_k))` (see **Replicas**; without replicas this is `chains * calc_cpus(N_1)`) is compared with `cores_per_node`, and the script calls `mfwater -a markov-chain -c <absolute path of run.toml>`.
The `run.toml` must contain `forward-model` (and normally `workdir`), because the job script runs `markov-chain` with it; `mfda-jobscript` stops with an error if `forward-model` is missing, so that the job does not fail only after it has waited in the queue. The `run.toml` may contain `algorithm = "markov-chain"`, because `mfda-jobscript` is a helper of that run; with another algorithm in the file the command stops with an error. The call in the script works with and without that key. Before it writes the script, the command parses the command line that the script runs (`-a <run algorithm> -c run.toml`, plus `--lammps-cmd`) and stops with an error if the parser rejects it. Run options on the command line of the helper that are not in `run.toml` would not reach the job, so the command refuses them and asks you to put them into `run.toml`.
`--lammps-cmd` is taken from the cluster profile unless `run.toml` sets `lammps_cmd` (the run TOML wins). The job name is the basename of `--workdir`.
The default output is `run-mfda-<cluster>.sh` in the current directory; an existing file is never overwritten. Restart = resubmit the script.
`mfwater -a mfda-ncpu --molecules 1000 500 100 --chains 4 [--replicas ...]` prints the number of tasks only.

**Runs on several nodes.** If the number of tasks fits on one node, the script asks for `--ntasks=<tasks>` and `--nodes=1`, and all MD runs use the `[lammps] cmd` of the profile.
If it does not fit and the profile has `[lammps] cmd_multi_node`, the script asks for `--nodes=<n>` and `--ntasks-per-node=<t>` and passes `cmd_multi_node` as `--lammps-cmd`.
Each MD run must fit on one node as a whole, and at the peak all chains may be on the same level. Therefore `n` is the smallest number of nodes, and `t` the smallest number of tasks per node, such that on every level `k` the `n` nodes hold at least `chains * M_k` runs of `calc_cpus(N_k)` cores each.
For example, 12 chains with `--replicas 10 10 10` and `--molecules 1024 128 32` give 120 runs of 8 cores on the first level, that is 10 nodes of 96 tasks.
A single MD run that needs more cores than a node has is an error.
On Marvin, `cmd_multi_node` is `srun --exact -N1 -n {ncpu} --mpi=pmix lmp -i {input}`, which starts every MD run through `srun` on one node.
It was tested in Slurm job 29541810 (2026-12-07, 2 nodes with 4 tasks each, module `LAMMPS/23Jun2022-foss-2022a-kokkos`): four concurrent 2-rank runs were placed two per node and all ended with exit code 0. The `srun` option `--mpi=pmi2` fails in `MPI_Init` with this module. The runs print harmless PMIx messages to stderr.
Two limitations remain. First, TRAVIS and msdiff are started by the Python process and not through `cmd_multi_node`, so they run in the batch step on the first node. Second, `srun` waits when no node has enough free tasks, so an MD run can start later than the other replicas of its evaluation.
If the run TOML sets `lammps_cmd`, it wins as before, and `mfda-jobscript` prints a warning (`Warning: ...`) because this command must place each MD run on a single node.

**Adding a cluster.** Add one TOML file (copy `src/mfwater/algo_mfda/data/clusters/marvin.toml`), or pass it with `--cluster-file my_cluster.toml`.
It defines `scheduler` (currently only `slurm`; the script comes from `data/jobscript_<scheduler>.sh.template`), `cores_per_node`, the scheduler table (`[slurm]`: `partition`, `account`, `time`, `extra`), `[environment] setup` (shell snippet; it should set `MFWATER` to the `mfwater` executable), `[lammps] cmd` (with `{ncpu}` and `{input}`) and, optionally, `[lammps] cmd_multi_node` (same placeholders; without it, a run that needs more than one node is refused).
The Marvin profile needs fftool `d89546c` or newer (`--lmp`).
TRAVIS and msdiff are serial programs. Each chain, and each replica of a chain, runs its own TRAVIS and msdiff after its LAMMPS run has ended.

**OrthoBoXY and msdiff.** With `--orthoboxy`, the MD forward model uses tetragonal OrthoBoXY boxes and the TRAVIS input `travis_input_msd_orthoboxy.txt` (two MSD observations, x-y and z).
msdiff is called as in paper I, so that MFDA values are comparable to paper-I data: `msdiff -f msd_H2O_#2.csv --from-travis --hummer 298.15 0.89e-3 0.0` (cubic) or `msdiff -f msd_H2O_#2_XY.csv --from-travis --hummer 298.15 0.89e-3 0.0 --orthoboxy msd_H2O_#2_Z.csv` (OrthoBoXY); the box lengths are read from `travis.log`.
The returned D is the `D_0` column (Hummer term K not added), converted from 1e-12 to 1e-9 m^2/s.
The cache stores the box shape and refuses to mix cubic and OrthoBoXY results; use a separate `--workdir` per box shape.
Several chains start `mpirun` concurrently in one allocation; use `--bind-to none` (default of the script) or `srun --exact -n {ncpu} lmp -i {input}` via `--lammps-cmd`. Concurrent `mpirun --bind-to none` was tested on Marvin with cubic boxes for runs with 1 and 2 ranks (job 29557607, see **Replicas**). Runs started through `srun` were tested in the multi-node jobs 29544309 and 29544310 (2026-12-07, 2 nodes each, cubic boxes, see **Runs on several nodes**), which also covered `N` = 1024 with 8 ranks; 8-rank runs with replicas through concurrent `mpirun` are untested.

#### Code structure of markov-chain

This section is written for a reader who wants to compare the sampling algorithm with the pseudocode in the Supporting Information (SI) of paper II (see [Reference](#reference)), without reading the code that handles files, restarts and cluster jobs.
It uses the letters of the SI: the level is called `i` in the sampler and `l` in the likelihood and the other problem data, and `k` is the position of the proposal in a subchain; the quantities that the option descriptions above call `t_k`, `C_k` and `M_k` (the number of replicas of `--replicas`) are `t_l`, `C_l` and `R_l` in the SI and in this section.
The letter `M` denotes only chain lengths here, as in the SI: `M_1` is the number of kept steps on the finest level, and `M~_l` is the subchain length of level `l`.

For this comparison the code is divided into three parts.
The *engine* is the sampler of the multifidelity delayed-acceptance MCMC: the chain on every level, the acceptance probabilities, the likelihood, the prior, the proposal kernel and the estimator of one chain.
The *problem data* are the numbers that define the calibration and enter the sampler as settings: the reference values, the prior and the finite-size corrections.
The *technical part* is everything around them: it reads the command line, writes the files, restarts an interrupted run, runs several chains at the same time, and runs and stores the molecular dynamics (MD) simulations.

**The engine and its interface.** The engine is the module `src/mfwater/algo_mfda/engine.py`, together with the interface of the forward model in `src/mfwater/md/forward_model.py`.
The import statements of `engine.py` name only the Python standard library, numpy, the reference values and this interface, and the module reads and writes no files.
Importing it nevertheless loads the whole package, including h5py and the command-line code, because Python first runs the `__init__.py` files of `mfwater` and `mfwater.algo_mfda`.
The engine and the technical part meet in one function call, `run_chain(config, forward, rng, seed)`.
The technical part builds the first three arguments. The fourth, the seed of the run, is not used by the sampler and is only stored in the result.
- `config` is an `MFDAConfig` object with the settings of the sampler: the molecule numbers `N_1 > ... > N_eta` of the levels, the subchain lengths, the chain length `M_1` and the burn-in `B`, the prior mean and widths, the calibrated components, the likelihood widths `t_l` and the finite-size corrections `C_l`. It also carries two settings that enter no formula, `print_level` and `replicas` (the numbers of replicas `R_l`).
- `forward` is the forward model, a function `forward(N, vartheta)` that returns the diffusion coefficient `D_N(vartheta)` in 1e-9 m^2/s for a sample or a proposal `vartheta`. The engine calls it whenever it needs a value, also for a pair `(N, vartheta)` it has asked for before, and it relies on the function returning the same value for the same arguments. This is the rule of the SI that a diffusion coefficient is computed only once per chain and then reused.
- `rng` is the random number generator of the chain. All random numbers of the sampler come from it, and the forward model does not use it.

`run_chain` returns the samples `X` and the proposals `X'` of all levels after the burn-in, together with the estimator of the chain.

Four things in `engine.py` are not mathematics.
First, the error messages of `MFDAConfig` name command-line options, because the class also checks the values given by the user. It checks only what neither argparse nor `arguments.py` has checked before: at least two levels, strictly decreasing molecule numbers, one subchain length per coarse level and finite likelihood widths.
Second, `multifidelity_markov_chain` and `chemical_mh` print one line at the start and at the end of every chain if `print_level` is 1.
Third, the field `replicas` of `MFDAConfig` enters no formula; it is carried along for the forward model, which forms the average over the replicas.
Fourth, `run_chain` copies the seed into its result without using it.

**Table 1.** Where the five algorithms of the SI are implemented. The functions of the first four algorithms are in `src/mfwater/algo_mfda/engine.py`.

| SI algorithm | Code |
|---|---|
| `MarkovChain` | `run_chain`; its last step, the estimator, is `mfda_estimator` |
| `MultifidelityMCMC` | `multifidelity_markov_chain` (the loop) and `mfda_step` (one pass through the loop body) |
| `ChemicalMH` | `chemical_mh` |
| `AcceptanceProb` | `acceptance_probability` |
| `ForwardModelEval` | for the engine the argument `forward` (interface `ForwardModel` in `src/mfwater/md/forward_model.py`); one pass through the loop over the replicas, that is, one simulation, is `MDForwardModel.__call__` in `src/mfwater/md/pipeline.py`, and the mean over the `R_l` replicas is `ReplicatedForwardModel.__call__` in `src/mfwater/md/replicas.py` |

The problem data of the SI are found as follows.
The proposal kernel `Q` is `proposal_kernel`, the prior `pi_prior` is `log_prior` and the likelihood `L_l` is `log_likelihood`, all three in `engine.py`.
The reference values, the prior mean and the prior widths are the constants of `src/mfwater/algo_mfda/problem.py`, and the finite-size corrections `C_l` are computed in `src/mfwater/algo_mfda/finite_size.py`.

One piece of mathematics is neither in the engine nor in the SI pseudocode.
The estimator of a run with several chains is the mean of the estimators of the chains, and it is reported with the standard deviation between the chains (`ddof=1`).
Both are computed in `write_summary` in `src/mfwater/algo_mfda/result_files.py`, and once more for the printed output in `markov_chain_eval` in `src/mfwater/algo_mfda/run_manager.py`.

The stored rows need care when they are interpreted.
The row of level 1 is a Markov chain that targets the posterior of level 1.
The row of a level `i >= 2` consists of subchains, each of which restarts from the current sample of level `i - 1`, so in general it is not a sample of the posterior of level `i`.
For the same reason the single entries of `contributions` in `chain_{c:03d}.hdf5` are not corrections between the posteriors of two levels; only their sum, the estimator, has a meaning.

The code deviates from the pseudocode in two places, neither of which changes the distribution of the samples.
First, `run_chain` performs the `B + M_1` steps on level 1 in its own loop over `mfda_step` instead of calling `MultifidelityMCMC` for level 1, because it has to record the lengths of `X` and `X'` after step `B` in order to discard the burn-in. The SI names this loop in its paragraph on the implementation.
Second, likelihood, prior and acceptance ratios are computed as logarithms.

**What happens in a run.** The steps from the command line to the result files are the following.
1. `mfwater -a markov-chain ...` is dispatched by `src/mfwater/cli/entrypoint.py` to `markov_chain_eval` in `src/mfwater/algo_mfda/run_manager.py`.
2. `prepare_run` checks the arguments by building the configuration once (`build_config` in `arguments.py`), and it refuses the run if the summary file already exists, because such a run is complete. For a new run it creates the run directory and writes `manifest.json`, the record of the settings of the run, including the seed and the resolved corrections `C_l`. If the run directory already contains a manifest, the run is a restart: the settings that determine the results are compared with the manifest, and the run aborts if one of them differs. As described under **Restart** above, `--lammps-cmd` and the print level are stored but not compared, `-o` is not stored, and a different git hash or package version, or uncommitted changes of the source, only print a warning. In both cases a copy of the run TOML given with `-c` is kept in the run directory (`archive_config`).
3. `run_chains` skips every chain whose result file exists and runs the other chains at the same time, each in its own process. If only one chain is left to run, it runs in the calling process.
4. For each chain, `_run_one_chain` builds the three objects of the interface. The configuration is built (`make_config`) from the settings that were compared with the manifest. The generator of chain `c` is `np.random.default_rng([seed, c])`. The forward model consists of three layers: `MDForwardModel` (or `DummyForwardModel`) computes one value, `CachedForwardModel` stores every value below `cache/chain_{c:03d}/` and returns the stored value on a repeated call, and `ReplicatedForwardModel` returns the mean over the replicas.
5. `run_chain` runs the sampler.
6. `write_results` writes the samples, the proposals and the estimator of the chain to `chain_{c:03d}.hdf5`.
7. When all chains have ended, `write_summary` writes the summary file with the estimators of all chains, their mean and their standard deviation.

Two properties of the technical part explain why the engine contains no code for restarts and none for the seeds of the simulations.
First, a restart needs no stored state of the sampler. The chain is run again from its first step with the same seed, so it draws the same random numbers, and every forward evaluation it asks for is found in the cache until the chain reaches the point where the earlier run stopped.
Second, an MD simulation is itself stochastic, because packmol and LAMMPS need seeds for the initial positions and velocities. These seeds are derived from a hash of `N`, `vartheta` and the number of the replica in `src/mfwater/md/keys.py` and not from `rng`, so the random numbers of the sampler do not depend on which simulations were run.

**Table 2.** Modules of a `markov-chain` run, with the part they belong to. Paths are relative to `src/mfwater/`.

| Module | Part | Content |
|---|---|---|
| `algo_mfda/engine.py` | engine | sampler (`MarkovChain`, `MultifidelityMCMC`, `ChemicalMH`, `AcceptanceProb`), likelihood, prior, proposal kernel, estimator of one chain, `MFDAConfig` |
| `md/forward_model.py` | engine | interface `ForwardModel` of the forward model, without implementation |
| `algo_mfda/problem.py` | problem data | reference values, prior mean and widths, parameter subsets of `--params`; the numbers are defined in `constants.py` |
| `algo_mfda/finite_size.py` | problem data | finite-size corrections `C_l` (Yeh and Hummer); the module takes the temperature (298.15 K) and the viscosity (0.89e-3 Pa s) from the msdiff arguments in `md/pipeline.py` and the box length from `md/system.py`, and it resolves the name given with `--fs-correction` |
| `algo_mfda/arguments.py` | technical | command-line arguments to `MFDAConfig` |
| `algo_mfda/run_manager.py` | technical | run directory, manifest, restart check, running the chains at the same time, `mfda-ncpu`, `mfda-smoke` |
| `algo_mfda/result_files.py` | technical | HDF5 file of a chain and summary file, with the mean and the standard deviation of the chain estimators |
| `algo_mfda/jobscript.py` | technical | job script for a cluster (`mfda-jobscript`) |
| `md/pipeline.py` | technical | `MDForwardModel`: fftool, packmol, LAMMPS, TRAVIS, msdiff; restart of an interrupted simulation |
| `md/protocol.py`, `md/system.py`, `md/lammps_log.py` | technical | run lengths and analysis settings; box size and number of CPUs; cost of a simulation |
| `md/keys.py` | technical | key, hash (directory name) and seeds of an evaluation |
| `md/cache.py` | technical | `CachedForwardModel`: results on disk |
| `md/replicas.py` | technical | `ReplicatedForwardModel`: mean over concurrent replicas |
| `md/dummy.py` | technical | `DummyForwardModel`: stand-in without simulation |
| `md/pool.py` | technical | pool of evaluations for `mfmc-run`; not used by `markov-chain` |

The two modules of the problem data contain mathematics that enters the sampler as numbers. They are not counted as engine because they depend on other parts of the package, as the table states.

Module paths changed when the code was divided in this way. First, `mfwater.algo_mfda.multifidelity_mcmc` is now `mfwater.algo_mfda.engine`. Second, the content of `mfwater.algo_mfda.markov_chain` is now in `engine` (`ChainResult`, `run_chain`), `arguments` (the functions that build the configuration) and `result_files` (`write_results`). Third, the keys, hashes, seeds and the dummy model moved from `mfwater.md.forward_model` to `mfwater.md.keys` and `mfwater.md.dummy`. Fourth, the modules `cache`, `forward_model` and `md_pipeline` of `mfwater.algo_mfda` were removed. They contained no code of their own and only made names of `mfwater.md` available under their old paths. `CachedForwardModel` is now imported from `mfwater.md.cache`, the interface `ForwardModel` from `mfwater.md.forward_model`, and `MDForwardModel` with the other functions of the MD pipeline from `mfwater.md.pipeline`.

### mfmc-run
The whole paper-I forward workflow in one resumable command (`mfwater -a mfmc-run -c run.toml`), meant for SLURM jobs that are simply resubmitted to continue, like `markov-chain`.
The legacy algorithms (`build` ... `mfmc`) stay available and use the same mathematics (`mfwater.mfmc_core`).

Workflow:
1. **Calibration** (phase 1): `len(molecules)` models x `evals` evaluations at shared samples (parameters and packmol/velocity seeds are the same for all models). Writes `calibration.hdf5`, then selects the models (SI Alg. 3) and writes `selection.json`.
2. **Performance** (phase 2): for every budget the allocation `m*` (SI Alg. 4), fresh independent samples, evaluation of all budgets in one pool, then the estimator (Eq. 19), RMSE (Eq. 20) and gamma (Eq. 22). Writes `performance_<budget>.hdf5` per budget and `summary.hdf5`.

All MD runs of a phase go through one evaluation pool: concurrent processes on `total_cpus` cores, largest system first, never more ranks than `total_cpus`.

Settings (TOML keys = long option names; the TOML file overrides the command line, except that `-a` must not contradict `algorithm`; defaults in brackets):
- `forward_model` (required, no default; `md` for real runs, `dummy` is a cheap correlated stand-in for tests whose numbers only look like results) and `workdir` [`.`, the current directory; different from `markov-chain`, whose default is `./mfda_run`]. A missing `forward_model` is an error before anything is written.
- `molecules` (strictly descending), `evals` (calibration evaluations per model, >= 2), `budgets` (core-seconds, the unit of the cost `w`), `params` [`lj`] (`lj`, `q`, `lj-q`; paper I never perturbs both), `orthoboxy`, `protocol` [`paper1`] (`paper1`, `paper1-exact` or `mfda`, see below), `seed` [random, printed and stored], `lammps_cmd`, `msdiff_cmd` [`msdiff`], `rmse_cost` [`calibration`].
- `total_cpus` [`$SLURM_NTASKS`, else the ranks of the largest system]: cores the pool may use. `ncpu_override`: table `N = ranks` replacing `calc_cpus`, e.g. `{1024 = 6, 512 = 4}` (on the command line `--ncpu-override 1024=6 512=4`). Neither is compared on restart; the ranks are not part of the cache key.
- `stop_after = "calibration"`: stop after selection and print the table (models, rho, sigma, w, number of excluded costs, selected set, gamma, `m*` and expected RMSE per budget; a budget that is too small is listed as `NO ALLOCATION` instead of raising). Not compared on restart: remove it to continue.
- `calibration_from`: paper-I-format calibration file that replaces phase 1 (sigma, rho and `w` from its attributes). `molecules` and `evals` may then be omitted.
- `replay_from`: paper-I-format calibration file whose stored `/models/{lj_params,charges,seeds}` are used as the calibration samples (the MD runs are done again; without `charges` the OPC3 charge is used).
- `replay_performance_from`: table `budget = path` of paper-I performance (`oms`) files whose stored samples are evaluated again, e.g. `{"1e5" = "/path/oms_1e5/x_oms.hdf5"}`. If the models or `n_evals` of the file differ from the allocation computed from this run's calibration, the run stops with a message. With `replay_use_oms_allocation = true` the models and `n_evals` of the file are used instead (printed, stored as `allocation_source = "oms"`).
- `claim_timeout` [1800]: seconds without heartbeat after which the claim of another job is stale.
- `rmse_cost` chooses the cost basis of `mfmc_error` and `gamma`: `calibration` (the `w` of the allocation) or `performance` (the `w` measured in the performance evaluations). Both are stored (`*_calibration_cost`, `*_performance_cost`).

Sampling: calibration samples come from `default_rng([seed, 0])`, the samples of budget number `b` from `default_rng([seed, 1, b])`; widths 1/300 (LJ) and 1/50 (`q_O`, `q_H = -q_O/2`) as in `chemmod-prep`, seeds in `[1, 100000)`. The seeds are part of the cache key.

Run directory:
```
manifest.json                 settings, seed, algorithm/package version, git hash, msdiff command and version
config.toml                   copy of the -c file (changed content is kept as config_1.toml, ...)
cache/N{n}/{key_hash}/        evaluation cache and MD output (result.json, attempt_k/, claim files)
calibration.hdf5              phase 1, paper-I format
selection.json                selected models (1-based model_k numbers, indices, rho, std, w)
performance_<budget>.hdf5     phase 2, one per budget (budget 1e5 -> performance_100000.hdf5)
summary.hdf5                  all budgets: estimator, RMSE, gamma, allocation
```

HDF5 schema (names as in paper I; sort models by the attribute `n_molecules`, never by h5py name order):
- `calibration.hdf5`: `/models` (attr `n_models`) with datasets `lj_params`, `charges`, `seeds` (shape `(2, m)`), groups `model_k` (k = 1.. in order of decreasing `n_molecules`) with attrs `n_molecules`, `n_evals`, `mean`, `std`, `correlation`, `computation_time` (w, core-s), `n_cost_excluded` and datasets `diffusion_coeff`, `computation_time_all`, `cost_complete`.
- `performance_<budget>.hdf5`: `/models` attrs `budget`, `mfmc_estimator`, `mfmc_error`, `gamma`, `rmse_cost`, `mfmc_error_{calibration,performance}_cost`, `gamma_{calibration,performance}_cost`, `selected_models` (1-based numbers of the calibration groups `model_k`), `selected_molecules`, `unspent_budget`, `allocation_source`, `run_settings`; datasets `lj_params`, `charges`, `seeds` and `*_initial` (calibration); groups `model_k` (k in order of decreasing rho^2) with attrs `n_molecules`, `calibration_model`, `n_evals`, `n_evals_initial`, `alpha`, `correlation`, `mean`, `mean_initial`, `std_initial`, `computation_time`, `computation_time_initial`, `n_cost_excluded`, `n_cost_excluded_initial` and datasets `diffusion_coeff`, `diffusion_coeff_initial`.
- `D` is stored in 1e-12 m^2/s (the paper-I unit) as float64 (paper I: float32).
- Evaluations with an incomplete cost (a killed attempt has no `Total wall time`) still count for D but are excluded from `w`; the number per model is stored (`n_cost_excluded`) and printed at the end of each phase. If all evaluations of a model are excluded, the run stops with an error.

**Protocols.**
- `paper1`: paper-I LAMMPS input (1 ns + 2 ns, minimizer caps 100/1000) plus `restart 100000` and `run ... upto`, so that interrupted runs resume from restart files. TRAVIS reads **all** frames (empty answer to "How many trajectory frames to read", 2001 frames incl. frame 0) with depth 600; the non-comment lines of the generated TRAVIS inputs equal the paper-I post-processing inputs. (The shared template `travis_input_msd.txt` says 2000 frames: `travis_frames = None` in a protocol keeps that answer, the sentinel `ALL_FRAMES` writes the blank one.)
- `paper1-exact`: bitwise replay of paper I. The LAMMPS template is the unchanged paper-I `input.lmp` (no `restart`, no `upto`; only the `read_data` path is rewritten, which is harmless). Replayed trajectories were bitwise identical to paper I until the first `restart` write, which perturbs at round-off level. Hence **no resume**: an interrupted evaluation starts again in a new `attempt_{k}` (old attempts are kept, never deleted). TRAVIS as in `paper1`.
- `mfda`: shortened protocol of the MFDA algorithm.

**msdiff.** `msdiff_cmd` selects the executable (name or path). The command and the output of `<msdiff_cmd> --version` (builds without that flag give `unknown (<path>)`) are stored in the manifest (a changed version warns on restart) and in every `result.json` (`msdiff_cmd`, `msdiff_version`), because the msdiff version changes D. Both `msdiff_out.csv` layouts (with and without the leading `Species` column) are read.

**Restart.** Resubmit the same job script. Finished files are never rewritten, evaluations with a `result.json` are never repeated and interrupted MD runs resume from their LAMMPS restart files (not with `paper1-exact`). The manifest is compared (strict: algorithm version, forward model, box shape, protocol, molecules, evals, budgets, params, seed, `rmse_cost`, hashes of replay/calibration files). Stored but not compared: `total_cpus`, `ncpu_override`, `lammps_cmd`, `msdiff_cmd`, `print_level`, `claim_timeout`, `stop_after`. A different git hash, package version or `msdiff --version` only prints a warning (the msdiff version changes D).

**Several jobs on one run directory.** Submit the same job script k times (`for i in 1 2 3; do sbatch run.sh; done`). The jobs claim evaluations with files in `cache/` (`O_EXCL`, heartbeat) and share the work; the first job writes the manifest, the others compare. A job that has nothing left to claim while others still compute prints a message and exits with code 0; the job that completes the last evaluation of a phase continues with the next phase. Output files are written under a temporary name and linked into place; if another job was faster, the existing file is verified to be identical. A job that died leaves a claim that becomes stale after `claim_timeout`; resubmit afterwards to take it over. `O_EXCL` atomicity between nodes of the Lustre file system was verified on Marvin (2026-10-15, two nodes, 60 tasks, each computed exactly once).

**Job script.**
```
mfwater -a mfmc-jobscript --cluster marvin -c run.toml [--jobscript run.sh]
```
`--ntasks = total_cpus` (required in `run.toml`, as is `forward_model`; must fit on one node), the script calls `mfwater -a mfmc-run -c <absolute path of run.toml>` (the cluster profile is shared with `mfda-jobscript`). The `run.toml` may contain `algorithm = "mfmc-run"`; with another algorithm in the file the command stops with an error. The call in the script works with and without that key. Before it writes the script, the command parses the command line that the script runs (`-a <run algorithm> -c run.toml`, plus `--lammps-cmd`) and stops with an error if the parser rejects it. Run options on the command line of the helper that are not in `run.toml` would not reach the job, so the command refuses them and asks you to put them into `run.toml`. The default output is `run-mfmc-<cluster>.sh`; an existing file is never overwritten.

Example `run.toml` (T3: bitwise replay of the paper-I calibration `m6_e10_c_lj` and its `oms_1e5` samples on Marvin):
```toml
forward_model = "md"
workdir = "./t3_m6_e10_c_lj"
protocol = "paper1-exact"
msdiff_cmd = "/lustre/mlnvme/data/tomfroe_hpc-myscratch/mfmc_forward_tests/2026-10-15/msdiff_versions/v_801fe9c/bin/msdiff"
params = "lj"
total_cpus = 96
replay_from = "/lustre/mlnvme/data/tomfroe_hpc-myscratch/mfmc_water/m6_e10_c_lj/m6_e10_c_lj.hdf5"
budgets = [1e5]
replay_performance_from = {"1e5" = "/lustre/mlnvme/data/tomfroe_hpc-myscratch/mfmc_water/m6_e10_c_lj/oms_1e5/m6_e10_c_lj_oms.hdf5"}
replay_use_oms_allocation = true
ncpu_override = {1024 = 6, 512 = 4, 256 = 2, 128 = 2, 64 = 1, 32 = 1}
```

## Notes
The generation of input files for LAMMPS involves external software, namely [fftool](https://github.com/paduagroup/fftool) and [packmol](https://m3g.github.io/packmol/).
After completion of the MD simulation, the diffusion coefficient of water is calculated externally, using [TRAVIS](http://www.travis-analyzer.de/) and [msdiff](https://github.com/kirchners-manta/msdiff).
Which of these programs the code runs itself depends on the algorithm.
In the step-by-step procedure of paper I, `chemmodel-prep` runs fftool and packmol, whereas the user runs LAMMPS, TRAVIS and msdiff, and `chemmodel-post` then reads the output files of LAMMPS and msdiff.
In contrast, `markov-chain` and `mfda-smoke` with `--forward-model md`, and `mfmc-run` with `forward_model = "md"`, run fftool, packmol, LAMMPS, TRAVIS and msdiff themselves, so all five programs must be installed.


## Reference

This software accompanies two papers.
The MFMC forward problem is described in paper I, the multifidelity inverse problem (MFDA) in paper II.

1. T. Frömbgen, A. Kuhn, J. Dölz, B. Kirchner, [A Multifidelity Monte Carlo Approach for Simulating the Diffusion Coefficient of Water. I. Forward Problem](https://doi.org/10.1063/5.0308381). *J. Chem. Phys.* **2026**, 164, 024504.
2. T. Frömbgen, A. Kuhn, J. Dölz, B. Kirchner, A Multifidelity Monte Carlo Approach for Simulating the Diffusion Coefficient of Water. II. Inverse Problem. *In preparation.*
