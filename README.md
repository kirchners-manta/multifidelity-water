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

`mfwater` computes the self-diffusion coefficient $D$ of water from molecular dynamics (MD) simulations at several levels of accuracy, which are boxes with different numbers of molecules.
It accompanies two papers (see [Reference](#reference)).
Paper I solves the forward problem, from parameters to $D$: it estimates the expected value of $D$ for uncertain force-field parameters with the multifidelity Monte Carlo (MFMC) method of [Peherstorfer *et al.*](https://doi.org/10.1137/15M1046472).
Paper II solves the inverse problem, from $D$ to parameters: it calibrates parameters of the [OPC3](https://doi.org/10.1063/1.4960175) water model against experimental values of $D$ with a multifidelity delayed-acceptance Markov chain Monte Carlo method (MFDA), which follows [Lykkegaard *et al.*](https://arxiv.org/abs/2202.03876)

## Installation
```bash
git clone git@github.com:kirchners-manta/multifidelity-water.git
cd multifidelity-water
pip install .
```
For development, create the conda environment (channel conda-forge only) and install the package in editable mode:
```bash
conda env create -f environment.yaml
pip install -e .
```
The MD simulations need five external programs in `PATH`.
[fftool](https://github.com/paduagroup/fftool) (commit `d89546c` or newer) and [packmol](https://m3g.github.io/packmol/) build the simulation box, [LAMMPS](https://www.lammps.org/) runs the simulation, and [TRAVIS](http://www.travis-analyzer.de/) and [msdiff](https://github.com/kirchners-manta/msdiff) compute the mean squared displacement and $D$.
`mfmc-run`, `markov-chain` and `mfda-smoke` run all five programs themselves when they use the MD forward model; `chemmodel-prep` runs only fftool and packmol.

## Usage
Every command selects an algorithm with `-a`:
```bash
mfwater -a <algorithm> [options]
mfwater -h                      # lists all algorithms and options
```
Table 1 lists the algorithms in the order of the two papers.
A helper prepares or tests a run of the main algorithm above it.

**Table 1.** Algorithms of `mfwater`.

| Paper | Algorithm | Purpose |
|---|---|---|
| I: MFMC, forward problem | [`mfmc-run`](#mfmc-run) | the whole MFMC procedure of paper I in one command that can be restarted |
| | `mfmc-jobscript` | helper: writes the SLURM job script of an `mfmc-run` |
| | [`build`, `chemmodel-prep`, `chemmodel-post`, `mfmc-prep`, `model-select`, `eval-estimator`, `mfmc`](#step-by-step-procedure) | the same procedure step by step, as it was carried out for paper I |
| II: MFDA, inverse problem | [`markov-chain`](#markov-chain) | the MFDA Markov chains |
| | `mfda-jobscript` | helper: writes the SLURM job script of a `markov-chain` run |
| | `mfda-ncpu` | helper: prints the number of cores that a `markov-chain` run needs |
| | `mfda-smoke` | test: one MD evaluation, to check the external programs |

**Configuration file.** All options can also be given in a [TOML](https://toml.io/en/) file, which is read with `-c`:
```bash
mfwater -c run.toml
```
The keys are the long option names without the leading dashes (`molecules`, `forward-model`, ...; `-` and `_` are interchangeable), and `algorithm`, `input` and `output` for `-a`, `-i` and `-o`.
Values in the file override the command line, because the file is the record of a run; `mfmc-run` and `markov-chain` keep a copy of it in their run directory.
The algorithm is the exception: if `-a` and the key `algorithm` name different algorithms, the program stops before anything runs.
A helper of Table 1 may be called with `-a` on the TOML file of the run it belongs to, for example `mfwater -a mfda-ncpu -c run.toml`.

**Forward model.** `mfmc-run`, `markov-chain`, `mfda-smoke` and the two job-script helpers require `--forward-model`.
The value `md` runs the MD simulations, and `dummy` is a cheap stand-in for tests whose numbers only look like results.
The option has no default, so that a forgotten option cannot silently produce such numbers.

**Box shape.** The boxes are cubic by default; `--orthoboxy` selects tetragonal boxes of the [OrthoBoXY](https://doi.org/10.1021/acs.jpcb.3c04492) method. Cubic and tetragonal results need separate run directories.

**Units.** $D$ is given in $10^{-9}$ m²/s by the MFDA algorithms and stored in $10^{-12}$ m²/s in the HDF5 files of paper I. Costs and budgets are in core-seconds: the LAMMPS wall time multiplied by the number of MPI ranks.

## Paper I: MFMC forward problem

### mfmc-run
`mfmc-run` carries out the MFMC procedure of paper I in two phases.
In the calibration phase, every model (one number of molecules) is evaluated at the same parameter sets.
From these results the program computes the standard deviation, the correlation with the largest model and the cost of every model, and it selects the models for the estimator.
In the performance phase, the program distributes each budget over the selected models, evaluates new parameter sets and computes the MFMC estimator, its root mean squared error and the ratio `gamma` of its mean squared error to that of plain Monte Carlo with the largest model.

All settings go into a run TOML, for example:
```toml
algorithm     = "mfmc-run"
forward_model = "md"
workdir       = "./mfmc_run"
molecules     = [1024, 512, 256, 128, 64, 32]
evals         = 10          # calibration evaluations per model
budgets       = [1e5, 1e6]  # core-seconds
params        = "lj"        # perturbed parameters: lj, q or lj-q
total_cpus    = 96          # cores of the job
seed          = 1
```
On a cluster, write the job script and submit it:
```bash
mfwater -a mfmc-jobscript --cluster marvin -c run.toml    # writes run-mfmc-marvin.sh
sbatch run-mfmc-marvin.sh
```
To continue an interrupted run, submit the same script again.
Evaluations with a result are not repeated, and an interrupted MD simulation resumes from its LAMMPS restart files.
To share the work, the same script can be submitted several times; the jobs claim evaluations through files in `cache/`.
The settings that determine the results are stored in `manifest.json` and compared on every restart, and a run with different settings is refused.

Further settings are described in `mfwater -h`. The most important ones are `protocol` (`paper1` by default; `paper1-exact` replays paper I bitwise but cannot resume interrupted simulations), `stop_after = "calibration"`, `rmse_cost`, and `calibration_from`, `replay_from` and `replay_performance_from`, which reuse the calibration or the parameter sets of paper-I files.

The run directory contains:
```
manifest.json               settings, seed, package version, git hash, msdiff version
config.toml                 copy of the run TOML
cache/N{n}/{key_hash}/      one directory per MD evaluation (result.json, attempt_k/)
calibration.hdf5            calibration phase, file format of paper I
selection.json              selected models
performance_<budget>.hdf5   performance phase, one file per budget
summary.hdf5                estimator, RMSE, gamma and allocation of all budgets
```
The layout of the HDF5 files is described in the module `mfwater.algo_mfmc_run.results`.

### Step-by-step procedure
The algorithms `build` to `mfmc` carry out the same procedure one step at a time on one HDF5 file.
The user runs LAMMPS, TRAVIS and msdiff between the steps.
Each step stores its name in the file (attribute `last_algo`) and refuses to run in the wrong order.
The files can be inspected with `h5dump -n 1 <file>`.
```bash
mfwater -a build --models 3 --molecules 128 64 32 --evals 50 50 50 -o models.hdf5
mfwater -a chemmodel-prep -i models.hdf5 --models-dir calib --seed 1
#   run LAMMPS, TRAVIS and msdiff in every calib/model_k/eval_j
mfwater -a chemmodel-post -i models.hdf5 --models-dir calib
mfwater -a mfmc-prep -i models.hdf5
mfwater -a model-select -i models.hdf5 -o selected.hdf5
mfwater -a eval-estimator -i selected.hdf5 --budget 1e6
mfwater -a chemmodel-prep -i selected.hdf5 --models-dir perf
#   run LAMMPS, TRAVIS and msdiff in every perf/model_k/eval_j
mfwater -a chemmodel-post -i selected.hdf5 --models-dir perf
mfwater -a mfmc -i selected.hdf5
```

**Table 2.** Steps of the procedure.

| Step | What it does |
|---|---|
| `build` | creates the input file with the number of molecules and evaluations per model |
| `chemmodel-prep` | draws the parameter sets and MD seeds and writes the LAMMPS input of every evaluation; `--params lj` perturbs the Lennard-Jones parameters, `--params q` the oxygen partial charge, `--params lj-q` both |
| `chemmodel-post` | reads $D$ and the cost of every evaluation from the msdiff and LAMMPS output |
| `mfmc-prep` | computes mean, standard deviation and correlation of every model |
| `model-select` | selects the subset of models whose estimator has the smallest error for its cost, and writes it to a new file |
| `eval-estimator` | distributes the budget (`--budget`, core-seconds) over the selected models; then the simulations are run again with the new numbers of evaluations |
| `mfmc` | computes the MFMC estimator, its root mean squared error and `gamma` |

Use a new `--models-dir` for every phase: `chemmodel-prep` refuses to write into existing simulation directories.
Which files `chemmodel-prep` writes into each evaluation directory and which output files `chemmodel-post` reads is described in the docstrings of `mfwater.algo_chemical_model.chemical_model`.

## Paper II: MFDA inverse problem

### markov-chain
`markov-chain` samples the posterior distribution of the calibrated OPC3 parameters: the Lennard-Jones parameters $\epsilon_\text{OO}$ and $\sigma_\text{OO}$ of the oxygen pair and the oxygen partial charge $q_\text{O}$.
The posterior is the probability distribution of the parameters given the experimental data; the likelihood is the factor in it that measures how well a simulated $D$ agrees with the data.
The levels are numbered from 1, the largest box, to the smallest box.
Every step on a level runs a short Markov chain (a subchain) on the next smaller box, takes one of its states as the proposal and accepts it with the delayed-acceptance probability. This probability corrects for the difference between the two boxes, so that the chain on level 1 samples the posterior of the largest box, although most simulations run in the small boxes.
The likelihood compares the simulated $D$ of a level with the mean of 24 experimental values. Because $D$ grows with the box length, a finite-size correction $C_l$ (Yeh and Hummer) is added to the simulated value first.
```bash
mfwater -a markov-chain --forward-model md --workdir ./mfda_run --chains 4 \
    --molecules 1024 128 32 --mcchainlength 1000 --mcburnin 100 --mcsubchainlength 10 \
    --likelihood-widths <t_1> <t_2> <t_3> --fs-correction yeh-hummer --params lj --seed 1
```
The likelihood widths $t_l$ are a setting of the sampler; how to choose them is described under `--likelihood-widths` in `mfwater -h`.

**Table 3.** Main options of `markov-chain`; the full list is in `mfwater -h`.

| Option | Meaning (default) |
|---|---|
| `--forward-model {md,dummy}` | forward model (required) |
| `--likelihood-widths` | width $t_l$ added to the likelihood on each level $l$, in $10^{-9}$ m²/s, one value per level (required) |
| `--fs-correction {yeh-hummer,none}` | finite-size correction $C_l$ added to the simulated $D$ on every level (required) |
| `--molecules` | molecules per level, strictly decreasing; the number of values is the number of levels |
| `--mcchainlength`, `--mcburnin` | kept steps $M_1$ (1000) and burn-in steps $B$ (100) on level 1; the burn-in steps are discarded because the chain has not yet reached the posterior |
| `--mcsubchainlength` | subchain length on levels 2 and higher (10) |
| `--params {lj,q,lj-q}` | calibrated parameters; the others stay at the OPC3 values (`lj`) |
| `--chains` | independent chains, run at the same time (1) |
| `--replicas` | number $R_l$ of independent MD runs per evaluation on each level, whose mean $D$ the chain uses (1 per level) |
| `--seed` | seed of the run (random, printed and stored) |
| `--workdir`, `-o` | run directory (`./mfda_run`) and name of the summary file in it (`default.hdf5`) |

Replicas reduce the noise of $D$: the standard deviation of the mean of $R_l$ independent runs is $\sqrt{R_l}$ times smaller than that of one run.
The replicas of one evaluation run at the same time, so they multiply the core-hours but not the wall time, provided the job has enough cores.

The run directory contains:
```
manifest.json               settings, seed, package version, git hash
config.toml                 copy of the run TOML
cache/chain_000/N{n}/...    one directory per MD evaluation and replica
chain_000.hdf5, ...         samples and proposals of every level after the burn-in, estimator of the chain
default.hdf5                estimators of all chains, their mean and standard deviation
```
To continue an interrupted run, run the same command or submit the same job script again.
Finished chains are skipped, and a run whose summary file exists is complete and is refused.
The other chains start again from their first step with the same seed and find their earlier evaluations in the cache, so they continue where they stopped; an interrupted MD simulation resumes from its LAMMPS restart files.
The settings that determine the results are compared with `manifest.json`, and a run with different settings is refused.
Nothing in the run directory is overwritten or deleted.

### Cluster jobs and tests
For a cluster job, the options of the run go into a run TOML with `algorithm = "markov-chain"`.
`mfda-ncpu` prints the number of cores the run needs, and `mfda-jobscript` writes the job script:
```bash
mfwater -a mfda-ncpu -c run.toml
mfwater -a mfda-jobscript --cluster marvin -c run.toml    # writes run-mfda-marvin.sh
sbatch run-mfda-marvin.sh
```
A run needs as many cores as all chains use when they evaluate the same level at the same time, that is, the number of chains times the largest product of $R_l$ and the cores of one MD run on level $l$.
If this exceeds one node and the cluster profile defines a command for several nodes, the job script spreads the MD runs over several nodes; each MD run stays on one node.
A cluster is described by a profile; to add one, copy `src/mfwater/algo_mfda/data/clusters/marvin.toml` and pass it with `--cluster-file`.

`mfda-smoke` runs one MD evaluation at the OPC3 parameters and prints $D$, to test the external programs and the job environment:
```bash
mfwater -a mfda-smoke --forward-model md --molecules 32 --workdir ./mfda_run
```
The evaluation is stored in `<workdir>/smoke`. With `--replicas R` it runs `R` simulations at the same time.

### Where the mathematics is
The sampler is in `src/mfwater/algo_mfda/engine.py`, which reads and writes no files.
Its module docstring relates each algorithm of the Supporting Information of paper II to a function and each symbol to a variable.
The problem data are in `algo_mfda/problem.py` (reference values, prior) and `algo_mfda/finite_size.py` (finite-size corrections $C_l$), and the interface of the forward model is in `md/forward_model.py`.
All other modules handle the command line, files, restarts, cluster jobs and the MD simulations.

## Reference
This software accompanies two papers.

1. T. Frömbgen, A. Kuhn, J. Dölz, B. Kirchner, [A Multifidelity Monte Carlo Approach for Simulating the Diffusion Coefficient of Water. I. Forward Problem](https://doi.org/10.1063/5.0308381). *J. Chem. Phys.* **2026**, 164, 024504.
2. T. Frömbgen, A. Kuhn, J. Dölz, B. Kirchner, A Multifidelity Monte Carlo Approach for Simulating the Diffusion Coefficient of Water. II. Inverse Problem. *In preparation.*
