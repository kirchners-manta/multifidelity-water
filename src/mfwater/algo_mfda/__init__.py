"""
Algorithm: Markov Chain
=========================

Multifidelity delayed-acceptance MCMC (MFDA) of the MF-Water program: the
algorithms ``markov-chain``, ``mfda-smoke``, ``mfda-ncpu`` and
``mfda-jobscript``.

The package is divided into three parts: the engine, which is the sampler;
the problem data, which are the numbers that define the calibration; and the
technical code around them. A reader who wants to compare the sampler with the
pseudocode of the SI needs the engine, and the problem data for the numbers.

Engine
------
``engine.py``
    The sampler. It implements the SI algorithms ``MarkovChain``
    (``run_chain``), ``MultifidelityMCMC`` (``multifidelity_markov_chain`` and
    ``mfda_step``), ``ChemicalMH`` (``chemical_mh``) and ``AcceptanceProb``
    (``acceptance_probability``), together with the likelihood, the prior, the
    proposal kernel and the estimator of one chain. Its own import statements
    name only the standard library, numpy, the forward-model interface and the
    reference values. Importing it nevertheless loads the whole package,
    because Python runs this ``__init__.py`` first. The module docstring lists
    what in ``engine.py`` is not mathematics.

The fifth SI algorithm, ``ForwardModelEval``, enters the sampler as a callable
``forward(N, theta) -> D``. Its interface is
:class:`mfwater.md.forward_model.ForwardModel`, which belongs to the engine;
its implementations are in :mod:`mfwater.md`.

Problem data
------------
``problem.py``
    The experimental reference values, the prior mean and widths and the
    parameter subsets that can be calibrated. The numbers are defined in
    ``mfwater.argparser.constants``.
``finite_size.py``
    The finite-size corrections ``C_l`` of the likelihood (Yeh and Hummer).
    The formula is mathematics; the module takes the temperature and the
    viscosity from the msdiff arguments of the MD analysis and the box length
    from the MD code, and it resolves the name given with ``--fs-correction``.

Technical side
--------------
``arguments.py``
    Builds the configuration of the sampler from the command-line arguments.
``run_manager.py``
    Run directory, manifest and restart checks, running the chains at the
    same time, number of CPUs, smoke test. It is the only module that calls
    the sampler.
``result_files.py``
    The HDF5 result file of a chain and the summary file. The summary holds
    the estimator of a run with several chains, the mean of the chain
    estimators, and their standard deviation; this is the one piece of
    mathematics on the technical side.
``jobscript.py``
    Batch job script for a cluster.
``cache.py``, ``forward_model.py``, ``md_pipeline.py``
    Old import paths of names that moved to :mod:`mfwater.md`. They contain
    no logic and the package does not use them.

A ``markov-chain`` run
----------------------
``mfwater -a markov-chain ...`` is dispatched by ``mfwater.cli`` to
``run_manager.markov_chain_eval``. This function checks the arguments, creates
the run directory with its manifest (or compares the arguments with the
manifest of an existing run directory) and runs the unfinished chains at the
same time, each in its own process; a single remaining chain runs in the
calling process. For each chain the code builds an ``MFDAConfig``
(``arguments.make_config``), a forward model (``mfwater.md``: MD programs or
dummy, wrapped by the cache and the replica average) and a random number
generator, and calls ``engine.run_chain(config, forward, rng, seed)``. The
returned samples, proposals and estimator are written to
``chain_{c:03d}.hdf5``. When all chains have ended, the summary file with the
mean of their estimators is written.
"""

from ..md.cache import CachedForwardModel
from ..md.dummy import DummyForwardModel
from ..md.forward_model import ForwardModel
from ..md.keys import derive_seeds, evaluation_key, key_hash
from ..md.pipeline import MDForwardModel
from .arguments import build_config, make_config
from .engine import (
    ChainResult,
    ChainState,
    MFDAConfig,
    mfda_estimator,
    mfda_step,
    run_chain,
)
from .jobscript import ClusterProfile, load_profile, mfda_jobscript
from .run_manager import markov_chain_eval, mfda_ncpu, mfda_smoke, required_cpus
