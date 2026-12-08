"""
Command line interface
======================

This package contains the entry point of the command line interface, which dispatches
``mfwater -a <algorithm>`` to the algorithm functions.
"""

from .entrypoint import console_entry_point
