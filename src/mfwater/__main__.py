"""
Entry point for the command line interface via ``python -m mfwater``.

The exit code of :func:`mfwater.cli.console_entry_point` becomes the exit code of the
process.
"""

from .cli import console_entry_point

if __name__ == "__main__":
    raise SystemExit(console_entry_point())
