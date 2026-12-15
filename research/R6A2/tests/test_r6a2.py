"""Entry point for the 27 registered checks.

The pipeline calls run_registered_checks with the artifact context after inference is sealed.
Importing this module does not score a fingerprint.
"""

from r6a2.checks import execute as run_registered_checks

__all__ = ["run_registered_checks"]
