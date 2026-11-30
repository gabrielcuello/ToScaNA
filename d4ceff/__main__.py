"""Allows ``python -m toscana.d4ceff [options] numors`` (runs cli.main)."""

import sys

from .cli import main

sys.exit(main())
