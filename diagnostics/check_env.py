#!/usr/bin/env python3
"""Environment and GPU check: offline model load, no dataset.

Usage: cd diagnostics && sbatch check_env.sh, or in an allocation:
    srun python diagnostics/check_env.py [--model <repo_id or dir>]
Same on MI300A and MI250X. Exit code 1 if a check fails.
Ref: https://dci.dci-gitlab.cines.fr/webextranet/user_support/index.html

The model and environment checks live in check_data.py (shared with the
dataset checks); this entry point runs them without a dataset.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import check_data


if __name__ == "__main__":
    check_data.__doc__ = __doc__  # --help describes this entry point, not check_data
    if "--no-dataset" not in sys.argv:
        sys.argv.append("--no-dataset")
    check_data.main()
