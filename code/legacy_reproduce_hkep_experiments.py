"""Compatibility entry point for the retained descriptive examples.

The older monolithic implementation has moved to descriptive_core.py and
reproduce_descriptive.py. This command reproduces current Figure 3, Tables 2/3,
and Appendix D descriptive illustrations with PDF/PNG/CSV output, without TeX.
Historical asymptotic/truncation demonstrations remain in notebook 02.

    python code/legacy_reproduce_hkep_experiments.py --output runs/descriptive
"""
from descriptive_core import (  # Existing descriptive helper imports remain usable.
    BASE_SEED, display_name, normalize, sample_uniform_s2, sample_vmf_s2,
    fibonacci_sphere, make_synthetic, make_synthetic_one, make_digits,
    spectral_energies_s2, heat_from_B, lc_diversity, metrics, profile_values,
)
from reproduce_descriptive import main

if __name__ == '__main__':
    main()
