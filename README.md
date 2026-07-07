# Heat Kernel Entropy Profiles

This repository contains jupyter notebooks to reproduce examples from the manuscript titled

> **Heat-Kernel Entropy Profiles and Geometric Effective Sample Size for Weighted Measures on Manifolds**.

The repository is intentionally lightweight. Each notebook, accompanied by description, code, and inline plots, can be opened and run independently.

## Notebooks

- [01_s2_synthetic_profiles](notebooks/01_s2_synthetic_profiles.ipynb)  
  Synthetic spherical examples, summary table, heat-kernel entropy profiles, and point-cloud visualizations.

- [02_asymptotics_and_truncation](notebooks/02_asymptotics_and_truncation.ipynb)  
  Small-time and large-time profile checks, plus sensitivity of the spherical heat-kernel series to harmonic truncation.

- [03_self_normalized_importance_sampling](notebooks/03_self_normalized_importance_sampling.ipynb)  
  A self-normalized importance-sampling stress test on the sphere.

- [04_digits_embedding_profiles](notebooks/04_digits_embedding_profiles.ipynb)
  A reproducible normalized-embedding example using the scikit-learn digits dataset.

## Installation

Create a clean environment and install the requirements:

```bash
pip install -r requirements.txt
```

Then start Jupyter:

```bash
jupyter notebook
```

or

```bash
jupyter lab
```

## Reproducibility

The notebooks set their own random seeds and define all helper functions they need.  Running the notebooks from top to bottom regenerates the tables and plots shown in the repository.

## License

MIT License.  See `LICENSE`.
