# Bifurcation Signatures in Sleep-Stage Transitions

Analysis pipeline testing for nonlinear dynamics signatures in EEG-derived consciousness gradient trajectories during sleep-stage transitions.

## Overview

This repository contains the complete analysis code for detecting bifurcation signatures — threshold dynamics, hysteresis, and critical slowing down — in the Consciousness Gradient Index (CGI) computed from polysomnographic EEG recordings. Lempel-Ziv complexity (LZc) is used as a convergent validity measure.

**Dataset:** [Sleep-EDF Expanded Database](https://physionet.org/content/sleep-edfx/) (PhysioNet)
**Subjects:** 10 participants from the Cassette study (SC4011–SC4101)
**EEG channels:** Fpz-Cz, Pz-Oz (100 Hz)

## Analyses

| Script | Description |
|--------|-------------|
| `bifurcation_analysis.py` | Core pipeline: loads Sleep-EDF data, computes CGI trajectories around transitions, runs variance inflation, autocorrelation, model comparison (linear vs sigmoid vs tanh), and hysteresis tests |
| `within_subject_bifurcation.py` | Per-subject model comparison and hysteresis to test consistency across individuals |
| `transition_locked_averaging.py` | Grand-average CGI trajectories aligned to transition point with SEM, inflection detection, and model fits |
| `spindle_cgi_coupling.py` | Spindle detection (11–16 Hz) and temporal coupling with CGI inflection points at N1-to-N2 transitions |
| `null_model_bootstrap.py` | Permutation tests for hysteresis (1000 shuffles) and bootstrap confidence intervals (1000 subject-level resamples) |
| `lempel_ziv_convergent.py` | Lempel-Ziv complexity analysis for convergent validity with CGI |
| `publication_figures.py` | Publication-quality figures (300 DPI): grand averages, hysteresis loops, spindle coupling |
| `publication_summary_table.py` | Formatted summary tables of all findings |
| `comprehensive_figure.py` | Combined 12-panel overview figure |
| `methods_section.md` | Full methods text for manuscript |

## Key Findings

- **Nonlinear dynamics:** Tanh (threshold-like) models outperform linear fits for 5/6 transition types on grand-averaged trajectories (R² 0.41–0.85 vs 0.13–0.67)
- **Hysteresis:** Deepening and lightening transitions follow asymmetric paths (N1↔N2: z = 24.7, p < 0.0001; N2↔N3: z = 3.0, p = 0.014)
- **Spindle coupling:** Sleep spindles precede CGI inflection by 46 ± 11 s (p = 0.0001) in 71% of N1→N2 transitions
- **No critical slowing down:** Variance inflation and autocorrelation increase were not detected (0/6 transitions)
- **Convergent validity:** LZc agrees with CGI on best model for 5/6 transitions; within-stage correlations up to r = 0.74
- **Within-subject consistency:** Wake→N1 shows nonlinear superiority in 10/10 subjects; bootstrap confirms tanh wins 98–100% of resamples

## Requirements

```
numpy
scipy
pandas
matplotlib
mne
```

Install with:

```bash
pip install numpy scipy pandas matplotlib mne
```

## Data Setup

1. Download the Sleep-EDF Cassette files from [PhysioNet](https://physionet.org/content/sleep-edfx/)
2. Place PSG files (`SC*-PSG.edf`) in a `sleep_cassette/` directory
3. Place hypnogram files (`SC*-Hypnogram.edf`) in a `hypno/` directory alongside `sleep_cassette/`
4. Update `DATA_DIR` and `HYPNO_DIR` paths in each script

## Usage

Run scripts in order (each is self-contained):

```bash
python bifurcation_analysis.py
python within_subject_bifurcation.py
python transition_locked_averaging.py
python spindle_cgi_coupling.py
python null_model_bootstrap.py
python lempel_ziv_convergent.py
python publication_figures.py
python publication_summary_table.py
python comprehensive_figure.py
```

All outputs (figures, CSVs) are saved to `bifurcation_analysis/` subdirectories.

## CGI Formula

```
CGI = sqrt(phi * rho) * 10
```

Where phi is an adaptive spectral metric:
- **Wake↔N1:** Alpha power (8–12 Hz)
- **N1↔N2:** Spindle density (11–16 Hz, inverted for deepening)
- **N2↔N3:** Spectral entropy (0.5–30 Hz)

rho = 1.0 for natural sleep.

## Citation

If you use this code, please cite:

> Dobbin, E. (2026). Bifurcation signatures in sleep-stage transitions: Evidence for nonlinear consciousness dynamics. *Consciousness Gradient Theory Group Ltd.*

## License

MIT
