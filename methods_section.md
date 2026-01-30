# Methods

## Participants and Data

We analysed polysomnographic (PSG) recordings from 10 healthy participants (subject IDs SC4011, SC4021, SC4031, SC4041, SC4051, SC4061, SC4071, SC4081, SC4091, SC4101) drawn from the Sleep-EDF Cassette Database, a publicly available dataset hosted on PhysioNet (Kemp et al., 2000; Goldberger et al., 2000). Recordings were acquired during full-night sleep sessions using standard European Data Format (EDF). Sleep stages were manually scored in 30-second epochs according to Rechtschaffen and Kales criteria, with annotations provided as separate hypnogram EDF files.

## EEG Acquisition and Preprocessing

Two bipolar EEG channels were selected for analysis: Fpz-Cz (frontal-central midline) and Pz-Oz (parietal-occipital midline), providing anterior-to-posterior coverage along the scalp midline. Non-neural channels (EOG, EMG, respiration, temperature) were excluded prior to analysis to prevent physiological artifact contamination. EEG data were sampled at 100 Hz. Raw signals were converted from volts to microvolts (multiplication by 10^6) to ensure physiologically interpretable scaling. Data from both EEG channels were averaged to produce a single composite signal for each participant.

## Sleep-Stage Transition Identification

We identified six transition types from the hypnogram annotations: three deepening transitions (Wake-to-N1, N1-to-N2, N2-to-N3) and three lightening transitions (N3-to-N2, N2-to-N1, N1-to-Wake). A transition was defined as any consecutive pair of 30-second epochs scored as different stages. For each identified transition, we extracted a 600-second analysis window centred on the transition boundary: 300 seconds before (pre-transition) and 300 seconds after (post-transition). Transitions occurring within 300 seconds of the recording start or end were excluded. This procedure yielded 773 usable transitions across all subjects (Wake-to-N1: 104; N1-to-N2: 173; N2-to-N3: 203; N3-to-N2: 183; N2-to-N1: 76; N1-to-Wake: 34).

## Consciousness Gradient Index (CGI) Calculation

For each 30-second epoch within the analysis window, we computed the Consciousness Gradient Index as:

CGI = sqrt(phi * rho) * 10

where phi is an adaptive information-integration metric and rho = 1.0 for natural (unperturbed) sleep. The phi metric was tailored to the spectral feature most informative for each transition type:

- *Alpha power* (8-12 Hz) for Wake-to-N1, N1-to-Wake, and REM-related transitions, computed as the mean power spectral density (PSD) within the alpha band.
- *Spindle density proxy* (11-16 Hz) for N1-to-N2 and N2-to-N1 transitions. For N1-to-N2 (deepening), the metric was inverted: phi = 10 / (1 + P_spindle * 10^12), reflecting the inverse relationship between spindle emergence and waking-state information integration.
- *Spectral entropy* (0.5-30 Hz) for N2-to-N3 and N3-to-N2 transitions, computed as the normalised Shannon entropy of the PSD: H = -sum(p_i * log2(p_i)), where p_i are the normalised power values across the 0.5-30 Hz band.

All PSD estimates used Welch's method with 2-second Hanning windows (nperseg = 200 samples at 100 Hz).

## Lempel-Ziv Complexity (LZc)

As a convergent validity measure, we computed normalised Lempel-Ziv complexity (Lempel & Ziv, 1976) for each 30-second epoch. The EEG signal was binarised relative to the epoch median, and the LZ76 algorithm was applied to the resulting binary sequence. Raw complexity values were normalised by the theoretical maximum for a sequence of length n: LZc_norm = LZc / (n / log2(n)). This metric provides a model-free estimate of signal complexity that is independent of spectral assumptions.

## Spindle Detection

For the spindle-CGI coupling analysis, sleep spindles were detected in N1-to-N2 transitions using the following procedure. The EEG signal was bandpass filtered at 11-16 Hz using a fourth-order Butterworth filter applied bidirectionally (zero-phase). Root-mean-square (RMS) amplitude was computed in 0.5-second sliding windows (50 samples at 100 Hz). A spindle event was defined as any interval where the RMS exceeded the mean plus 1.5 standard deviations for a minimum duration of 0.5 seconds. For each transition, we recorded the timing of the first spindle onset after the transition boundary (t = 0) and the spindle density (events per second) within a 60-second window centred on the transition.

## Analysis 1: Transition-Locked Grand Averaging

All CGI trajectories of a given transition type were interpolated onto a common time grid (20 equally spaced points spanning -300 to +300 seconds relative to the transition boundary) and averaged across all transitions and subjects. Standard error of the mean (SEM) was computed at each time point. The point of maximum rate of change was identified as the time at which |dCGI/dt| was maximal in the averaged trajectory.

## Analysis 2: Model Comparison

For each transition type, we fit three models to the grand-averaged trajectory using nonlinear least-squares optimisation (scipy.optimize.curve_fit):

- *Linear*: CGI(t) = a*t + b (2 parameters)
- *Sigmoid*: CGI(t) = L / (1 + exp(-k*(t - t_0))) + b (4 parameters)
- *Hyperbolic tangent*: CGI(t) = a * tanh(k*(t - t_0)) + b (4 parameters)

Model selection was performed using the Akaike Information Criterion (AIC = n * ln(SS_res / n) + 2k, where k is the number of parameters). R-squared values were computed as 1 - SS_res / SS_tot. For the tanh and sigmoid models, initial parameter estimates were set to [range(CGI)/2, 0.02, 0, mean(CGI)] with bounds constraining the steepness parameter k to [0.001, 10] and the inflection point t_0 to [-300, 300] seconds. Maximum function evaluations were set to 5000.

## Analysis 3: Within-Subject Consistency

To assess whether nonlinear dynamics were consistent across individuals or driven by outlier subjects, model comparison was repeated separately for each subject. For each subject, all transitions of a given type were pooled and the linear and tanh models were fit to the concatenated data. The proportion of subjects for which tanh outperformed linear (by AIC) was recorded for each transition type. Bootstrap confidence intervals on this proportion were obtained by resampling subjects with replacement (1000 iterations).

## Analysis 4: Hysteresis

Hysteresis was tested by comparing deepening and lightening trajectories at each stage boundary (N1-to-N2 vs N2-to-N1; N2-to-N3 vs N3-to-N2). Trajectories were interpolated onto the common time grid and averaged separately for each direction. Hysteresis magnitude was quantified as the area between the mean deepening and lightening curves (trapezoidal integration of |CGI_deep(t) - CGI_light(t)|). Statistical significance was assessed using a permutation test: transition labels (deepening vs lightening) were randomly shuffled 1000 times, and the hysteresis magnitude was recalculated for each permutation to construct a null distribution. The p-value was defined as the proportion of null values equal to or exceeding the observed hysteresis magnitude.

## Analysis 5: Critical Slowing Down

We tested for two signatures of critical slowing down in the pre-transition period (t < 0). First, the pre-transition interval was divided into five equally spaced temporal bins, and the CGI variance was computed within each bin. A positive linear trend in variance approaching the transition (slope > 0, p < 0.05 by linear regression) was taken as evidence of variance inflation. Second, rolling lag-1 autocorrelation was computed in a sliding window of four epochs, and the trend in autocorrelation toward the transition was assessed by linear regression.

## Analysis 6: Spindle-CGI Coupling

For each N1-to-N2 transition, the CGI inflection point was defined as the time at which |dCGI/dt| was maximal. The temporal lag between the first detected spindle onset and the CGI inflection point was computed as: lag = t_inflection - t_spindle. Negative lag values indicate that spindle onset preceded CGI inflection. The distribution of lags was tested against zero using a one-sample t-test. Bootstrap confidence intervals (1000 resamples at the subject level) were computed on the mean lag. Additionally, we tested the correlation between spindle density and CGI change magnitude (post minus pre mean), and between first spindle timing and CGI inflection timing, using Pearson correlation.

## Analysis 7: Convergent Validity (CGI-LZc)

Epoch-level CGI and LZc values were correlated using Pearson correlation, both overall and separately within each sleep stage (Wake, N1, N2, N3). Model comparison (linear vs tanh) was repeated on the grand-averaged LZc trajectories for all six transition types. Hysteresis was tested on LZc trajectories using the same permutation procedure described above. Convergence was assessed as the proportion of transitions for which CGI and LZc agreed on the best-fitting model.

## Analysis 8: Null Model and Bootstrap Validation

To ensure robustness, three validation procedures were applied. First, hysteresis significance was tested against shuffled null distributions (1000 permutations, as described above). Second, subject-level bootstrap resampling (1000 iterations, sampling 10 subjects with replacement) was used to estimate 95% confidence intervals on the proportion of resamples in which tanh outperformed linear, the hysteresis magnitude, and the mean spindle-CGI lag. Third, the bootstrap confidence interval for the spindle-CGI lag was inspected to determine whether it excluded zero.

## Software and Reproducibility

All analyses were implemented in Python 3.13. EEG data were read and preprocessed using MNE-Python (Gramfort et al., 2013). Spectral analysis used SciPy (Virtanen et al., 2020). Nonlinear model fitting used scipy.optimize.curve_fit. Statistical tests used scipy.stats. Figures were generated with Matplotlib (Hunter, 2007). All analysis scripts and outputs are available at the project repository.
