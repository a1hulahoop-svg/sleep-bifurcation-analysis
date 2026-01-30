"""
Null Model and Bootstrap Validation
====================================
Part A: Shuffled null model for hysteresis
Part B: Bootstrap confidence intervals
Part C: Summary statistics
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats, signal
from scipy.signal import welch
from scipy.optimize import curve_fit
import mne
import os
import glob
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\sleep_cassette"
HYPNO_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\hypno"
OUTPUT_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\bifurcation_analysis\null_bootstrap"
EEG_CHANNELS = ['EEG Fpz-Cz', 'EEG Pz-Oz']

EPOCH_LENGTH = 30
WINDOW_BEFORE = 300
WINDOW_AFTER = 300
N_PERM = 1000
N_BOOT = 1000

SUBJECTS = ['SC4011', 'SC4021', 'SC4031', 'SC4041', 'SC4051',
            'SC4061', 'SC4071', 'SC4081', 'SC4091', 'SC4101']

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(42)

# --- Reusable functions ---

def calculate_phi_adaptive(data, sfreq, transition_type):
    if 'N1->N2' in transition_type or 'N2->N1' in transition_type:
        freqs, psd = welch(data, fs=sfreq, nperseg=min(len(data), int(sfreq * 2)))
        mask = (freqs >= 11) & (freqs <= 16)
        if np.any(mask):
            sp = np.mean(psd[mask])
            if 'N1->N2' in transition_type:
                return 10 / (1 + sp * 1e12)
            return sp
        return np.mean(psd)
    elif 'N2->N3' in transition_type or 'N3->N2' in transition_type:
        freqs, psd = welch(data, fs=sfreq, nperseg=min(len(data), int(sfreq * 2)))
        mask = (freqs >= 0.5) & (freqs <= 30)
        psd_band = psd[mask]
        psd_norm = psd_band / np.sum(psd_band)
        psd_norm = psd_norm[psd_norm > 0]
        return -np.sum(psd_norm * np.log2(psd_norm))
    else:
        freqs, psd = welch(data, fs=sfreq, nperseg=min(len(data), int(sfreq * 2)))
        mask = (freqs >= 8) & (freqs <= 12)
        if np.any(mask):
            return np.mean(psd[mask])
        return np.mean(psd)

def extract_epoch_trajectory(eeg_data, sfreq, transition_sample, transition_type):
    samples_per_epoch = int(EPOCH_LENGTH * sfreq)
    samples_before = int(WINDOW_BEFORE * sfreq)
    samples_after = int(WINDOW_AFTER * sfreq)
    start = int(transition_sample - samples_before)
    end = int(transition_sample + samples_after)
    if start < 0 or end > len(eeg_data):
        return None, None
    n_epochs = (end - start) // samples_per_epoch
    times, cgis = [], []
    for i in range(n_epochs):
        es = start + i * samples_per_epoch
        ee = es + samples_per_epoch
        phi = calculate_phi_adaptive(eeg_data[es:ee], sfreq, transition_type)
        cgis.append(np.sqrt(phi) * 10)
        times.append((es + samples_per_epoch // 2 - transition_sample) / sfreq)
    return np.array(times), np.array(cgis)

def hysteresis_area(trajs_a, trajs_b):
    common_t = np.linspace(-WINDOW_BEFORE, WINDOW_AFTER, 20)
    def avg(trajs):
        interped = [np.interp(common_t, t, c) for t, c in trajs if len(t) > 3]
        return np.mean(interped, axis=0) if interped else None
    ma, mb = avg(trajs_a), avg(trajs_b)
    if ma is None or mb is None:
        return np.nan
    return np.trapz(np.abs(ma - mb), common_t)

def linear_model(t, a, b):
    return a * t + b

def tanh_model(t, a, k, t0, b):
    return a * np.tanh(k * (t - t0)) + b

def fit_r2(times, cgis, model_func, p0=None, bounds=None):
    ss_tot = np.sum((cgis - np.mean(cgis)) ** 2)
    if ss_tot == 0:
        return np.nan
    try:
        if bounds:
            popt, _ = curve_fit(model_func, times, cgis, p0=p0, bounds=bounds, maxfev=5000)
        else:
            popt, _ = curve_fit(model_func, times, cgis)
        ss_res = np.sum((cgis - model_func(times, *popt)) ** 2)
        return 1 - ss_res / ss_tot
    except Exception:
        return np.nan

def tanh_r2(times, cgis):
    p0 = [np.ptp(cgis) / 2, 0.02, 0, np.mean(cgis)]
    bounds = ([-np.inf, 0.001, -300, -np.inf], [np.inf, 10, 300, np.inf])
    return fit_r2(times, cgis, tanh_model, p0, bounds)

def linear_r2(times, cgis):
    return fit_r2(times, cgis, linear_model)

def detect_spindles(eeg_segment, sfreq, threshold_sd=1.5, min_duration=0.5):
    nyq = sfreq / 2
    low, high = 11 / nyq, min(16 / nyq, 0.99)
    if low >= high or low <= 0:
        return []
    b, a = signal.butter(4, [low, high], btype='band')
    filtered = signal.filtfilt(b, a, eeg_segment)
    win_samples = int(0.5 * sfreq)
    if win_samples < 1 or len(filtered) < win_samples:
        return []
    rms = np.array([np.sqrt(np.mean(filtered[i:i+win_samples]**2))
                     for i in range(len(filtered) - win_samples + 1)])
    thresh = np.mean(rms) + threshold_sd * np.std(rms)
    above = rms > thresh
    min_s = max(int(min_duration * sfreq / win_samples), 1)
    spindles = []
    in_sp, start = False, 0
    for i in range(len(above)):
        if above[i] and not in_sp:
            start = i; in_sp = True
        elif not above[i] and in_sp:
            if i - start >= min_s:
                spindles.append((start, i - 1))
            in_sp = False
    if in_sp and len(above) - start >= min_s:
        spindles.append((start, len(above) - 1))
    return spindles

def spindle_cgi_lag(eeg_data, sfreq, transition_sample):
    """Return lag = CGI_inflection_time - first_spindle_time for one trial."""
    # CGI inflection
    t, c = extract_epoch_trajectory(eeg_data, sfreq, transition_sample, 'N1->N2')
    if t is None or len(t) < 4:
        return np.nan
    dt_ = np.diff(t)
    dc = np.diff(c)
    rate = dc / dt_
    rate_t = (t[:-1] + t[1:]) / 2
    inflection_t = rate_t[np.argmax(np.abs(rate))]

    # First spindle after t=0
    search_end = transition_sample + int(WINDOW_AFTER * sfreq)
    if search_end > len(eeg_data):
        return np.nan
    seg = eeg_data[transition_sample:search_end]
    spindles = detect_spindles(seg, sfreq)
    if not spindles:
        return np.nan
    first_sp_time = spindles[0][0] / sfreq
    return inflection_t - first_sp_time


# === LOAD DATA (per-subject) ===

print("Loading data per subject...")

# Store per-subject trajectories and spindle lags
subject_data = {}

for subject_id in SUBJECTS:
    eeg_path = os.path.join(DATA_DIR, f"{subject_id}E0-PSG.edf")
    hypno_candidates = glob.glob(os.path.join(HYPNO_DIR, f"{subject_id}*-Hypnogram.edf"))
    if not os.path.exists(eeg_path) or not hypno_candidates:
        continue

    print(f"  {subject_id}...")
    raw = mne.io.read_raw_edf(eeg_path, preload=True, verbose=False)
    annot = mne.read_annotations(hypno_candidates[0])
    raw.set_annotations(annot)
    eeg_chs = [ch for ch in raw.ch_names if ch in EEG_CHANNELS]
    if not eeg_chs:
        eeg_chs = [ch for ch in raw.ch_names if 'EEG' in ch]
    raw.pick(eeg_chs)
    raw.apply_function(lambda x: x * 1e6, picks='all')
    sfreq = raw.info['sfreq']
    eeg_data = raw.get_data().mean(axis=0)
    onsets = annot.onset
    descs = annot.description

    PAIRS = {
        'N1->N2': ('Sleep stage 1', 'Sleep stage 2'),
        'N2->N1': ('Sleep stage 2', 'Sleep stage 1'),
        'N2->N3': ('Sleep stage 2', 'Sleep stage 3'),
        'N3->N2': ('Sleep stage 3', 'Sleep stage 2'),
    }

    sd = {k: [] for k in PAIRS}
    spindle_lags = []

    for trans_type, (fs, ts) in PAIRS.items():
        for i in range(len(descs) - 1):
            if descs[i] == fs and descs[i + 1] == ts:
                tsamp = int(onsets[i + 1] * sfreq)
                t, c = extract_epoch_trajectory(eeg_data, sfreq, tsamp, trans_type)
                if t is not None and len(t) > 3:
                    sd[trans_type].append((t, c))
                if trans_type == 'N1->N2':
                    lag = spindle_cgi_lag(eeg_data, sfreq, tsamp)
                    if not np.isnan(lag):
                        spindle_lags.append(lag)

    sd['spindle_lags'] = spindle_lags
    subject_data[subject_id] = sd
    del raw

# Flatten trajectories
all_trajs = {k: [] for k in ['N1->N2', 'N2->N1', 'N2->N3', 'N3->N2']}
all_spindle_lags = []
for sid, sd in subject_data.items():
    for k in all_trajs:
        all_trajs[k].extend(sd[k])
    all_spindle_lags.extend(sd['spindle_lags'])

print(f"\nTrajectories: N1->N2={len(all_trajs['N1->N2'])}, N2->N1={len(all_trajs['N2->N1'])}, "
      f"N2->N3={len(all_trajs['N2->N3'])}, N3->N2={len(all_trajs['N3->N2'])}")
print(f"Spindle lags: {len(all_spindle_lags)}")

# =====================================================================
# PART A: Shuffled null model for hysteresis
# =====================================================================

print("\n" + "=" * 70)
print("PART A: SHUFFLED NULL MODEL FOR HYSTERESIS")
print("=" * 70)

def permutation_test_hysteresis(deep_trajs, light_trajs, n_perm=N_PERM):
    real_hyst = hysteresis_area(deep_trajs, light_trajs)
    if np.isnan(real_hyst):
        return real_hyst, np.nan, np.nan, np.array([])

    combined = deep_trajs + light_trajs
    n_deep = len(deep_trajs)
    null_dist = []

    for _ in range(n_perm):
        perm = np.random.permutation(len(combined))
        shuf_deep = [combined[i] for i in perm[:n_deep]]
        shuf_light = [combined[i] for i in perm[n_deep:]]
        null_dist.append(hysteresis_area(shuf_deep, shuf_light))

    null_dist = np.array(null_dist)
    null_dist = null_dist[~np.isnan(null_dist)]

    if len(null_dist) == 0:
        return real_hyst, np.nan, np.nan, null_dist

    p_value = np.mean(null_dist >= real_hyst)
    z_score = (real_hyst - np.mean(null_dist)) / np.std(null_dist) if np.std(null_dist) > 0 else np.nan

    return real_hyst, p_value, z_score, null_dist

results_a = {}
for label, dk, lk in [('N1<->N2', 'N1->N2', 'N2->N1'), ('N2<->N3', 'N2->N3', 'N3->N2')]:
    print(f"\n{label}: {len(all_trajs[dk])} deep, {len(all_trajs[lk])} light")
    real, pval, zscore, null = permutation_test_hysteresis(all_trajs[dk], all_trajs[lk])
    results_a[label] = {'real': real, 'p': pval, 'z': zscore, 'null': null}
    print(f"  Real hysteresis: {real:.2f}")
    print(f"  Null mean +/- SD: {np.mean(null):.2f} +/- {np.std(null):.2f}")
    print(f"  p-value: {pval:.4f}")
    print(f"  z-score: {zscore:.2f}")

# =====================================================================
# PART B: Bootstrap confidence intervals (subject-level resampling)
# =====================================================================

print("\n" + "=" * 70)
print("PART B: BOOTSTRAP CONFIDENCE INTERVALS")
print("=" * 70)

subject_ids = list(subject_data.keys())
n_subj = len(subject_ids)

boot_tanh_wins = {k: [] for k in ['N1->N2', 'N2->N3']}
boot_hyst = {'N1<->N2': [], 'N2<->N3': []}
boot_spindle_lag = []

common_t = np.linspace(-WINDOW_BEFORE, WINDOW_AFTER, 20)

for b in range(N_BOOT):
    if b % 200 == 0:
        print(f"  Bootstrap {b}/{N_BOOT}...")

    # Resample subjects with replacement
    resampled = np.random.choice(subject_ids, size=n_subj, replace=True)

    # Collect resampled trajectories
    r_trajs = {k: [] for k in ['N1->N2', 'N2->N1', 'N2->N3', 'N3->N2']}
    r_lags = []
    for sid in resampled:
        for k in r_trajs:
            r_trajs[k].extend(subject_data[sid][k])
        r_lags.extend(subject_data[sid]['spindle_lags'])

    # Model comparison: pool resampled trajectories, fit on grand average
    for trans in ['N1->N2', 'N2->N3']:
        trajs = r_trajs[trans]
        if len(trajs) < 3:
            continue
        interped = [np.interp(common_t, t, c) for t, c in trajs if len(t) > 3]
        if len(interped) < 3:
            continue
        gm = np.mean(interped, axis=0)
        lr = linear_r2(common_t, gm)
        tr = tanh_r2(common_t, gm)
        if not np.isnan(lr) and not np.isnan(tr):
            boot_tanh_wins[trans].append(1 if tr > lr else 0)

    # Hysteresis
    for label, dk, lk in [('N1<->N2', 'N1->N2', 'N2->N1'), ('N2<->N3', 'N2->N3', 'N3->N2')]:
        h = hysteresis_area(r_trajs[dk], r_trajs[lk])
        if not np.isnan(h):
            boot_hyst[label].append(h)

    # Spindle-CGI lag
    if r_lags:
        boot_spindle_lag.append(np.mean(r_lags))

# Results
print("\nModel comparison (proportion of resamples where tanh > linear):")
for trans in ['N1->N2', 'N2->N3']:
    wins = np.array(boot_tanh_wins[trans])
    prop = np.mean(wins)
    ci_lo = np.percentile(wins, 2.5) if len(wins) > 0 else np.nan
    ci_hi = np.percentile(wins, 97.5) if len(wins) > 0 else np.nan
    # CI on proportion via bootstrap of bootstrap isn't meaningful; use normal approx
    se = np.sqrt(prop * (1 - prop) / len(wins)) if len(wins) > 0 else np.nan
    ci_lo_p = max(0, prop - 1.96 * se)
    ci_hi_p = min(1, prop + 1.96 * se)
    print(f"  {trans}: tanh wins {prop*100:.1f}% [{ci_lo_p*100:.1f}%, {ci_hi_p*100:.1f}%] of {len(wins)} resamples")

print("\nHysteresis magnitude 95% CI:")
for label in ['N1<->N2', 'N2<->N3']:
    vals = np.array(boot_hyst[label])
    if len(vals) > 0:
        mean_h = np.mean(vals)
        ci_lo = np.percentile(vals, 2.5)
        ci_hi = np.percentile(vals, 97.5)
        print(f"  {label}: {mean_h:.1f} [{ci_lo:.1f}, {ci_hi:.1f}]")

print("\nSpindle-CGI lag 95% CI:")
lags_arr = np.array(boot_spindle_lag)
if len(lags_arr) > 0:
    mean_l = np.mean(lags_arr)
    ci_lo = np.percentile(lags_arr, 2.5)
    ci_hi = np.percentile(lags_arr, 97.5)
    print(f"  Mean lag: {mean_l:.1f}s [{ci_lo:.1f}, {ci_hi:.1f}]")
    ci_excludes_zero = ci_hi < 0 or ci_lo > 0
    print(f"  95% CI excludes zero: {'YES' if ci_excludes_zero else 'NO'}")

# =====================================================================
# PART C: Summary
# =====================================================================

print("\n" + "=" * 70)
print("PART C: SUMMARY - ARE FINDINGS ROBUST?")
print("=" * 70)

print("\n1. HYSTERESIS: Is it real (not chance)?")
for label in ['N1<->N2', 'N2<->N3']:
    r = results_a[label]
    sig = "YES" if r['p'] < 0.05 else "NO"
    print(f"   {label}: p={r['p']:.4f}, z={r['z']:.2f} -> Significant: {sig}")

print("\n2. NONLINEAR > LINEAR: Robust across bootstrap?")
for trans in ['N1->N2', 'N2->N3']:
    wins = np.array(boot_tanh_wins[trans])
    prop = np.mean(wins) if len(wins) > 0 else np.nan
    robust = "YES" if prop > 0.95 else ("MODERATE" if prop > 0.80 else "NO")
    print(f"   {trans}: tanh wins {prop*100:.1f}% -> Robust: {robust}")

print("\n3. SPINDLE-CGI LAG: Reliably negative?")
if len(lags_arr) > 0:
    ci_lo = np.percentile(lags_arr, 2.5)
    ci_hi = np.percentile(lags_arr, 97.5)
    reliable = "YES" if ci_hi < 0 else "NO"
    print(f"   95% CI: [{ci_lo:.1f}, {ci_hi:.1f}]s -> Reliably negative: {reliable}")

# =====================================================================
# FIGURE: 2x2
# =====================================================================

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle('Null Model & Bootstrap Validation', fontsize=14, fontweight='bold')

# A1: N1<->N2 null distribution
ax = axes[0, 0]
r = results_a['N1<->N2']
if len(r['null']) > 0:
    ax.hist(r['null'], bins=40, color='gray', alpha=0.7, label='Null distribution')
    ax.axvline(r['real'], color='red', linewidth=2, label=f"Real={r['real']:.0f}")
    ax.set_title(f"A. N1<->N2 Hysteresis Null Test\np={r['p']:.4f}, z={r['z']:.1f}")
    ax.set_xlabel('Hysteresis magnitude')
    ax.set_ylabel('Count')
    ax.legend()

# A2: N2<->N3 null distribution
ax = axes[0, 1]
r = results_a['N2<->N3']
if len(r['null']) > 0:
    ax.hist(r['null'], bins=40, color='gray', alpha=0.7, label='Null distribution')
    ax.axvline(r['real'], color='red', linewidth=2, label=f"Real={r['real']:.0f}")
    ax.set_title(f"B. N2<->N3 Hysteresis Null Test\np={r['p']:.4f}, z={r['z']:.1f}")
    ax.set_xlabel('Hysteresis magnitude')
    ax.set_ylabel('Count')
    ax.legend()

# B1: Bootstrap hysteresis CIs
ax = axes[1, 0]
positions = []
labels_plot = []
for i, label in enumerate(['N1<->N2', 'N2<->N3']):
    vals = np.array(boot_hyst[label])
    if len(vals) > 0:
        bp = ax.boxplot([vals], positions=[i], widths=0.5, patch_artist=True)
        bp['boxes'][0].set_facecolor('steelblue' if i == 0 else 'coral')
        bp['boxes'][0].set_alpha(0.6)
        positions.append(i)
        labels_plot.append(label)
ax.set_xticks(positions)
ax.set_xticklabels(labels_plot)
ax.set_ylabel('Hysteresis magnitude')
ax.set_title('C. Bootstrap Hysteresis 95% CI')
ax.grid(True, alpha=0.3, axis='y')

# B2: Bootstrap spindle lag
ax = axes[1, 1]
if len(lags_arr) > 0:
    ax.hist(lags_arr, bins=40, color='teal', alpha=0.7)
    ci_lo = np.percentile(lags_arr, 2.5)
    ci_hi = np.percentile(lags_arr, 97.5)
    ax.axvline(0, color='red', linestyle='--', linewidth=1.5, label='Zero')
    ax.axvline(ci_lo, color='orange', linestyle='--', label=f'2.5%={ci_lo:.1f}s')
    ax.axvline(ci_hi, color='orange', linestyle='--', label=f'97.5%={ci_hi:.1f}s')
    ax.axvline(np.mean(lags_arr), color='blue', linewidth=2, label=f'Mean={np.mean(lags_arr):.1f}s')
    ax.set_xlabel('Mean spindle-CGI lag (s)')
    ax.set_ylabel('Count')
    ax.set_title('D. Bootstrap Spindle-CGI Lag')
    ax.legend(fontsize=8)

plt.tight_layout()
fig_path = os.path.join(OUTPUT_DIR, 'null_bootstrap_validation.png')
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nFigure saved: {fig_path}")

# Save summary CSV
summary = []
for label in ['N1<->N2', 'N2<->N3']:
    r = results_a[label]
    vals = np.array(boot_hyst[label])
    summary.append({
        'test': f'Hysteresis {label}',
        'real_value': r['real'],
        'null_p': r['p'],
        'null_z': r['z'],
        'boot_mean': np.mean(vals) if len(vals) > 0 else np.nan,
        'boot_ci_lo': np.percentile(vals, 2.5) if len(vals) > 0 else np.nan,
        'boot_ci_hi': np.percentile(vals, 97.5) if len(vals) > 0 else np.nan,
    })
for trans in ['N1->N2', 'N2->N3']:
    wins = np.array(boot_tanh_wins[trans])
    prop = np.mean(wins) if len(wins) > 0 else np.nan
    se = np.sqrt(prop * (1 - prop) / len(wins)) if len(wins) > 0 else np.nan
    summary.append({
        'test': f'Tanh>Linear {trans}',
        'real_value': prop,
        'null_p': np.nan,
        'null_z': np.nan,
        'boot_mean': prop,
        'boot_ci_lo': max(0, prop - 1.96 * se) if not np.isnan(se) else np.nan,
        'boot_ci_hi': min(1, prop + 1.96 * se) if not np.isnan(se) else np.nan,
    })
if len(lags_arr) > 0:
    summary.append({
        'test': 'Spindle-CGI lag (N1->N2)',
        'real_value': np.mean(lags_arr),
        'null_p': np.nan,
        'null_z': np.nan,
        'boot_mean': np.mean(lags_arr),
        'boot_ci_lo': np.percentile(lags_arr, 2.5),
        'boot_ci_hi': np.percentile(lags_arr, 97.5),
    })
pd.DataFrame(summary).to_csv(os.path.join(OUTPUT_DIR, 'validation_summary.csv'), index=False)
print(f"CSV saved: {os.path.join(OUTPUT_DIR, 'validation_summary.csv')}")
