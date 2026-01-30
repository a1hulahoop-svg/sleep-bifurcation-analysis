"""
Within-Subject Bifurcation Analysis
====================================
Per-subject model comparison and hysteresis, testing consistency
of nonlinear findings across all 10 subjects.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit
from scipy.signal import welch
import mne
import os
import glob
import warnings
warnings.filterwarnings('ignore')

# Paths
DATA_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\sleep_cassette"
HYPNO_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\hypno"
OUTPUT_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\bifurcation_analysis\within_subject"
EEG_CHANNELS = ['EEG Fpz-Cz', 'EEG Pz-Oz']

EPOCH_LENGTH = 30
WINDOW_BEFORE = 300
WINDOW_AFTER = 300

SUBJECTS = ['SC4011', 'SC4021', 'SC4031', 'SC4041', 'SC4051',
            'SC4061', 'SC4071', 'SC4081', 'SC4091', 'SC4101']

STAGE_MAP = {
    'Wake->N1': ('Sleep stage W', 'Sleep stage 1'),
    'N1->N2':   ('Sleep stage 1', 'Sleep stage 2'),
    'N2->N3':   ('Sleep stage 2', 'Sleep stage 3'),
    'N3->N2':   ('Sleep stage 3', 'Sleep stage 2'),
    'N2->N1':   ('Sleep stage 2', 'Sleep stage 1'),
    'N1->Wake': ('Sleep stage 1', 'Sleep stage W'),
}

# --- Model functions ---

def linear_model(t, a, b):
    return a * t + b

def sigmoid_model(t, L, k, t0, b):
    return L / (1 + np.exp(-k * (t - t0))) + b

def tanh_model(t, a, k, t0, b):
    return a * np.tanh(k * (t - t0)) + b

# --- Phi / CGI ---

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

def extract_epoch_trajectory(eeg_data, sfreq, transition_onset, transition_type):
    samples_per_epoch = int(EPOCH_LENGTH * sfreq)
    samples_before = int(WINDOW_BEFORE * sfreq)
    samples_after = int(WINDOW_AFTER * sfreq)
    start = int(transition_onset - samples_before)
    end = int(transition_onset + samples_after)
    if start < 0 or end > len(eeg_data):
        return None, None
    total = end - start
    n_epochs = total // samples_per_epoch
    times, cgis = [], []
    for i in range(n_epochs):
        es = start + i * samples_per_epoch
        ee = es + samples_per_epoch
        epoch = eeg_data[es:ee]
        t_rel = (es + samples_per_epoch // 2 - transition_onset) / sfreq
        phi = calculate_phi_adaptive(epoch, sfreq, transition_type)
        cgis.append(np.sqrt(phi * 1.0) * 10)
        times.append(t_rel)
    return np.array(times), np.array(cgis)

# --- Model fitting ---

def fit_models(time_points, cgi_values):
    n = len(time_points)
    ss_tot = np.sum((cgi_values - np.mean(cgi_values)) ** 2)
    if ss_tot == 0:
        return None
    results = {}
    # Linear
    try:
        popt, _ = curve_fit(linear_model, time_points, cgi_values)
        ss_res = np.sum((cgi_values - linear_model(time_points, *popt)) ** 2)
        r2 = 1 - ss_res / ss_tot
        aic = n * np.log(ss_res / n) + 2 * 2
        results['linear'] = {'r2': r2, 'aic': aic}
    except Exception:
        results['linear'] = None
    # Sigmoid
    try:
        p0 = [np.ptp(cgi_values), 0.1, 0, np.mean(cgi_values)]
        popt, _ = curve_fit(sigmoid_model, time_points, cgi_values,
                            p0=p0, bounds=([-np.inf, 0.001, -300, -np.inf],
                                           [np.inf, 10, 300, np.inf]), maxfev=5000)
        ss_res = np.sum((cgi_values - sigmoid_model(time_points, *popt)) ** 2)
        r2 = 1 - ss_res / ss_tot
        aic = n * np.log(ss_res / n) + 2 * 4
        results['sigmoid'] = {'r2': r2, 'aic': aic}
    except Exception:
        results['sigmoid'] = None
    # Tanh
    try:
        p0 = [np.ptp(cgi_values) / 2, 0.1, 0, np.mean(cgi_values)]
        popt, _ = curve_fit(tanh_model, time_points, cgi_values,
                            p0=p0, bounds=([-np.inf, 0.001, -300, -np.inf],
                                           [np.inf, 10, 300, np.inf]), maxfev=5000)
        ss_res = np.sum((cgi_values - tanh_model(time_points, *popt)) ** 2)
        r2 = 1 - ss_res / ss_tot
        aic = n * np.log(ss_res / n) + 2 * 4
        results['tanh'] = {'r2': r2, 'aic': aic}
    except Exception:
        results['tanh'] = None

    valid = {k: v for k, v in results.items() if v is not None}
    if valid:
        results['best'] = min(valid, key=lambda k: valid[k]['aic'])
    else:
        results['best'] = None
    return results

# --- Hysteresis magnitude ---

def hysteresis_magnitude(deep_trajs, light_trajs):
    """Area between mean deepening and lightening curves."""
    if not deep_trajs or not light_trajs:
        return np.nan
    common_t = np.linspace(-WINDOW_BEFORE, WINDOW_AFTER, 20)
    def interp_mean(trajs):
        interped = []
        for t, c in trajs:
            if len(t) > 3:
                interped.append(np.interp(common_t, t, c))
        return np.mean(interped, axis=0) if interped else None
    dm = interp_mean(deep_trajs)
    lm = interp_mean(light_trajs)
    if dm is None or lm is None:
        return np.nan
    return np.trapz(np.abs(dm - lm), common_t)

# === MAIN ===

os.makedirs(OUTPUT_DIR, exist_ok=True)

rows = []

for subject_id in SUBJECTS:
    eeg_path = os.path.join(DATA_DIR, f"{subject_id}E0-PSG.edf")
    hypno_candidates = glob.glob(os.path.join(HYPNO_DIR, f"{subject_id}*-Hypnogram.edf"))
    if not os.path.exists(eeg_path) or not hypno_candidates:
        print(f"Skipping {subject_id}: files not found")
        continue

    print(f"Processing {subject_id}...")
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

    # Collect trajectories per transition type
    subject_trajs = {k: [] for k in STAGE_MAP}
    for trans_type, (fs, ts) in STAGE_MAP.items():
        for i in range(len(descs) - 1):
            if descs[i] == fs and descs[i + 1] == ts:
                t_sample = int(onsets[i + 1] * sfreq)
                t, c = extract_epoch_trajectory(eeg_data, sfreq, t_sample, trans_type)
                if t is not None and len(t) > 3:
                    subject_trajs[trans_type].append((t, c))

    del raw

    # Model fits per transition (pool this subject's transitions)
    row = {'subject': subject_id}
    for trans_type, trajs in subject_trajs.items():
        n = len(trajs)
        row[f'{trans_type}_n'] = n
        if n < 2:
            row[f'{trans_type}_best'] = 'N/A'
            row[f'{trans_type}_lin_r2'] = np.nan
            row[f'{trans_type}_tanh_r2'] = np.nan
            row[f'{trans_type}_nl_adv'] = np.nan
            continue
        all_t = np.concatenate([t for t, c in trajs])
        all_c = np.concatenate([c for t, c in trajs])
        fits = fit_models(all_t, all_c)
        if fits is None:
            row[f'{trans_type}_best'] = 'N/A'
            row[f'{trans_type}_lin_r2'] = np.nan
            row[f'{trans_type}_tanh_r2'] = np.nan
            row[f'{trans_type}_nl_adv'] = np.nan
        else:
            row[f'{trans_type}_best'] = fits['best'] or 'N/A'
            lin_r2 = fits['linear']['r2'] if fits.get('linear') else np.nan
            tanh_r2 = fits['tanh']['r2'] if fits.get('tanh') else np.nan
            row[f'{trans_type}_lin_r2'] = lin_r2
            row[f'{trans_type}_tanh_r2'] = tanh_r2
            if not np.isnan(lin_r2) and not np.isnan(tanh_r2):
                row[f'{trans_type}_nl_adv'] = tanh_r2 - lin_r2
            else:
                row[f'{trans_type}_nl_adv'] = np.nan

    # Hysteresis
    row['hyst_N1N2'] = hysteresis_magnitude(subject_trajs['N1->N2'], subject_trajs['N2->N1'])
    row['hyst_N2N3'] = hysteresis_magnitude(subject_trajs['N2->N3'], subject_trajs['N3->N2'])

    # Average nonlinear advantage across deepening transitions
    nl_advs = [row.get(f'{t}_nl_adv', np.nan) for t in ['Wake->N1', 'N1->N2', 'N2->N3']]
    nl_advs = [v for v in nl_advs if not np.isnan(v)]
    row['mean_nl_adv_deep'] = np.mean(nl_advs) if nl_advs else np.nan

    rows.append(row)
    print(f"  Done: hyst_N1N2={row['hyst_N1N2']:.1f}, hyst_N2N3={row['hyst_N2N3']:.1f}, "
          f"mean_nl_adv={row['mean_nl_adv_deep']:.4f}")

df = pd.DataFrame(rows)

# --- Print summary table ---
print("\n" + "=" * 80)
print("WITHIN-SUBJECT SUMMARY")
print("=" * 80)

# Best model per transition
print("\nBest model per subject per transition:")
best_cols = [c for c in df.columns if c.endswith('_best')]
print(df[['subject'] + best_cols].to_string(index=False))

print("\nHysteresis & Nonlinear Advantage:")
print(df[['subject', 'hyst_N1N2', 'hyst_N2N3', 'mean_nl_adv_deep']].to_string(index=False))

# --- Correlation: hysteresis vs nonlinear advantage ---
print("\n" + "=" * 80)
print("CORRELATION: Hysteresis magnitude vs Nonlinear advantage")
print("=" * 80)

for hyst_col, label in [('hyst_N1N2', 'N1<->N2'), ('hyst_N2N3', 'N2<->N3')]:
    valid = df[[hyst_col, 'mean_nl_adv_deep']].dropna()
    if len(valid) >= 4:
        r, p = stats.pearsonr(valid[hyst_col], valid['mean_nl_adv_deep'])
        print(f"  {label}: r={r:.3f}, p={p:.4f}, n={len(valid)}")
    else:
        print(f"  {label}: insufficient data (n={len(valid)})")

# --- Model winner counts across subjects ---
print("\nModel winner counts (across subjects):")
for trans in STAGE_MAP:
    col = f'{trans}_best'
    if col in df.columns:
        counts = df[col].value_counts()
        print(f"  {trans}: {dict(counts)}")

# --- Scatter plot ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Within-Subject: Hysteresis vs Nonlinear Advantage', fontweight='bold')

for ax, hyst_col, label in [(axes[0], 'hyst_N1N2', 'N1<->N2'),
                              (axes[1], 'hyst_N2N3', 'N2<->N3')]:
    valid = df[['subject', hyst_col, 'mean_nl_adv_deep']].dropna()
    if len(valid) < 2:
        ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center',
                transform=ax.transAxes)
        ax.set_title(label)
        continue

    ax.scatter(valid[hyst_col], valid['mean_nl_adv_deep'], s=60, zorder=5)
    for _, row_data in valid.iterrows():
        ax.annotate(row_data['subject'], (row_data[hyst_col], row_data['mean_nl_adv_deep']),
                    fontsize=7, xytext=(4, 4), textcoords='offset points')

    if len(valid) >= 4:
        r, p = stats.pearsonr(valid[hyst_col], valid['mean_nl_adv_deep'])
        # Regression line
        z = np.polyfit(valid[hyst_col], valid['mean_nl_adv_deep'], 1)
        xline = np.linspace(valid[hyst_col].min(), valid[hyst_col].max(), 50)
        ax.plot(xline, np.polyval(z, xline), 'r--', alpha=0.7)
        ax.set_title(f'{label}\nr={r:.3f}, p={p:.3f}')
    else:
        ax.set_title(label)

    ax.set_xlabel('Hysteresis magnitude')
    ax.set_ylabel('Mean nonlinear advantage (tanh R2 - linear R2)')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'hysteresis_vs_nonlinear_advantage.png'), dpi=150,
            bbox_inches='tight')
plt.close()
print(f"\nScatter plot saved: {os.path.join(OUTPUT_DIR, 'hysteresis_vs_nonlinear_advantage.png')}")

# Save CSV
df.to_csv(os.path.join(OUTPUT_DIR, 'within_subject_results.csv'), index=False)
print(f"Results CSV saved: {os.path.join(OUTPUT_DIR, 'within_subject_results.csv')}")
