"""
Transition-Locked Averaging Analysis
=====================================
Grand average CGI trajectories aligned to transition point (t=0),
with SEM bands, inflection detection, and model comparison.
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
OUTPUT_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\bifurcation_analysis\transition_locked"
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

PLOT_ORDER = ['Wake->N1', 'N1->N2', 'N2->N3', 'N3->N2', 'N2->N1', 'N1->Wake']

def linear_model(t, a, b):
    return a * t + b

def tanh_model(t, a, k, t0, b):
    return a * np.tanh(k * (t - t0)) + b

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

# === Load all data ===
print("Loading Sleep-EDF data...")
all_transitions = {k: [] for k in STAGE_MAP}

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

    for trans_type, (fs, ts) in STAGE_MAP.items():
        for i in range(len(descs) - 1):
            if descs[i] == fs and descs[i + 1] == ts:
                t_sample = int(onsets[i + 1] * sfreq)
                t, c = extract_epoch_trajectory(eeg_data, sfreq, t_sample, trans_type)
                if t is not None and len(t) > 3:
                    all_transitions[trans_type].append((t, c))
    del raw

# === Compute grand averages and analyses ===
os.makedirs(OUTPUT_DIR, exist_ok=True)
common_times = np.linspace(-WINDOW_BEFORE, WINDOW_AFTER, 20)

summary_rows = []
avg_data = {}

for trans_type in PLOT_ORDER:
    trajs = all_transitions[trans_type]
    n = len(trajs)
    print(f"\n{trans_type}: {n} transitions")

    if n < 3:
        print("  Too few transitions, skipping")
        summary_rows.append({
            'transition': trans_type, 'n_transitions': n,
            'time_max_dCGI': np.nan, 'max_dCGI_dt': np.nan,
            'near_t0': 'N/A', 'inflection_visible': 'N/A',
            'linear_r2': np.nan, 'tanh_r2': np.nan, 'best_model': 'N/A'
        })
        avg_data[trans_type] = None
        continue

    # Interpolate all trajectories to common time grid
    interped = []
    for t, c in trajs:
        if len(t) > 3:
            interped.append(np.interp(common_times, t, c))

    interped = np.array(interped)
    grand_mean = np.mean(interped, axis=0)
    grand_sem = np.std(interped, axis=0) / np.sqrt(len(interped))

    # Rate of change (dCGI/dt)
    dt = np.diff(common_times)
    dCGI = np.diff(grand_mean)
    rate = dCGI / dt
    rate_times = (common_times[:-1] + common_times[1:]) / 2

    max_rate_idx = np.argmax(np.abs(rate))
    max_rate_time = rate_times[max_rate_idx]
    max_rate_val = rate[max_rate_idx]

    # Is max rate near t=0? (within 60 seconds)
    near_t0 = abs(max_rate_time) <= 60

    # Inflection: check if second derivative changes sign near t=0
    d2CGI = np.diff(rate)
    sign_changes = np.where(np.diff(np.sign(d2CGI)))[0]
    inflection_near_t0 = False
    for sc in sign_changes:
        if abs(rate_times[sc]) <= 90:
            inflection_near_t0 = True
            break

    # Model fits on grand average
    ss_tot = np.sum((grand_mean - np.mean(grand_mean)) ** 2)
    lin_r2 = np.nan
    tanh_r2 = np.nan

    if ss_tot > 0:
        try:
            popt, _ = curve_fit(linear_model, common_times, grand_mean)
            ss_res = np.sum((grand_mean - linear_model(common_times, *popt)) ** 2)
            lin_r2 = 1 - ss_res / ss_tot
        except Exception:
            pass

        try:
            p0 = [np.ptp(grand_mean) / 2, 0.02, 0, np.mean(grand_mean)]
            popt_t, _ = curve_fit(tanh_model, common_times, grand_mean,
                                  p0=p0, bounds=([-np.inf, 0.001, -300, -np.inf],
                                                 [np.inf, 10, 300, np.inf]), maxfev=5000)
            ss_res = np.sum((grand_mean - tanh_model(common_times, *popt_t)) ** 2)
            tanh_r2 = 1 - ss_res / ss_tot
        except Exception:
            pass

    if not np.isnan(tanh_r2) and not np.isnan(lin_r2):
        best = 'tanh' if tanh_r2 > lin_r2 else 'linear'
    elif not np.isnan(tanh_r2):
        best = 'tanh'
    elif not np.isnan(lin_r2):
        best = 'linear'
    else:
        best = 'N/A'

    best_r2 = max(lin_r2 if not np.isnan(lin_r2) else -1,
                  tanh_r2 if not np.isnan(tanh_r2) else -1)

    avg_data[trans_type] = {
        'times': common_times, 'mean': grand_mean, 'sem': grand_sem,
        'max_rate_time': max_rate_time, 'max_rate_val': max_rate_val,
        'max_rate_cgi': np.interp(max_rate_time, common_times, grand_mean),
        'best_r2': best_r2, 'best_model': best,
    }

    summary_rows.append({
        'transition': trans_type, 'n_transitions': n,
        'time_max_dCGI': max_rate_time, 'max_dCGI_dt': max_rate_val,
        'near_t0': 'YES' if near_t0 else 'NO',
        'inflection_visible': 'YES' if inflection_near_t0 else 'NO',
        'linear_r2': lin_r2, 'tanh_r2': tanh_r2, 'best_model': best,
    })

    print(f"  Max |dCGI/dt| = {abs(max_rate_val):.4f} at t = {max_rate_time:.0f}s "
          f"(near t=0: {'YES' if near_t0 else 'NO'})")
    print(f"  Inflection near t=0: {'YES' if inflection_near_t0 else 'NO'}")
    print(f"  Linear R2={lin_r2:.4f}, Tanh R2={tanh_r2:.4f} -> best: {best}")

# === 2x3 Figure ===
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Transition-Locked Grand Average CGI Trajectories', fontsize=14, fontweight='bold')

for idx, trans_type in enumerate(PLOT_ORDER):
    ax = axes[idx // 3, idx % 3]
    d = avg_data[trans_type]

    if d is None:
        ax.text(0.5, 0.5, f'{trans_type}\nInsufficient data', ha='center', va='center',
                transform=ax.transAxes, fontsize=12)
        ax.set_title(trans_type)
        continue

    t = d['times']
    m = d['mean']
    sem = d['sem']

    # SEM band
    ax.fill_between(t, m - sem, m + sem, alpha=0.3, color='steelblue')
    # Grand average line
    ax.plot(t, m, 'b-', linewidth=2)
    # Transition point
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.7, linewidth=1)
    # Max rate point
    ax.plot(d['max_rate_time'], d['max_rate_cgi'], 'ro', markersize=8, zorder=5,
            label=f"max |dCGI/dt| at t={d['max_rate_time']:.0f}s")

    n_trans = [r for r in summary_rows if r['transition'] == trans_type][0]['n_transitions']
    label = trans_type.replace('->', '\u2192')
    ax.set_title(f"{label}\nn={n_trans}, best={d['best_model']} (R\u00b2={d['best_r2']:.3f})",
                 fontsize=11)
    ax.set_xlabel('Time from transition (s)')
    ax.set_ylabel('CGI')
    ax.legend(fontsize=7, loc='best')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(OUTPUT_DIR, 'transition_locked_averages.png')
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nFigure saved: {fig_path}")

# === Summary table ===
df = pd.DataFrame(summary_rows)
print("\n" + "=" * 90)
print("TRANSITION-LOCKED AVERAGING SUMMARY")
print("=" * 90)
print(df.to_string(index=False))

csv_path = os.path.join(OUTPUT_DIR, 'transition_locked_summary.csv')
df.to_csv(csv_path, index=False)
print(f"\nCSV saved: {csv_path}")
