"""
Spindle-CGI Coupling Analysis for N1->N2 Transitions
=====================================================
Tests whether spindle onset predicts CGI inflection on a trial-by-trial basis.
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
OUTPUT_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\bifurcation_analysis\spindle_coupling"
EEG_CHANNELS = ['EEG Fpz-Cz', 'EEG Pz-Oz']

EPOCH_LENGTH = 30
WINDOW_BEFORE = 300
WINDOW_AFTER = 300
SUBJECTS = ['SC4011', 'SC4021', 'SC4031', 'SC4041', 'SC4051',
            'SC4061', 'SC4071', 'SC4081', 'SC4091', 'SC4101']

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Spindle detection ---

def detect_spindles(eeg_segment, sfreq, threshold_sd=1.5, min_duration=0.5):
    """
    Detect spindles in an EEG segment.
    Returns list of (onset_sample, offset_sample) relative to segment start.
    """
    # Bandpass 11-16 Hz
    nyq = sfreq / 2
    low, high = 11 / nyq, min(16 / nyq, 0.99)
    if low >= high or low <= 0:
        return []
    b, a = signal.butter(4, [low, high], btype='band')
    filtered = signal.filtfilt(b, a, eeg_segment)

    # RMS in 0.5s sliding windows
    win_samples = int(0.5 * sfreq)
    if win_samples < 1 or len(filtered) < win_samples:
        return []

    rms = np.array([
        np.sqrt(np.mean(filtered[i:i + win_samples] ** 2))
        for i in range(len(filtered) - win_samples + 1)
    ])

    # Threshold
    thresh = np.mean(rms) + threshold_sd * np.std(rms)
    above = rms > thresh

    # Find contiguous runs >= min_duration
    min_samples = int(min_duration * sfreq / win_samples)  # in rms-window units
    min_samples = max(min_samples, 1)

    spindles = []
    in_spindle = False
    start = 0
    for i in range(len(above)):
        if above[i] and not in_spindle:
            start = i
            in_spindle = True
        elif not above[i] and in_spindle:
            if i - start >= min_samples:
                # Convert back to sample indices
                spindles.append((start * 1, (i - 1) * 1))  # in rms-window units
            in_spindle = False
    if in_spindle and len(above) - start >= min_samples:
        spindles.append((start, len(above) - 1))

    # Convert rms-window indices to sample indices (each rms window starts at that index)
    spindles_samples = [(s, e) for s, e in spindles]
    return spindles_samples


def spindle_analysis(eeg_data, sfreq, transition_sample):
    """
    For a single N1->N2 transition:
    - Find first spindle onset after t=0
    - Calculate spindle density in 60s window around t=0
    Returns dict or None.
    """
    # 60s window centred on transition for density
    density_half = int(30 * sfreq)
    d_start = transition_sample - density_half
    d_end = transition_sample + density_half

    # Full analysis window for first-spindle search (t=0 to +300s)
    search_start = transition_sample
    search_end = transition_sample + int(WINDOW_AFTER * sfreq)

    if d_start < 0 or search_end > len(eeg_data):
        return None

    # Spindle density in 60s window
    density_segment = eeg_data[d_start:d_end]
    density_spindles = detect_spindles(density_segment, sfreq)
    spindle_density = len(density_spindles) / 60.0  # spindles per second

    # First spindle after t=0
    search_segment = eeg_data[search_start:search_end]
    post_spindles = detect_spindles(search_segment, sfreq)

    if post_spindles:
        first_spindle_sample = post_spindles[0][0]  # in rms-window units
        first_spindle_time = first_spindle_sample * 0.5  # each window = 0.5s step approx
        # More precise: sample index
        first_spindle_time_sec = first_spindle_sample / (sfreq / (0.5 * sfreq))
        # Actually rms windows are at 1-sample steps, so onset is at sample index
        first_spindle_time_sec = first_spindle_sample / sfreq
    else:
        first_spindle_time_sec = np.nan

    return {
        'spindle_density': spindle_density,
        'n_spindles_60s': len(density_spindles),
        'first_spindle_time': first_spindle_time_sec,  # seconds after t=0
    }


# --- CGI trajectory and inflection ---

def calculate_phi_spindle(data, sfreq):
    """Spindle-density phi for N1->N2."""
    freqs, psd = welch(data, fs=sfreq, nperseg=min(len(data), int(sfreq * 2)))
    mask = (freqs >= 11) & (freqs <= 16)
    if np.any(mask):
        sp = np.mean(psd[mask])
        return 10 / (1 + sp * 1e12)
    return np.mean(psd)


def cgi_trajectory_and_inflection(eeg_data, sfreq, transition_sample):
    """
    Calculate CGI trajectory and find inflection point.
    Returns (time_points, cgi_values, inflection_time, cgi_change_magnitude) or Nones.
    """
    samples_per_epoch = int(EPOCH_LENGTH * sfreq)
    samples_before = int(WINDOW_BEFORE * sfreq)
    samples_after = int(WINDOW_AFTER * sfreq)
    start = int(transition_sample - samples_before)
    end = int(transition_sample + samples_after)

    if start < 0 or end > len(eeg_data):
        return None, None, None, None

    n_epochs = (end - start) // samples_per_epoch
    times, cgis = [], []
    for i in range(n_epochs):
        es = start + i * samples_per_epoch
        ee = es + samples_per_epoch
        epoch = eeg_data[es:ee]
        t_rel = (es + samples_per_epoch // 2 - transition_sample) / sfreq
        phi = calculate_phi_spindle(epoch, sfreq)
        cgis.append(np.sqrt(phi) * 10)
        times.append(t_rel)

    times = np.array(times)
    cgis = np.array(cgis)

    if len(times) < 4:
        return None, None, None, None

    # dCGI/dt
    dt = np.diff(times)
    dcgi = np.diff(cgis)
    rate = dcgi / dt
    rate_times = (times[:-1] + times[1:]) / 2

    max_idx = np.argmax(np.abs(rate))
    inflection_time = rate_times[max_idx]

    # CGI change magnitude: difference between pre and post means
    pre = cgis[times < 0]
    post = cgis[times > 0]
    if len(pre) > 0 and len(post) > 0:
        cgi_change = np.mean(post) - np.mean(pre)
    else:
        cgi_change = np.nan

    return times, cgis, inflection_time, cgi_change


# === MAIN ANALYSIS ===

print("=" * 70)
print("SPINDLE-CGI COUPLING ANALYSIS: N1->N2 TRANSITIONS")
print("=" * 70)

trial_rows = []

for subject_id in SUBJECTS:
    eeg_path = os.path.join(DATA_DIR, f"{subject_id}E0-PSG.edf")
    hypno_candidates = glob.glob(os.path.join(HYPNO_DIR, f"{subject_id}*-Hypnogram.edf"))
    if not os.path.exists(eeg_path) or not hypno_candidates:
        continue

    print(f"\n  {subject_id}...")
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

    n1_n2_times = []
    for i in range(len(descs) - 1):
        if descs[i] == 'Sleep stage 1' and descs[i + 1] == 'Sleep stage 2':
            n1_n2_times.append(onsets[i + 1])

    for tidx, trans_time in enumerate(n1_n2_times):
        trans_sample = int(trans_time * sfreq)

        # Spindle analysis
        sp = spindle_analysis(eeg_data, sfreq, trans_sample)
        if sp is None:
            continue

        # CGI trajectory and inflection
        times, cgis, inflection_time, cgi_change = cgi_trajectory_and_inflection(
            eeg_data, sfreq, trans_sample)
        if inflection_time is None:
            continue

        # Lag = CGI inflection - first spindle time
        if not np.isnan(sp['first_spindle_time']):
            lag = inflection_time - sp['first_spindle_time']
        else:
            lag = np.nan

        trial_rows.append({
            'subject': subject_id,
            'transition_idx': tidx,
            'spindle_density': sp['spindle_density'],
            'n_spindles_60s': sp['n_spindles_60s'],
            'first_spindle_time': sp['first_spindle_time'],
            'cgi_inflection_time': inflection_time,
            'cgi_change': cgi_change,
            'lag': lag,
        })

    del raw

df = pd.DataFrame(trial_rows)
print(f"\nTotal trials analysed: {len(df)}")

# === RESULTS ===

print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

# 1. Does spindle onset precede CGI inflection?
valid_lag = df['lag'].dropna()
print(f"\n1. SPINDLE-CGI TEMPORAL RELATIONSHIP")
print(f"   Trials with detected spindles: {len(valid_lag)}/{len(df)}")
if len(valid_lag) > 2:
    mean_lag = valid_lag.mean()
    sem_lag = valid_lag.sem()
    t_stat, p_val = stats.ttest_1samp(valid_lag, 0)
    pct_negative = (valid_lag < 0).mean() * 100
    print(f"   Mean lag (CGI_inflection - spindle_onset): {mean_lag:.2f} +/- {sem_lag:.2f} s")
    print(f"   t-test vs 0: t={t_stat:.3f}, p={p_val:.4f}")
    print(f"   Negative lag (spindles lead): {pct_negative:.1f}% of trials")
    if mean_lag > 0:
        print(f"   -> Spindles tend to PRECEDE CGI inflection (spindles lead by ~{abs(mean_lag):.0f}s)"
              if mean_lag < 0 else
              f"   -> CGI inflection tends to PRECEDE spindle onset (CGI leads by ~{mean_lag:.0f}s)")

# 2. Correlation: spindle density vs CGI change magnitude
print(f"\n2. SPINDLE DENSITY vs CGI CHANGE MAGNITUDE")
valid2 = df[['spindle_density', 'cgi_change']].dropna()
if len(valid2) > 4:
    r, p = stats.pearsonr(valid2['spindle_density'], valid2['cgi_change'])
    print(f"   r={r:.3f}, p={p:.4f}, n={len(valid2)}")
else:
    r, p = np.nan, np.nan
    print(f"   Insufficient data (n={len(valid2)})")

# 3. Correlation: first spindle timing vs CGI inflection timing
print(f"\n3. FIRST SPINDLE TIMING vs CGI INFLECTION TIMING")
valid3 = df[['first_spindle_time', 'cgi_inflection_time']].dropna()
if len(valid3) > 4:
    r3, p3 = stats.pearsonr(valid3['first_spindle_time'], valid3['cgi_inflection_time'])
    print(f"   r={r3:.3f}, p={p3:.4f}, n={len(valid3)}")
else:
    r3, p3 = np.nan, np.nan
    print(f"   Insufficient data (n={len(valid3)})")

# 4. Per-subject summary
print(f"\n4. PER-SUBJECT SUMMARY")
subj_summary = df.groupby('subject').agg(
    n_transitions=('lag', 'count'),
    mean_lag=('lag', 'mean'),
    spindle_density=('spindle_density', 'mean'),
    mean_cgi_change=('cgi_change', 'mean'),
    pct_spindles_lead=('lag', lambda x: (x.dropna() < 0).mean() * 100),
).reset_index()
print(subj_summary.to_string(index=False))

# === FIGURE: 2x2 ===

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Spindle-CGI Coupling: N1->N2 Transitions', fontsize=14, fontweight='bold')

# Panel A: Lag distribution
ax = axes[0, 0]
if len(valid_lag) > 0:
    ax.hist(valid_lag, bins=25, color='steelblue', edgecolor='black', alpha=0.7)
    ax.axvline(x=0, color='red', linestyle='--', linewidth=1.5, label='Zero lag')
    ax.axvline(x=valid_lag.mean(), color='orange', linestyle='-', linewidth=2,
               label=f'Mean={valid_lag.mean():.1f}s')
    ax.set_xlabel('Lag: CGI inflection - spindle onset (s)')
    ax.set_ylabel('Count')
    ax.set_title(f'A. Temporal lag distribution\n'
                 f'Negative = spindles lead ({pct_negative:.0f}% of trials)')
    ax.legend()
else:
    ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('A. Temporal lag distribution')

# Panel B: Spindle density vs CGI change
ax = axes[0, 1]
if len(valid2) > 2:
    ax.scatter(valid2['spindle_density'], valid2['cgi_change'], alpha=0.4, s=20)
    if not np.isnan(r):
        z = np.polyfit(valid2['spindle_density'], valid2['cgi_change'], 1)
        xline = np.linspace(valid2['spindle_density'].min(), valid2['spindle_density'].max(), 50)
        ax.plot(xline, np.polyval(z, xline), 'r-', linewidth=2)
    ax.set_xlabel('Spindle density (events/s)')
    ax.set_ylabel('CGI change (post - pre)')
    ax.set_title(f'B. Spindle density vs CGI change\nr={r:.3f}, p={p:.4f}')
else:
    ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('B. Spindle density vs CGI change')
ax.grid(True, alpha=0.3)

# Panel C: First spindle time vs CGI inflection time
ax = axes[1, 0]
if len(valid3) > 2:
    ax.scatter(valid3['first_spindle_time'], valid3['cgi_inflection_time'], alpha=0.4, s=20)
    # Unity line
    lims = [min(valid3['first_spindle_time'].min(), valid3['cgi_inflection_time'].min()),
            max(valid3['first_spindle_time'].max(), valid3['cgi_inflection_time'].max())]
    ax.plot(lims, lims, 'k--', alpha=0.4, label='Unity line')
    if not np.isnan(r3):
        z = np.polyfit(valid3['first_spindle_time'], valid3['cgi_inflection_time'], 1)
        xline = np.linspace(valid3['first_spindle_time'].min(), valid3['first_spindle_time'].max(), 50)
        ax.plot(xline, np.polyval(z, xline), 'r-', linewidth=2)
    ax.set_xlabel('First spindle time after t=0 (s)')
    ax.set_ylabel('CGI inflection time (s)')
    ax.set_title(f'C. Spindle timing vs CGI inflection\nr={r3:.3f}, p={p3:.4f}')
    ax.legend()
else:
    ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('C. Spindle timing vs CGI inflection')
ax.grid(True, alpha=0.3)

# Panel D: Per-subject mean lag
ax = axes[1, 1]
if len(subj_summary) > 0:
    colors = ['green' if ml < 0 else 'orange' for ml in subj_summary['mean_lag']]
    ax.barh(range(len(subj_summary)), subj_summary['mean_lag'], color=colors)
    ax.set_yticks(range(len(subj_summary)))
    ax.set_yticklabels(subj_summary['subject'])
    ax.axvline(x=0, color='red', linestyle='--')
    ax.set_xlabel('Mean lag (s), negative = spindles lead')
    ax.set_title('D. Per-subject mean lag')
ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
fig_path = os.path.join(OUTPUT_DIR, 'spindle_cgi_coupling.png')
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nFigure saved: {fig_path}")

# Save trial-level CSV
df.to_csv(os.path.join(OUTPUT_DIR, 'spindle_cgi_trials.csv'), index=False)
subj_summary.to_csv(os.path.join(OUTPUT_DIR, 'spindle_cgi_per_subject.csv'), index=False)
print(f"CSVs saved to: {OUTPUT_DIR}")
