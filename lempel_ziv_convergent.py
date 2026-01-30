"""
Lempel-Ziv Complexity Analysis for Convergent Validity
=======================================================
Tests whether LZc converges with CGI findings across sleep transitions.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import welch
from scipy.optimize import curve_fit
import mne
import os
import glob
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\sleep_cassette"
HYPNO_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\hypno"
OUTPUT_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\bifurcation_analysis\lempel_ziv"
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
DEEP = ['Wake->N1', 'N1->N2', 'N2->N3']
LIGHT = ['N3->N2', 'N2->N1', 'N1->Wake']
ALL_TRANS = DEEP + LIGHT

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(42)

# =============================================================================
# PART A: Lempel-Ziv complexity
# =============================================================================

def lempel_ziv_complexity(binary_seq):
    """Standard Lempel-Ziv complexity (1976 algorithm)."""
    s = binary_seq
    n = len(s)
    if n == 0:
        return 0
    i = 0
    c = 1
    l = 1
    while i + l <= n:
        # Check if s[i:i+l] is a new word
        substr = s[i:i+l]
        # Search in s[0:i+l-1]
        found = False
        search_end = i + l - 1
        for j in range(search_end):
            if s[j:j+l] == substr and j + l <= search_end + 1:
                # But we need j != i
                if j != i:
                    found = True
                    break
        if found:
            l += 1
            if i + l > n:
                break
        else:
            c += 1
            i = i + l
            l = 1
    return c


def lempel_ziv_fast(binary_string):
    """Faster LZ complexity using set-based lookup."""
    n = len(binary_string)
    if n == 0:
        return 0
    words = set()
    w = ''
    c = 0
    for bit in binary_string:
        w += bit
        if w not in words:
            words.add(w)
            c += 1
            w = ''
    if w:
        c += 1
    return c


def calc_lzc_epoch(eeg_epoch):
    """Calculate normalized LZc for one epoch."""
    n = len(eeg_epoch)
    if n < 10:
        return np.nan
    # Binarize at median
    median = np.median(eeg_epoch)
    binary = ''.join(['1' if x > median else '0' for x in eeg_epoch])
    lzc = lempel_ziv_fast(binary)
    # Normalize by theoretical maximum
    log2n = np.log2(n)
    if log2n == 0:
        return np.nan
    lzc_norm = lzc / (n / log2n)
    return lzc_norm


# =============================================================================
# CGI calculation (same as other scripts)
# =============================================================================

def calculate_phi_adaptive(data, sfreq, tt):
    if 'N1->N2' in tt or 'N2->N1' in tt:
        f, p = welch(data, fs=sfreq, nperseg=min(len(data), int(sfreq*2)))
        m = (f>=11)&(f<=16)
        if np.any(m):
            sp = np.mean(p[m])
            return (10/(1+sp*1e12)) if 'N1->N2' in tt else sp
        return np.mean(p)
    elif 'N2->N3' in tt or 'N3->N2' in tt:
        f, p = welch(data, fs=sfreq, nperseg=min(len(data), int(sfreq*2)))
        m = (f>=0.5)&(f<=30)
        pb = p[m]; pn = pb/np.sum(pb); pn = pn[pn>0]
        return -np.sum(pn*np.log2(pn))
    else:
        f, p = welch(data, fs=sfreq, nperseg=min(len(data), int(sfreq*2)))
        m = (f>=8)&(f<=12)
        return np.mean(p[m]) if np.any(m) else np.mean(p)


def extract_dual_trajectory(eeg_data, sfreq, tsamp, tt):
    """Extract both CGI and LZc trajectories for one transition."""
    spe = int(EPOCH_LENGTH * sfreq)
    s = int(tsamp - WINDOW_BEFORE * sfreq)
    e = int(tsamp + WINDOW_AFTER * sfreq)
    if s < 0 or e > len(eeg_data):
        return None
    ne = (e - s) // spe
    times, cgis, lzcs = [], [], []
    for i in range(ne):
        es = s + i * spe
        ee = es + spe
        epoch = eeg_data[es:ee]
        t_rel = (es + spe // 2 - tsamp) / sfreq
        phi = calculate_phi_adaptive(epoch, sfreq, tt)
        cgi = np.sqrt(phi) * 10
        lzc = calc_lzc_epoch(epoch)
        times.append(t_rel)
        cgis.append(cgi)
        lzcs.append(lzc)
    return {
        'times': np.array(times),
        'cgis': np.array(cgis),
        'lzcs': np.array(lzcs),
    }


# =============================================================================
# Model fitting
# =============================================================================

def linear_model(t, a, b): return a * t + b
def tanh_model(t, a, k, t0, b): return a * np.tanh(k * (t - t0)) + b

def fit_both_r2(times, values):
    ss_tot = np.sum((values - np.mean(values)) ** 2)
    if ss_tot == 0:
        return np.nan, np.nan
    lr = tr = np.nan
    try:
        p, _ = curve_fit(linear_model, times, values)
        lr = 1 - np.sum((values - linear_model(times, *p)) ** 2) / ss_tot
    except: pass
    try:
        p0 = [np.ptp(values)/2, 0.02, 0, np.mean(values)]
        p, _ = curve_fit(tanh_model, times, values, p0=p0,
                         bounds=([-np.inf,0.001,-300,-np.inf],[np.inf,10,300,np.inf]),
                         maxfev=5000)
        tr = 1 - np.sum((values - tanh_model(times, *p)) ** 2) / ss_tot
    except: pass
    return lr, tr

def hysteresis_area(trajs_a, trajs_b, key='lzcs'):
    ct = np.linspace(-WINDOW_BEFORE, WINDOW_AFTER, 20)
    def avg(trajs):
        ip = [np.interp(ct, d['times'], d[key]) for d in trajs if len(d['times']) > 3]
        return np.mean(ip, axis=0) if ip else None
    ma, mb = avg(trajs_a), avg(trajs_b)
    if ma is None or mb is None:
        return np.nan
    return np.trapz(np.abs(ma - mb), ct)


# =============================================================================
# LOAD DATA
# =============================================================================

print("=" * 70)
print("LEMPEL-ZIV CONVERGENT VALIDITY ANALYSIS")
print("=" * 70)
print("\nLoading data and computing LZc + CGI per epoch...")

# Store per-subject, per-transition
subject_data = {}
# Also collect all epoch-level pairs for correlation
all_epochs = []  # list of dicts with subject, transition, stage, time, cgi, lzc

for sid in SUBJECTS:
    ep = os.path.join(DATA_DIR, f"{sid}E0-PSG.edf")
    hc = glob.glob(os.path.join(HYPNO_DIR, f"{sid}*-Hypnogram.edf"))
    if not os.path.exists(ep) or not hc:
        continue

    print(f"  {sid}...")
    raw = mne.io.read_raw_edf(ep, preload=True, verbose=False)
    annot = mne.read_annotations(hc[0])
    raw.set_annotations(annot)
    ec = [ch for ch in raw.ch_names if ch in EEG_CHANNELS]
    if not ec:
        ec = [ch for ch in raw.ch_names if 'EEG' in ch]
    raw.pick(ec)
    raw.apply_function(lambda x: x * 1e6, picks='all')
    sfreq = raw.info['sfreq']
    eeg = raw.get_data().mean(axis=0)
    ons = annot.onset
    desc = annot.description

    sd = {k: [] for k in STAGE_MAP}

    for tt, (fs, ts) in STAGE_MAP.items():
        for i in range(len(desc) - 1):
            if desc[i] == fs and desc[i + 1] == ts:
                tsamp = int(ons[i + 1] * sfreq)
                result = extract_dual_trajectory(eeg, sfreq, tsamp, tt)
                if result is not None and len(result['times']) > 3:
                    sd[tt].append(result)
                    # Determine pre/post stage for epoch-level data
                    pre_stage = fs.replace('Sleep stage ', '')
                    post_stage = ts.replace('Sleep stage ', '')
                    for idx in range(len(result['times'])):
                        stage = pre_stage if result['times'][idx] < 0 else post_stage
                        # Map stage labels
                        stage_map = {'W': 'Wake', '1': 'N1', '2': 'N2', '3': 'N3', 'R': 'REM'}
                        all_epochs.append({
                            'subject': sid,
                            'transition': tt,
                            'stage': stage_map.get(stage, stage),
                            'time': result['times'][idx],
                            'cgi': result['cgis'][idx],
                            'lzc': result['lzcs'][idx],
                        })

    subject_data[sid] = sd
    del raw

# Flatten all trajectories
all_t = {k: [] for k in STAGE_MAP}
for sid, sd in subject_data.items():
    for k in STAGE_MAP:
        all_t[k].extend(sd[k])

epoch_df = pd.DataFrame(all_epochs)
print(f"\nTotal epochs: {len(epoch_df)}")
for tt in ALL_TRANS:
    print(f"  {tt}: {len(all_t[tt])} transitions")


# =============================================================================
# PART B: CGI-LZc correlation
# =============================================================================

print("\n" + "=" * 70)
print("PART B: CGI-LZc CORRELATION")
print("=" * 70)

valid = epoch_df[['cgi', 'lzc']].dropna()
r_all, p_all = stats.pearsonr(valid['cgi'], valid['lzc'])
print(f"\nOverall: r={r_all:.4f}, p={p_all:.2e}, n={len(valid)}")

print("\nBy sleep stage:")
stage_corrs = {}
for stage in ['Wake', 'N1', 'N2', 'N3']:
    sv = epoch_df[epoch_df['stage'] == stage][['cgi', 'lzc']].dropna()
    if len(sv) > 10:
        r, p = stats.pearsonr(sv['cgi'], sv['lzc'])
        stage_corrs[stage] = {'r': r, 'p': p, 'n': len(sv)}
        print(f"  {stage}: r={r:.4f}, p={p:.2e}, n={len(sv)}")
    else:
        stage_corrs[stage] = {'r': np.nan, 'p': np.nan, 'n': len(sv)}
        print(f"  {stage}: insufficient data (n={len(sv)})")


# =============================================================================
# PART C: LZc transition dynamics
# =============================================================================

print("\n" + "=" * 70)
print("PART C: LZc TRANSITION DYNAMICS")
print("=" * 70)

common_times = np.linspace(-WINDOW_BEFORE, WINDOW_AFTER, 20)

lzc_results = {}
cgi_results = {}

for tt in ALL_TRANS:
    trajs = all_t[tt]
    if len(trajs) < 3:
        print(f"\n{tt}: insufficient data")
        continue

    # Grand average LZc
    lzc_ip = np.array([np.interp(common_times, d['times'], d['lzcs']) for d in trajs if len(d['times']) > 3])
    cgi_ip = np.array([np.interp(common_times, d['times'], d['cgis']) for d in trajs if len(d['times']) > 3])

    lzc_mean = np.mean(lzc_ip, axis=0)
    lzc_sem = np.std(lzc_ip, axis=0) / np.sqrt(len(lzc_ip))
    cgi_mean = np.mean(cgi_ip, axis=0)
    cgi_sem = np.std(cgi_ip, axis=0) / np.sqrt(len(cgi_ip))

    # Model fits on LZc
    lzc_lin_r2, lzc_tanh_r2 = fit_both_r2(common_times, lzc_mean)
    cgi_lin_r2, cgi_tanh_r2 = fit_both_r2(common_times, cgi_mean)

    lzc_best = 'tanh' if (not np.isnan(lzc_tanh_r2) and not np.isnan(lzc_lin_r2) and lzc_tanh_r2 > lzc_lin_r2) else 'linear'
    cgi_best = 'tanh' if (not np.isnan(cgi_tanh_r2) and not np.isnan(cgi_lin_r2) and cgi_tanh_r2 > cgi_lin_r2) else 'linear'

    lzc_results[tt] = dict(mean=lzc_mean, sem=lzc_sem, lin_r2=lzc_lin_r2, tanh_r2=lzc_tanh_r2, best=lzc_best, n=len(trajs))
    cgi_results[tt] = dict(mean=cgi_mean, sem=cgi_sem, lin_r2=cgi_lin_r2, tanh_r2=cgi_tanh_r2, best=cgi_best, n=len(trajs))

    agree = "AGREE" if lzc_best == cgi_best else "DISAGREE"
    print(f"\n{tt} (n={len(trajs)}):")
    print(f"  LZc: linear R2={lzc_lin_r2:.4f}, tanh R2={lzc_tanh_r2:.4f} -> {lzc_best}")
    print(f"  CGI: linear R2={cgi_lin_r2:.4f}, tanh R2={cgi_tanh_r2:.4f} -> {cgi_best}")
    print(f"  Convergence: {agree}")


# Hysteresis on LZc
print("\n--- LZc Hysteresis ---")
for label, dk, lk in [('N1<->N2', 'N1->N2', 'N2->N1'), ('N2<->N3', 'N2->N3', 'N3->N2')]:
    h_lzc = hysteresis_area(all_t[dk], all_t[lk], key='lzcs')
    h_cgi = hysteresis_area(all_t[dk], all_t[lk], key='cgis')
    print(f"  {label}: LZc hysteresis={h_lzc:.2f}, CGI hysteresis={h_cgi:.2f}")

# Permutation test on LZc hysteresis
print("\n--- LZc Hysteresis Permutation Test ---")
perm_results = {}
for label, dk, lk in [('N1<->N2', 'N1->N2', 'N2->N1'), ('N2<->N3', 'N2->N3', 'N3->N2')]:
    combined = all_t[dk] + all_t[lk]
    nd = len(all_t[dk])
    real_h = hysteresis_area(all_t[dk], all_t[lk], key='lzcs')
    null = []
    for _ in range(1000):
        perm = np.random.permutation(len(combined))
        null.append(hysteresis_area([combined[i] for i in perm[:nd]],
                                     [combined[i] for i in perm[nd:]], key='lzcs'))
    null = np.array(null)
    null = null[~np.isnan(null)]
    pval = np.mean(null >= real_h) if len(null) > 0 else np.nan
    zscore = (real_h - np.mean(null)) / np.std(null) if np.std(null) > 0 else np.nan
    perm_results[label] = dict(real=real_h, p=pval, z=zscore)
    print(f"  {label}: real={real_h:.2f}, null_mean={np.mean(null):.2f}, p={pval:.4f}, z={zscore:.2f}")


# =============================================================================
# CONVERGENCE SUMMARY
# =============================================================================

print("\n" + "=" * 70)
print("CONVERGENCE SUMMARY")
print("=" * 70)

n_agree = sum(1 for tt in ALL_TRANS if tt in lzc_results and tt in cgi_results
              and lzc_results[tt]['best'] == cgi_results[tt]['best'])
n_total = sum(1 for tt in ALL_TRANS if tt in lzc_results and tt in cgi_results)
print(f"\nModel agreement (LZc vs CGI): {n_agree}/{n_total} transitions")
print(f"Overall CGI-LZc correlation: r={r_all:.4f}, p={p_all:.2e}")

for tt in ALL_TRANS:
    if tt in lzc_results and tt in cgi_results:
        agree = "AGREE" if lzc_results[tt]['best'] == cgi_results[tt]['best'] else "DISAGREE"
        print(f"  {tt}: LZc={lzc_results[tt]['best']} vs CGI={cgi_results[tt]['best']} -> {agree}")


# =============================================================================
# FIGURE: 3 rows x 3 cols
# =============================================================================

fig, axes = plt.subplots(3, 3, figsize=(18, 16))
fig.suptitle('Lempel-Ziv Complexity: Convergent Validity with CGI',
             fontsize=15, fontweight='bold', y=0.98)

labels = iter('ABCDEFGHIJKLMN')

def lbl(ax):
    ax.text(-0.08, 1.06, next(labels), transform=ax.transAxes, fontsize=14, fontweight='bold', va='top')

# --- Row 1: CGI-LZc correlation ---

# A: Overall scatter
ax = axes[0, 0]; lbl(ax)
sample = epoch_df[['cgi', 'lzc']].dropna()
if len(sample) > 2000:
    sample = sample.sample(2000, random_state=42)
ax.scatter(sample['cgi'], sample['lzc'], alpha=0.15, s=8, color='#2166ac')
ax.set_xlabel('CGI'); ax.set_ylabel('LZc (normalized)')
ax.set_title(f'Overall CGI vs LZc\nr={r_all:.3f}, p={p_all:.1e}, n={len(valid)}', fontsize=11)
# Regression line
z = np.polyfit(sample['cgi'], sample['lzc'], 1)
xr = np.linspace(sample['cgi'].min(), sample['cgi'].max(), 50)
ax.plot(xr, np.polyval(z, xr), 'r-', linewidth=2)
ax.grid(True, alpha=0.2)

# B: Per-stage correlation bars
ax = axes[0, 1]; lbl(ax)
stages = ['Wake', 'N1', 'N2', 'N3']
rs = [stage_corrs[s]['r'] for s in stages]
ps = [stage_corrs[s]['p'] for s in stages]
ns = [stage_corrs[s]['n'] for s in stages]
colors = ['#d6604d' if p < 0.05 else '#bdbdbd' for p in ps]
bars = ax.bar(stages, rs, color=colors, edgecolor='black', linewidth=0.5)
for i, (r, p, n) in enumerate(zip(rs, ps, ns)):
    if not np.isnan(r):
        sig = '*' if p < 0.05 else ''
        ax.text(i, r + 0.01 * np.sign(r), f'{r:.3f}{sig}\nn={n}', ha='center', fontsize=8)
ax.set_ylabel('Pearson r')
ax.set_title('CGI-LZc Correlation by Stage\n(red = p<0.05)', fontsize=11)
ax.axhline(0, color='black', linewidth=0.5)
ax.grid(True, alpha=0.2, axis='y')

# C: Model agreement summary
ax = axes[0, 2]; lbl(ax)
agree_data = []
for tt in ALL_TRANS:
    if tt in lzc_results and tt in cgi_results:
        agree_data.append({
            'transition': tt,
            'LZc_best': lzc_results[tt]['best'],
            'CGI_best': cgi_results[tt]['best'],
            'agree': lzc_results[tt]['best'] == cgi_results[tt]['best'],
        })
adf = pd.DataFrame(agree_data)
ax.axis('off')
cell_colors = []
for _, row in adf.iterrows():
    c = '#c7e9c0' if row['agree'] else '#fddbc7'
    cell_colors.append([c] * 4)
table = ax.table(
    cellText=adf[['transition', 'LZc_best', 'CGI_best', 'agree']].values,
    colLabels=['Transition', 'LZc Best', 'CGI Best', 'Agree?'],
    cellLoc='center', loc='center',
    cellColours=cell_colors,
)
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.5)
for j in range(4):
    table[0, j].set_facecolor('#2166ac')
    table[0, j].set_text_props(color='white', fontweight='bold')
ax.set_title(f'Model Convergence: {n_agree}/{n_total} agree', fontsize=11)

# --- Row 2: Transition-locked LZc (3 deepening) ---

for col, tt in enumerate(DEEP):
    ax = axes[1, col]; lbl(ax)
    if tt not in lzc_results:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
        continue
    ld = lzc_results[tt]
    cd = cgi_results[tt]
    # LZc on left y-axis
    l1 = ax.plot(common_times, ld['mean'], '-', color='#d6604d', linewidth=2.5, label='LZc')
    ax.fill_between(common_times, ld['mean']-ld['sem'], ld['mean']+ld['sem'],
                     alpha=0.2, color='#d6604d')
    ax.set_ylabel('LZc (normalized)', color='#d6604d', fontsize=9)
    ax.tick_params(axis='y', labelcolor='#d6604d')
    # CGI on right y-axis
    ax2 = ax.twinx()
    l2 = ax2.plot(common_times, cd['mean'], '-', color='#2166ac', linewidth=2.5, label='CGI')
    ax2.fill_between(common_times, cd['mean']-cd['sem'], cd['mean']+cd['sem'],
                      alpha=0.2, color='#2166ac')
    ax2.set_ylabel('CGI', color='#2166ac', fontsize=9)
    ax2.tick_params(axis='y', labelcolor='#2166ac')
    ax.axvline(0, color='black', linestyle='--', alpha=0.4)
    pretty = tt.replace('->', '\u2192')
    ax.set_title(f'{pretty} (n={ld["n"]})\nLZc: {ld["best"]} R\u00b2={max(ld["lin_r2"],ld["tanh_r2"]):.3f}  '
                 f'CGI: {cd["best"]} R\u00b2={max(cd["lin_r2"],cd["tanh_r2"]):.3f}', fontsize=10)
    ax.set_xlabel('Time from transition (s)', fontsize=9)
    lns = l1 + l2
    labs = [l.get_label() for l in lns]
    ax.legend(lns, labs, fontsize=8, loc='best')
    ax.grid(True, alpha=0.2)

# --- Row 3: LZc hysteresis + summary ---

# G: LZc hysteresis overlay N1<->N2
ax = axes[2, 0]; lbl(ax)
dk_t = all_t['N1->N2']; lk_t = all_t['N2->N1']
dip = [np.interp(common_times, d['times'], d['lzcs']) for d in dk_t if len(d['times']) > 3]
lip = [np.interp(common_times, d['times'], d['lzcs']) for d in lk_t if len(d['times']) > 3]
if dip and lip:
    dm = np.mean(dip, axis=0); ds = np.std(dip, axis=0)/np.sqrt(len(dip))
    lm = np.mean(lip, axis=0); ls = np.std(lip, axis=0)/np.sqrt(len(lip))
    ax.fill_between(common_times, dm-ds, dm+ds, alpha=0.15, color='#2166ac')
    ax.fill_between(common_times, lm-ls, lm+ls, alpha=0.15, color='#b2182b')
    ax.plot(common_times, dm, '-', color='#2166ac', linewidth=2.5, label=f'N1\u2192N2 (n={len(dip)})')
    ax.plot(common_times, lm, '-', color='#b2182b', linewidth=2.5, label=f'N2\u2192N1 (n={len(lip)})')
pr = perm_results['N1<->N2']
ax.axvline(0, color='black', linestyle='--', alpha=0.4)
ax.set_title(f'LZc: N1\u2194N2 Hysteresis\nArea={pr["real"]:.1f}, p={pr["p"]:.4f}, z={pr["z"]:.1f}', fontsize=11)
ax.set_xlabel('Time from transition (s)', fontsize=9)
ax.set_ylabel('LZc (normalized)', fontsize=9)
ax.legend(fontsize=8)
ax.grid(True, alpha=0.2)

# H: LZc hysteresis overlay N2<->N3
ax = axes[2, 1]; lbl(ax)
dk_t = all_t['N2->N3']; lk_t = all_t['N3->N2']
dip = [np.interp(common_times, d['times'], d['lzcs']) for d in dk_t if len(d['times']) > 3]
lip = [np.interp(common_times, d['times'], d['lzcs']) for d in lk_t if len(d['times']) > 3]
if dip and lip:
    dm = np.mean(dip, axis=0); ds = np.std(dip, axis=0)/np.sqrt(len(dip))
    lm = np.mean(lip, axis=0); ls = np.std(lip, axis=0)/np.sqrt(len(lip))
    ax.fill_between(common_times, dm-ds, dm+ds, alpha=0.15, color='#2166ac')
    ax.fill_between(common_times, lm-ls, lm+ls, alpha=0.15, color='#b2182b')
    ax.plot(common_times, dm, '-', color='#2166ac', linewidth=2.5, label=f'N2\u2192N3 (n={len(dip)})')
    ax.plot(common_times, lm, '-', color='#b2182b', linewidth=2.5, label=f'N3\u2192N2 (n={len(lip)})')
pr = perm_results['N2<->N3']
ax.axvline(0, color='black', linestyle='--', alpha=0.4)
ax.set_title(f'LZc: N2\u2194N3 Hysteresis\nArea={pr["real"]:.1f}, p={pr["p"]:.4f}, z={pr["z"]:.1f}', fontsize=11)
ax.set_xlabel('Time from transition (s)', fontsize=9)
ax.set_ylabel('LZc (normalized)', fontsize=9)
ax.legend(fontsize=8)
ax.grid(True, alpha=0.2)

# I: Final convergence summary
ax = axes[2, 2]; lbl(ax)
ax.axis('off')

summary_lines = [
    "CONVERGENT VALIDITY SUMMARY",
    "=" * 36,
    "",
    f"CGI-LZc overall correlation:",
    f"  r = {r_all:.4f}, p = {p_all:.1e}",
    "",
    "Per-stage correlations:",
]
for s in ['Wake', 'N1', 'N2', 'N3']:
    sc = stage_corrs[s]
    sig = '*' if sc['p'] < 0.05 else ''
    summary_lines.append(f"  {s}: r={sc['r']:.3f}{sig} (n={sc['n']})")

summary_lines += [
    "",
    f"Model agreement: {n_agree}/{n_total} transitions",
    "",
    "LZc hysteresis:",
    f"  N1<->N2: p={perm_results['N1<->N2']['p']:.4f}, z={perm_results['N1<->N2']['z']:.1f}",
    f"  N2<->N3: p={perm_results['N2<->N3']['p']:.4f}, z={perm_results['N2<->N3']['z']:.1f}",
    "",
    "Interpretation:",
]

# Determine interpretation
if r_all > 0.3 and n_agree >= 4:
    summary_lines.append("  STRONG convergence: LZc confirms CGI")
elif r_all > 0.1 and n_agree >= 3:
    summary_lines.append("  MODERATE convergence: LZc partially")
    summary_lines.append("  confirms CGI dynamics")
else:
    summary_lines.append("  WEAK convergence: LZc and CGI capture")
    summary_lines.append("  different aspects of the transition")

text = '\n'.join(summary_lines)
ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='#f7f7f7', edgecolor='#636363', alpha=0.9))

plt.tight_layout(rect=[0, 0, 1, 0.96])
fig_path = os.path.join(OUTPUT_DIR, 'lempel_ziv_convergent.png')
plt.savefig(fig_path, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"\nFigure saved: {fig_path}")

# Save CSVs
epoch_df.to_csv(os.path.join(OUTPUT_DIR, 'epoch_cgi_lzc.csv'), index=False)

summary_rows = []
for tt in ALL_TRANS:
    if tt in lzc_results and tt in cgi_results:
        summary_rows.append({
            'transition': tt, 'n': lzc_results[tt]['n'],
            'lzc_lin_r2': lzc_results[tt]['lin_r2'], 'lzc_tanh_r2': lzc_results[tt]['tanh_r2'],
            'lzc_best': lzc_results[tt]['best'],
            'cgi_lin_r2': cgi_results[tt]['lin_r2'], 'cgi_tanh_r2': cgi_results[tt]['tanh_r2'],
            'cgi_best': cgi_results[tt]['best'],
            'agree': lzc_results[tt]['best'] == cgi_results[tt]['best'],
        })
pd.DataFrame(summary_rows).to_csv(os.path.join(OUTPUT_DIR, 'convergence_summary.csv'), index=False)
print(f"CSVs saved to: {OUTPUT_DIR}")
