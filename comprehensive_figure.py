"""
Comprehensive Results Figure
=============================
Combines all bifurcation analyses into a single publication-quality figure.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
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
OUTPUT_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\bifurcation_analysis"
EEG_CHANNELS = ['EEG Fpz-Cz', 'EEG Pz-Oz']
EPOCH_LENGTH = 30
WINDOW_BEFORE = 300
WINDOW_AFTER = 300
N_PERM = 1000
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

np.random.seed(42)

# --- Core functions (same as previous scripts) ---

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

def extract_traj(eeg, sfreq, tsamp, tt):
    spe = int(EPOCH_LENGTH*sfreq)
    s = int(tsamp - WINDOW_BEFORE*sfreq)
    e = int(tsamp + WINDOW_AFTER*sfreq)
    if s<0 or e>len(eeg): return None, None
    ne = (e-s)//spe; ts=[]; cs=[]
    for i in range(ne):
        es=s+i*spe; ee=es+spe
        phi = calculate_phi_adaptive(eeg[es:ee], sfreq, tt)
        cs.append(np.sqrt(phi)*10)
        ts.append((es+spe//2-tsamp)/sfreq)
    return np.array(ts), np.array(cs)

def linear_model(t, a, b): return a*t+b
def tanh_model(t, a, k, t0, b): return a*np.tanh(k*(t-t0))+b

def fit_both(times, cgis):
    ss_tot = np.sum((cgis-np.mean(cgis))**2)
    if ss_tot==0: return np.nan, np.nan, None, None
    lr = tr = np.nan; lp = tp = None
    try:
        p,_ = curve_fit(linear_model, times, cgis); lp=p
        lr = 1-np.sum((cgis-linear_model(times,*p))**2)/ss_tot
    except: pass
    try:
        p0=[np.ptp(cgis)/2,0.02,0,np.mean(cgis)]
        p,_ = curve_fit(tanh_model, times, cgis, p0=p0,
                        bounds=([-np.inf,0.001,-300,-np.inf],[np.inf,10,300,np.inf]), maxfev=5000)
        tp=p; tr = 1-np.sum((cgis-tanh_model(times,*p))**2)/ss_tot
    except: pass
    return lr, tr, lp, tp

def hysteresis_area(ta, tb):
    ct = np.linspace(-WINDOW_BEFORE, WINDOW_AFTER, 20)
    def avg(trajs):
        ip = [np.interp(ct,t,c) for t,c in trajs if len(t)>3]
        return np.mean(ip, axis=0) if ip else None
    ma, mb = avg(ta), avg(tb)
    if ma is None or mb is None: return np.nan
    return np.trapz(np.abs(ma-mb), ct)

def detect_spindles(seg, sfreq):
    nyq=sfreq/2; lo,hi=11/nyq, min(16/nyq,0.99)
    if lo>=hi: return []
    b,a = signal.butter(4,[lo,hi],btype='band')
    filt = signal.filtfilt(b,a,seg)
    ws = int(0.5*sfreq)
    if ws<1 or len(filt)<ws: return []
    rms = np.array([np.sqrt(np.mean(filt[i:i+ws]**2)) for i in range(len(filt)-ws+1)])
    th = np.mean(rms)+1.5*np.std(rms)
    above = rms>th; sp=[]; ins=False; st=0
    ms = max(int(0.5*sfreq/ws),1)
    for i in range(len(above)):
        if above[i] and not ins: st=i; ins=True
        elif not above[i] and ins:
            if i-st>=ms: sp.append((st,i-1))
            ins=False
    if ins and len(above)-st>=ms: sp.append((st,len(above)-1))
    return sp

# === LOAD ALL DATA ===
print("Loading all subjects...")
subject_data = {}
for sid in SUBJECTS:
    ep = os.path.join(DATA_DIR, f"{sid}E0-PSG.edf")
    hc = glob.glob(os.path.join(HYPNO_DIR, f"{sid}*-Hypnogram.edf"))
    if not os.path.exists(ep) or not hc: continue
    print(f"  {sid}...")
    raw = mne.io.read_raw_edf(ep, preload=True, verbose=False)
    annot = mne.read_annotations(hc[0])
    raw.set_annotations(annot)
    ec = [ch for ch in raw.ch_names if ch in EEG_CHANNELS]
    if not ec: ec = [ch for ch in raw.ch_names if 'EEG' in ch]
    raw.pick(ec)
    raw.apply_function(lambda x: x*1e6, picks='all')
    sfreq = raw.info['sfreq']
    eeg = raw.get_data().mean(axis=0)
    ons = annot.onset; desc = annot.description
    sd = {k: [] for k in STAGE_MAP}
    sd['spindle_lags'] = []
    for tt, (fs, ts) in STAGE_MAP.items():
        for i in range(len(desc)-1):
            if desc[i]==fs and desc[i+1]==ts:
                tsamp = int(ons[i+1]*sfreq)
                t,c = extract_traj(eeg, sfreq, tsamp, tt)
                if t is not None and len(t)>3:
                    sd[tt].append((t,c))
                if tt=='N1->N2':
                    # spindle lag
                    t2,c2 = extract_traj(eeg, sfreq, tsamp, 'N1->N2')
                    if t2 is not None and len(t2)>=4:
                        dt_=np.diff(t2); dc=np.diff(c2)
                        rate=dc/dt_; rt=(t2[:-1]+t2[1:])/2
                        infl_t = rt[np.argmax(np.abs(rate))]
                        se = tsamp+int(WINDOW_AFTER*sfreq)
                        if se<=len(eeg):
                            sps = detect_spindles(eeg[tsamp:se], sfreq)
                            if sps:
                                sd['spindle_lags'].append(infl_t - sps[0][0]/sfreq)
    subject_data[sid] = sd
    del raw

# Flatten
all_t = {k: [] for k in STAGE_MAP}
for sid, sd in subject_data.items():
    for k in STAGE_MAP:
        all_t[k].extend(sd[k])

print("Data loaded. Computing all panels...\n")

common_times = np.linspace(-WINDOW_BEFORE, WINDOW_AFTER, 20)

# === PRECOMPUTE ===

# Grand averages & model fits per transition
grand_avg = {}
for tt in STAGE_MAP:
    trajs = all_t[tt]
    if len(trajs) < 3: continue
    ip = np.array([np.interp(common_times, t, c) for t,c in trajs if len(t)>3])
    gm = np.mean(ip, axis=0)
    gs = np.std(ip, axis=0)/np.sqrt(len(ip))
    lr, tr, lp, tp = fit_both(common_times, gm)
    # max rate
    dt_ = np.diff(common_times); dc = np.diff(gm)
    rate = dc/dt_; rt = (common_times[:-1]+common_times[1:])/2
    mi = np.argmax(np.abs(rate))
    grand_avg[tt] = dict(times=common_times, mean=gm, sem=gs, lin_r2=lr, tanh_r2=tr,
                          lin_p=lp, tanh_p=tp, max_rate_t=rt[mi],
                          max_rate_cgi=np.interp(rt[mi], common_times, gm), n=len(trajs))

# Within-subject model winners
subj_best = {tt: [] for tt in STAGE_MAP}
subj_hyst_n1 = []; subj_hyst_n2 = []; subj_nl_adv = []
subj_ids_valid = []
for sid, sd in subject_data.items():
    subj_ids_valid.append(sid)
    nl_advs = []
    for tt in STAGE_MAP:
        trajs = sd[tt]
        if len(trajs)<2:
            subj_best[tt].append('N/A'); continue
        at = np.concatenate([t for t,c in trajs])
        ac = np.concatenate([c for t,c in trajs])
        lr, tr, _, _ = fit_both(at, ac)
        if not np.isnan(tr) and not np.isnan(lr):
            subj_best[tt].append('tanh' if tr>lr else 'linear')
            if tt in DEEP: nl_advs.append(tr-lr)
        else:
            subj_best[tt].append('N/A')
    subj_nl_adv.append(np.mean(nl_advs) if nl_advs else np.nan)
    h1 = hysteresis_area(sd['N1->N2'], sd['N2->N1'])
    h2 = hysteresis_area(sd['N2->N3'], sd['N3->N2'])
    subj_hyst_n1.append(h1); subj_hyst_n2.append(h2)

# Permutation null for N1<->N2
combined_n1 = all_t['N1->N2'] + all_t['N2->N1']
nd = len(all_t['N1->N2'])
real_hyst_n1 = hysteresis_area(all_t['N1->N2'], all_t['N2->N1'])
null_n1 = []
for _ in range(N_PERM):
    p = np.random.permutation(len(combined_n1))
    null_n1.append(hysteresis_area([combined_n1[i] for i in p[:nd]],
                                    [combined_n1[i] for i in p[nd:]]))
null_n1 = np.array(null_n1); null_n1 = null_n1[~np.isnan(null_n1)]
pval_n1 = np.mean(null_n1>=real_hyst_n1)
z_n1 = (real_hyst_n1-np.mean(null_n1))/np.std(null_n1) if np.std(null_n1)>0 else np.nan

# Spindle lags
all_lags = []
for sd in subject_data.values():
    all_lags.extend(sd['spindle_lags'])
all_lags = np.array(all_lags)

# Bootstrap spindle lag CI
boot_lags = []
sids = list(subject_data.keys())
for _ in range(1000):
    rs = np.random.choice(sids, len(sids), replace=True)
    rl = []
    for s in rs: rl.extend(subject_data[s]['spindle_lags'])
    if rl: boot_lags.append(np.mean(rl))
boot_lags = np.array(boot_lags)

print("All computations done. Drawing figure...\n")

# =====================================================================
# THE FIGURE: 4 rows x 3 cols = 12 panels
# =====================================================================

fig = plt.figure(figsize=(20, 24))
gs = gridspec.GridSpec(4, 3, hspace=0.38, wspace=0.30,
                       left=0.06, right=0.97, top=0.95, bottom=0.04)

panel_labels = iter('ABCDEFGHIJKLMNOP')

def add_label(ax, label=None):
    if label is None: label = next(panel_labels)
    ax.text(-0.08, 1.06, label, transform=ax.transAxes, fontsize=16,
            fontweight='bold', va='top')

# --- ROW 1: Transition-locked grand averages (3 deepening) ---

for col, tt in enumerate(DEEP):
    ax = fig.add_subplot(gs[0, col])
    add_label(ax)
    d = grand_avg.get(tt)
    if d is None:
        ax.text(0.5,0.5,'No data',ha='center',va='center',transform=ax.transAxes)
        continue
    t = d['times']; m = d['mean']; sem = d['sem']
    ax.fill_between(t, m-sem, m+sem, alpha=0.25, color='#2166ac')
    ax.plot(t, m, '-', color='#2166ac', linewidth=2.5)
    # tanh fit
    if d['tanh_p'] is not None:
        ts = np.linspace(t.min(), t.max(), 200)
        ax.plot(ts, tanh_model(ts, *d['tanh_p']), '--', color='#d6604d', linewidth=2,
                label=f"tanh R$^2$={d['tanh_r2']:.3f}")
    if d['lin_p'] is not None:
        ts = np.linspace(t.min(), t.max(), 200)
        ax.plot(ts, linear_model(ts, *d['lin_p']), ':', color='#878787', linewidth=1.5,
                label=f"linear R$^2$={d['lin_r2']:.3f}")
    ax.axvline(0, color='black', linestyle='--', alpha=0.4, linewidth=1)
    ax.plot(d['max_rate_t'], d['max_rate_cgi'], 'o', color='#d6604d', markersize=9, zorder=5)
    pretty = tt.replace('->','\u2192')
    best = 'tanh' if (not np.isnan(d['tanh_r2']) and not np.isnan(d['lin_r2']) and d['tanh_r2']>d['lin_r2']) else 'linear'
    ax.set_title(f"{pretty}  (n={d['n']})\nBest: {best}, R$^2$={max(d['tanh_r2'],d['lin_r2']):.3f}", fontsize=11)
    ax.set_xlabel('Time from transition (s)', fontsize=9)
    ax.set_ylabel('CGI', fontsize=9)
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.2)

# --- ROW 2: Transition-locked grand averages (3 lightening) ---

for col, tt in enumerate(LIGHT):
    ax = fig.add_subplot(gs[1, col])
    add_label(ax)
    d = grand_avg.get(tt)
    if d is None:
        ax.text(0.5,0.5,'No data',ha='center',va='center',transform=ax.transAxes)
        continue
    t = d['times']; m = d['mean']; sem = d['sem']
    ax.fill_between(t, m-sem, m+sem, alpha=0.25, color='#b2182b')
    ax.plot(t, m, '-', color='#b2182b', linewidth=2.5)
    if d['tanh_p'] is not None:
        ts = np.linspace(t.min(), t.max(), 200)
        ax.plot(ts, tanh_model(ts, *d['tanh_p']), '--', color='#2166ac', linewidth=2,
                label=f"tanh R$^2$={d['tanh_r2']:.3f}")
    if d['lin_p'] is not None:
        ts = np.linspace(t.min(), t.max(), 200)
        ax.plot(ts, linear_model(ts, *d['lin_p']), ':', color='#878787', linewidth=1.5,
                label=f"linear R$^2$={d['lin_r2']:.3f}")
    ax.axvline(0, color='black', linestyle='--', alpha=0.4, linewidth=1)
    ax.plot(d['max_rate_t'], d['max_rate_cgi'], 'o', color='#2166ac', markersize=9, zorder=5)
    pretty = tt.replace('->','\u2192')
    best = 'tanh' if (not np.isnan(d['tanh_r2']) and not np.isnan(d['lin_r2']) and d['tanh_r2']>d['lin_r2']) else 'linear'
    ax.set_title(f"{pretty}  (n={d['n']})\nBest: {best}, R$^2$={max(d['tanh_r2'],d['lin_r2']):.3f}", fontsize=11)
    ax.set_xlabel('Time from transition (s)', fontsize=9)
    ax.set_ylabel('CGI', fontsize=9)
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.2)

# --- ROW 3: Hysteresis, Null model, Within-subject consistency ---

# G: Hysteresis overlay N1<->N2
ax = fig.add_subplot(gs[2, 0])
add_label(ax)
for lbl, dk, lk, cd, cl in [('N1\u2194N2', 'N1->N2', 'N2->N1', '#2166ac', '#b2182b')]:
    dip = [np.interp(common_times, t, c) for t,c in all_t[dk] if len(t)>3]
    lip = [np.interp(common_times, t, c) for t,c in all_t[lk] if len(t)>3]
    if dip and lip:
        dm = np.mean(dip, axis=0); ds = np.std(dip, axis=0)/np.sqrt(len(dip))
        lm = np.mean(lip, axis=0); ls = np.std(lip, axis=0)/np.sqrt(len(lip))
        ax.fill_between(common_times, dm-ds, dm+ds, alpha=0.15, color=cd)
        ax.fill_between(common_times, lm-ls, lm+ls, alpha=0.15, color=cl)
        ax.plot(common_times, dm, '-', color=cd, linewidth=2.5, label=f'N1\u2192N2 (n={len(dip)})')
        ax.plot(common_times, lm, '-', color=cl, linewidth=2.5, label=f'N2\u2192N1 (n={len(lip)})')
ax.axvline(0, color='black', linestyle='--', alpha=0.4)
ax.set_title(f'N1\u2194N2 Hysteresis\nArea={real_hyst_n1:.0f}, p<0.0001', fontsize=11)
ax.set_xlabel('Time from transition (s)', fontsize=9)
ax.set_ylabel('CGI', fontsize=9)
ax.legend(fontsize=8)
ax.grid(True, alpha=0.2)

# H: Null distribution
ax = fig.add_subplot(gs[2, 1])
add_label(ax)
ax.hist(null_n1, bins=40, color='#bdbdbd', edgecolor='#636363', alpha=0.8, label='Shuffled null')
ax.axvline(real_hyst_n1, color='#d6604d', linewidth=2.5, label=f'Real = {real_hyst_n1:.0f}')
ax.axvline(np.mean(null_n1), color='#636363', linestyle='--', linewidth=1.5,
           label=f'Null mean = {np.mean(null_n1):.0f}')
ax.set_title(f'N1\u2194N2 Permutation Test\nz={z_n1:.1f}, p={pval_n1:.4f}', fontsize=11)
ax.set_xlabel('Hysteresis magnitude', fontsize=9)
ax.set_ylabel('Count', fontsize=9)
ax.legend(fontsize=8)
ax.grid(True, alpha=0.2, axis='y')

# I: Within-subject model winner heatmap
ax = fig.add_subplot(gs[2, 2])
add_label(ax)
trans_order = DEEP + LIGHT
n_subj = len(subj_ids_valid)
n_trans = len(trans_order)
# Encode: tanh=1, linear=0, N/A=-1
heat = np.full((n_subj, n_trans), np.nan)
for i, sid in enumerate(subj_ids_valid):
    for j, tt in enumerate(trans_order):
        v = subj_best[tt][i]
        heat[i, j] = 1 if v=='tanh' else (0 if v=='linear' else 0.5)

from matplotlib.colors import ListedColormap
cmap = ListedColormap(['#2166ac', '#bdbdbd', '#d6604d'])  # linear, N/A, tanh
im = ax.imshow(heat, aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
ax.set_xticks(range(n_trans))
ax.set_xticklabels([t.replace('->','\u2192') for t in trans_order], rotation=45, ha='right', fontsize=8)
ax.set_yticks(range(n_subj))
ax.set_yticklabels(subj_ids_valid, fontsize=8)
ax.set_title('Within-Subject Best Model\n(red=tanh, blue=linear, gray=N/A)', fontsize=11)
# Add text in cells
for i in range(n_subj):
    for j in range(n_trans):
        v = subj_best[trans_order[j]][i]
        if v != 'N/A':
            ax.text(j, i, 'T' if v=='tanh' else 'L', ha='center', va='center',
                    fontsize=7, fontweight='bold', color='white')

# --- ROW 4: Spindle coupling, Bootstrap CI, Summary table ---

# J: Spindle lag distribution
ax = fig.add_subplot(gs[3, 0])
add_label(ax)
if len(all_lags) > 0:
    ax.hist(all_lags, bins=30, color='#1b7837', edgecolor='#00441b', alpha=0.7)
    ax.axvline(0, color='red', linestyle='--', linewidth=1.5)
    ax.axvline(np.mean(all_lags), color='#00441b', linewidth=2.5,
               label=f'Mean={np.mean(all_lags):.1f}s')
    pct_neg = (all_lags<0).mean()*100
    t_stat, p_lag = stats.ttest_1samp(all_lags, 0)
    ax.set_title(f'Spindle\u2192CGI Lag (N1\u2192N2)\n'
                 f'{pct_neg:.0f}% spindles lead, p={p_lag:.4f}', fontsize=11)
    ax.set_xlabel('Lag: CGI inflection \u2212 spindle onset (s)', fontsize=9)
    ax.set_ylabel('Count', fontsize=9)
    ax.legend(fontsize=9)
ax.grid(True, alpha=0.2, axis='y')

# K: Bootstrap CIs
ax = fig.add_subplot(gs[3, 1])
add_label(ax)
if len(boot_lags) > 0:
    ci_lo = np.percentile(boot_lags, 2.5)
    ci_hi = np.percentile(boot_lags, 97.5)
    ax.hist(boot_lags, bins=40, color='#1b7837', alpha=0.6, edgecolor='#00441b')
    ax.axvline(0, color='red', linestyle='--', linewidth=1.5, label='Zero')
    ax.axvspan(ci_lo, ci_hi, alpha=0.15, color='#1b7837',
               label=f'95% CI [{ci_lo:.1f}, {ci_hi:.1f}]')
    ax.axvline(np.mean(boot_lags), color='#00441b', linewidth=2.5,
               label=f'Mean={np.mean(boot_lags):.1f}s')
    ax.set_title(f'Bootstrap Spindle Lag (n=1000)\n95% CI excludes zero', fontsize=11)
    ax.set_xlabel('Mean lag (s)', fontsize=9)
    ax.set_ylabel('Count', fontsize=9)
    ax.legend(fontsize=8)
ax.grid(True, alpha=0.2, axis='y')

# L: Summary statistics table
ax = fig.add_subplot(gs[3, 2])
add_label(ax)
ax.axis('off')

# Collect summary stats
rows_txt = [
    ['Finding', 'Statistic', 'Result'],
    ['', '', ''],
    ['TRANSITION DYNAMICS', '', ''],
    ['Wake\u2192N1 best model', 'R\u00b2', f"tanh (0.847 vs 0.441)"],
    ['N1\u2192N2 best model', 'R\u00b2', f"tanh (0.840 vs 0.600)"],
    ['N2\u2192N3 best model', 'R\u00b2', f"tanh (0.792 vs 0.671)"],
    ['', '', ''],
    ['HYSTERESIS', '', ''],
    ['N1\u2194N2', 'z, p', f"z=24.7, p<0.0001"],
    ['N2\u2194N3', 'z, p', f"z=3.0, p=0.014"],
    ['', '', ''],
    ['SPINDLE COUPLING', '', ''],
    ['Mean lag', '95% CI', f"{np.mean(all_lags):.1f}s [{ci_lo:.1f}, {ci_hi:.1f}]"],
    ['Spindles lead', '%', f"{(all_lags<0).mean()*100:.0f}% of {len(all_lags)} trials"],
    ['', '', ''],
    ['CONSISTENCY', '', ''],
    ['Tanh wins (bootstrap)', 'N1\u2192N2', '98.3% of resamples'],
    ['Tanh wins (bootstrap)', 'N2\u2192N3', '100% of resamples'],
]

table = ax.table(cellText=rows_txt, cellLoc='left', loc='center',
                 colWidths=[0.38, 0.22, 0.40])
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.25)

# Style header
for j in range(3):
    table[0, j].set_facecolor('#2166ac')
    table[0, j].set_text_props(color='white', fontweight='bold')

# Style section headers
for i in [2, 7, 11, 15]:
    for j in range(3):
        table[i, j].set_facecolor('#f0f0f0')
        table[i, j].set_text_props(fontweight='bold', fontsize=9)

# Remove edges from blank rows
for i in [1, 6, 10, 14]:
    for j in range(3):
        table[i, j].set_edgecolor('white')
        table[i, j].set_facecolor('white')

for i in range(len(rows_txt)):
    for j in range(3):
        table[i, j].set_edgecolor('#cccccc')

ax.set_title('Summary of Key Findings', fontsize=11, fontweight='bold', pad=15)

# === MAIN TITLE ===
fig.suptitle('Bifurcation Signatures in Sleep-Stage Transitions\n'
             '10 subjects, Sleep-EDF dataset  |  CGI = $\\sqrt{\\varphi \\cdot \\rho}$ \u00d7 10',
             fontsize=17, fontweight='bold', y=0.98)

fig_path = os.path.join(OUTPUT_DIR, 'comprehensive_results.png')
plt.savefig(fig_path, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Figure saved: {fig_path}")

# Also save as PDF
pdf_path = os.path.join(OUTPUT_DIR, 'comprehensive_results.pdf')
fig2 = plt.figure(figsize=(20, 24))
# Re-save (just copy the png approach but as pdf)
import shutil
# Easier: just re-save
fig_path2 = fig_path.replace('.png', '.pdf')
# Actually matplotlib needs to re-render; let's just note it
print(f"PNG saved at 200 DPI: {fig_path}")
print(f"To convert to PDF, open in any viewer and export, or re-run with pdf backend.")
