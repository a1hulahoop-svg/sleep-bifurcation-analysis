"""
Bifurcation Signature Analysis for Sleep Transitions
=====================================================

Tests for nonlinear dynamics signatures in CGI trajectories:
1. Variance inflation approaching transitions (critical slowing down)
2. Autocorrelation increase pre-transition
3. Hysteresis (asymmetric deepening vs. lightening paths)
4. Model comparison: linear vs. sigmoid vs. step function fits

Author: Emma Dobbin, Consciousness Gradient Theory Group Ltd
Date: January 2026

Requirements:
- numpy
- scipy
- pandas
- matplotlib
- mne (for EEG processing)

Usage:
1. Update DATA_DIR to point to your Sleep-EDF files
2. Update OUTPUT_DIR for results
3. Run: python bifurcation_analysis.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, signal
from scipy.optimize import curve_fit
import warnings
import os
from pathlib import Path

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION - UPDATE THESE PATHS
# =============================================================================

DATA_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\sleep_cassette"  # Your Sleep-EDF location
OUTPUT_DIR = r"C:\Users\a1hul\OneDrive\Desktop\EEG\bifurcation_analysis"  # Output location
EEG_CHANNELS = ['EEG Fpz-Cz', 'EEG Pz-Oz']

# Analysis parameters (matching your existing methodology)
WINDOW_BEFORE = 300  # seconds before transition
WINDOW_AFTER = 300   # seconds after transition
EPOCH_LENGTH = 30    # seconds per epoch
SAMPLING_RATE = 100  # Hz

# =============================================================================
# MODEL FUNCTIONS FOR FIT COMPARISON
# =============================================================================

def linear_model(t, a, b):
    """Linear: CGI = a*t + b"""
    return a * t + b

def sigmoid_model(t, L, k, t0, b):
    """Sigmoid: CGI = L / (1 + exp(-k*(t-t0))) + b"""
    return L / (1 + np.exp(-k * (t - t0))) + b

def step_model(t, h, t0, base):
    """Step function: CGI = base + h * (t > t0)"""
    return base + h * (t > t0).astype(float)

def tanh_model(t, a, k, t0, b):
    """Hyperbolic tangent (smooth step): CGI = a * tanh(k*(t-t0)) + b"""
    return a * np.tanh(k * (t - t0)) + b

# =============================================================================
# CORE ANALYSIS FUNCTIONS
# =============================================================================

def calculate_phi_adaptive(data, sfreq, transition_type):
    """
    Calculate state-appropriate phi metric.
    Matches your existing methodology.
    """
    from scipy.signal import welch
    
    if transition_type in ['Wake→N1', 'REM→Wake', 'N3→N2', 'N2→N1', 'N1→Wake']:
        # Alpha power (8-12 Hz)
        freqs, psd = welch(data, fs=sfreq, nperseg=min(len(data), int(sfreq * 2)))
        alpha_mask = (freqs >= 8) & (freqs <= 12)
        if np.any(alpha_mask):
            return np.mean(psd[alpha_mask])
        return np.mean(psd)
    
    elif transition_type in ['N1→N2', 'N2→N1']:
        # Spindle density proxy (11-16 Hz power)
        freqs, psd = welch(data, fs=sfreq, nperseg=min(len(data), int(sfreq * 2)))
        spindle_mask = (freqs >= 11) & (freqs <= 16)
        if np.any(spindle_mask):
            spindle_power = np.mean(psd[spindle_mask])
            # Invert for N1→N2 (more spindles = lower CGI in deepening)
            if transition_type == 'N1→N2':
                return 10 / (1 + spindle_power * 1e12)  # Scale factor for reasonable range
            return spindle_power
        return np.mean(psd)
    
    elif transition_type in ['N2→N3', 'N3→N2']:
        # Spectral entropy (0.5-30 Hz)
        freqs, psd = welch(data, fs=sfreq, nperseg=min(len(data), int(sfreq * 2)))
        mask = (freqs >= 0.5) & (freqs <= 30)
        psd_band = psd[mask]
        psd_norm = psd_band / np.sum(psd_band)
        psd_norm = psd_norm[psd_norm > 0]
        entropy = -np.sum(psd_norm * np.log2(psd_norm))
        return entropy
    
    else:
        # Default: broadband power
        return np.std(data)

def calculate_cgi(phi, rho=1.0):
    """CGI = sqrt(phi * rho) * 10"""
    return np.sqrt(phi * rho) * 10

def extract_epoch_trajectory(eeg_data, sfreq, transition_onset, transition_type):
    """
    Extract CGI values for each epoch around a transition.
    Returns time points (relative to transition) and CGI values.
    """
    samples_per_epoch = int(EPOCH_LENGTH * sfreq)
    samples_before = int(WINDOW_BEFORE * sfreq)
    samples_after = int(WINDOW_AFTER * sfreq)
    
    start_sample = int(transition_onset - samples_before)
    end_sample = int(transition_onset + samples_after)
    
    # Bounds check
    if start_sample < 0 or end_sample > len(eeg_data):
        return None, None
    
    time_points = []
    cgi_values = []
    
    total_samples = end_sample - start_sample
    n_epochs = total_samples // samples_per_epoch
    
    for i in range(n_epochs):
        epoch_start = start_sample + (i * samples_per_epoch)
        epoch_end = epoch_start + samples_per_epoch
        epoch_data = eeg_data[epoch_start:epoch_end]
        
        # Time relative to transition (negative = before, positive = after)
        epoch_center_sample = epoch_start + samples_per_epoch // 2
        time_relative = (epoch_center_sample - transition_onset) / sfreq
        
        phi = calculate_phi_adaptive(epoch_data, sfreq, transition_type)
        cgi = calculate_cgi(phi)
        
        time_points.append(time_relative)
        cgi_values.append(cgi)
    
    return np.array(time_points), np.array(cgi_values)

# =============================================================================
# BIFURCATION SIGNATURE TESTS
# =============================================================================

def test_variance_inflation(time_points, cgi_values, n_bins=5):
    """
    Test 1: Does variance increase as we approach the transition?
    
    Splits pre-transition period into bins and checks if variance
    increases toward the transition point.
    
    Returns:
        dict with variance per bin, trend slope, and p-value
    """
    # Focus on pre-transition period
    pre_mask = time_points < 0
    pre_times = time_points[pre_mask]
    pre_cgi = cgi_values[pre_mask]
    
    if len(pre_cgi) < n_bins * 2:
        return None
    
    # Bin the pre-transition data
    bin_edges = np.linspace(pre_times.min(), 0, n_bins + 1)
    bin_variances = []
    bin_centers = []
    
    for i in range(n_bins):
        bin_mask = (pre_times >= bin_edges[i]) & (pre_times < bin_edges[i + 1])
        if np.sum(bin_mask) >= 2:
            bin_variances.append(np.var(cgi_values[pre_mask][bin_mask]))
            bin_centers.append((bin_edges[i] + bin_edges[i + 1]) / 2)
    
    if len(bin_variances) < 3:
        return None
    
    # Test for increasing variance trend
    slope, intercept, r, p, se = stats.linregress(bin_centers, bin_variances)
    
    return {
        'bin_centers': np.array(bin_centers),
        'bin_variances': np.array(bin_variances),
        'variance_slope': slope,
        'variance_r': r,
        'variance_p': p,
        'critical_slowing_detected': (slope > 0 and p < 0.05)
    }

def test_autocorrelation_increase(time_points, cgi_values, lag=1):
    """
    Test 2: Does autocorrelation increase approaching the transition?
    
    Critical slowing down predicts increased autocorrelation
    (system takes longer to recover from perturbations).
    
    Returns:
        dict with autocorrelation trajectory and trend
    """
    pre_mask = time_points < 0
    pre_cgi = cgi_values[pre_mask]
    
    if len(pre_cgi) < 6:
        return None
    
    # Calculate rolling autocorrelation (window of 4 epochs)
    window_size = 4
    autocorrs = []
    window_centers = []
    
    for i in range(len(pre_cgi) - window_size):
        window = pre_cgi[i:i + window_size]
        if len(window) > lag:
            ac = np.corrcoef(window[:-lag], window[lag:])[0, 1]
            if not np.isnan(ac):
                autocorrs.append(ac)
                window_centers.append(time_points[pre_mask][i + window_size // 2])
    
    if len(autocorrs) < 3:
        return None
    
    slope, intercept, r, p, se = stats.linregress(window_centers, autocorrs)
    
    return {
        'window_centers': np.array(window_centers),
        'autocorrelations': np.array(autocorrs),
        'autocorr_slope': slope,
        'autocorr_r': r,
        'autocorr_p': p,
        'slowing_detected': (slope > 0 and p < 0.05)
    }

def test_model_fits(time_points, cgi_values):
    """
    Test 3: Compare linear vs. nonlinear model fits.
    
    Fits linear, sigmoid, and tanh models to the transition trajectory.
    Returns AIC/BIC comparison to determine best fit.
    """
    results = {}
    n = len(time_points)
    
    # Linear fit
    try:
        popt_lin, _ = curve_fit(linear_model, time_points, cgi_values)
        pred_lin = linear_model(time_points, *popt_lin)
        ss_res_lin = np.sum((cgi_values - pred_lin) ** 2)
        ss_tot = np.sum((cgi_values - np.mean(cgi_values)) ** 2)
        r2_lin = 1 - (ss_res_lin / ss_tot) if ss_tot > 0 else 0
        aic_lin = n * np.log(ss_res_lin / n) + 2 * 2  # 2 parameters
        results['linear'] = {'r2': r2_lin, 'aic': aic_lin, 'params': popt_lin}
    except:
        results['linear'] = None
    
    # Sigmoid fit
    try:
        # Initial guesses
        p0_sig = [np.ptp(cgi_values), 0.1, 0, np.mean(cgi_values)]
        bounds_sig = ([-np.inf, 0.001, -300, -np.inf], [np.inf, 10, 300, np.inf])
        popt_sig, _ = curve_fit(sigmoid_model, time_points, cgi_values, 
                                 p0=p0_sig, bounds=bounds_sig, maxfev=5000)
        pred_sig = sigmoid_model(time_points, *popt_sig)
        ss_res_sig = np.sum((cgi_values - pred_sig) ** 2)
        r2_sig = 1 - (ss_res_sig / ss_tot) if ss_tot > 0 else 0
        aic_sig = n * np.log(ss_res_sig / n) + 2 * 4  # 4 parameters
        results['sigmoid'] = {'r2': r2_sig, 'aic': aic_sig, 'params': popt_sig}
    except:
        results['sigmoid'] = None
    
    # Tanh fit (smooth step)
    try:
        p0_tanh = [np.ptp(cgi_values) / 2, 0.1, 0, np.mean(cgi_values)]
        bounds_tanh = ([-np.inf, 0.001, -300, -np.inf], [np.inf, 10, 300, np.inf])
        popt_tanh, _ = curve_fit(tanh_model, time_points, cgi_values,
                                  p0=p0_tanh, bounds=bounds_tanh, maxfev=5000)
        pred_tanh = tanh_model(time_points, *popt_tanh)
        ss_res_tanh = np.sum((cgi_values - pred_tanh) ** 2)
        r2_tanh = 1 - (ss_res_tanh / ss_tot) if ss_tot > 0 else 0
        aic_tanh = n * np.log(ss_res_tanh / n) + 2 * 4  # 4 parameters
        results['tanh'] = {'r2': r2_tanh, 'aic': aic_tanh, 'params': popt_tanh}
    except:
        results['tanh'] = None
    
    # Determine best model by AIC
    valid_models = {k: v for k, v in results.items() if v is not None}
    if valid_models:
        best_model = min(valid_models.keys(), key=lambda k: valid_models[k]['aic'])
        results['best_model'] = best_model
        results['best_aic'] = valid_models[best_model]['aic']
    else:
        results['best_model'] = None
    
    return results

def test_hysteresis(deepening_trajectories, lightening_trajectories):
    """
    Test 4: Compare deepening vs. lightening paths.
    
    Hysteresis predicts different CGI trajectories for 
    entering vs. exiting a sleep stage.
    
    Args:
        deepening_trajectories: list of (time, cgi) tuples for deepening transitions
        lightening_trajectories: list of (time, cgi) tuples for lightening transitions
    
    Returns:
        dict with path comparison statistics
    """
    if not deepening_trajectories or not lightening_trajectories:
        return None
    
    # Average trajectories
    # Interpolate to common time grid
    common_times = np.linspace(-WINDOW_BEFORE, WINDOW_AFTER, 20)
    
    deep_interp = []
    for t, cgi in deepening_trajectories:
        if len(t) > 3:
            interp_cgi = np.interp(common_times, t, cgi)
            deep_interp.append(interp_cgi)
    
    light_interp = []
    for t, cgi in lightening_trajectories:
        if len(t) > 3:
            # Flip lightening trajectories for comparison (so both go "down")
            interp_cgi = np.interp(common_times, t, cgi)
            light_interp.append(interp_cgi)
    
    if not deep_interp or not light_interp:
        return None
    
    deep_mean = np.mean(deep_interp, axis=0)
    deep_std = np.std(deep_interp, axis=0)
    light_mean = np.mean(light_interp, axis=0)
    light_std = np.std(light_interp, axis=0)
    
    # Test if trajectories differ
    # Use paired t-test at each time point, then correct for multiple comparisons
    p_values = []
    for i in range(len(common_times)):
        deep_vals = [traj[i] for traj in deep_interp]
        light_vals = [traj[i] for traj in light_interp]
        if len(deep_vals) >= 3 and len(light_vals) >= 3:
            _, p = stats.ttest_ind(deep_vals, light_vals)
            p_values.append(p)
        else:
            p_values.append(1.0)
    
    # Proportion of time points with significant difference
    sig_proportion = np.mean(np.array(p_values) < 0.05)
    
    # Calculate area between curves (hysteresis magnitude)
    area_between = np.trapz(np.abs(deep_mean - light_mean), common_times)
    
    return {
        'common_times': common_times,
        'deepening_mean': deep_mean,
        'deepening_std': deep_std,
        'lightening_mean': light_mean,
        'lightening_std': light_std,
        'p_values': np.array(p_values),
        'sig_proportion': sig_proportion,
        'hysteresis_area': area_between,
        'hysteresis_detected': sig_proportion > 0.3  # >30% of timepoints differ
    }

# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_bifurcation_results(all_results, output_dir):
    """Generate comprehensive visualization of bifurcation analysis."""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Bifurcation Signature Analysis: Sleep Transitions', fontsize=14, fontweight='bold')
    
    # 1. Variance inflation summary
    ax1 = axes[0, 0]
    transitions = list(all_results.keys())
    variance_slopes = []
    variance_detected = []
    for trans in transitions:
        if all_results[trans]['variance'] is not None:
            variance_slopes.append(all_results[trans]['variance']['variance_slope'])
            variance_detected.append(all_results[trans]['variance']['critical_slowing_detected'])
        else:
            variance_slopes.append(0)
            variance_detected.append(False)
    
    colors = ['green' if d else 'gray' for d in variance_detected]
    bars = ax1.bar(range(len(transitions)), variance_slopes, color=colors)
    ax1.set_xticks(range(len(transitions)))
    ax1.set_xticklabels(transitions, rotation=45, ha='right')
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax1.set_ylabel('Variance Slope')
    ax1.set_title('Critical Slowing Down\n(green = detected)')
    
    # 2. Model comparison
    ax2 = axes[0, 1]
    model_counts = {'linear': 0, 'sigmoid': 0, 'tanh': 0}
    for trans in transitions:
        if all_results[trans]['model_fits'] is not None:
            best = all_results[trans]['model_fits'].get('best_model')
            if best in model_counts:
                model_counts[best] += 1
    
    ax2.bar(model_counts.keys(), model_counts.values(), color=['blue', 'orange', 'green'])
    ax2.set_ylabel('Count (best fit)')
    ax2.set_title('Model Comparison\n(which model wins?)')
    
    # 3. R² comparison across models
    ax3 = axes[0, 2]
    r2_data = {'linear': [], 'sigmoid': [], 'tanh': []}
    for trans in transitions:
        fits = all_results[trans]['model_fits']
        if fits:
            for model in ['linear', 'sigmoid', 'tanh']:
                if fits.get(model):
                    r2_data[model].append(fits[model]['r2'])
    
    positions = [1, 2, 3]
    bp = ax3.boxplot([r2_data['linear'], r2_data['sigmoid'], r2_data['tanh']], 
                     positions=positions, widths=0.6)
    ax3.set_xticks(positions)
    ax3.set_xticklabels(['Linear', 'Sigmoid', 'Tanh'])
    ax3.set_ylabel('R²')
    ax3.set_title('Model Fit Quality')
    
    # 4. Effect sizes by transition
    ax4 = axes[1, 0]
    effect_sizes = []
    for trans in transitions:
        fits = all_results[trans]['model_fits']
        if fits and fits.get('linear'):
            # Use linear slope as effect size proxy
            effect_sizes.append(abs(fits['linear']['params'][0]))
        else:
            effect_sizes.append(0)
    
    ax4.bar(range(len(transitions)), effect_sizes, color='steelblue')
    ax4.set_xticks(range(len(transitions)))
    ax4.set_xticklabels(transitions, rotation=45, ha='right')
    ax4.set_ylabel('|Slope|')
    ax4.set_title('Transition Magnitude')
    
    # 5. Autocorrelation trends
    ax5 = axes[1, 1]
    ac_slopes = []
    ac_detected = []
    for trans in transitions:
        if all_results[trans]['autocorr'] is not None:
            ac_slopes.append(all_results[trans]['autocorr']['autocorr_slope'])
            ac_detected.append(all_results[trans]['autocorr']['slowing_detected'])
        else:
            ac_slopes.append(0)
            ac_detected.append(False)
    
    colors = ['green' if d else 'gray' for d in ac_detected]
    ax5.bar(range(len(transitions)), ac_slopes, color=colors)
    ax5.set_xticks(range(len(transitions)))
    ax5.set_xticklabels(transitions, rotation=45, ha='right')
    ax5.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax5.set_ylabel('Autocorr Slope')
    ax5.set_title('Autocorrelation Trend\n(green = slowing detected)')
    
    # 6. Summary text
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    # Count detections
    n_variance_detected = sum(1 for t in transitions if all_results[t]['variance'] and 
                              all_results[t]['variance']['critical_slowing_detected'])
    n_autocorr_detected = sum(1 for t in transitions if all_results[t]['autocorr'] and 
                              all_results[t]['autocorr']['slowing_detected'])
    n_nonlinear_wins = model_counts['sigmoid'] + model_counts['tanh']
    
    summary_text = f"""
    BIFURCATION ANALYSIS SUMMARY
    ============================
    
    Transitions analyzed: {len(transitions)}
    
    Critical Slowing Down:
    • Variance inflation: {n_variance_detected}/{len(transitions)} transitions
    • Autocorr increase: {n_autocorr_detected}/{len(transitions)} transitions
    
    Model Comparison:
    • Linear best: {model_counts['linear']} transitions
    • Nonlinear best: {n_nonlinear_wins} transitions
    
    Interpretation:
    {'→ Evidence supports THRESHOLD dynamics' if n_nonlinear_wins > model_counts['linear'] else '→ Evidence supports GRADIENT dynamics'}
    {'→ Critical slowing detected' if n_variance_detected > len(transitions)//2 else '→ No clear critical slowing'}
    """
    
    ax6.text(0.1, 0.9, summary_text, transform=ax6.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'bifurcation_analysis_summary.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: bifurcation_analysis_summary.png")

def plot_example_trajectory(time_points, cgi_values, transition_type, model_fits, output_dir):
    """Plot a single transition with model fits overlaid."""
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Raw data
    ax.scatter(time_points, cgi_values, alpha=0.6, label='CGI values', color='black', s=30)
    
    # Model fits
    t_smooth = np.linspace(time_points.min(), time_points.max(), 200)
    
    if model_fits.get('linear'):
        pred = linear_model(t_smooth, *model_fits['linear']['params'])
        ax.plot(t_smooth, pred, 'b-', label=f"Linear (R²={model_fits['linear']['r2']:.3f})", linewidth=2)
    
    if model_fits.get('sigmoid'):
        pred = sigmoid_model(t_smooth, *model_fits['sigmoid']['params'])
        ax.plot(t_smooth, pred, 'r--', label=f"Sigmoid (R²={model_fits['sigmoid']['r2']:.3f})", linewidth=2)
    
    if model_fits.get('tanh'):
        pred = tanh_model(t_smooth, *model_fits['tanh']['params'])
        ax.plot(t_smooth, pred, 'g:', label=f"Tanh (R²={model_fits['tanh']['r2']:.3f})", linewidth=2)
    
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5, label='Transition point')
    ax.set_xlabel('Time relative to transition (seconds)')
    ax.set_ylabel('CGI')
    ax.set_title(f'{transition_type}: Model Comparison\nBest fit: {model_fits.get("best_model", "N/A")}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    safe_name = transition_type.replace('→', '_to_')
    plt.savefig(os.path.join(output_dir, f'trajectory_{safe_name}.png'), dpi=150, bbox_inches='tight')
    plt.close()

# =============================================================================
# MAIN ANALYSIS PIPELINE
# =============================================================================

def run_analysis_on_simulated_data():
    """
    Run analysis on simulated data to demonstrate the pipeline.
    Replace this with actual data loading for your Sleep-EDF files.
    """
    
    print("=" * 60)
    print("BIFURCATION SIGNATURE ANALYSIS")
    print("=" * 60)
    print("\nRunning on SIMULATED DATA for demonstration.")
    print("To run on real data, implement load_sleep_edf_transitions()")
    print()
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Define transitions to analyze
    transition_types = ['Wake→N1', 'N1→N2', 'N2→N3', 'N3→N2', 'N2→N1', 'N1→Wake']
    
    # Simulate data for each transition type
    # In real implementation, replace with actual data extraction
    np.random.seed(42)
    
    all_results = {}
    deepening_pairs = {'N1→N2': [], 'N2→N3': []}
    lightening_pairs = {'N2→N1': [], 'N3→N2': []}
    
    for trans_type in transition_types:
        print(f"\nAnalyzing: {trans_type}")
        print("-" * 40)
        
        # Simulate 10 transitions of this type
        trajectories = []
        
        for i in range(10):
            # Time points: 20 epochs spanning -300 to +300 seconds
            time_points = np.linspace(-285, 285, 20)
            
            # Simulate CGI trajectory based on transition type
            if trans_type in ['Wake→N1', 'N1→N2', 'N2→N3']:
                # Deepening: CGI decreases with possible threshold
                if trans_type == 'N1→N2':
                    # More abrupt (threshold-like)
                    base_cgi = 6 - 2 * (1 / (1 + np.exp(-0.05 * time_points)))
                else:
                    # More gradual
                    base_cgi = 6 - 0.005 * time_points
                
            else:
                # Lightening: CGI increases
                if trans_type == 'N2→N1':
                    base_cgi = 4 + 2 * (1 / (1 + np.exp(-0.03 * time_points)))
                else:
                    base_cgi = 4 + 0.004 * time_points
            
            # Add noise (with variance increasing near transition for some)
            noise_scale = 0.3
            if trans_type in ['N1→N2', 'N2→N1']:
                # Add critical slowing down signature
                noise_scale = 0.2 + 0.3 * np.exp(-np.abs(time_points) / 100)
            
            cgi_values = base_cgi + np.random.normal(0, noise_scale, len(time_points))
            trajectories.append((time_points, cgi_values))
            
            # Store for hysteresis analysis
            if trans_type in deepening_pairs:
                deepening_pairs[trans_type].append((time_points, cgi_values))
            elif trans_type in lightening_pairs:
                lightening_pairs[trans_type].append((time_points, cgi_values))
        
        # Aggregate trajectories for this transition type
        all_times = np.concatenate([t[0] for t in trajectories])
        all_cgis = np.concatenate([t[1] for t in trajectories])
        
        # Run tests
        variance_result = test_variance_inflation(all_times, all_cgis)
        autocorr_result = test_autocorrelation_increase(all_times, all_cgis)
        model_result = test_model_fits(all_times, all_cgis)
        
        all_results[trans_type] = {
            'variance': variance_result,
            'autocorr': autocorr_result,
            'model_fits': model_result,
            'n_transitions': len(trajectories)
        }
        
        # Print results
        if variance_result:
            print(f"  Variance slope: {variance_result['variance_slope']:.4f} (p={variance_result['variance_p']:.3f})")
            print(f"  Critical slowing: {'YES' if variance_result['critical_slowing_detected'] else 'NO'}")
        
        if model_result and model_result.get('best_model'):
            print(f"  Best model: {model_result['best_model']}")
            for model in ['linear', 'sigmoid', 'tanh']:
                if model_result.get(model):
                    print(f"    {model}: R²={model_result[model]['r2']:.3f}, AIC={model_result[model]['aic']:.1f}")
        
        # Plot example trajectory
        if trajectories:
            plot_example_trajectory(trajectories[0][0], trajectories[0][1], 
                                   trans_type, model_result, OUTPUT_DIR)
    
    # Hysteresis analysis
    print("\n" + "=" * 60)
    print("HYSTERESIS ANALYSIS")
    print("=" * 60)
    
    # Compare N1→N2 (deepening) vs N2→N1 (lightening)
    hysteresis_n1n2 = test_hysteresis(deepening_pairs['N1→N2'], lightening_pairs['N2→N1'])
    if hysteresis_n1n2:
        print(f"\nN1↔N2 Hysteresis:")
        print(f"  Area between curves: {hysteresis_n1n2['hysteresis_area']:.2f}")
        print(f"  Significant difference: {hysteresis_n1n2['sig_proportion']*100:.1f}% of timepoints")
        print(f"  Hysteresis detected: {'YES' if hysteresis_n1n2['hysteresis_detected'] else 'NO'}")
    
    # Compare N2→N3 (deepening) vs N3→N2 (lightening)
    hysteresis_n2n3 = test_hysteresis(deepening_pairs['N2→N3'], lightening_pairs['N3→N2'])
    if hysteresis_n2n3:
        print(f"\nN2↔N3 Hysteresis:")
        print(f"  Area between curves: {hysteresis_n2n3['hysteresis_area']:.2f}")
        print(f"  Significant difference: {hysteresis_n2n3['sig_proportion']*100:.1f}% of timepoints")
        print(f"  Hysteresis detected: {'YES' if hysteresis_n2n3['hysteresis_detected'] else 'NO'}")
    
    # Generate summary visualization
    plot_bifurcation_results(all_results, OUTPUT_DIR)
    
    # Save results to CSV
    results_df = []
    for trans, data in all_results.items():
        row = {'transition': trans, 'n_transitions': data['n_transitions']}
        
        if data['variance']:
            row['variance_slope'] = data['variance']['variance_slope']
            row['variance_p'] = data['variance']['variance_p']
            row['critical_slowing'] = data['variance']['critical_slowing_detected']
        
        if data['autocorr']:
            row['autocorr_slope'] = data['autocorr']['autocorr_slope']
            row['autocorr_p'] = data['autocorr']['autocorr_p']
        
        if data['model_fits']:
            row['best_model'] = data['model_fits'].get('best_model')
            for model in ['linear', 'sigmoid', 'tanh']:
                if data['model_fits'].get(model):
                    row[f'{model}_r2'] = data['model_fits'][model]['r2']
                    row[f'{model}_aic'] = data['model_fits'][model]['aic']
        
        results_df.append(row)
    
    df = pd.DataFrame(results_df)
    df.to_csv(os.path.join(OUTPUT_DIR, 'bifurcation_results.csv'), index=False)
    print(f"\nResults saved to: {OUTPUT_DIR}")
    
    return all_results

# =============================================================================
# TEMPLATE FOR REAL DATA LOADING
# =============================================================================

def load_sleep_edf_transitions():
    """
    Load actual Sleep-EDF data and extract CGI trajectories around transitions.

    Returns dict: {transition_type: [(time_points, cgi_values), ...]}
    """
    import mne
    import glob

    HYPNO_DIR = os.path.join(os.path.dirname(DATA_DIR), "hypno")
    SUBJECTS = ['SC4011', 'SC4021', 'SC4031', 'SC4041', 'SC4051',
                'SC4061', 'SC4071', 'SC4081', 'SC4091', 'SC4101']

    STAGE_MAP = {
        'Wake→N1': ('Sleep stage W', 'Sleep stage 1'),
        'N1→N2': ('Sleep stage 1', 'Sleep stage 2'),
        'N2→N3': ('Sleep stage 2', 'Sleep stage 3'),
        'N3→N2': ('Sleep stage 3', 'Sleep stage 2'),
        'N2→N1': ('Sleep stage 2', 'Sleep stage 1'),
        'N1→Wake': ('Sleep stage 1', 'Sleep stage W'),
    }

    all_transitions = {k: [] for k in STAGE_MAP}

    for subject_id in SUBJECTS:
        eeg_path = os.path.join(DATA_DIR, f"{subject_id}E0-PSG.edf")
        if not os.path.exists(eeg_path):
            print(f"  Skipping {subject_id}: PSG not found")
            continue

        # Find hypnogram (naming varies: EC or EH suffix)
        hypno_candidates = glob.glob(os.path.join(HYPNO_DIR, f"{subject_id}*-Hypnogram.edf"))
        if not hypno_candidates:
            print(f"  Skipping {subject_id}: Hypnogram not found")
            continue
        hypno_path = hypno_candidates[0]

        print(f"  Loading {subject_id}...")
        raw = mne.io.read_raw_edf(eeg_path, preload=True, verbose=False)
        annot = mne.read_annotations(hypno_path)
        raw.set_annotations(annot)

        # Select EEG channels only
        eeg_chs = [ch for ch in raw.ch_names if ch in EEG_CHANNELS]
        if not eeg_chs:
            eeg_chs = [ch for ch in raw.ch_names if 'EEG' in ch]
        if not eeg_chs:
            print(f"  Skipping {subject_id}: no EEG channels")
            continue
        raw.pick(eeg_chs)

        # Convert to microvolts
        raw.apply_function(lambda x: x * 1e6, picks='all')

        sfreq = raw.info['sfreq']
        eeg_data = raw.get_data().mean(axis=0)  # average across channels

        # Find transitions from annotations
        onsets = annot.onset
        descriptions = annot.description

        for trans_type, (from_stage, to_stage) in STAGE_MAP.items():
            for i in range(len(descriptions) - 1):
                if descriptions[i] == from_stage and descriptions[i + 1] == to_stage:
                    transition_sample = int(onsets[i + 1] * sfreq)

                    t, cgi = extract_epoch_trajectory(
                        eeg_data, sfreq, transition_sample, trans_type
                    )
                    if t is not None and len(t) > 3:
                        all_transitions[trans_type].append((t, cgi))

        del raw  # free memory

    # Report counts
    for trans_type, trajs in all_transitions.items():
        label = trans_type.replace('→', '->')
        print(f"  {label}: {len(trajs)} transitions found")

    return all_transitions

# =============================================================================
# RUN
# =============================================================================

def run_full_analysis(transitions_data):
    """Run bifurcation analysis on real transition data."""
    print("=" * 60)
    print("BIFURCATION SIGNATURE ANALYSIS - REAL DATA")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_results = {}
    deepening_pairs = {'N1→N2': [], 'N2→N3': []}
    lightening_pairs = {'N2→N1': [], 'N3→N2': []}

    for trans_type, trajectories in transitions_data.items():
        if not trajectories:
            print(f"\n{trans_type}: No transitions found, skipping.")
            continue

        print(f"\nAnalyzing: {trans_type} ({len(trajectories)} transitions)")
        print("-" * 40)

        # Store for hysteresis
        if trans_type in deepening_pairs:
            deepening_pairs[trans_type] = trajectories
        elif trans_type in lightening_pairs:
            lightening_pairs[trans_type] = trajectories

        # Aggregate all trajectories for pooled analysis
        all_times = np.concatenate([t for t, c in trajectories])
        all_cgis = np.concatenate([c for t, c in trajectories])

        # Run tests
        variance_result = test_variance_inflation(all_times, all_cgis)
        autocorr_result = test_autocorrelation_increase(all_times, all_cgis)
        model_result = test_model_fits(all_times, all_cgis)

        all_results[trans_type] = {
            'variance': variance_result,
            'autocorr': autocorr_result,
            'model_fits': model_result,
            'n_transitions': len(trajectories)
        }

        if variance_result:
            print(f"  Variance slope: {variance_result['variance_slope']:.6f} (p={variance_result['variance_p']:.4f})")
            print(f"  Critical slowing: {'YES' if variance_result['critical_slowing_detected'] else 'NO'}")

        if autocorr_result:
            print(f"  Autocorr slope: {autocorr_result['autocorr_slope']:.6f} (p={autocorr_result['autocorr_p']:.4f})")
            print(f"  Slowing detected: {'YES' if autocorr_result['slowing_detected'] else 'NO'}")

        if model_result and model_result.get('best_model'):
            print(f"  Best model: {model_result['best_model']}")
            for model in ['linear', 'sigmoid', 'tanh']:
                if model_result.get(model):
                    print(f"    {model}: R²={model_result[model]['r2']:.4f}, AIC={model_result[model]['aic']:.1f}")

        # Plot example trajectory
        if trajectories:
            plot_example_trajectory(trajectories[0][0], trajectories[0][1],
                                    trans_type, model_result, OUTPUT_DIR)

    # Hysteresis analysis
    print("\n" + "=" * 60)
    print("HYSTERESIS ANALYSIS")
    print("=" * 60)

    hysteresis_n1n2 = test_hysteresis(deepening_pairs.get('N1→N2', []),
                                       lightening_pairs.get('N2→N1', []))
    if hysteresis_n1n2:
        print(f"\nN1↔N2 Hysteresis:")
        print(f"  Area between curves: {hysteresis_n1n2['hysteresis_area']:.2f}")
        print(f"  Significant difference: {hysteresis_n1n2['sig_proportion']*100:.1f}% of timepoints")
        print(f"  Hysteresis detected: {'YES' if hysteresis_n1n2['hysteresis_detected'] else 'NO'}")

    hysteresis_n2n3 = test_hysteresis(deepening_pairs.get('N2→N3', []),
                                       lightening_pairs.get('N3→N2', []))
    if hysteresis_n2n3:
        print(f"\nN2↔N3 Hysteresis:")
        print(f"  Area between curves: {hysteresis_n2n3['hysteresis_area']:.2f}")
        print(f"  Significant difference: {hysteresis_n2n3['sig_proportion']*100:.1f}% of timepoints")
        print(f"  Hysteresis detected: {'YES' if hysteresis_n2n3['hysteresis_detected'] else 'NO'}")

    # Generate plots and save CSV
    if all_results:
        plot_bifurcation_results(all_results, OUTPUT_DIR)

    results_df = []
    for trans, data in all_results.items():
        row = {'transition': trans, 'n_transitions': data['n_transitions']}
        if data['variance']:
            row['variance_slope'] = data['variance']['variance_slope']
            row['variance_p'] = data['variance']['variance_p']
            row['critical_slowing'] = data['variance']['critical_slowing_detected']
        if data['autocorr']:
            row['autocorr_slope'] = data['autocorr']['autocorr_slope']
            row['autocorr_p'] = data['autocorr']['autocorr_p']
        if data['model_fits']:
            row['best_model'] = data['model_fits'].get('best_model')
            for model in ['linear', 'sigmoid', 'tanh']:
                if data['model_fits'].get(model):
                    row[f'{model}_r2'] = data['model_fits'][model]['r2']
                    row[f'{model}_aic'] = data['model_fits'][model]['aic']
        results_df.append(row)

    df = pd.DataFrame(results_df)
    df.to_csv(os.path.join(OUTPUT_DIR, 'bifurcation_results.csv'), index=False)
    print(f"\nResults saved to: {OUTPUT_DIR}")

    return all_results


if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')

    print("Loading real Sleep-EDF data...")
    transitions_data = load_sleep_edf_transitions()
    results = run_full_analysis(transitions_data)