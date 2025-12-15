# Wireless Fading & Delay Spread Analysis System
# Author: (Your Name)
# Run: python delay_spread_analysis.py

import numpy as np
import matplotlib.pyplot as plt


def parse_list(prompt, dtype=float):
    """
    Reads a comma-separated list from input and returns a numpy array.
    Example: 0, 1, 2.5, 5
    """
    s = input(prompt).strip()
    arr = np.array([dtype(x.strip()) for x in s.split(",") if x.strip() != ""], dtype=float)
    return arr


def to_linear_power(powers, unit):
    """
    If powers are entered in dB/dBm, convert them to linear (relative) power.
    Otherwise keep as linear.
    """
    unit = unit.lower().strip()
    if unit in ["db", "dbm"]:
        return 10 ** (powers / 10.0)
    return powers


def normalize_power(p_lin):
    s = np.sum(p_lin)
    if s == 0:
        raise ValueError("Sum of powers is zero. Please enter valid powers.")
    return p_lin / s


def compute_metrics(delays_s, p_norm):
    """
    delays_s: delays in seconds
    p_norm: normalized linear powers that sum to 1
    """
    tau_excess = np.max(delays_s) - np.min(delays_s)
    tau_mean = np.sum(p_norm * delays_s)
    tau2_mean = np.sum(p_norm * (delays_s ** 2))
    tau_rms = np.sqrt(max(tau2_mean - tau_mean ** 2, 0.0))

    if tau_rms > 0:
        bc_5 = 1.0 / (5.0 * tau_rms)
        bc_50 = 1.0 / (50.0 * tau_rms)
    else:
        bc_5 = np.inf
        bc_50 = np.inf

    return tau_excess, tau_mean, tau_rms, bc_5, bc_50


def classify_channel(bw_signal_hz, bc_hz):
    if not np.isfinite(bc_hz) or bc_hz <= 0:
        return "Flat (no measurable time dispersion)"
    ratio = bw_signal_hz / bc_hz
    if ratio <= 0.1:
        return "Flat fading (likely)"
    elif ratio >= 1.0:
        return "Frequency-selective fading (likely)"
    else:
        return "Borderline / depends on system details"


def recommend_guard_interval(tau_rms_s):
    gi_2 = 2.0 * tau_rms_s
    gi_4 = 4.0 * tau_rms_s
    return gi_2, gi_4


def plot_pdp(delays_s, p_norm, title_suffix=""):
    idx = np.argsort(delays_s)
    d = delays_s[idx]
    p = p_norm[idx]

    # PDP (stem) - FIXED: removed use_line_collection for compatibility
    plt.figure()
    plt.stem(d * 1e6, p)  # microseconds
    plt.xlabel("Delay (µs)")
    plt.ylabel("Normalized Power")
    plt.title(f"Power Delay Profile (PDP){title_suffix}")
    plt.grid(True)

    # Bar chart
    plt.figure()
    width = (0.05 * (np.max(d) - np.min(d)) * 1e6 + 0.1) if np.max(d) > np.min(d) else 0.2
    plt.bar(d * 1e6, p, width=width)
    plt.xlabel("Delay (µs)")
    plt.ylabel("Normalized Power")
    plt.title(f"Path Powers vs Delay (Bar){title_suffix}")
    plt.grid(True)

    # Time dispersion illustration (cumulative energy vs delay)
    plt.figure()
    cum = np.cumsum(p)
    plt.step(d * 1e6, cum, where="post")
    plt.xlabel("Delay (µs)")
    plt.ylabel("Cumulative Normalized Energy")
    plt.title(f"Time Dispersion Illustration (Cumulative Energy){title_suffix}")
    plt.ylim(0, 1.05)
    plt.grid(True)


def main():
    print("=== Wireless Fading & Delay Spread Analysis System ===")
    print("Enter multipath delays and powers as comma-separated values.\n")

    delays = parse_list("Delays (in microseconds) e.g. 0, 0.5, 1.2, 3 : ")
    if len(delays) < 2:
        raise ValueError("Please enter at least 2 multipath components.")

    powers = parse_list("Powers for each path (same count) e.g. 0.4, 0.3, 0.2, 0.1 : ")
    if len(powers) != len(delays):
        raise ValueError("Delays and powers must have the same length.")

    unit = input("Power unit? type 'linear' or 'dB' (or 'dBm') [linear]: ").strip()
    if unit == "":
        unit = "linear"

    p_lin = to_linear_power(powers, unit)
    p_norm = normalize_power(p_lin)

    bw_in = input("Optional: Signal bandwidth in kHz (press Enter to skip): ").strip()
    bw_signal_hz = None
    if bw_in != "":
        bw_signal_hz = float(bw_in) * 1e3

    delays_s = delays * 1e-6

    tau_excess, tau_mean, tau_rms, bc_5, bc_50 = compute_metrics(delays_s, p_norm)
    gi_2, gi_4 = recommend_guard_interval(tau_rms)

    print("\n--- Results ---")
    print(f"Excess Delay (tau_excess)      = {tau_excess*1e6:.6f} µs")
    print(f"Mean Excess Delay (tau_mean)   = {tau_mean*1e6:.6f} µs")
    print(f"RMS Delay Spread (tau_RMS)     = {tau_rms*1e6:.6f} µs")

    if np.isfinite(bc_5):
        print(f"Coherence Bandwidth ~ 1/(5*tau_RMS)  = {bc_5/1e3:.3f} kHz")
        print(f"Coherence Bandwidth ~ 1/(50*tau_RMS) = {bc_50/1e3:.3f} kHz")
    else:
        print("Coherence Bandwidth: infinite (tau_RMS = 0)")

    print("\n--- ISI / Guard Interval Recommendation ---")
    print(f"Suggested Guard Interval ≈ 2*tau_RMS  = {gi_2*1e6:.6f} µs")
    print(f"Suggested Guard Interval ≈ 4*tau_RMS  = {gi_4*1e6:.6f} µs")

    if bw_signal_hz is not None:
        channel_type_5 = classify_channel(bw_signal_hz, bc_5)
        channel_type_50 = classify_channel(bw_signal_hz, bc_50)
        print("\n--- Channel Type (using your bandwidth) ---")
        print(f"Using Bc≈1/(5*tauRMS):  {channel_type_5}")
        print(f"Using Bc≈1/(50*tauRMS): {channel_type_50}")
    else:
        print("\n--- Channel Type ---")
        print("If your signal bandwidth is much smaller than Bc => Flat fading.")
        print("If your signal bandwidth is larger than Bc => Frequency-selective.")

    plot_pdp(delays_s, p_norm, title_suffix="")
    print("\nShowing plots... close figures to end.")
    plt.show()


if __name__ == "__main__":
    main()