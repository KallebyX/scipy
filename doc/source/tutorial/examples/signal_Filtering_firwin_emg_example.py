import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt

# Synthetic surface-EMG-like signal: two contraction bursts made of
# sinusoids in the 50-250 Hz range, sampled at 2 kHz. This is an
# illustration only, not recorded physiological data.
fs = 2000  # sampling frequency in hertz
t = np.arange(0, 2, 1 / fs)
rng = np.random.default_rng(0)
envelope = np.exp(-((t - 0.6) / 0.15) ** 2) + np.exp(-((t - 1.4) / 0.15) ** 2)
clean = envelope * sum(
    np.sin(2 * np.pi * f * t + phase)
    for f, phase in zip(rng.uniform(50, 250, 40), rng.uniform(0, 2 * np.pi, 40))
) / 40

# Slow movement artifact, well below the EMG band of interest, plus a
# small amount of broadband measurement noise.
artifact = 0.5 * np.sin(2 * np.pi * 3 * t) + 0.3 * np.sin(2 * np.pi * 7 * t)
recorded = clean + artifact + 0.01 * rng.standard_normal(t.size)

# Band-pass FIR filter for the 20-400 Hz range commonly used for
# surface EMG. The odd number of taps gives a constant group delay of
# (numtaps - 1) / 2 samples, which is compensated for below so that
# the filtered signal lines up with the original.
numtaps = 401
b = signal.firwin(numtaps, [20, 400], pass_zero=False, fs=fs)
delay = (numtaps - 1) // 2
filtered = signal.lfilter(b, 1.0, recorded)[delay:]
t_filtered = t[:-delay]

# Numerical check: how much of the artifact survives the filter, and
# how closely the filtered signal matches the clean one. The first
# 0.2 s are skipped to exclude the filter transient.
steady = t_filtered > 0.2
artifact_out = signal.lfilter(b, 1.0, artifact)[delay:]
attenuation = 20 * np.log10(
    np.sqrt(np.mean(artifact_out[steady] ** 2))
    / np.sqrt(np.mean(artifact[:-delay][steady] ** 2))
)
correlation = np.corrcoef(filtered[steady], clean[:-delay][steady])[0, 1]
print(f"Movement artifact attenuation: {attenuation:.1f} dB")
print(f"Correlation with the clean signal: {correlation:.4f}")

fg, (ax0, ax1) = plt.subplots(2, 1, sharex="all", layout="constrained",
                              figsize=(6, 4))
ax0.set(title="Synthetic EMG with Movement Artifact", ylabel="Amplitude")
ax0.plot(t, recorded, label="Recorded")
ax0.plot(t, clean, label="Clean (synthetic)")
ax1.set(title=f"After {numtaps}-tap FIR Band-pass Filter (20-400 Hz)",
        xlabel="Time in seconds", ylabel="Amplitude")
ax1.plot(t_filtered, filtered, label="Filtered")
ax1.plot(t, clean, label="Clean (synthetic)")
for ax_ in (ax0, ax1):
    ax_.legend()
    ax_.grid()
plt.show()
