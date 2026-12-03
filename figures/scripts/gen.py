import numpy as np
F0, FS, N_CYC = 50.0, 3200.0, 10
N = int(FS / F0 * N_CYC)
T = 1.0 / F0
t = np.arange(N) / FS
W = 2*np.pi*F0
# Cell 3 — PQD signal generator (16 classes, parameter ranges of Machlev et al. 2022, Table I)
def u(a, b):
    """Rectangular window u(t-a) - u(t-b)."""
    return ((t >= a) & (t < b)).astype(np.float64)

def window(rng, dmin, dmax):
    d = rng.uniform(dmin, dmax)
    t1 = rng.uniform(0.0, t[-1] - d)
    return t1, t1 + d

# Every signal gets a random initial phase (the recording window is not synchronised to a zero
# crossing), and optionally a fundamental frequency other than 50 Hz (used only for the
# frequency-deviation test set). TH is the instantaneous phase angle of the fundamental.
TH = None
F_SIG = F0

def harmonic_wave(rng):
    a3, a5, a7 = rng.uniform(0.05, 0.15, 3)
    a1 = np.sqrt(1.0 - (a3**2 + a5**2 + a7**2))
    return a1*np.sin(TH) + a3*np.sin(3*TH) + a5*np.sin(5*TH) + a7*np.sin(7*TH)

def flicker_env(rng):
    af, beta = rng.uniform(0.1, 0.2), rng.uniform(5.0, 20.0)
    return 1.0 + af*np.sin(2*np.pi*beta*t)

def notch_train(rng):
    """Rectangular pulses locked to the same point of every cycle, signed by the sine (Machlev et al.)."""
    Tc = 1.0 / F_SIG
    k = rng.uniform(0.1, 0.4)
    width = rng.uniform(0.01*Tc, 0.05*Tc)
    t1 = rng.uniform(0.0, 0.5*Tc - width)
    tc = np.mod(TH, 2*np.pi) / (2*np.pi) * Tc          # time since the start of the current cycle
    p = ((tc >= t1) & (tc < t1 + width)).astype(np.float64)
    return k * np.sign(np.sin(TH)) * p

def make_signal(c, rng, f_range=None):
    global TH, F_SIG
    F_SIG = F0 if f_range is None else rng.uniform(*f_range)
    TH = 2*np.pi*F_SIG*t + rng.uniform(0.0, 2*np.pi)
    s = np.sin(TH)
    if c == 0:                                   # Normal
        a = rng.uniform(0.0, 0.04); t1, t2 = window(rng, T, 9*T)
        return (1 + rng.choice([-1, 1])*a*u(t1, t2)) * s
    if c == 1:                                   # Sag
        a = rng.uniform(0.1, 0.9); t1, t2 = window(rng, T, 9*T)
        return (1 - a*u(t1, t2)) * s
    if c == 2:                                   # Swell
        a = rng.uniform(0.1, 0.8); t1, t2 = window(rng, T, 9*T)
        return (1 + a*u(t1, t2)) * s
    if c == 3:                                   # Interruption
        a = rng.uniform(0.9, 1.0); t1, t2 = window(rng, T, 9*T)
        return (1 - a*u(t1, t2)) * s
    if c == 4:                                   # Harmonics
        return harmonic_wave(rng)
    if c == 5:                                   # Flicker
        return flicker_env(rng) * s
    if c == 6:                                   # Oscillatory transient
        a = rng.uniform(0.1, 0.8); t1, t2 = window(rng, 0.5*T, 3*T)
        tau, fn = rng.uniform(0.008, 0.040), rng.uniform(300.0, 900.0)
        return s + a*np.exp(-(t - t1)/tau)*np.sin(2*np.pi*fn*(t - t1))*u(t1, t2)
    if c == 7:                                   # Impulsive transient
        a = rng.uniform(0.1, 0.414); t1, t2 = window(rng, T/20, T/10)
        return (1 - a*u(t1, t2)) * s
    if c == 8:                                   # Notch
        return s - notch_train(rng)
    if c == 9:                                   # Spike
        return s + notch_train(rng)
    if c == 10:                                  # Sag + harmonics
        a = rng.uniform(0.1, 0.9); t1, t2 = window(rng, T, 9*T)
        return (1 - a*u(t1, t2)) * harmonic_wave(rng)
    if c == 11:                                  # Swell + harmonics
        a = rng.uniform(0.1, 0.8); t1, t2 = window(rng, T, 9*T)
        return (1 + a*u(t1, t2)) * harmonic_wave(rng)
    if c == 12:                                  # Interruption + harmonics
        a = rng.uniform(0.9, 1.0); t1, t2 = window(rng, T, 9*T)
        return (1 - a*u(t1, t2)) * harmonic_wave(rng)
    if c == 13:                                  # Flicker + harmonics
        return flicker_env(rng) * harmonic_wave(rng)
    if c == 14:                                  # Flicker + sag
        a = rng.uniform(0.1, 0.9); t1, t2 = window(rng, T, 9*T)
        return flicker_env(rng) * (1 - a*u(t1, t2)) * s
    if c == 15:                                  # Flicker + swell
        a = rng.uniform(0.1, 0.8); t1, t2 = window(rng, T, 9*T)
        return flicker_env(rng) * (1 + a*u(t1, t2)) * s
    raise ValueError(c)

def add_awgn(x, snr_db, rng):
    p = np.mean(x**2)
    return x + rng.normal(0.0, np.sqrt(p / 10**(snr_db/10)), x.shape)
