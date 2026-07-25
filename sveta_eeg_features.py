"""sveta_eeg_features.py

Faithful Python replica of Sveta's get_eeg_features_full.m: 49 features per channel, computed on her
VARIABLE inter-trial windows, at her native sampling rate (no EEG downsampling). Every feature and
setting matches her MATLAB code (Welch hamming 0.5 s / 50% overlap / nfft=8*fs; bandpower=PSD trapz;
ApEn m=2 r=0.2*SD on a 4 Hz downsample; her exact SampEn; box-counting fractal dimension; db4 level-10
wavelet detail levels 5-10 mean/var/energy/entropy; Hilbert band mean-power-dB + within-window slope).
NON-DESTRUCTIVE helper module (no side effects on import).
"""
import numpy as np
import pywt
from scipy.signal import welch, butter, filtfilt, hilbert
from scipy.stats import skew, kurtosis

NF = 49
THETA, ALPHA, BETA = (4.0, 8.0), (8.0, 13.0), (13.0, 30.0)


def _bandpower_psd(f, pxx, lo, hi):
    m = (f >= lo) & (f <= hi)
    if m.sum() < 2:
        return np.nan
    return float(np.trapz(pxx[m], f[m]))


def _apen(x, m=2, r=None):
    x = np.asarray(x, float); n = len(x)
    if r is None:
        r = 0.2 * np.std(x, ddof=0)
    if n < m + 2 or r <= 0:
        return np.nan

    def phi(mm):
        if n - mm + 1 <= 0:
            return np.nan
        templ = np.array([x[i:i + mm] for i in range(n - mm + 1)])
        d = np.max(np.abs(templ[:, None, :] - templ[None, :, :]), axis=2)
        c = np.mean(d <= r, axis=1)
        c = c[c > 0]
        return np.mean(np.log(c)) if len(c) else np.nan
    a, b = phi(m), phi(m + 1)
    return float(a - b) if np.isfinite(a) and np.isfinite(b) else np.nan


def _sampen_sveta(x, m=2, r=0.2):
    """exact replica of her sampen.m (r scaled by SD, strict '<', single-count pairs)."""
    x = np.asarray(x, float); n = len(x)
    r = r * np.std(x, ddof=0)
    if n < m + 2 or r <= 0:
        return np.nan
    templ_m = np.array([x[i:i + m] for i in range(n - m)])          # i = 1..N-m
    templ_m1 = np.array([x[i:i + m + 1] for i in range(n - m - 1)])  # i = 1..N-m-1
    dm = np.max(np.abs(templ_m[:, None, :] - templ_m[None, :, :]), axis=2)
    phi_m = np.sum(np.triu(dm < r, k=1))
    dm1 = np.max(np.abs(templ_m1[:, None, :] - templ_m1[None, :, :]), axis=2)
    phi_m1 = np.sum(np.triu(dm1 < r, k=1))
    phi_m = max(phi_m, 1e-10); phi_m1 = max(phi_m1, 1e-10)
    phi_m = phi_m / ((n - m) * (n - m - 1) / 2.0)
    phi_m1 = phi_m1 / ((n - m - 1) * (n - m - 2) / 2.0)
    return float(-np.log(phi_m1 / phi_m))


def _fractal_dim(sig):
    sig = np.asarray(sig, float)
    rng = sig.max() - sig.min()
    if rng <= 0:
        return np.nan
    sig = (sig - sig.min()) / rng
    n = len(sig)
    scales = np.unique(np.round(np.logspace(np.log10(2), np.log10(n / 2.0), 10)).astype(int))
    scales = scales[scales >= 1]
    pos = sig > 0
    counts = []
    for s in scales:                                   # vectorized box-counting (same result as loop)
        full = n // s
        cov = 0
        if full > 0:
            cov += int(np.any(pos[:full * s].reshape(full, s), axis=1).sum())
        if full * s < n:                               # trailing partial box
            cov += int(np.any(pos[full * s:]))
        counts.append(cov)
    counts = np.array(counts, float)
    good = counts > 0
    if good.sum() < 2:
        return np.nan
    p = np.polyfit(np.log(1.0 / scales[good]), np.log(counts[good]), 1)
    return float(-p[0])


def _hilbert_band(sig, fs, f1, f2):
    """returns (mean dB power, slope dB/s, mean linear power) - replica of local_hilbert_band_feats."""
    x = np.asarray(sig, float) - np.mean(sig)
    L = len(x)
    pad = min(int(round(0.5 * fs)), L // 2 - 1)
    if pad < 1:
        pad = 0
    xp = np.concatenate([x[:pad][::-1], x, x[-pad:][::-1]]) if pad > 0 else x
    wn = np.array([f1, f2]) / (fs / 2.0)
    wn = np.clip(wn, 1e-3, 0.999)
    b, a = butter(4, wn, btype="bandpass")
    xf = filtfilt(b, a, xp)
    if pad > 0:
        xf = xf[pad:-pad]
    pw = np.abs(hilbert(xf)) ** 2
    mean_lin = float(np.mean(pw))
    logdb = 10 * np.log10(mean_lin + 1e-20)
    pdb = 10 * np.log10(pw + 1e-20)
    t = np.arange(len(pdb)) / fs
    t = t - t.mean()
    slope = float((t @ pdb) / (t @ t)) if (t @ t) > 0 else np.nan
    return logdb, slope, mean_lin


def _band_power_series(sig, fs, f1, f2):
    """whole-signal band envelope power (linear) and its dB - for fast per-window slicing."""
    x = np.asarray(sig, float) - np.mean(sig)
    wn = np.clip(np.array([f1, f2]) / (fs / 2.0), 1e-3, 0.999)
    b, a = butter(4, wn, btype="bandpass")
    xf = filtfilt(b, a, x)
    pw = np.abs(hilbert(xf)) ** 2
    return pw, 10 * np.log10(pw + 1e-20)


def channel_features(sig_full, fs, timesmp):
    """sig_full: 1-D channel signal; timesmp: array of trial (stimulus) sample indices. -> (nt, 49)."""
    sig_full = np.asarray(sig_full, float)
    nt = len(timesmp)
    N = len(sig_full)
    out = np.full((nt, NF), np.nan)
    nper = int(round(0.5 * fs)); nov = nper // 2; nfft = int(round(8 * fs))
    ds = max(1, int(round(fs / 4.0)))       # ApEn/SampEn 4 Hz downsample factor
    # precompute Hilbert band power once per channel (slice per window below)
    hb_pw = {}; hb_db = {}
    for nm, (f1, f2) in (("theta", THETA), ("alpha", ALPHA), ("beta", BETA)):
        hb_pw[nm], hb_db[nm] = _band_power_series(sig_full, fs, f1, f2)
    for t in range(nt):
        s = int(round(timesmp[t] - 0.5 * fs))
        e = int(round(timesmp[t + 1])) if t < nt - 1 else int(round(timesmp[t] + 2 * fs))
        s = max(0, s); e = min(N, e)
        seg = sig_full[s:e]
        if len(seg) < nper or len(seg) < 32:
            continue
        v = np.empty(NF)
        v[0] = np.mean(seg); v[1] = np.std(seg, ddof=1)
        v[2] = skew(seg, bias=True); v[3] = kurtosis(seg, fisher=False, bias=True)
        v[4] = seg.max() - seg.min()
        v[5] = int(np.sum(seg[:-1] * seg[1:] < 0))
        f, pxx = welch(seg, fs=fs, window="hamming", nperseg=nper, noverlap=nov, nfft=nfft,
                       detrend=False)
        delta = _bandpower_psd(f, pxx, 0.2, 4); theta = _bandpower_psd(f, pxx, 4, 8)
        alpha = _bandpower_psd(f, pxx, 8, 13); beta = _bandpower_psd(f, pxx, 13, 30)
        gamma = _bandpower_psd(f, pxx, 30, 45); total = _bandpower_psd(f, pxx, 0.2, 45)
        v[6:12] = [delta, theta, alpha, beta, gamma, total]
        v[12] = theta / (alpha + 2.2e-16)
        v[13] = beta / (theta + alpha + 2.2e-16)
        seg_ds = seg[::ds]
        v[14] = _apen(seg_ds, 2, 0.2 * np.std(seg_ds, ddof=0))
        v[15] = _sampen_sveta(seg_ds, 2, 0.2)
        v[16] = _fractal_dim(seg)
        # wavelet db4 level 10 (cap to max level; missing deep levels -> nan)
        maxlev = pywt.dwt_max_level(len(seg), pywt.Wavelet("db4").dec_len)
        lev = min(10, maxlev)
        coeffs = pywt.wavedec(seg, "db4", level=lev)  # [cA_lev, cD_lev, ..., cD1]
        v[17] = np.mean(coeffs[0])
        # detail level i -> for a full 10-level decomp, cD_i is at index (11-i); here index (lev+1-i)
        det = {}
        for i in range(1, lev + 1):
            det[i] = coeffs[lev + 1 - i]      # cD_i
        levels = [5, 6, 7, 8, 9, 10]
        means = [np.mean(det[i]) if i in det else np.nan for i in levels]
        varis = [np.var(det[i], ddof=1) if i in det else np.nan for i in levels]
        energ = [np.sum(det[i] ** 2) if i in det else np.nan for i in levels]
        entro = [(-np.sum((det[i] ** 2) * np.log(det[i] ** 2 + 2.2e-16))) if i in det else np.nan
                 for i in levels]
        v[18:24] = means; v[24:30] = varis; v[30:36] = energ; v[36:42] = entro
        def hb(nm):
            pw = hb_pw[nm][s:e]; pdb = hb_db[nm][s:e]
            mean_lin = float(np.mean(pw))
            tt = np.arange(len(pdb)) / fs; tt = tt - tt.mean()
            slope = float((tt @ pdb) / (tt @ tt)) if (tt @ tt) > 0 else np.nan
            return 10 * np.log10(mean_lin + 1e-20), slope, mean_lin
        htm, hts, htp = hb("theta"); ham, has, hap = hb("alpha"); hbm, hbs, hbp = hb("beta")
        v[42] = htm; v[43] = hts; v[44] = ham; v[45] = has; v[46] = hbm; v[47] = hbs
        v[48] = np.log10((htp + 2.2e-16) / (hap + 2.2e-16))
        out[t] = v
    return out


def names_for_channel(ch):
    base = ["mean_amp", "std_amp", "skew", "kurt", "ptp", "zerocross", "delta", "theta", "alpha",
            "beta", "gamma", "total", "theta_alpha", "beta_theta_alpha", "ApEn", "SampEn", "FD",
            "W_approx_mean"] + \
        [f"W_det{i}_mean" for i in (5, 6, 7, 8, 9, 10)] + \
        [f"W_det{i}_var" for i in (5, 6, 7, 8, 9, 10)] + \
        [f"W_det{i}_energy" for i in (5, 6, 7, 8, 9, 10)] + \
        [f"W_det{i}_entropy" for i in (5, 6, 7, 8, 9, 10)] + \
        ["H_theta_mean", "H_theta_slope", "H_alpha_mean", "H_alpha_slope", "H_beta_mean",
         "H_beta_slope", "H_theta_alpha"]
    return [f"{b}_{ch}" for b in base]


def extract_all(eeg_2d, fs, timesmp, ch_names):
    """eeg_2d: (n_samples, n_channels). Returns (nt, 49*n_channels) feature matrix + names."""
    nc = eeg_2d.shape[1]
    mats = [channel_features(eeg_2d[:, c], fs, timesmp) for c in range(nc)]
    feat = np.concatenate(mats, axis=1)
    names = []
    for c in range(nc):
        names += names_for_channel(ch_names[c])
    return feat, names
