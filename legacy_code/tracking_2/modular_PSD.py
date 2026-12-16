import numpy as np
from scipy.signal import welch

def psd_from_results(results, *, fs=40.0, mode_idx=0, signal="z_refined",
                     nperseg=256, noverlap=None, min_seg_len=16,
                     return_concat=False):
    """
    Concatenate all plateau interior segments (results[mode_idx]["plateau_start_end_used_frames"]),
    demean each segment, then compute Welch PSD.

    Returns:
      f, Pxx
      plus (optionally) x_concat and a small info dict for debugging.
    """
    res = results[mode_idx]

    pairs = res.get("plateau_start_end_used_frames", None)
    if pairs is None:
        raise KeyError(
            "plateau_start_end_used_frames missing. "
            "Run track_and_plot with piezo_excel and plateau outputs enabled."
        )

    pairs = np.asarray(pairs, dtype=int)
    x_full = np.asarray(res[signal], dtype=float)

    segs = []
    used_pairs = []
    seg_means = []
    seg_lengths = []

    for s, e in pairs:
        s = int(s); e = int(e)
        if e < s:
            continue

        seg = x_full[s:e+1]
        seg = seg[np.isfinite(seg)]
        if len(seg) < min_seg_len:
            continue

        m = float(np.mean(seg))
        seg = seg - m  # remove plateau level before concatenation

        segs.append(seg)
        used_pairs.append((s, e))
        seg_means.append(m)
        seg_lengths.append(len(seg))

    if len(segs) == 0:
        raise ValueError("No valid plateau segments found after cleaning.")

    x_concat = np.concatenate(segs)

    nperseg_eff = min(int(nperseg), len(x_concat))
    f, Pxx = welch(
        x_concat,
        fs=float(fs),
        window="hann",
        detrend="constant",
        nperseg=nperseg_eff,
        noverlap=noverlap,
        scaling="density",
        return_onesided=True,
    )

    info = {
        "fs": float(fs),
        "n_concat": int(len(x_concat)),
        "n_segments": int(len(segs)),
        "segment_lengths": np.asarray(seg_lengths, dtype=int),
        "segment_means": np.asarray(seg_means, dtype=float),
        "used_frame_pairs": np.asarray(used_pairs, dtype=int),
    }

    if return_concat:
        return f, Pxx, x_concat, info
    return f, Pxx