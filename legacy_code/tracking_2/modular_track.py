from .modular_profile_builder import radial_profile
from .modular_matcher import match_and_refine
from .modular_feature_transform import transform_profile
import time

import cv2
import numpy as np

def track_z_video(
    track_video_path,
    lut_profiles,
    z_um,
    r,
    mode="l1",
    *,
    match_mode="l1",
    window=5,
    feature="d1",
    smooth_mode="gaussian",
    smooth_params=None,
    deriv_wrt="index",
    hp_smooth_mode="gaussian",
    hp_smooth_params=None,
    margin=1.0,
    n_angles=64,
    border_mode=cv2.BORDER_REFLECT_101,
    border_value=0.0,
    debug=False
):
    """Track z across a video.

    mode : "l1" | "l2" | "ncc" | "cosine" | "chi2_sym" | "chi2_pearson" | "feature"
        Matching mode. If mode == "feature", profiles are transformed first (see below),
        then matched using `match_mode`.

    match_mode : "l1" | "l2" | "ncc" | "cosine" | "chi2_sym" | "chi2_pearson"
        Matching metric used only when mode == "feature". Same options as `mode`
        (excluding "feature").

    Feature parameters
    ------------------
    feature : "raw" | "d1" | "d2" | "highpass"
        Feature transform applied to both LUT and frame profiles when mode == "feature".
        "raw" is for applying smoothin filters

    smooth_mode : "none" | "ma" | "gaussian" | None
        Optional pre-smoothing before the feature transform.
        - "none"/None disables smoothing.

    smooth_params : dict | None
        Parameters for `smooth_mode`:
        - smooth_mode == "ma": {"win": odd_int}
        - smooth_mode == "gaussian": {"sigma": float, "radius": int (optional)}
          sigma is in bins/samples; if radius is omitted, radius = ceil(3*sigma).
        None is treated as {}.

    deriv_wrt : "index" | "r"
        Only used for feature == "d1" or "d2".

        - "index": assume the radius bins are uniformly spaced; take derivatives per bin step.
        - "r": use the actual radius array `r` to handle non-uniform bin spacing; take derivatives
        with respect to radius.

    hp_smooth_mode : "none" | "ma" | "gaussian" | None
        Baseline smoother used only for feature == "highpass" (same options as smooth_mode).

    hp_smooth_params : dict | None
        Parameters for `hp_smooth_mode` (same format/keys as smooth_params). None -> {}.
    """


    mode = str(mode).lower()
    use_feature = (mode == "feature")
    matcher_mode = str(match_mode).lower() if use_feature else mode

    # Precompute transformed LUT once for feature mode
    if use_feature:
        lut_profiles_use = transform_profile(
            lut_profiles,
            feature=feature,
            smooth_mode=smooth_mode,
            smooth_params=smooth_params,
            deriv_wrt=deriv_wrt,
            r=r,
            hp_smooth_mode=hp_smooth_mode,
            hp_smooth_params=hp_smooth_params,
        )
    else:
        lut_profiles_use = lut_profiles

    cap = cv2.VideoCapture(track_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {track_video_path!r}")

    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    z_discrete = np.empty(n_frames, dtype=np.float32)
    z_refined  = np.empty(n_frames, dtype=np.float32)

    debug_out = None
    if debug:
        debug_out = {
            "z_um": np.asarray(z_um),
            "mode": mode,
            "match_mode": matcher_mode,
            "feature": feature if use_feature else None,
            "smooth_mode": smooth_mode if use_feature else None,
            "smooth_params": smooth_params if use_feature else None,
            "deriv_wrt": deriv_wrt if use_feature else None,
            "hp_smooth_mode": hp_smooth_mode if use_feature else None,
            "hp_smooth_params": hp_smooth_params if use_feature else None,
            "per_frame": [],
        }

    for k in range(n_frames):
        ret, frame = cap.read()
        if not ret or frame is None:
            z_discrete[k] = np.nan
            z_refined[k]  = np.nan
            if debug:
                debug_out["per_frame"].append({
                    "k": k,
                    "ok": False,
                    "reason": "read_failed",
                })
            continue

        img = frame[:, :, 0] if frame.ndim == 3 else frame
        img = np.asarray(img, dtype=np.float32)

        t0 = time.perf_counter()
        frame_profile = radial_profile(
            img,
            r=r,
            margin=float(margin),
            n_angles=int(n_angles),
            border_mode=border_mode,
            border_value=float(border_value),
        )

        if use_feature:
            frame_profile = transform_profile(
                frame_profile,
                feature=feature,
                smooth_mode=smooth_mode,
                smooth_params=smooth_params,
                deriv_wrt=deriv_wrt,
                r=r,
                hp_smooth_mode=hp_smooth_mode,
                hp_smooth_params=hp_smooth_params,
            )

        if debug:
            
            z_hat, i0, delta, vals, conf, flags = match_and_refine(
                lut_profiles_use,
                frame_profile,
                z_um,
                window=int(window),
                mode=matcher_mode,
                refine=True,
                return_confidence=True,
                return_flags=True,
            )
        else:
            z_hat, i0, delta, vals = match_and_refine(
                lut_profiles_use,
                frame_profile,
                z_um,
                window=int(window),
                mode=matcher_mode,
                refine=True,
                return_confidence=False,
                return_flags=False,
            )
        time_taken_s = time.perf_counter() - t0
        z_refined[k]  = np.float32(z_hat)
        z_discrete[k] = np.float32(np.asarray(z_um)[i0])

        if debug:
            debug_out["per_frame"].append({
                "k": k,
                "ok": True,
                "i0": int(i0),
                "z_hat": float(z_hat),
                "delta": float(delta),
                "vals": np.asarray(vals),
                "conf": conf,
                "flags": flags,
            })

    cap.release()

    if debug:
        return z_refined, z_discrete, n_frames, debug_out, time_taken_s
    return z_refined, z_discrete, n_frames, time_taken_s