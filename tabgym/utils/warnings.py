import builtins
import contextlib


@contextlib.contextmanager
def silence_baselines_prints():
    # Drop only these lines; every other print goes through.
    noisy_markers = (
        # TabM using 1.6.1 pytabkit version
        "y_pred.flatten(0, 1).shape=",
        "Setting seed:",
        "Reducing num_emb_n_bins",
        # LightGBM
        "No further splits with positive gain, best gain",
        "Stopped training because there are no more leaves that meet the split",
        # torch TF32 API deprecation
        "UserWarning: Please use the new API settings to control TF32 behavior",
    )
    orig_print = builtins.print
    def _filtered_print(*args, **kwargs):
        s = " ".join(str(a) for a in args)
        if any(m in s for m in noisy_markers):
            return
        return orig_print(*args, **kwargs)

    builtins.print = _filtered_print
    try:
        yield
    finally:
        builtins.print = orig_print
