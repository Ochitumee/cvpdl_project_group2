"""Writes ``<run_dir>/training_log.txt`` at the end of each training run.

The log is a concise, human-readable record of the run's configuration,
initialization, per-epoch timing summary, and final metrics.
"""

from datetime import datetime
from pathlib import Path
from statistics import mean


def _fmt_secs(s: float) -> str:
    """Render a seconds value as ``'2.4 s'`` or ``'12 min 31.4 s'``."""
    if s < 60:
        return f"{s:.1f} s"
    m, s2 = divmod(s, 60)
    return f"{int(m)} min {s2:.1f} s"


def _loss_formula(cfg) -> str:
    """Compose ``'L1 + 0.2 · DSSIM + 0.2 · FFL'`` from cfg lambda weights."""
    parts = ["L1"]
    if cfg.lambda_dssim > 0:
        parts.append(f"{cfg.lambda_dssim} · DSSIM")
    if cfg.lambda_freq > 0:
        parts.append(f"{cfg.lambda_freq} · {cfg.freq_loss_type.upper()}")
    return " + ".join(parts)


def write_training_log(report: dict) -> str:
    """Format and write the training log for one run.

    Args:
        report: dict with the fields the log needs:
            ``cfg``                  GeneralParams.
            ``initial_num_gaussians`` int.
            ``final_num_gaussians``  int.
            ``final_train_psnr``     float or None.
            ``final_eval_psnr``      float or None.
            ``final_val_psnr``       dict[str, float] per external val set.
            ``use_external_val``     bool.
            ``val_sets``             dict[str, list[Slice]] (sizes only).
            ``epoch_wall_times``     list[(epoch_idx, cumulative_seconds)].

    Returns:
        Path to the written log file.
    """
    cfg = report['cfg']
    initial_n = report['initial_num_gaussians']
    final_n = report['final_num_gaussians']
    train_psnr = report['final_train_psnr']
    eval_psnr = report['final_eval_psnr']
    val_psnr = report['final_val_psnr']
    use_val = report['use_external_val']
    val_sets = report['val_sets']
    wall_times = report['epoch_wall_times']

    # Per-epoch wall-time stats, derived from the cumulative series.
    if wall_times:
        per_epoch = [wall_times[0][1]]
        for prev, cur in zip(wall_times, wall_times[1:]):
            per_epoch.append(cur[1] - prev[1])
        total_sec = wall_times[-1][1]
        epochs_completed = wall_times[-1][0]
        mean_sec = mean(per_epoch)
        min_sec, max_sec = min(per_epoch), max(per_epoch)
    else:
        total_sec = 0.0
        epochs_completed = 0
        mean_sec = min_sec = max_sec = 0.0

    train_str = f"{train_psnr:.2f} dB" if train_psnr is not None else "n/a"
    eval_str = (f"{eval_psnr:.2f} dB" if eval_psnr is not None
                else "n/a (no held-out slices)")

    slice_mode_str = cfg.slice_mode
    if cfg.slice_mode == 'jitter':
        slice_mode_str += f" (±{cfg.pose_jitter_deg}°)"

    run_dir = Path(cfg.output_dir)
    log_path = run_dir / "training_log.txt"

    L = []
    L.append("BIGUS training log")
    L.append("==================")
    L.append("")
    L.append(f"Run name        : {run_dir.name}")
    L.append(f"Generated       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"Total wall time : {_fmt_secs(total_sec)} over {epochs_completed} epochs")
    L.append("")

    L.append("Configuration")
    L.append("-------------")
    L.append(f"Data dir        : {cfg.data_dir}")
    L.append(f"Output dir      : {cfg.output_dir}")
    L.append(f"Seed            : {cfg.seed}")
    L.append(f"Epochs          : {cfg.epochs} requested, {epochs_completed} completed")
    L.append(f"Slice mode      : {slice_mode_str}")
    L.append(f"Loss            : {_loss_formula(cfg)}")
    L.append(f"Densification   : {'on (EA-D)' if cfg.enable_densification else 'off'}")
    L.append(f"Mask-aware      : {'yes' if cfg.isCurvilinear else 'no'}")
    L.append(f"Poses           : {'yes' if cfg.isPosed else 'no (identity fallback)'}")
    L.append("")

    L.append("Initial point cloud")
    L.append("-------------------")
    L.append(f"Gaussians       : {initial_n} initial → {final_n} final")
    L.append(f"Sampling        : harris"
             f" (cross-slice dedup: {'on' if cfg.cross_slice_dedup else 'off'})")
    if cfg.adaptive_scale_init:
        L.append(f"Scale init      : adaptive k-NN (k={cfg.scale_nn_k})")
    else:
        L.append(f"Scale init      : uniform ({cfg.init_sx}, {cfg.init_sy}, {cfg.init_sz})")
    L.append("")

    if epochs_completed > 0:
        L.append("Per-epoch wall time")
        L.append("-------------------")
        L.append(f"Mean            : {_fmt_secs(mean_sec)}")
        L.append(f"Min / Max       : {_fmt_secs(min_sec)} / {_fmt_secs(max_sec)}")
        L.append(f"Total           : {_fmt_secs(total_sec)}")
        L.append("")

    L.append("Final metrics")
    L.append("-------------")
    L.append(f"PSNR (train)    : {train_str}")
    L.append(f"PSNR (eval)     : {eval_str}")
    if use_val and val_psnr:
        L.append("")
        L.append("External validation sets:")
        for vn, vp in val_psnr.items():
            n = len(val_sets.get(vn, []))
            L.append(f"  {vn}: {vp:.2f} dB  ({n} slices)")
    L.append("")

    body = "\n".join(L)
    with open(log_path, 'w') as f:
        f.write(body)

    # Mirror to console.
    print()
    print(body)
    print(f"→ saved to {log_path}\n")

    return str(log_path)
