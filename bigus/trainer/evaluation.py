"""Final evaluation: render every slice, save triptychs, write CSV, assemble video.

Runs at end-of-training and during ``--mode eval``. Triptychs go to
``frames/``, per-slice metrics to ``per_slice_metrics.csv``, aggregates
plus pooled BFS to ``summary.txt``, and an MP4 to ``final_rendering.mp4``.
"""

import os
import csv
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from trainer.metrics import (
    compute_psnr, compute_ssim,
    _extract_scr_pairs, _scr_to_bfs,
)


def _to_numpy_2d(tensor):
    """Convert a (1, H, W) or (H, W) tensor to a 2D numpy array in [0,1]."""
    if tensor.dim() == 3:
        tensor = tensor.squeeze(0)
    return tensor.detach().cpu().clamp(0.0, 1.0).numpy()


def _compute_slice_metrics(rendered, gt, mask=None):
    """Compute PSNR and SSIM for a single slice, plus per-patch SCR arrays
    (the SCR arrays are pooled across slices by the caller for one BFS)."""
    with torch.no_grad():
        psnr_val = compute_psnr(rendered, gt, mask=mask).item()
        ssim_val = compute_ssim(rendered, gt).item()
    scr_r, scr_g = _extract_scr_pairs(rendered, gt)
    return psnr_val, ssim_val, scr_r, scr_g


def _make_triptych(gt_np, rendered_np, diff_np, fid, psnr_val, ssim_val,
                   split_label, dpi=120):
    """Create a GT | Rendered | Difference figure and return it.

    Args:
        gt_np, rendered_np, diff_np: 2D numpy arrays in [0,1]
        fid: frame/slice ID
        psnr_val, ssim_val: metric values
        split_label: 'train' or 'eval'
        dpi: figure resolution

    Returns:
        matplotlib Figure object (caller must close it)
    """
    fig = plt.figure(figsize=(15, 5), dpi=dpi)
    gs = GridSpec(1, 3, figure=fig, wspace=0.05)

    titles = [
        'Ground Truth',
        f'Rendered  (PSNR={psnr_val:.2f} dB)',
        f'|Difference|  (SSIM={ssim_val:.4f})',
    ]
    images = [gt_np, rendered_np, diff_np]
    cmaps  = ['gray', 'gray', 'hot']

    for idx, (img, title, cmap) in enumerate(zip(images, titles, cmaps)):
        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.axis('off')

    fig.suptitle(
        f'Slice {fid:04d}  [{split_label}]    '
        f'PSNR={psnr_val:.2f} dB   SSIM={ssim_val:.4f}',
        fontsize=13, fontweight='bold', y=0.98,
    )
    # tight_layout is incompatible with GridSpec + suptitle and emits a
    # spurious UserWarning; use explicit subplots_adjust instead.
    fig.subplots_adjust(top=0.92, wspace=0.05, left=0.0, right=1.0, bottom=0.02)
    return fig


def _render_and_save_slice(renderer, slc, split_label, mask, frames_dir, dpi):
    """Render one slice, compute its PSNR/SSIM and per-patch SCR, save its
    triptych PNG. The SCR arrays are returned for downstream pooling."""
    with torch.no_grad():
        rendered = torch.clamp(renderer.render(slc), 0.0, 1.0)
    gt = torch.clamp(slc.image_cuda, 0.0, 1.0)

    psnr_val, ssim_val, scr_r, scr_g = _compute_slice_metrics(
        rendered, gt, mask=mask)

    gt_np = _to_numpy_2d(gt)
    rendered_np = _to_numpy_2d(rendered)
    diff_np = np.abs(gt_np - rendered_np)

    fig = _make_triptych(gt_np, rendered_np, diff_np, slc.fid, psnr_val,
                         ssim_val, split_label, dpi=dpi)
    fname = f"{slc.fid:04d}_psnr{psnr_val:.2f}_ssim{ssim_val:.4f}.png"
    fpath = os.path.join(frames_dir, fname)
    fig.savefig(fpath, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)

    return fpath, {
        'fid':   slc.fid,
        'split': split_label,
        'psnr':  round(psnr_val, 4),
        'ssim':  round(ssim_val, 6),
    }, scr_r, scr_g


def run_final_evaluation(renderer, slices, eval_slices, mask, output_dir,
                         fps=5, dpi=120, val_sets=None):
    """Execute the full post-training evaluation and video generation.

    Args:
        renderer:    Renderer (already holds trained model state)
        slices:      list[Slice] — training slices
        eval_slices: list[Slice] — evaluation (holdout) slices
        mask:        (H, W) bool tensor or None
        output_dir:  experiment output directory
        fps:         frames-per-second for the output video
        dpi:         figure DPI for saved frames
        val_sets:    dict {name: list[Slice]} — external validation sets (or None)
    """
    print(f"\n{'='*80}")
    print("FINAL EVALUATION — Rendering all slices with the trained model")
    print(f"{'='*80}\n")

    # ── 1. Merge train + eval, tag each, sort by fid ──
    tagged = []
    for s in slices:
        tagged.append((s, 'train'))
    for s in eval_slices:
        tagged.append((s, 'eval'))
    tagged.sort(key=lambda x: x[0].fid)

    total = len(tagged)
    print(f"  Total slices: {total}  (train={len(slices)}, eval={len(eval_slices)})")

    # ── 2. Create output directory ──
    final_dir = os.path.join(output_dir, 'final_evaluation')
    frames_dir = os.path.join(final_dir, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    # ── 3. Render every slice and collect metrics ──
    metrics_rows = []     # list of dicts for CSV
    frame_paths  = []     # ordered list of frame file-paths for video
    # BFS pool — per-patch SCR over all rendered slices.
    scr_r_pool, scr_g_pool = [], []

    for idx, (slc, split_label) in enumerate(tagged):
        fpath, row, scr_r, scr_g = _render_and_save_slice(
            renderer, slc, split_label, mask, frames_dir, dpi)
        frame_paths.append(fpath)
        metrics_rows.append(row)
        if len(scr_r) > 0:
            scr_r_pool.extend(scr_r.tolist())
            scr_g_pool.extend(scr_g.tolist())

        if (idx + 1) % 25 == 0 or (idx + 1) == total:
            print(f"  [{idx+1}/{total}]  slice {slc.fid:04d}  "
                  f"PSNR={row['psnr']:.2f}  SSIM={row['ssim']:.4f}  "
                  f"({split_label})")

    # ── 4. Write per-slice CSV ──
    csv_path = os.path.join(final_dir, 'per_slice_metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['fid', 'split', 'psnr', 'ssim'])
        writer.writeheader()
        writer.writerows(metrics_rows)

    # ── 5. Aggregate metrics ──
    def _split_vals(key, split=None):
        return [r[key] for r in metrics_rows
                if split is None or r['split'] == split]

    all_psnr, all_ssim    = _split_vals('psnr'), _split_vals('ssim')
    train_psnr, train_ssim = _split_vals('psnr', 'train'), _split_vals('ssim', 'train')
    eval_psnr, eval_ssim   = _split_vals('psnr', 'eval'),  _split_vals('ssim', 'eval')

    # BFS — one number, pooled per-patch SCR across all rendered slices.
    bfs = _scr_to_bfs(np.asarray(scr_r_pool, dtype=np.float64),
                      np.asarray(scr_g_pool, dtype=np.float64))

    summary_path = os.path.join(final_dir, 'summary.txt')
    with open(summary_path, 'w') as f:
        _line = _make_line_writer(f)

        _line(f"\n{'='*60}")
        _line("FINAL EVALUATION SUMMARY")
        _line(f"{'='*60}")
        _line(f"  Total slices evaluated: {total}")
        _line(f"  Frames saved to:  {frames_dir}")
        _line(f"  CSV metrics:      {csv_path}")
        _line(f"")
        _line(f"  ── Overall ──")
        _line_psnr_ssim(_line, all_psnr, all_ssim)
        if train_psnr:
            _line(f"")
            _line(f"  ── Train ({len(train_psnr)} slices) ──")
            _line_psnr_ssim(_line, train_psnr, train_ssim)
        if eval_psnr:
            _line(f"")
            _line(f"  ── Eval ({len(eval_psnr)} slices) ──")
            _line_psnr_ssim(_line, eval_psnr, eval_ssim)
        _line(f"")
        _line(f"  BFS  {bfs:.4f}")
        _line(f"{'='*60}\n")

    # ── 5b. External validation sets ──
    val_results = {}
    if val_sets:
        for val_name, val_slices in val_sets.items():
            print(f"\n  Evaluating external validation set: {val_name} ({len(val_slices)} slices)")
            val_metrics = []
            val_frames_dir = os.path.join(final_dir, f'frames_val_{val_name}')
            os.makedirs(val_frames_dir, exist_ok=True)

            val_scr_r, val_scr_g = [], []
            for vi, vs in enumerate(val_slices):
                _, row, vscr_r, vscr_g = _render_and_save_slice(
                    renderer, vs, f'val:{val_name}', mask, val_frames_dir, dpi)
                val_metrics.append(row)
                if len(vscr_r) > 0:
                    val_scr_r.extend(vscr_r.tolist())
                    val_scr_g.extend(vscr_g.tolist())

                if (vi + 1) % 25 == 0 or (vi + 1) == len(val_slices):
                    print(f"    [{vi+1}/{len(val_slices)}]  slice {vs.fid:04d}  "
                          f"PSNR={row['psnr']:.2f}  SSIM={row['ssim']:.4f}")

            # Write per-val-set CSV
            val_csv = os.path.join(final_dir, f'per_slice_metrics_val_{val_name}.csv')
            with open(val_csv, 'w', newline='') as fv:
                writer = csv.DictWriter(fv, fieldnames=['fid', 'split', 'psnr', 'ssim'])
                writer.writeheader()
                writer.writerows(val_metrics)

            vp      = [r['psnr'] for r in val_metrics]
            vs_ssim = [r['ssim'] for r in val_metrics]
            val_bfs = _scr_to_bfs(np.asarray(val_scr_r, dtype=np.float64),
                                  np.asarray(val_scr_g, dtype=np.float64))
            val_results[val_name] = {'psnr': vp, 'ssim': vs_ssim, 'bfs': val_bfs}

            # Append to summary
            with open(summary_path, 'a') as f:
                _line = _make_line_writer(f)
                _line(f"  ── Val: {val_name} ({len(vp)} slices) ──")
                _line_psnr_ssim(_line, vp, vs_ssim)
                _line(f"     BFS  {val_bfs:.4f}")
                _line(f"{'='*60}\n")

    # ── 6. Assemble video ──
    video_path = os.path.join(final_dir, 'final_rendering.mp4')
    _create_video(frame_paths, video_path, fps=fps)

    print(f"  Final evaluation complete.  Output dir: {final_dir}")

    return {
        'metrics': metrics_rows,
        'video_path': video_path,
        'frames_dir': frames_dir,
        'summary_path': summary_path,
        'csv_path': csv_path,
        'mean_psnr': float(np.mean(all_psnr)),
        'mean_ssim': float(np.mean(all_ssim)),
        'bfs':       bfs,
    }


# ---------------------------------------------------------------------------
#  Small writer helpers used by the summary block
# ---------------------------------------------------------------------------

def _make_line_writer(file_handle):
    """Return a closure that writes the same line to file_handle and stdout."""
    def _line(msg):
        file_handle.write(msg + '\n')
        print(msg)
    return _line


def _line_psnr_ssim(line_fn, psnrs, ssims):
    """Emit a 2-line PSNR/SSIM block (mean, min, max) using `line_fn`."""
    line_fn(f"     PSNR  mean={np.mean(psnrs):.2f}  "
            f"min={np.min(psnrs):.2f}  max={np.max(psnrs):.2f}")
    line_fn(f"     SSIM  mean={np.mean(ssims):.4f}  "
            f"min={np.min(ssims):.4f}  max={np.max(ssims):.4f}")


# ---------------------------------------------------------------------------
#  Video assembly — try imageio, fall back to matplotlib animation
# ---------------------------------------------------------------------------

def _create_video(frame_paths, video_path, fps=5):
    """Assemble ordered frame PNGs into an MP4 video.

    Tries three backends in order:
      1. imageio[ffmpeg]   — fastest, best compression
      2. cv2 (OpenCV)      — good fallback
      3. matplotlib.animation.ArtistAnimation — always available
    """
    if not frame_paths:
        print("  [video] No frames to assemble — skipping.")
        return

    # ── Attempt 1: imageio ──
    try:
        import imageio.v2 as iio

        # macro_block_size=2: smallest value satisfying libx264 + yuv420p
        # (which require even dimensions) while avoiding imageio's default
        # 16-pixel pad. Don't lower to 1 (libx264 rejects odd dimensions).
        writer = iio.get_writer(video_path, fps=fps, codec='libx264',
                                quality=8, pixelformat='yuv420p',
                                macro_block_size=2)
        for fp in frame_paths:
            frame = iio.imread(fp)
            writer.append_data(frame)
        writer.close()
        print(f"  [video] Saved via imageio → {video_path}")
        return
    except Exception:
        pass

    # ── Attempt 2: OpenCV ──
    try:
        import cv2

        sample = cv2.imread(frame_paths[0])
        h, w = sample.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
        for fp in frame_paths:
            img = cv2.imread(fp)
            out.write(img)
        out.release()
        print(f"  [video] Saved via OpenCV → {video_path}")
        return
    except Exception:
        pass

    # ── Attempt 3: matplotlib (always available) ──
    try:
        from matplotlib.animation import FuncAnimation
        from PIL import Image

        frames = [np.array(Image.open(fp)) for fp in frame_paths]
        fig, ax = plt.subplots(figsize=(frames[0].shape[1] / 100,
                                        frames[0].shape[0] / 100), dpi=100)
        ax.axis('off')
        im = ax.imshow(frames[0])

        def update(i):
            im.set_data(frames[i])
            return [im]

        ani = FuncAnimation(fig, update, frames=len(frames), blit=True)
        ani.save(video_path, writer='pillow', fps=fps)
        plt.close(fig)
        print(f"  [video] Saved via matplotlib/Pillow → {video_path}")
        return
    except Exception as e:
        # Last-resort: save as animated GIF using PIL
        try:
            from PIL import Image as PILImage
            gif_path = video_path.replace('.mp4', '.gif')
            imgs = [PILImage.open(fp) for fp in frame_paths]
            duration_ms = int(1000 / fps)
            imgs[0].save(gif_path, save_all=True, append_images=imgs[1:],
                         duration=duration_ms, loop=0)
            print(f"  [video] MP4 unavailable; saved GIF → {gif_path}")
            return
        except Exception as e2:
            print(f"  [video] WARNING: Could not create video. "
                  f"Frames are available in the frames/ directory.  "
                  f"Error: {e2}")
