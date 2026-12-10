"""BIGUS configuration surface.

All runtime knobs live as attributes on :class:`GeneralParams`. They are
exposed on the CLI by :class:`ParamGroup`, which reflects the attribute
name and type into an ``argparse`` flag. To reproduce a specific
experiment you can either edit the defaults below or pass the
corresponding ``--<flag>`` on the command line.

Boolean flags use ``argparse.BooleanOptionalAction``: a default-True flag
``foo`` is turned off with ``--no-foo``; a default-False flag is turned on
with ``--foo``. Tuple flags take a comma-separated value, e.g.
``--scale_sx_limits 8.0,32.0``.
"""

from argparse import ArgumentParser, BooleanOptionalAction


def _parse_float_tuple(text):
    """Parse a comma-separated CLI string into a tuple of floats.

    Used so tuple-valued knobs (e.g. per-axis scale limits) remain
    overridable from the command line: ``--scale_sx_limits 8.0,32.0``.
    """
    return tuple(float(x) for x in text.split(","))


class GroupParams:
    """Plain attribute holder populated by :meth:`ParamGroup.extract`."""
    pass


class ParamGroup:
    """Reflect a subclass's attributes into an ``argparse`` group.

    For each public attribute on the subclass, register a CLI flag with
    the same name, using the attribute value as the default and the
    value's type as the parser ``type``:

    * Booleans use :class:`argparse.BooleanOptionalAction`, so they get
      both ``--flag`` and ``--no-flag`` variants automatically.
    * Tuples are parsed from a comma-separated string (see
      :func:`_parse_float_tuple`).
    * Everything else is parsed with its own type.
    """

    def __init__(self, parser: ArgumentParser, name: str):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            t = type(value)
            if t == bool:
                group.add_argument(
                    "--" + key, default=value, action=BooleanOptionalAction
                )
            elif t == tuple:
                group.add_argument(
                    "--" + key, default=value, type=_parse_float_tuple
                )
            else:
                group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        """Copy CLI-parsed values into a fresh :class:`GroupParams`."""
        group = GroupParams()
        for arg_name, arg_value in vars(args).items():
            if arg_name in vars(self):
                setattr(group, arg_name, arg_value)
        return group


class GeneralParams(ParamGroup):
    """All BIGUS runtime knobs.

    Defaults reproduce the canonical configuration used in the paper.
    Override any value by editing this file (recommended for replicating
    paper tables) or by passing the corresponding CLI flag.
    """

    def __init__(self, parser):

        # ──────────────────────────── Run control ────────────────────────────

        self.seed = 13

        # Required at runtime via --data_dir <path>. The directory must
        # contain images/ (the slice .png/.jpg/.jpeg files); poses.txt is
        # required if isPosed=True, mask.png if isCurvilinear=True.
        self.data_dir = ""
        self.output_dir = "./output"

        # Subdirectory under output_dir for this run. Empty = auto, named
        # "<data_name>_<timestamp>". Set explicitly to reuse a name.
        self.run_name = ""

        self.isCurvilinear = True   # Apply fan mask from data_dir/mask.png
        self.isPosed = True          # Use poses from data_dir/poses.txt

        self.mode = "train"          # train / eval
        self.eval = False            # Evaluate after each epoch (or use val_dirs)

        # Comma-separated external validation directories. When non-empty,
        # all available slices are used for training (no holdout split) and
        # val PSNR/SSIM/BFS are reported per external set.
        # Each directory must contain images/ and poses.txt.
        self.val_dirs = ""

        # Resume training from a previous checkpoint.
        self.load_checkpoint = False
        self.checkpoint_path = ""    # Path to a model_epoch_NNN.pth

        # For --mode eval: load this checkpoint and run evaluation only.
        self.eval_model_path = ""

        # ────────────────────────── Initialization ──────────────────────────

        self.init_pcd_size = 2 ** 21    # Total Gaussians across all init frames
        self.perframe_points = 2 ** 13  # Points sampled per frame
        self.init_pcd_frames = 207      # Number of frames used for initialization

        self.SavePCDPly = True          # Save the seed cloud to init_pcd.ply
        self.usePrevPCD = False         # Reuse a previously saved init_pcd.ply

        # Slice selection mode:
        #   'all'         — Use all available slices
        #   'every_other' — Use every other slice (50% density)
        #   'jitter'      — every_other + random rotation noise on each pose
        self.slice_mode = "all"
        self.pose_jitter_deg = 5.0      # Max jitter angle in degrees (jitter mode only)

        # Train/eval split. "random": original 80/20 random split.
        # "even": train on n_train_views evenly spaced slices (in file order),
        # evaluate on all the others (sparse-view study).
        self.split = "random"
        self.n_train_views = 0
        # Gradient steps per epoch. 0 = one pass over the training slices
        # (original). >0 = cycle the shuffled training slices until this many
        # steps, so runs with different slice counts get the same number of
        # updates and the same epoch-based LR / densification schedule.
        self.steps_per_epoch = 0

        # Cross-slice deduplication: removes redundant points from
        # overlapping slices while preserving intra-slice density.
        self.cross_slice_dedup = True
        self.dedup_min_distance = 0.2

        # Adaptive scale initialization via k-nearest-neighbour distances.
        self.adaptive_scale_init = False
        self.scale_nn_k = 21
        self.scale_nn_multiplier = 4.0

        # Per-axis scale clamps in real (not log) space — used only when
        # adaptive_scale_init is True. Override from the CLI with a
        # comma-separated pair, e.g. --scale_sx_limits 8.0,32.0
        self.scale_sx_limits = (8.0, 32.0)
        self.scale_sy_limits = (8.0, 32.0)
        self.scale_sz_limits = (8.0, 32.0)

        # Fallback uniform scales when adaptive_scale_init is False.
        self.init_sx, self.init_sy, self.init_sz = 8.0, 8.0, 8.0

        # ────────────────────── Elevation Beam Integration ──────────────────
        # Beam profile w(z) = exp(-z² / 2σ_E²), integrated analytically via
        # Schur-complement marginalization (paper §2.2).
        self.elevation_sigma = 0.5      # mm — elevation beam half-width at 1/e

        # BIG-R culling thresholds (Phase 1)
        self.kappa_min = 1e-4           # Drop Gaussians with κ₀ below this
        self.chi2_2d_thresh = 5.991     # χ²₂ @ 95% for 2D bbox half-extent
        self.min_contribution = 1e-10   # Phase 2 per-pixel splatting cutoff

        # ─────────────────────────── Optimization ───────────────────────────

        self.epochs = 250

        # Checkpoint cadence. Saves every Nth epoch plus the final epoch;
        # set to 1 to save every epoch.
        self.checkpoint_save_every = 25

        # Per-parameter Adam learning rates.
        self.xyz_lr = 0.01
        self.scale_lr = 0.01
        self.quaternion_lr = 0.01
        self.reflectivity_lr = 0.01

        # Initial reflectivity scale: r_init = this × pixel_intensity.
        self.reflectivity_init_scale = 0.01

        # Hard clamp on signed reflectivity after every optimizer step.
        # Setting min = 0 forces positive-only (no destructive interference).
        self.reflectivity_clamp_min = -10.0
        self.reflectivity_clamp_max =  10.0

        # γ (c_scale) is fixed, not learned: γ = -ln(1 - mean_GT), computed
        # at training start from masked GT intensity (paper §2.2).
        # This fallback is used only if mean_GT can't be computed.
        self.c_scale_fallback = 0.132

        # Per-group exponential LR decay:
        #     lr(epoch) = lr_final + (lr_init - lr_final) × exp(-epoch / τ)
        self.lr_decay_enabled = True
        self.lr_decay_tau = 80
        self.lr_decay_final_factor = 0.01   # lr_final = lr_init × this

        # Save GT-vs-render comparison PNGs during training.
        self.save_renders = False
        self.render_save_interval = 1   # Save every Nth slice when save_renders is on

        # ──────────────────────────── Loss weights ──────────────────────────
        # Total loss = L1 + λ_dssim × DSSIM + λ_freq × Freq

        self.lambda_dssim = 0.2

        self.lambda_freq = 0.2          # 0.0 disables frequency loss

        # Frequency loss type:
        #   'ffl'      — Focal Frequency Loss (Jiang et al., ICCV 2021)
        #   'spectral' — Log-magnitude L1 in centered FFT space
        self.freq_loss_type = "ffl"

        self.freq_alpha = 1.5           # FFL focal exponent
        self.freq_use_phase = True      # Include phase term in FFL

        # ──────────────────── Error-Attributed Densification ────────────────
        # EA-D selects primitives by error attribution
        #     E_i = Σ_p |∂L/∂S(p)| · Φ_i(p) / n_observations    (paper Eq. 14)
        # and routes by scale percentile into clone (small) or split (large);
        # an age-gated |r| floor prunes inactive primitives in parallel.

        self.enable_densification = True

        # Schedule (epochs are 1-indexed)
        self.densify_from_epoch = 15            # Start after initial settling
        self.densify_until_epoch = 90           # Last clone/split epoch
        self.prune_until_epoch = 130            # Last prune epoch (extends past split)
        self.densification_epoch_interval = 10  # Every N epochs

        # Depth-aware diagnostic weighting — modulates only the
        # gradient-magnitude diagnostic signal, NOT the EA selection signal.
        self.depth_aware_densification = True
        self.depth_decay_factor = 2.0

        # Operation parameters
        self.clone_r_fraction = 0.1             # Companion r = α × r_parent
        self.densify_offset_factor = 0.5        # Offset = factor × max(scale)
        self.split_scale_reduction = 0.693      # log(2): children at half-scale

        # Selection thresholds (percentile-based, self-calibrating)
        self.densify_ea_percentile = 90         # Top 10% by EA → candidates
        self.split_scale_percentile = 75        # Of candidates, top 25% by scale → split

        # Population bounds
        self.max_gaussians = 3000000            # Hard ceiling (3M)
        self.min_gaussians = 100000             # Hard floor (100K)

        # Pruning
        self.prune_reflectivity_abs_floor = 0.01    # |r| floor for pruning
        self.prune_grace_cycles = 1                 # Newborn protection (cycles)

        super().__init__(parser, name="General Parameters")
