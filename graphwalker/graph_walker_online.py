# graph_walker_online.py
#
# Online variant of GraphWalker that consumes raw SensorLogger IMU and runs
# RoNIN inference in-process, 5-second-segment by 5-second-segment.
#
# Pipeline per tick:
#   1. Advance an IMU buffer high-water mark by `segment_duration` seconds.
#   2. Run the loaded RoNIN ResNet model on any newly-valid sliding windows.
#   3. Integrate velocity predictions into raw metres positions; convert to
#      floor-plan pixels (y-flip).
#   4. Apply the single global rotation locked in on segment 0 (computed
#      from the first ~1m of RoNIN output -> the start_pos -> direction_anchor
#      vector). Translate by start_pos_px: one rotation, applied to every
#      sample. Drift correction happens later, per-beam, inside the inner
#      loop via compute_beam_rotation.
#   5. Append the new slice to self.trajectory / self.pdr_times. From here,
#      the existing GraphWalker beam-search loop runs over it.

import json
import os
import sys
import time
import csv as _csv

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .graph_walker import (
    GraphWalker, VALID_TRANSITIONS,
    _STEP_LOG_FIELDS, _BEAM_LOG_FIELDS, _BEAM_GEN_LOG_FIELDS,
)

from . import paths  # noqa: E402

# RoNIN source modules (paths.RONIN_SOURCE_DIR) use flat imports between
# siblings, so we add that dir to sys.path before importing.
_RONIN_SRC = paths.RONIN_SOURCE_DIR
if _RONIN_SRC not in sys.path:
    sys.path.insert(0, _RONIN_SRC)

import torch  # noqa: E402
import quaternion  # noqa: E402
from scipy.interpolate import interp1d  # noqa: E402
try:
    from model_resnet1d import ResNet1D, BasicBlock1D, FCOutputModule  # noqa: E402
except ImportError as e:  # the RoNIN fork is a separate (GPL-3.0) download
    raise ImportError(
        f"RoNIN source not found at {paths.RONIN_SOURCE_DIR}. Run `python setup_ronin.py` "
        "from the GraphWalker repository (see README), or set GRAPHWALKER_RONIN to an "
        "existing ronin_for_sensorlogger checkout.") from e


_DEFAULT_RONIN_MODEL = paths.RONIN_CHECKPOINT
_IMU_SAMPLE_RATE_HZ = 200
_IMU_DT = 1.0 / _IMU_SAMPLE_RATE_HZ


def _build_resnet18(window_size):
    fc_config = {
        'fc_dim': 512,
        'in_dim': window_size // 32 + 1,
        'dropout': 0.5,
        'trans_planes': 128,
    }
    return ResNet1D(
        6, 2, BasicBlock1D, [2, 2, 2, 2],
        base_plane=64, output_block=FCOutputModule,
        kernel_size=3, **fc_config
    )


def _rotation_between(src_vec, dst_vec):
    """2x2 rotation matrix taking src_vec direction to dst_vec direction."""
    sn = float(np.linalg.norm(src_vec))
    dn = float(np.linalg.norm(dst_vec))
    if sn < 1e-9 or dn < 1e-9:
        return np.eye(2)
    s = src_vec / sn
    d = dst_vec / dn
    cos_t = float(np.dot(s, d))
    sin_t = float(s[0] * d[1] - s[1] * d[0])
    return np.array([[cos_t, -sin_t], [sin_t, cos_t]])


# Adopted operating point, used whenever walk() is not given score settings.
# Weights (carry, alignment, similarity): a long memory, half-life ~6.6 expansions.
ADOPTED_SCORE_WEIGHTS = (0.9, 0.05, 0.05)
# Drift correction: a per-hypothesis heading estimate, refreshed every interval
# ("live"), taken over the chord of the last 5 committed edges and clamped to +-30 deg.
# A score_variant passed explicitly replaces this whole dict; its unspecified keys
# take the base values set in walk().
ADOPTED_SCORE_VARIANT = {"rotation": "live", "rot_edges": 5, "rot_cap_deg": 30, "rot_cap_mode": "clamp"}


class GraphWalkerOnline(GraphWalker):
    """GraphWalker fed by raw IMU + in-process RoNIN, processed in 5s chunks.

    A single global rotation is locked in on segment 0 from
    (start_input -> direction_anchor) and reused for every subsequent chunk.

    The heading is measured from the caller's start POINT, while the trajectory
    is translated to sit on the resolved start NODE. Those are two different
    points whenever the start input is a pixel coordinate that does not land
    exactly on a node, and the distinction matters: measuring the heading from
    the node instead would let nearest-node snapping rotate the initial heading
    (7.6 deg on average over the batch set, up to 110 deg), which is equivalent
    to snapping the node without carrying the anchor along with it.

    Remaining heading drift is corrected per hypothesis (compute_beam_rotation).
    """

    def __init__(self, graph_json_path, raw_imu_dir, start_input,
                 direction_anchor_px,
                 resolution=0.03155116388,
                 ronin_model_path=None,
                 ronin_window_size=200,
                 ronin_step_size=10,
                 ronin_batch_size=1024,
                 ronin_segment_duration=5.0,
                 align_distance_m=1.0,
                 edge_metric_alpha=None,
                 device=None):
        # Skip the GraphWalker base __init__ because it auto-loads a finished
        # PDR CSV — we have raw IMU and produce PDR lazily instead.
        self.graph_json_path = graph_json_path
        self.raw_imu_dir = raw_imu_dir
        self.pdr_csv_path = raw_imu_dir  # used only for naming in results dir
        self.start_input = start_input
        self.direction_anchor_px = np.array(direction_anchor_px, dtype=float)

        self.resolution = float(resolution)
        # corridor-diagonal edge-length correction; None keeps the module default (off)
        if edge_metric_alpha is not None:
            self.edge_metric_alpha = float(edge_metric_alpha)
        self.ronin_model_path = ronin_model_path or _DEFAULT_RONIN_MODEL
        self.ronin_window_size = int(ronin_window_size)
        self.ronin_step_size = int(ronin_step_size)
        self.ronin_batch_size = int(ronin_batch_size)
        self.ronin_segment_duration = float(ronin_segment_duration)
        self.align_distance_m = float(align_distance_m)

        # Graph + walker state (mirrors GraphWalker)
        self.nodes = {}
        self.edges = {}
        self.edge_distances = {}
        self.trajectory = np.zeros((0, 2), dtype=float)
        self.pdr_times = np.zeros(0, dtype=float)
        self.node_path = []
        self.node_times = []
        self.segment_log = []
        self.hallway_neighbors = {}
        self.distance_cache = {}
        self.error_over_time_log = []

        # Distance caches — grown in lockstep with self.trajectory.
        self.pdr_step_distances = np.zeros(0, dtype=float)
        self.pdr_cumulative_distances = np.zeros(0, dtype=float)
        self._cum_dist_high_water = -1

        # RoNIN runtime state
        if device is None:
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self._device = device
        self._ronin_model = None
        self._imu_features = None   # (N, 6) globalised gyro+acce in world frame
        self._imu_ts = None         # (N,) seconds_elapsed
        self._next_frame_id = 0     # next sliding-window start to predict at
        self._pred_frame_ids = []   # list of frame_ids predicted so far
        self._pred_velocities = []  # list of (vx, vy) at each prediction
        self._raw_traj_m = None     # (M, 2) reconstructed RoNIN positions, metres
        self._traj_imu_high_water = -1  # last IMU idx appended to self.trajectory
        self._global_rotation_set = False
        self._global_R = np.eye(2)  # locked in on segment 0, reused for all later chunks
        self._start_pos_px = None   # resolved start NODE — translation anchor
        self._start_input_px = None  # caller's start POINT — heading reference

        # Init order matches the base class.
        self.load_graph()
        self._load_imu_buffer()
        self._load_ronin_model()
        self.start_node = self.resolve_start_node()
        self._start_pos_px = np.array(self.nodes[self.start_node]['pos'], dtype=float)
        # Where the caller said they were standing, before nearest-node snapping.
        # resolve_start_node accepts either a node id or an (x, y) pair; when it
        # is a node id the start point *is* the node, so the two coincide.
        if isinstance(self.start_input, str):
            self._start_input_px = self._start_pos_px.copy()
        else:
            self._start_input_px = np.array(self.start_input, dtype=float)

    # ------------------------------------------------------------------
    # IMU buffer + RoNIN model loading
    # ------------------------------------------------------------------
    def _load_imu_buffer(self):
        """Read SensorLogger CSVs, resample to 200 Hz, globalise IMU features."""
        acc = pd.read_csv(os.path.join(self.raw_imu_dir, "TotalAcceleration.csv"))
        gyr = pd.read_csv(os.path.join(self.raw_imu_dir, "Gyroscope.csv"))
        rv = pd.read_csv(os.path.join(self.raw_imu_dir, "Orientation.csv"))

        t0 = float(acc.seconds_elapsed.iloc[0])
        t1 = float(acc.seconds_elapsed.iloc[-1])
        ts = np.arange(t0, t1, _IMU_DT)

        acce = np.stack([
            np.interp(ts, acc.seconds_elapsed, acc.x),
            np.interp(ts, acc.seconds_elapsed, acc.y),
            np.interp(ts, acc.seconds_elapsed, acc.z),
        ], axis=1)
        gyro = np.stack([
            np.interp(ts, gyr.seconds_elapsed, gyr.x),
            np.interp(ts, gyr.seconds_elapsed, gyr.y),
            np.interp(ts, gyr.seconds_elapsed, gyr.z),
        ], axis=1)
        game_rv = np.stack([
            np.interp(ts, rv.seconds_elapsed, rv.qw),
            np.interp(ts, rv.seconds_elapsed, rv.qx),
            np.interp(ts, rv.seconds_elapsed, rv.qy),
            np.interp(ts, rv.seconds_elapsed, rv.qz),
        ], axis=1)

        # Rotate gyro and acce into the world frame using game_rv, as RoNIN's
        # RIDIGlobSpeedSequence.load does.
        q = quaternion.from_float_array(game_rv)
        nz = np.zeros((len(ts), 1))
        gyro_q = quaternion.from_float_array(np.concatenate([nz, gyro], axis=1))
        acce_q = quaternion.from_float_array(np.concatenate([nz, acce], axis=1))
        gyro_glob = quaternion.as_float_array(q * gyro_q * q.conj())[:, 1:]
        acce_glob = quaternion.as_float_array(q * acce_q * q.conj())[:, 1:]

        self._imu_features = np.concatenate([gyro_glob, acce_glob], axis=1).astype(np.float32)
        self._imu_ts = ts.astype(float)
        print(f"[GraphWalkerOnline] Loaded {len(ts)} IMU samples "
              f"({t0:.2f}s -> {t1:.2f}s, duration {t1 - t0:.2f}s)")

    def _load_ronin_model(self):
        if not os.path.isfile(self.ronin_model_path):
            raise FileNotFoundError(
                f"RoNIN checkpoint not found: {self.ronin_model_path}. "
                "Install it with `python setup_ronin.py --checkpoint <downloaded .pt>` (see README).")
        net = _build_resnet18(self.ronin_window_size)
        ckpt = torch.load(self.ronin_model_path, map_location=self._device, weights_only=True)
        net.load_state_dict(ckpt['model_state_dict'])
        net.eval().to(self._device)
        self._ronin_model = net
        print(f"[GraphWalkerOnline] RoNIN ResNet loaded on {self._device}")

    # ------------------------------------------------------------------
    # Online RoNIN inference + trajectory reconstruction
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _advance_predictions(self, target_imu_idx):
        """Run RoNIN forward on any sliding windows that just became valid."""
        max_frame = target_imu_idx + 1 - self.ronin_window_size
        if max_frame < self._next_frame_id:
            return
        new_frame_ids = list(range(self._next_frame_id, max_frame + 1, self.ronin_step_size))
        if not new_frame_ids:
            return

        feats = self._imu_features
        for batch_start in range(0, len(new_frame_ids), self.ronin_batch_size):
            batch_ids = new_frame_ids[batch_start:batch_start + self.ronin_batch_size]
            # Each input is (6, window_size); model expects (B, 6, W).
            batch = np.stack(
                [feats[f:f + self.ronin_window_size].T for f in batch_ids],
                axis=0,
            )
            x = torch.from_numpy(batch).to(self._device)
            pred = self._ronin_model(x).cpu().numpy()
            for fid, v in zip(batch_ids, pred):
                self._pred_frame_ids.append(fid)
                self._pred_velocities.append(v[:2])

        self._next_frame_id = new_frame_ids[-1] + self.ronin_step_size

    def _reconstruct_raw_positions(self, target_imu_idx):
        """Cumulative integration + interpolation -> positions at each IMU idx.

        Mirrors recon_traj_with_preds from RoNIN's ronin_resnet.py but
        operates on the current rolling prediction buffer.
        """
        if not self._pred_frame_ids:
            return None

        ind = np.asarray(self._pred_frame_ids, dtype=np.int64)
        preds = np.asarray(self._pred_velocities, dtype=float)
        ts = self._imu_ts

        # Average dt between predictions (matches recon_traj_with_preds).
        if len(ind) >= 2:
            dts = float(np.mean(ts[ind[1:]] - ts[ind[:-1]]))
        else:
            dts = self.ronin_step_size * _IMU_DT

        # Build a (n_preds + 2, 2) anchor table with sentinels at both ends so
        # interp1d can evaluate at any IMU timestamp inside [ts[0], ts[end]].
        pos = np.zeros((len(ind) + 2, 2), dtype=float)
        pos[0] = 0.0
        pos[1:-1] = np.cumsum(preds * dts, axis=0) + pos[0]
        pos[-1] = pos[-2]

        ts_ext = np.concatenate([
            [ts[0] - 1e-6],
            ts[ind],
            [ts[target_imu_idx] + 1e-6],
        ])
        # Clamp eval range to currently visible IMU samples.
        eval_idx = np.arange(0, target_imu_idx + 1)
        eval_ts = ts[eval_idx]
        # interp1d would error if eval_ts goes past ts_ext bounds; the
        # sentinels above guarantee inclusion.
        pos_full = interp1d(ts_ext, pos, axis=0,
                            bounds_error=False, fill_value=(pos[0], pos[-1]))(eval_ts)
        return pos_full

    # ------------------------------------------------------------------
    # Per-segment trajectory extension — single global rotation, locked in
    # on segment 0.
    # ------------------------------------------------------------------
    def _extend_trajectory_to_imu_idx(self, target_imu_idx):
        """Run RoNIN for newly-valid windows, apply the fixed global rotation,
        translate by the start anchor, and append the new slice.

        Only IMU samples backed by a *real* RoNIN prediction are committed.
        Samples past the most recent prediction's frame_id would otherwise be
        flat-extrapolated by interp1d; we leave them for a later tick to fill
        with real values. The trailing ~window_size samples therefore lag
        behind the visible IMU by ~1 s — the true online latency of a
        sliding-window model. The final tick (no more IMU coming) commits
        whatever flat tail remains.
        """
        target_imu_idx = int(min(target_imu_idx, len(self._imu_ts) - 1))
        self._advance_predictions(target_imu_idx)

        # Last IMU index backed by a real prediction. Predictions live at
        # frame_ids [0, step_size, 2*step_size, ...]; the most recent one's
        # frame_id is self._next_frame_id - self.ronin_step_size.
        last_valid_idx = self._next_frame_id - self.ronin_step_size
        is_final_tick = target_imu_idx >= len(self._imu_ts) - 1
        commit_upto = target_imu_idx if is_final_tick else last_valid_idx

        if commit_upto <= self._traj_imu_high_water:
            return  # no new prediction-backed samples yet (RoNIN warm-up)

        raw_pos_m = self._reconstruct_raw_positions(commit_upto)
        if raw_pos_m is None:
            return

        # Convert to pixel space with a y-flip (image y points down).
        # raw_pos_px[0] is always (0, 0) by construction in _reconstruct_raw_positions,
        # so a single global affine (R @ p + start_pos_px) places sample 0 exactly
        # at start_pos_px and every other sample at its globally-consistent location.
        raw_pos_px = np.stack([
            raw_pos_m[:, 0] / self.resolution,
            -raw_pos_m[:, 1] / self.resolution,
        ], axis=1)

        start_offset = self._traj_imu_high_water + 1
        if start_offset > commit_upto:
            return

        # On the first call, lock in the global rotation from the first ~1m
        # of RoNIN output. From then on, every chunk uses the same matrix.
        if not self._global_rotation_set:
            threshold_px = self.align_distance_m / self.resolution
            init_vec = None
            for i in range(1, len(raw_pos_px)):
                if np.linalg.norm(raw_pos_px[i]) >= threshold_px:
                    init_vec = raw_pos_px[i]
                    break
            if init_vec is None and len(raw_pos_px) >= 2:
                init_vec = raw_pos_px[-1]

            # Measure the intended heading from the caller's start POINT, not the
            # snapped node: snapping must move the start and its anchor together
            # or it rotates the heading.
            desired = self.direction_anchor_px - self._start_input_px
            if init_vec is None or np.linalg.norm(desired) < 1e-9:
                self._global_R = np.eye(2)
            else:
                self._global_R = _rotation_between(init_vec, desired)
            self._global_rotation_set = True

        chunk = raw_pos_px[start_offset:commit_upto + 1]
        rotated = (self._global_R @ chunk.T).T + self._start_pos_px

        new_times = self._imu_ts[start_offset:commit_upto + 1]
        self.trajectory = np.concatenate([self.trajectory, rotated], axis=0)
        self.pdr_times = np.concatenate([self.pdr_times, new_times], axis=0)

        # Grow the cum-dist arrays so _extend_pdr_cum_dist has room to write.
        new_len = len(self.trajectory)
        if len(self.pdr_step_distances) < new_len:
            grow = new_len - len(self.pdr_step_distances)
            self.pdr_step_distances = np.concatenate([self.pdr_step_distances, np.zeros(grow)])
            self.pdr_cumulative_distances = np.concatenate([self.pdr_cumulative_distances, np.zeros(grow)])

        self._traj_imu_high_water = commit_upto

    # ------------------------------------------------------------------
    # _extend_pdr_cum_dist override — base class clamps to len(self.trajectory)
    # which here grows over time; the base implementation works as-is because
    # it only walks samples it has already seen. Override only to seed the
    # high-water mark properly when self.trajectory starts empty.
    # ------------------------------------------------------------------
    def _extend_pdr_cum_dist(self, target_idx):
        n = len(self.trajectory)
        if n == 0:
            return
        target_idx = min(int(target_idx), n - 1)
        if self._cum_dist_high_water < 0:
            # First sample has no predecessor — cum dist stays zero.
            self._cum_dist_high_water = 0
        while self._cum_dist_high_water < target_idx:
            i = self._cum_dist_high_water + 1
            step = float(np.linalg.norm(self.trajectory[i] - self.trajectory[i - 1]))
            self.pdr_step_distances[i] = step
            self.pdr_cumulative_distances[i] = self.pdr_cumulative_distances[i - 1] + step
            self._cum_dist_high_water = i

    # ------------------------------------------------------------------
    # Main walk loop — same beam search as GraphWalker, but the outer loop
    # is driven by IMU time. Before each segment we extend self.trajectory
    # via RoNIN, then run the existing inner-loop beam search over the
    # newly available samples.
    # ------------------------------------------------------------------
    def _record_immediate(self, beams, start_idx, end_idx):
        """Append what the system reports once an interval is processed.

        The top hypothesis's node at the interval's start (it may have revised where the
        user was) followed by every node it has committed since. Concatenated over
        intervals this is the estimate as first reported, at most one interval late;
        the final node path is the same search revised in hindsight.
        """
        path, tidx, _, _ = max(beams, key=getattr(self, "_rank", lambda b: b[2]))
        times = self.pdr_times[np.asarray(tidx, dtype=int)]
        t0 = float(self.pdr_times[min(start_idx, len(self.pdr_times) - 1)])
        t1 = float(self.pdr_times[min(end_idx, len(self.pdr_times) - 1)])
        h = max(0, int(np.searchsorted(times, t0, side='right')) - 1)
        out = [(path[h], t0)] + [(n, float(t)) for n, t in zip(path[h + 1:], times[h + 1:])
                                 if t <= t1]
        for n, t in out:
            if self.immediate_path and self.immediate_path[-1]["node"] == n:
                continue
            self.immediate_path.append({"node": n, "timestamp": t})

    def walk(self,
             resolution=None,
             beam_width=50,
             segment_duration=None,
             hallway_radius_m=2.2,
             trajectory_lookback_m=12.6,
             use_full_trajectory=False,
             temperature=0.0,
             save_folder=paths.output_dir("online"),
             gt_csv_path=None,
             start_radius_m=0.0,
             max_start_nodes=None,
             start_penalty_per_m=0.0,
             score_weights=None,
             score_variant=None,
             diag=None,
             debug=False,
             long_edge_m=5.0,
             long_edge_slack=0.25,
             distance_accounting="elastic",
             plot=True):

        # Honour the constructor-provided resolution / segment duration unless
        # the caller explicitly overrides at walk() time.
        if resolution is None:
            resolution = self.resolution
        if segment_duration is None:
            segment_duration = self.ronin_segment_duration

        current_node = self.start_node
        base_graph = os.path.splitext(os.path.basename(self.graph_json_path))[0]
        base_traj = os.path.basename(os.path.normpath(self.raw_imu_dir))

        results_dir = os.path.join(save_folder, base_graph, base_traj)
        os.makedirs(results_dir, exist_ok=True)

        _step_f = _beam_f = _bgen_f = None
        _step_w = _beam_w = _bgen_w = None
        if debug:
            _step_f = open(os.path.join(results_dir, "walker_debug.csv"), "w", newline='')
            _step_w = _csv.DictWriter(_step_f, fieldnames=_STEP_LOG_FIELDS, extrasaction='ignore')
            _step_w.writeheader()
            _beam_f = open(os.path.join(results_dir, "beam_debug.csv"), "w", newline='')
            _beam_w = _csv.DictWriter(_beam_f, fieldnames=_BEAM_LOG_FIELDS, extrasaction='ignore')
            _beam_w.writeheader()
            _bgen_f = open(os.path.join(results_dir, "beam_generation_debug.csv"), "w", newline='')
            _bgen_w = _csv.DictWriter(_bgen_f, fieldnames=_BEAM_GEN_LOG_FIELDS, extrasaction='ignore')
            _bgen_w.writeheader()

        # (carry, alignment, similarity). None uses ADOPTED_SCORE_WEIGHTS.
        # Only the carry and the alignment:similarity ratio affect beam ranking;
        # scaling all three together leaves every comparison unchanged.
        w_carry, w_align, w_sim = score_weights or ADOPTED_SCORE_WEIGHTS
        # score_variant (alternatives used in ablations; {} = the base values below):
        #   rotation  "live" | "live_edges3" | "last" | "edges3" | "off"
        #                                         per-hypothesis drift-correction variant
        #   rot_edges  int (live only)            edges in the chord estimate
        #   rot_cap_deg None | float              largest rotation treated as drift
        #   rot_cap_mode "clamp" | "reject"       beyond the cap: clamp, or apply none
        #   align     "cos" | "clip0" | "unit"     cos, max(cos,0), (cos+1)/2
        #   sim_mode  "mixed" | "efficiency" | "direction"
        #   sim_short 1.0 | 0.0                   similarity when history is too short
        #   type_gate True | False                False allows every transition
        #   merge     "off" | "node" | "node_prev" | "node_rot" | "cell"
        #             state merging at pruning: keep the best hypothesis per state so
        #             the beam holds distinct interpretations instead of duplicates
        #   merge_cell_m   cell size in metres for merge="cell"
        #   rot_scope "beam" | "global"           per-hypothesis drift estimates, or one
        #                                         estimate from the top hypothesis for all
        #   score_norm "none" | "debias"          rank by s / (1 - w_c^n), n = moves scored,
        #                                         removing the EMA's start-up bias
        # plot (walk kwarg): False skips walker_plot.png
        # distance_accounting (walk kwarg) "elastic" | "strict": strict queues a deferred move
        #   only once the distance walked since its start node covers the whole edge
        sv = {"rot_scope": "beam", "score_norm": "none","rotation": "last", "align": "cos", "sim_mode": "mixed",
              "sim_short": 1.0, "type_gate": True, "rot_edges": None,
              "rot_cap_deg": None, "rot_cap_mode": "clamp", "rot_chord_m": None,
              "rot_chord_per_graph": False,
              "merge": "off", "merge_cell_m": 1.0, "merge_per_state": 1,
              "merge_backfill": False,
              **(ADOPTED_SCORE_VARIANT if score_variant is None else score_variant)}
        _merge_mode = sv["merge"]
        _merge_cell_m = float(sv["merge_cell_m"])
        _merge_per_state = int(sv["merge_per_state"])
        _merge_backfill = bool(sv["merge_backfill"])
        _ne = sv["rot_edges"] or (3 if sv["rotation"] in ("edges3", "live_edges3") else 1)
        _chord_m = sv["rot_chord_m"]          # metres; overrides the edge count when set
        self.chord_per_graph = bool(sv["rot_chord_per_graph"])
        self._chord_edges = None
        _cap = np.radians(sv["rot_cap_deg"]) if sv["rot_cap_deg"] else None

        if sv["score_norm"] == "debias":
            def _rank(b):
                return b[2] / (1.0 - w_carry ** max(len(b[0]) - 1, 1))
        else:
            def _rank(b):
                return b[2]
        self._rank = _rank

        def beam_rot(p_, ti_):
            if sv["rotation"] == "off":
                return 0.0
            r = self.compute_beam_rotation(p_, ti_, n_edges=_ne,
                                           chord_m=_chord_m, resolution=resolution)
            if _cap is not None and abs(r) > _cap:
                r = float(np.sign(r) * _cap) if sv["rot_cap_mode"] == "clamp" else 0.0
            return r

        hallway_radius_px = hallway_radius_m / resolution
        trajectory_lookback_px = trajectory_lookback_m / resolution
        step_num = 0

        print(f"[GraphWalkerOnline] Walking graph for: {base_graph} / {base_traj}")
        print(f"[GraphWalkerOnline] Starting node: {current_node}, beam width: {beam_width}")
        print(f"[GraphWalkerOnline] Resolution: {resolution} m/px")
        print(f"[GraphWalkerOnline] Hallway radius: {hallway_radius_m}m ({hallway_radius_px:.1f}px)")
        if use_full_trajectory:
            print(f"[GraphWalkerOnline] Trajectory comparison: FULL trajectory")
        else:
            print(f"[GraphWalkerOnline] Trajectory lookback: {trajectory_lookback_m}m ({trajectory_lookback_px:.1f}px)")
        print(f"[GraphWalkerOnline] RoNIN segment duration: {segment_duration}s")

        self.precompute_hallway_neighbors(hallway_radius_px)
        _long_edge_px = (float(long_edge_m) / resolution) if long_edge_m else float("inf")

        gt_times_arr = None
        gt_positions_arr = None
        gt_check_idx = 0
        if gt_csv_path is not None and os.path.isfile(gt_csv_path):
            gt_df = pd.read_csv(gt_csv_path)
            gt_times_arr = gt_df['time'].values
            gt_positions_arr = gt_df[['xAxis', 'yAxis']].values
            print(f"[INFO] Ground truth loaded: {len(gt_times_arr)} waypoints for error tracking")

        # Beam roots. With start_radius_m = 0 (the default) there is one beam, at
        # the node nearest the anchor. Above zero, every
        # node within the radius becomes a root, so an initial-pose error that
        # snapped to the wrong node can still be recovered -- the trajectory
        # itself is left anchored at the nominal pose, and the scorer compares
        # shape and direction rather than absolute position, so a root a few
        # metres away is not penalised merely for being offset.
        #
        # The radius is the parameter because it is a statement about pose
        # uncertainty in metres, which transfers across graph representations;
        # a root count would be a statement about this graph's node density.
        #
        # Set the radius to the expected error of the start position; with an
        # accurate start, a single root is enough.
        #
        # Density still has to be bounded, or a dense junction fills the beam
        # with roots and leaves no width for the search itself. Roots are taken
        # nearest-first outward and capped at half the beam width.
        if start_radius_m and start_radius_m > 0.0:
            root_cap = max(1, beam_width // 2) if max_start_nodes is None \
                else max_start_nodes
            roots = self.resolve_start_nodes(start_radius_m / resolution,
                                             max_nodes=root_cap)
            beams = [([nid], [0], -start_penalty_per_m * dist_px * resolution, 0.0)
                     for nid, dist_px in roots]
            capped = " (capped by beam_width/2)" if len(roots) >= root_cap else ""
            print(f"[INFO] Seeding {len(beams)} beam root(s) within "
                  f"{start_radius_m:.1f} m of the anchor{capped}: "
                  f"{[n for n, _ in roots]}")
        else:
            beams = [([current_node], [0], 0.0, 0.0)]
        pending_beams = []

        # Reset incremental state in case walk() is re-run.
        self.trajectory = np.zeros((0, 2), dtype=float)
        self.pdr_times = np.zeros(0, dtype=float)
        self.pdr_step_distances = np.zeros(0, dtype=float)
        self.pdr_cumulative_distances = np.zeros(0, dtype=float)
        self._cum_dist_high_water = -1
        self._next_frame_id = 0
        self._pred_frame_ids = []
        self._pred_velocities = []
        self._traj_imu_high_water = -1
        self._global_rotation_set = False
        self._global_R = np.eye(2)

        start_time = time.time()
        # Timing instrumentation. _dvg_s accumulates learned-odometry inference;
        # interval_times holds the wall time of each processed interval, so the
        # latency case can be made per interval rather than per trajectory.
        self._dvg_s = 0.0
        self.interval_times = []
        self.immediate_path = []

        total_imu_samples = len(self._imu_ts)
        next_imu_target_time = self._imu_ts[0] + segment_duration
        segment_start_idx = 0
        segment_num = 0

        while True:
            # ---------- Extend the trajectory via RoNIN for this segment ----------
            if next_imu_target_time > self._imu_ts[-1] + 1e-9:
                target_imu_idx = total_imu_samples - 1
            else:
                target_imu_idx = int(np.searchsorted(self._imu_ts, next_imu_target_time, side='right')) - 1
            target_imu_idx = max(0, min(target_imu_idx, total_imu_samples - 1))

            _seg_t0 = time.perf_counter()
            _dvg_t0 = time.perf_counter()
            self._extend_trajectory_to_imu_idx(target_imu_idx)
            self._dvg_s += time.perf_counter() - _dvg_t0

            if segment_start_idx >= len(self.trajectory) - 1:
                # Either RoNIN hasn't produced any new samples yet (the first
                # ~1s before the sliding window warms up) or we've consumed
                # all available data.
                if target_imu_idx >= total_imu_samples - 1:
                    break
                next_imu_target_time += segment_duration
                continue

            # ---------- Determine segment_end_idx in the freshly-extended trajectory ----------
            segment_start_time = self.pdr_times[segment_start_idx]
            segment_end_idx = segment_start_idx
            while (segment_end_idx < len(self.pdr_times) - 1 and
                   self.pdr_times[segment_end_idx] - segment_start_time < segment_duration):
                segment_end_idx += 1

            if segment_end_idx > 0:
                self._extend_pdr_cum_dist(segment_end_idx - 1)

            if segment_end_idx > segment_start_idx:
                accumulated_dist = (self.pdr_cumulative_distances[segment_end_idx - 1] -
                                    self.pdr_cumulative_distances[segment_start_idx])
            else:
                accumulated_dist = 0.0

            if accumulated_dist < 1e-6:
                segment_start_idx = segment_end_idx
                next_imu_target_time += segment_duration
                continue

            self.segment_log.append({
                "segment_num": segment_num,
                "start_idx": segment_start_idx,
                "end_idx": segment_end_idx,
                "accumulated_dist": round(accumulated_dist, 2),
                "duration": round(self.pdr_times[segment_end_idx - 1] - self.pdr_times[segment_start_idx], 2),
                "num_beams": len(beams),
                "num_pending": len(pending_beams),
            })

            # Refresh each hypothesis's drift correction from its own committed
            # path (on top of the single global rotation applied at segment 0).
            beams = [
                (path, time_indices, score, beam_rot(path, time_indices))
                for path, time_indices, score, _ in beams
            ]
            if sv["rotation"].startswith("live"):
                pending_beams = [
                    ((p_, ti_, sc_, beam_rot(p_, ti_)), nb, md, el)
                    for (p_, ti_, sc_, _), nb, md, el in pending_beams
                ]
            if sv["rot_scope"] == "global" and beams:
                # one drift estimate, from the top-ranked hypothesis, shared by the beam
                _g = max(beams, key=_rank)[3]
                beams = [(p_, ti_, sc_, _g) for p_, ti_, sc_, _ in beams]
                pending_beams = [((p_, ti_, sc_, _g), nb, md, el)
                                 for (p_, ti_, sc_, _), nb, md, el in pending_beams]

            queued_beams = []

            in_final_segment = segment_end_idx >= len(self.trajectory) - 20 and target_imu_idx >= total_imu_samples - 1
            final_stuck_beams = []
            final_stuck_paths = set()

            while True:
                new_beams = []
                diag_meta = []  # (alignment, similarity, parent score) per new beam, for diag
                queued_moves = set()
                remaining_pending = []
                step_records = []

                if segment_end_idx > segment_start_idx:
                    segment_dist = (self.pdr_cumulative_distances[segment_end_idx - 1] -
                                    self.pdr_cumulative_distances[segment_start_idx])
                else:
                    segment_dist = 0.0

                # ---- pending beams from previous iterations
                # Elastic distance accounting. A held move's deficit is reduced by the
                # hypothesis's available distance at every pass, measured from its last
                # node, so a hypothesis whose odometry falls short of the graph (RoNIN
                # under-measures walked distance by ~10%, and corridor-centreline paths
                # are longer than the lines people walk) completes the move early and
                # keeps pace. Strict accounting falls steadily behind (1.06 -> 3.38 m).
                # Edges longer than long_edge_m are bounded instead: they commit only
                # once (1 - long_edge_slack) of their length has been walked, so a long
                # edge cannot be taken whole after a few metres (a 19.5 m room-to-door
                # edge on the dense FF_p3 graph was taken after 3-5 m).
                for beam_info, neighbor, missing_dist, edge_len in pending_beams:
                    path, time_indices, score, rotation_angle = beam_info
                    last_idx = time_indices[-1]
                    last_node_in_path = path[-1]

                    end_idx = min(segment_end_idx - 1, len(self.trajectory) - 1)
                    if end_idx > last_idx:
                        remaining_pdr_dist = (self.pdr_cumulative_distances[end_idx] -
                                              self.pdr_cumulative_distances[last_idx])
                    else:
                        remaining_pdr_dist = 0.0

                    _long = edge_len > _long_edge_px
                    if distance_accounting == "strict":
                        _ready = remaining_pdr_dist >= edge_len
                    elif _long:
                        _ready = remaining_pdr_dist >= (1.0 - long_edge_slack) * edge_len
                    else:
                        _ready = missing_dist <= remaining_pdr_dist
                    if _ready:
                        move_key = (tuple(path), neighbor)
                        if move_key not in queued_moves:
                            queued_beams.append((beam_info, neighbor))
                            queued_moves.add(move_key)
                            if debug and _bgen_w:
                                _bgen_w.writerow({
                                    "segment": segment_num,
                                    "step": step_num,
                                    "origin": "pending",
                                    "status": "queued_from_pending",
                                    "parent_current_node": last_node_in_path,
                                    "neighbor": neighbor,
                                    "parent_score": round(score, 4),
                                    "parent_path_length": len(path),
                                    "beam_full_path": " -> ".join(path + [neighbor]),
                                    "missing_distance": round(missing_dist, 4),
                                    "available_pdr_distance": round(remaining_pdr_dist, 4),
                                })
                    else:
                        remaining_dist = missing_dist - remaining_pdr_dist
                        remaining_pending.append((beam_info, neighbor,
                                                  missing_dist if _long else remaining_dist, edge_len))
                        if debug and _bgen_w:
                            _bgen_w.writerow({
                                "segment": segment_num,
                                "step": step_num,
                                "origin": "pending",
                                "status": "still_pending",
                                "parent_current_node": last_node_in_path,
                                "neighbor": neighbor,
                                "parent_score": round(score, 4),
                                "parent_path_length": len(path),
                                "beam_full_path": " -> ".join(path + [neighbor]),
                                "missing_distance": round(remaining_dist, 4),
                                "available_pdr_distance": round(remaining_pdr_dist, 4),
                            })
                pending_beams = remaining_pending

                # ---- expand current beams
                for path, time_indices, score, rotation_angle in beams:
                    last_node = path[-1]
                    last_idx = time_indices[-1]

                    edge_neighbors = self.edges.get(last_node, [])
                    radius_neighbors = self.get_hallway_neighbors(last_node)
                    edge_set = set(edge_neighbors)
                    all_neighbors = edge_neighbors + [n for n in radius_neighbors if n not in edge_set]

                    beam_made_any_move = False
                    for neighbor in all_neighbors:
                        if (last_node, neighbor) in self.edge_distances:
                            dist_to_neighbor = self.edge_distances[(last_node, neighbor)]
                        elif (last_node, neighbor) in self.distance_cache:
                            dist_to_neighbor = self.distance_cache[(last_node, neighbor)]
                        else:
                            vec = self.nodes[neighbor]['pos'] - self.nodes[last_node]['pos']
                            dist_to_neighbor = self.edge_length(last_node, neighbor,
                                                                euclid=np.linalg.norm(vec))
                            self.distance_cache[(last_node, neighbor)] = dist_to_neighbor
                            self.distance_cache[(neighbor, last_node)] = dist_to_neighbor
                        if dist_to_neighbor < 1e-3:
                            continue

                        move_key = (tuple(path), neighbor)
                        if move_key in queued_moves:
                            continue

                        end_idx = min(segment_end_idx - 1, len(self.trajectory) - 1)
                        if end_idx > last_idx:
                            remaining_pdr_dist = (self.pdr_cumulative_distances[end_idx] -
                                                  self.pdr_cumulative_distances[last_idx])
                        else:
                            remaining_pdr_dist = 0.0

                        if remaining_pdr_dist >= dist_to_neighbor:
                            queued_beams.append(((path, time_indices, score, rotation_angle), neighbor))
                            queued_moves.add(move_key)
                            beam_made_any_move = True
                        else:
                            remaining_dist = dist_to_neighbor - remaining_pdr_dist
                            pending_beams.append(((path, time_indices, score, rotation_angle), neighbor,
                                                  remaining_dist, dist_to_neighbor))
                            if debug and _bgen_w:
                                _bgen_w.writerow({
                                    "segment": segment_num,
                                    "step": step_num,
                                    "origin": "current_beam",
                                    "status": "pending",
                                    "parent_current_node": last_node,
                                    "neighbor": neighbor,
                                    "parent_score": round(score, 4),
                                    "parent_path_length": len(path),
                                    "edge_distance": round(dist_to_neighbor, 4),
                                    "available_pdr_distance": round(remaining_pdr_dist, 4),
                                    "missing_distance": round(remaining_dist, 4),
                                    "beam_full_path": " -> ".join(path + [neighbor]),
                                })

                    if in_final_segment and not beam_made_any_move:
                        path_key = tuple(path)
                        if path_key not in final_stuck_paths:
                            final_stuck_paths.add(path_key)
                            final_stuck_beams.append((path, time_indices, score, rotation_angle))

                if not queued_beams:
                    break

                for beam_info, neighbor in queued_beams:
                    path, time_indices, score, rotation_angle = beam_info
                    last_node = path[-1]
                    last_idx = time_indices[-1]

                    vec = self.nodes[neighbor]['pos'] - self.nodes[last_node]['pos']
                    if (last_node, neighbor) in self.edge_distances:
                        dist_to_neighbor = self.edge_distances[(last_node, neighbor)]
                    else:
                        dist_to_neighbor = self.distance_cache[(last_node, neighbor)]

                    neighbor_type = self.nodes[neighbor]['type']
                    current_type = self.nodes[last_node]['type']

                    next_pdr_idx = last_idx
                    target_dist = self.pdr_cumulative_distances[last_idx] + dist_to_neighbor

                    while (next_pdr_idx < segment_end_idx - 1 and
                           self.pdr_cumulative_distances[next_pdr_idx] < target_dist):
                        next_pdr_idx += 1

                    pdr_next_dir_original = self.trajectory[next_pdr_idx] - self.trajectory[last_idx]
                    pdr_next_dist = np.linalg.norm(pdr_next_dir_original)

                    if pdr_next_dist < 1e-6:
                        continue

                    pdr_next_dir_original = pdr_next_dir_original / pdr_next_dist

                    rotation_applied = abs(rotation_angle) > 1e-6
                    rotation_angle_deg = np.degrees(rotation_angle)
                    pdr_next_dir = self.apply_rotation(pdr_next_dir_original, rotation_angle)

                    vec_unit = vec / dist_to_neighbor
                    alignment = np.dot(pdr_next_dir, vec_unit)
                    alignment_before_rotation = np.dot(pdr_next_dir_original, vec_unit)

                    type_weight = (VALID_TRANSITIONS.get(current_type, {}).get(neighbor_type, 0.0)
                                   if sv["type_gate"] else 1.0)
                    if type_weight == 0.0:
                        continue

                    new_path = path + [neighbor]
                    new_time_indices = time_indices + [next_pdr_idx]
                    path_length = len(path)

                    new_rotation_angle = rotation_angle

                    trajectory_similarity = self.compute_trajectory_similarity(
                        new_path, new_time_indices,
                        lookback_distance=trajectory_lookback_px,
                        use_full_trajectory=use_full_trajectory,
                        mode=sv["sim_mode"], short_value=sv["sim_short"],
                        eff_weight=sv.get("sim_eff_weight", 0.6),
                    )
                    if sv["align"] == "clip0":
                        alignment = max(alignment, 0.0)
                    elif sv["align"] == "unit":
                        alignment = (alignment + 1.0) / 2.0

                    # Score weights (default 0.9/0.05/0.05, chosen with the correct
                    # pose and a single root). Carry acts
                    # as a memory length, not a weight: only the carry and the
                    # alignment:similarity ratio change the ranking. Carry 0.9
                    # (0.9/0.05/0.05) beats 0.5 (0.5/0.25/0.25) on all 152 sessions:
                    # mean error 1.94 -> 1.38 m (121 better / 26 worse), end-node
                    # match 57.9 -> 71.7%. Alignment carries most of the signal;
                    # similarity-only fails, alignment-only is 0.18 m behind
                    # (n.s.). Memory per hop, not per metre, is deliberate: a
                    # metre-based decay weights long hops more and chose paths of
                    # fewer, longer hops with back-and-forth moves, ~1 m worse.
                    move_score = (w_carry * score + w_align * alignment
                                  + w_sim * trajectory_similarity) * type_weight
                    new_score = move_score

                    new_beams.append((new_path, new_time_indices, new_score, new_rotation_angle))
                    if diag is not None:
                        diag_meta.append((float(alignment), float(trajectory_similarity), float(score)))

                    if debug and _bgen_w:
                        _bgen_w.writerow({
                            "segment": segment_num,
                            "step": step_num,
                            "origin": "current_beam",
                            "status": "queued_scored",
                            "parent_current_node": last_node,
                            "neighbor": neighbor,
                            "parent_score": round(score, 4),
                            "parent_path_length": len(path),
                            "edge_distance": round(dist_to_neighbor, 2),
                            "segment_distance": round(segment_dist, 2),
                            "alignment": round(alignment, 4),
                            "alignment_before_rotation": round(alignment_before_rotation, 4),
                            "rotation_applied": rotation_applied,
                            "parent_rotation_angle_deg": round(rotation_angle_deg, 2),
                            "new_rotation_angle_deg": round(np.degrees(new_rotation_angle), 2),
                            "pdr_dir_original": [round(pdr_next_dir_original[0], 4), round(pdr_next_dir_original[1], 4)],
                            "pdr_dir_rotated": [round(pdr_next_dir[0], 4), round(pdr_next_dir[1], 4)],
                            "trajectory_similarity": round(trajectory_similarity, 4),
                            "type_weight": type_weight,
                            "new_score": round(move_score, 4),
                            "new_normalized_score": round(new_score, 4),
                            "new_path_length": path_length + 1,
                            "beam_full_path": " -> ".join(new_path),
                        })

                    step_records.append({
                        "step": step_num,
                        "segment": segment_num,
                        "action": "move",
                        "node": last_node,
                        "neighbor": neighbor,
                        "current_type": self.nodes[last_node]['type'],
                        "neighbor_type": neighbor_type,
                        "distance": round(dist_to_neighbor, 2),
                        "segment_distance": round(segment_dist, 2),
                        "score": round(score, 4),
                        "alignment": round(alignment, 4),
                        "alignment_before_rotation": round(alignment_before_rotation, 4),
                        "rotation_applied": rotation_applied,
                        "rotation_angle_deg": round(rotation_angle_deg, 2),
                        "new_rotation_angle_deg": round(np.degrees(new_rotation_angle), 2),
                        "trajectory_similarity": round(trajectory_similarity, 4),
                        "type_weight": type_weight,
                        "move_score": round(move_score, 4),
                        "new_score": round(new_score, 4),
                        "path_length": path_length + 1,
                        "path": str(new_path),
                        "pdr_idx": next_pdr_idx,
                        "cumulative_dist": round(self.pdr_cumulative_distances[next_pdr_idx], 2)
                        if next_pdr_idx < len(self.pdr_cumulative_distances) else 0,
                    })

                if debug and _step_w:
                    _step_w.writerows(step_records)
                queued_beams.clear()

                all_candidate_beams = new_beams

                if all_candidate_beams:
                    if diag is not None:
                        # stable sort, so this order matches the list sort below
                        order = sorted(range(len(all_candidate_beams)),
                                       key=lambda i: all_candidate_beams[i][2], reverse=True)
                        diag(segment_num, [(all_candidate_beams[i], diag_meta[i]) for i in order],
                             beam_width)
                    all_candidate_beams.sort(key=_rank, reverse=True)
                    if _merge_mode == "off":
                        beams = all_candidate_beams[:beam_width]
                    else:
                        beams = self.merge_states(all_candidate_beams, beam_width,
                                                  mode=_merge_mode, cell_m=_merge_cell_m,
                                                  resolution=resolution,
                                                  per_state=_merge_per_state,
                                                  backfill=_merge_backfill)

                    for i, (path, time_indices, score, rot_angle) in enumerate(beams):
                        current_time = self.pdr_times[time_indices[-1]] if time_indices and time_indices[-1] < len(self.pdr_times) else 0.0
                        pdr_idx = time_indices[-1] if time_indices else 0
                        if debug and _beam_w:
                            _beam_w.writerow({
                                "step": step_num,
                                "segment": segment_num,
                                "beam_rank": i + 1,
                                "score": round(score, 4),
                                "rotation_deg": round(np.degrees(rot_angle), 2),
                                "path_length": len(path),
                                "current_node": path[-1] if path else None,
                                "path": str(path),
                                "recent_path": " -> ".join(path[-5:]) if len(path) >= 5 else " -> ".join(path),
                                "pdr_idx": pdr_idx,
                                "current_time": round(current_time, 2),
                                "num_total_beams": len(beams),
                                "num_candidates": len(all_candidate_beams),
                                "num_pruned": max(0, len(all_candidate_beams) - len(beams)),
                            })

                    if gt_times_arr is not None and beams:
                        top_path, top_tidx, top_score, top_rot = beams[0]
                        top_time = self.pdr_times[top_tidx[-1]]
                        top_node = top_path[-1]
                        top_pos = self.nodes[top_node]['pos']

                        top_times = self.pdr_times[np.asarray(top_tidx, dtype=int)]
                        while gt_check_idx < len(gt_times_arr) and gt_times_arr[gt_check_idx] <= top_time:
                            gt_px = gt_positions_arr[gt_check_idx]
                            # node the top hypothesis held AT the waypoint's time, not its
                            # endpoint, which has already moved past it
                            _h = max(0, int(np.searchsorted(top_times, gt_times_arr[gt_check_idx],
                                                            side='right')) - 1)
                            top_node = top_path[_h]
                            top_pos = self.nodes[top_node]['pos']
                            error_px = np.linalg.norm(top_pos - gt_px)
                            error_m = error_px * resolution
                            self.error_over_time_log.append({
                                "gt_index": gt_check_idx,
                                "gt_time": round(float(gt_times_arr[gt_check_idx]), 3),
                                "top_beam_time": round(float(top_time), 3),
                                "top_beam_node": top_node,
                                "top_beam_score": round(float(top_score), 4),
                                "error_px": round(float(error_px), 2),
                                "error_m": round(float(error_m), 3),
                                "path_length": len(top_path),
                                "step": step_num,
                                "segment": segment_num,
                            })
                            gt_check_idx += 1
                else:
                    break

                step_num += 1

            if final_stuck_beams:
                combined = beams + final_stuck_beams
                combined.sort(key=_rank, reverse=True)
                beams = combined[:beam_width]

            _imm_span = (segment_start_idx, segment_end_idx)
            segment_start_idx = segment_end_idx
            segment_num += 1
            next_imu_target_time += segment_duration
            self.interval_times.append(time.perf_counter() - _seg_t0)
            if beams:
                self._record_immediate(beams, *_imm_span)

            if target_imu_idx >= total_imu_samples - 1 and segment_start_idx >= len(self.trajectory) - 1:
                break

        # Final sweep over any remaining GT waypoints.
        if gt_times_arr is not None and beams:
            top_path, top_tidx, top_score, top_rot = max(beams, key=_rank)
            top_time = self.pdr_times[top_tidx[-1]]
            top_node = top_path[-1]
            top_pos = self.nodes[top_node]['pos']

            while gt_check_idx < len(gt_times_arr):
                gt_px = gt_positions_arr[gt_check_idx]
                error_px = np.linalg.norm(top_pos - gt_px)
                error_m = error_px * resolution
                self.error_over_time_log.append({
                    "gt_index": gt_check_idx,
                    "gt_time": round(float(gt_times_arr[gt_check_idx]), 3),
                    "top_beam_time": round(float(top_time), 3),
                    "top_beam_node": top_node,
                    "top_beam_score": round(float(top_score), 4),
                    "error_px": round(float(error_px), 2),
                    "error_m": round(float(error_m), 3),
                    "path_length": len(top_path),
                    "step": -1,
                    "segment": segment_num,
                })
                gt_check_idx += 1

        # Pick best beam.
        if beams:
            if temperature > 0.0:
                scores = np.array([b[2] for b in beams], dtype=float)
                logits = scores / temperature
                logits -= logits.max()
                weights = np.exp(logits)
                weights /= weights.sum()
                idx = np.random.choice(len(beams), p=weights)
                best_path, best_time_indices, best_score, best_rotation = beams[idx]
            else:
                best_path, best_time_indices, best_score, best_rotation = max(beams, key=_rank)
            if diag is not None:
                diag("final", sorted(beams, key=_rank, reverse=True), beam_width)
            self.node_path = best_path
            self.node_times = [self.pdr_times[i] for i in best_time_indices]
            self.final_rotation_angle = best_rotation
        else:
            self.node_path = [self.start_node]
            self.node_times = [self.pdr_times[0] if len(self.pdr_times) else 0.0]
            self.final_rotation_angle = 0.0

        end_time = time.time()
        self.execution_time = end_time - start_time
        self.pdr_duration = float(self._imu_ts[-1] - self._imu_ts[0])
        self.latency_ratio = self.execution_time / self.pdr_duration if self.pdr_duration > 0 else 0
        self.dvg_time_s = float(self._dvg_s)
        self.search_time_s = float(self.execution_time - self._dvg_s)

        print(f"[RESULT] Execution Time: {self.execution_time:.3f} seconds")
        print(f"[RESULT] IMU Duration: {self.pdr_duration:.3f} seconds")
        print(f"[RESULT] Latency Ratio: {self.latency_ratio:.3f}")

        # ==== Save path ====
        with open(os.path.join(results_dir, "walker_results.txt"), "w") as f:
            f.write(f"Anchor input: {str(self.start_input)}\n")
            f.write(f"Resolved start node: {self.start_node}\n")
            f.write("Node path:\n")
            for nid in self.node_path:
                f.write(f"{nid}\n")

        print(f"[RESULT] Final node path: {self.node_path}")
        print(f"    [SAVED] Path saved to: {os.path.join(results_dir, 'walker_results.txt')}")

        with open(os.path.join(results_dir, "latency.txt"), "w") as f:
            f.write(f"Execution Time: {self.execution_time:.3f} seconds\n")
            f.write(f"IMU Duration: {self.pdr_duration:.3f} seconds\n")
            f.write(f"Latency Ratio: {self.latency_ratio:.3f}\n")
        print(f"    [SAVED] Latency metrics saved to: {os.path.join(results_dir, 'latency.txt')}")

        if debug:
            if _step_f:
                _step_f.close()
                print(f"    [SAVED] Step-level debug log saved to: {os.path.join(results_dir, 'walker_debug.csv')}")
            if _beam_f:
                _beam_f.close()
                print(f"    [SAVED] Beam-level debug log saved to: {os.path.join(results_dir, 'beam_debug.csv')}")
            if _bgen_f:
                _bgen_f.close()
                print(f"    [SAVED] Beam generation log saved to: {os.path.join(results_dir, 'beam_generation_debug.csv')}")

        segment_df = pd.DataFrame(self.segment_log)
        segment_csv_path = os.path.join(results_dir, "segment_debug.csv")
        segment_df.to_csv(segment_csv_path, index=False)
        print(f"    [SAVED] Segment-level debug log saved to: {segment_csv_path}")

        if self.error_over_time_log:
            error_df = pd.DataFrame(self.error_over_time_log)
            error_csv_path = os.path.join(results_dir, "error_over_time.csv")
            error_df.to_csv(error_csv_path, index=False)
            print(f"    [SAVED] Error over time log saved to: {error_csv_path}")

        path_json_path = os.path.join(results_dir, "walked_node_path.json")
        path_with_times = [{
            'node': node,
            'timestamp': float(t),
        } for node, t in zip(self.node_path, self.node_times)]
        with open(path_json_path, "w") as f:
            json.dump(path_with_times, f, indent=2)
        print(f"    [SAVED] Walked node path saved to: {path_json_path}")

        # The estimate as first reported, interval by interval (immediate error is
        # scored on this; walked_node_path is the final hypothesis, revised in hindsight).
        with open(os.path.join(results_dir, "immediate_node_path.json"), "w") as f:
            json.dump(self.immediate_path, f, indent=2)

        # Save the produced online PDR trajectory for inspection / replays.
        pdr_csv_out = os.path.join(results_dir, "online_pdr.csv")
        pd.DataFrame({
            "seconds_elapsed": self.pdr_times,
            "x_px": self.trajectory[:, 0],
            "y_px": self.trajectory[:, 1],
        }).to_csv(pdr_csv_out, index=False)
        print(f"    [SAVED] Online PDR trajectory saved to: {pdr_csv_out}")

        if plot:
            self.plot_path(base_graph, base_traj, results_dir)
        return self.node_path
