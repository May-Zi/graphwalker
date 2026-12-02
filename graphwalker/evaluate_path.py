import os
import json
import pandas as pd
import numpy as np
import heapq
from collections import deque

from . import paths


# Graph-distance metrics (graph path error, end match) are measured on the structure
# the walker traverses: explicit edges plus corridor pairs within this radius. Held
# fixed rather than taken from each run's own radius, so configurations stay comparable.
DEFAULT_METRIC_RADIUS_M = 2.2

# Each waypoint is matched to the best position the system reported within this many
# seconds of the waypoint's time. The tolerance absorbs annotation timing error: on 164
# turn waypoints the annotated time differs from the gyroscope's turn peak by a median
# of -0.23 s (IQR -1.1 to 0.7 s), and 82% of offsets fall within +-2 s.
DEFAULT_TIME_TOLERANCE_S = 2.0
LEGACY_TIME_TOLERANCE_S = 3.0

# End match: the final estimate counts as correct within this distance of the end.
END_MATCH_THRESHOLD_M = 5.0


def load_graph_nodes(graph_json_path):
    with open(graph_json_path, 'r') as f:
        data = json.load(f)

    node_positions = {}
    node_types = {}
    edges = {}
    
    # Load nodes
    for node in data.get('nodes', []):
        if 'id' in node and 'position' in node:
            node_positions[node['id']] = np.array(node['position'])
            node_types[node['id']] = node.get('type', '').lower()
    
    # Load edges (bidirectional)
    for edge in data.get('edges', []):
        src = edge['source']
        tgt = edge['target']
        edges.setdefault(src, []).append(tgt)
        edges.setdefault(tgt, []).append(src)

    return node_positions, node_types, edges


def find_nearest_node(px, node_positions):
    px = np.array(px)
    closest_node = min(
        node_positions.items(),
        key=lambda item: np.linalg.norm(item[1] - px)
    )[0]
    return closest_node


def _compute_temporal_windows(pred_times, time_tolerance):
    """Per-prediction temporal "active" interval used for matching against GT.

    Each prediction owns a Voronoi-style interval (midway from the previous
    prediction to midway to the next), widened to at least ±time_tolerance.
    This normalises across heterogeneous baseline timestamp conventions:
      * CRF emits stamps at segment ENDS (≈5 s quantisation, lagging the
        actual occupation period).
      * RoNIN / PDR-KF / PF dedup consecutive samples and emit the
        first-entry stamp, which underrepresents lingering on a node.
      * GraphWalker emits distance-paced arrival stamps somewhere inside
        the occupation period.
    The Voronoi interval plus tolerance covers the true occupation period
    in every case (with some overhang into neighbours, which is symmetric).
    """
    n = len(pred_times)
    windows = []
    if n == 0:
        return windows
    for i in range(n):
        t = float(pred_times[i])
        lo_v = (float(pred_times[i - 1]) + t) / 2.0 if i > 0 else t - time_tolerance
        hi_v = (t + float(pred_times[i + 1])) / 2.0 if i < n - 1 else t + time_tolerance
        lo = min(lo_v, t - time_tolerance)
        hi = max(hi_v, t + time_tolerance)
        windows.append((lo, hi))
    return windows


def find_temporally_matched_nodes(gt_time, pred_times, pred_nodes, node_positions,
                                  time_tolerance, windows=None):
    """Predicted nodes whose temporal window covers gt_time."""
    if windows is None:
        windows = _compute_temporal_windows(pred_times, time_tolerance)
    matched_nodes = []
    for i, (lo, hi) in enumerate(windows):
        if lo <= gt_time <= hi:
            node_id = pred_nodes[i]
            if node_id in node_positions:
                matched_nodes.append((node_id, node_positions[node_id], float(pred_times[i])))
    return matched_nodes


def find_closest_temporal_match(gt_px, gt_time, pred_times, pred_nodes, node_positions,
                               spatial_radius, time_tolerance, windows=None):
    """Closest predicted node within both the temporal window and spatial_radius."""
    gt_px = np.array(gt_px)

    temporal_matches = find_temporally_matched_nodes(
        gt_time, pred_times, pred_nodes, node_positions, time_tolerance, windows=windows
    )

    if not temporal_matches:
        return None, float('inf'), float('inf')

    best_match = None
    best_spatial_dist = float('inf')
    best_temporal_dist = float('inf')

    for node_id, node_pos, pred_time in temporal_matches:
        spatial_dist = np.linalg.norm(gt_px - node_pos)
        temporal_dist = abs(gt_time - pred_time)

        if spatial_dist <= spatial_radius:
            if spatial_dist < best_spatial_dist:
                best_match = node_id
                best_spatial_dist = spatial_dist
                best_temporal_dist = temporal_dist

    return best_match, best_spatial_dist, best_temporal_dist


def compute_graph_distance_and_path(start_node, end_node, edges, node_positions, resolution,
                                    max_depth=1000, node_types=None):
    """Shortest path between two nodes, by metric distance.

    Returns (hop_distance, meter_distance, path), or (inf, inf, []) if no path exists.
    Dijkstra, not breadth-first search: BFS finds the path with the FEWEST HOPS and then
    reports its length, which on a graph whose edges differ in length (a corridor lattice
    mixing grid steps with diagonals) is not the shortest path. Measured on Tesseract
    graphs, hop-count search overstated the distance by 0.8-6.2 m on average and by up to
    54 m, which inflated shortest-path error and suppressed end match. On the
    hand-authored graphs, whose edges are short and uniform, the two agree to 0.01 m.

    When node_types is given, only room/door/corridor nodes are traversed, so a path
    cannot route through nodes the walker itself can never enter (e.g. Tesseract's
    'outside' nodes).
    """
    if start_node == end_node:
        return 0, 0.0, [start_node]
    if start_node not in edges or end_node not in edges:
        return float('inf'), float('inf'), []

    def passable(n):
        return node_types is None or node_types.get(n) in ("room", "door", "corridor")

    if not (passable(start_node) and passable(end_node)):
        return float('inf'), float('inf'), []

    dist = {start_node: 0.0}
    hops = {start_node: 0}
    prev = {}
    heap = [(0.0, start_node)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float('inf')):
            continue
        if u == end_node:
            break
        if hops[u] >= max_depth:
            continue
        for v in edges.get(u, []):
            if v not in node_positions or not passable(v):
                continue
            w = float(np.linalg.norm(node_positions[v] - node_positions[u]))
            nd = d + w
            if nd < dist.get(v, float('inf')):
                dist[v] = nd
                hops[v] = hops[u] + 1
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    if end_node not in dist:
        return float('inf'), float('inf'), []
    path = [end_node]
    while path[-1] != start_node:
        path.append(prev[path[-1]])
    path.reverse()
    return hops[end_node], dist[end_node] * resolution, path


def compute_spatial_distance(start_node, end_node, node_positions, resolution=0.03155116388):
    """
    Compute direct spatial distance between two nodes in meters.
    """
    if start_node not in node_positions or end_node not in node_positions:
        return float('inf')
    
    pixel_distance = np.linalg.norm(
        node_positions[end_node] - node_positions[start_node]
    )
    return pixel_distance * resolution


def find_connected_room_nodes(start_node, node_types, edges):
    """Room-to-room flood-fill from start_node.

    Traverses edges between room nodes only (no doors, no corridors).
    Returns the set of all reachable room node IDs including start_node.
    Returns an empty set if start_node is not a room node.
    """
    if node_types.get(start_node) != 'room':
        return set()
    visited = {start_node}
    queue = deque([start_node])
    while queue:
        current = queue.popleft()
        for nb in edges.get(current, []):
            if nb not in visited and node_types.get(nb) == 'room':
                visited.add(nb)
                queue.append(nb)
    return visited


def held_index(trace_t, t):
    """Index of the report in force at time t: the latest one at or before t.

    Reports hold until the next one, the first is held back to the start of the walk and
    the last forward to its end, so every waypoint has exactly one report in force.
    """
    return int(np.clip(np.searchsorted(trace_t, t, side='right') - 1, 0, len(trace_t) - 1))


def closest_held(trace_t, trace_xy, p, t_lo, t_hi):
    """Closest report held at any moment in [t_lo, t_hi]: (index, distance in px)."""
    i0, i1 = held_index(trace_t, t_lo), held_index(trace_t, t_hi)
    d = np.linalg.norm(trace_xy[i0:i1 + 1] - p, axis=1)
    j = int(np.argmin(d))
    return i0 + j, float(d[j])


def closest_on_polyline(trace_t, trace_xy, p, t_lo, t_hi):
    """Closest point to p on a continuous position trace restricted to [t_lo, t_hi].

    Positions are linearly interpolated between samples and held beyond the first and
    last sample. Returns the distance in px.
    """
    a = np.array([np.interp(t_lo, trace_t, trace_xy[:, 0]), np.interp(t_lo, trace_t, trace_xy[:, 1])])
    b = np.array([np.interp(t_hi, trace_t, trace_xy[:, 0]), np.interp(t_hi, trace_t, trace_xy[:, 1])])
    inside = (trace_t > t_lo) & (trace_t < t_hi)
    pts = np.vstack([a, trace_xy[inside], b])
    if len(pts) == 1:
        return float(np.linalg.norm(pts[0] - p))
    s, e = pts[:-1], pts[1:]
    v = e - s
    L2 = np.einsum('ij,ij->i', v, v)
    u = np.where(L2 > 0, np.einsum('ij,ij->i', p - s, v) / np.where(L2 > 0, L2, 1), 0.0)
    q = s + np.clip(u, 0, 1)[:, None] * v
    return float(np.min(np.linalg.norm(q - p, axis=1)))


def interpolate_ground_truth(gt_xy, gt_t, resolution, step_s=0.5,
                             min_speed_mps=0.4, max_speed_mps=2.0):
    """Insert ground-truth points every step_s along straight segments between waypoints.

    Assumes constant speed within a segment. Segments whose implied speed is outside
    [min_speed_mps, max_speed_mps] (pauses, timing glitches) are left uninterpolated.
    Annotators place a waypoint at every turn and doorway, so 99% of segments cross no
    wall. Annotation timing (about +-1 s) still limits the effective resolution, which the
    +-2 s matching tolerance absorbs. Every per-waypoint metric uses it by default
    (evaluate_path's gt_step_s).
    """
    out_xy, out_t = [gt_xy[0]], [gt_t[0]]
    for i in range(len(gt_xy) - 1):
        dt = gt_t[i + 1] - gt_t[i]
        L = float(np.linalg.norm(gt_xy[i + 1] - gt_xy[i])) * resolution
        if dt > 0 and min_speed_mps <= L / dt <= max_speed_mps:
            for tk in np.arange(gt_t[i] + step_s, gt_t[i + 1] - 1e-6, step_s):
                f = (tk - gt_t[i]) / dt
                out_xy.append(gt_xy[i] + f * (gt_xy[i + 1] - gt_xy[i]))
                out_t.append(tk)
        out_xy.append(gt_xy[i + 1])
        out_t.append(gt_t[i + 1])
    return np.array(out_xy, dtype=float), np.array(out_t, dtype=float)


def evaluate_path(graph_filename, trajectory_filename, resolution,
                  match_radius_m=1.0, time_tolerance_s=None,
                  results_dir=None, walkable_only=True, continuous=False,
                  hallway_radius_m=DEFAULT_METRIC_RADIUS_M,
                  matching="held", positions_csv=None,
                  node_path_file="walked_node_path.json", gt_step_s=0.5,
                  end_threshold_m=END_MATCH_THRESHOLD_M):
    """Score one system's output against ground truth.

    matching="held" (default): each waypoint is scored against the best position the
        system reported at any moment within +-time_tolerance_s (default 2 s) of the
        waypoint's time, where a report holds until the next one.
    matching="legacy": the earlier rule, kept for reference: per-prediction windows of
        at least +-3 s around each timestamp, closest prediction in space, and a fallback
        to the closest prediction at ANY time when no window covers a waypoint.
    positions_csv: a continuous system's own position trace (seconds_elapsed, x_px,
        y_px). Straight-line metrics and end error are then measured on it; the snapped
        node path is still used for graph metrics. Without it the system is treated as
        reporting graph nodes, and end error is measured to the node nearest the final
        waypoint, the closest such a system can get.
    node_path_file: which node path in results_dir to score, e.g.
        "immediate_node_path.json" for the estimate as first reported.
    gt_step_s: interpolate ground truth every gt_step_s seconds (per-waypoint metrics only).
        Default 0.5 s; None scores the annotated waypoints alone.
    """
    if time_tolerance_s is None:
        time_tolerance_s = LEGACY_TIME_TOLERANCE_S if matching == "legacy" else DEFAULT_TIME_TOLERANCE_S
    graph_base = os.path.splitext(graph_filename)[0]
    traj_base = os.path.splitext(trajectory_filename)[0]

    graph_json_path = paths.graph_json(graph_filename)
    ground_truth_csv_path = paths.ground_truth_csv(traj_base)

    if results_dir is None:
        results_dir = paths.output_dir("online", os.path.basename(graph_base), traj_base)
    walker_path_json = os.path.join(results_dir, node_path_file)

    for f in [graph_json_path, ground_truth_csv_path, walker_path_json]:
        if not os.path.isfile(f):
            raise FileNotFoundError(f"Missing file: {f}")

    match_radius_px = match_radius_m / resolution

    node_positions, node_types, edges = load_graph_nodes(graph_json_path)
    if hallway_radius_m and hallway_radius_m > 0:
        # Measure distance on the structure the walker actually traverses. Besides the
        # explicit edges it may step between corridor nodes within the corridor transition
        # radius, which is what lets it cross open hallway
        # regions; leaving those out makes the metric walk around spaces the system walks
        # across, inflating both shortest-path error and the end-match distance.
        from scipy.spatial import cKDTree as _KD
        _cids = [n for n, t in node_types.items() if t == "corridor" and n in node_positions]
        if len(_cids) > 1:
            _xy = np.array([node_positions[n] for n in _cids], dtype=float)
            _r_px = float(hallway_radius_m) / resolution
            edges = {k: list(v) for k, v in edges.items()}
            for _i, _j in _KD(_xy).query_pairs(_r_px):
                _a, _b = _cids[_i], _cids[_j]
                edges.setdefault(_a, []).append(_b)
                edges.setdefault(_b, []).append(_a)
    ground_truth = pd.read_csv(ground_truth_csv_path)
    with open(walker_path_json, 'r') as f:
        walker_node_path = json.load(f)

    if len(walker_node_path) == 0:
        print("[ERROR] Walker returned empty path.")
        return

    pred_nodes = [entry["node"] for entry in walker_node_path]
    pred_times = [entry["timestamp"] for entry in walker_node_path]
    missing_nodes = [nid for nid in pred_nodes if nid not in node_positions]
    if missing_nodes:
        print(f"[WARN] {len(missing_nodes)} pred_node(s) not found in graph — "
              f"walker_positions will be shorter than pred_nodes, causing index mismatch in fallback. "
              f"Missing: {missing_nodes[:5]}{'...' if len(missing_nodes) > 5 else ''}")
    valid_pred_nodes = [nid for nid in pred_nodes if nid in node_positions]
    walker_positions = [node_positions[nid] for nid in valid_pred_nodes]
    # time-aligned prediction polyline, used by the continuous reporting option
    _pred_pairs = [(t_, node_positions[n_]) for n_, t_ in zip(pred_nodes, pred_times)
                   if n_ in node_positions]
    _pred_t_arr = np.array([t_ for t_, _ in _pred_pairs], dtype=float)
    _pred_xy_arr = (np.array([q for _, q in _pred_pairs], dtype=float)
                    if _pred_pairs else np.zeros((0, 2)))

    # Extract ground truth positions (needed for multiple metrics)
    gt_positions = ground_truth[['xAxis', 'yAxis']].values
    gt_times = ground_truth['time'].values

    gt_start_px = [ground_truth.iloc[0]['xAxis'], ground_truth.iloc[0]['yAxis']]
    gt_end_px = [ground_truth.iloc[-1]['xAxis'], ground_truth.iloc[-1]['yAxis']]

    # Ground-truth points snap to the nearest node. With walkable_only, node types the
    # walker never enters (e.g. Tesseract 'outside', 'floor_transition') are ignored for
    # snapping without being removed from the graph.
    snap_positions = ({k: v for k, v in node_positions.items()
                       if node_types.get(k) in ("room", "door", "corridor")}
                      if walkable_only else node_positions)
    gt_start_node = find_nearest_node(gt_start_px, snap_positions)
    gt_end_node = find_nearest_node(gt_end_px, snap_positions)

    pred_start_node = pred_nodes[0]
    pred_end_node = pred_nodes[-1]

    gt_end_type = node_types.get(gt_end_node, '')
    pred_end_type = node_types.get(pred_end_node, '')

    end_hop_dist, end_path_meters, end_shortest_path = compute_graph_distance_and_path(
        pred_end_node, gt_end_node, edges, node_positions, resolution, max_depth=1000,
        node_types=node_types
    )

    # End match (graph): the final estimate lies within end_threshold_m of the node nearest
    # the final waypoint, measured along the graph. One rule for every walk, whatever
    # node type the walk ends at.
    end_match = bool(end_path_meters <= end_threshold_m)
    end_match_5m = end_match   # former name of the same rule, kept for older scripts

    # Reference only. Room-cluster rule: walks ending at a room
    # node additionally need the estimate in the same room cluster, i.e. room nodes
    # reachable from the end node through room-to-room edges alone.
    _cluster = (find_connected_room_nodes(gt_end_node, node_types, edges)
                if gt_end_type == 'room' else set())
    if gt_end_type == 'room':
        end_match_room_cluster = bool(pred_end_type == 'room' and pred_end_node in _cluster
                                      and end_path_meters <= end_threshold_m)
        # Room match: in the right room, no distance limit
        end_match_room = bool(pred_end_type == 'room' and pred_end_node in _cluster)
    else:
        end_match_room_cluster = end_match
        end_match_room = end_match

    # End error (straight-line). A system that can only report graph nodes is measured to
    # the node nearest the final waypoint, the best it can do; a system with a continuous
    # position trace is measured from its final position to the final waypoint itself.
    if positions_csv is not None:
        _raw_end = pd.read_csv(positions_csv)[["x_px", "y_px"]].values[-1].astype(float)
        end_spatial_meters = float(np.linalg.norm(_raw_end - np.asarray(gt_end_px, float))) * resolution
    else:
        end_spatial_meters = compute_spatial_distance(pred_end_node, gt_end_node, node_positions, resolution)
    end_match_euclid = bool(end_spatial_meters <= end_threshold_m)
    

    if gt_step_s:
        gt_positions, gt_times = interpolate_ground_truth(
            np.asarray(gt_positions, dtype=float), np.asarray(gt_times, dtype=float),
            resolution, step_s=gt_step_s)

    # Recall is capped by where the graph HAS nodes: a prediction can only land within
    # match_radius of a waypoint if some node does. On sparse graphs this ceiling falls
    # well below 1, so raw recall is not comparable across graphs of different density.
    _snap_xy = np.array(list(snap_positions.values()), dtype=float)
    recall_ceiling = float(np.mean([
        np.min(np.linalg.norm(_snap_xy - np.asarray(g, dtype=float), axis=1)) <= match_radius_px
        for g in gt_positions])) if len(_snap_xy) else 0.0
    
    gt_duration = gt_times[-1] - gt_times[0] if len(gt_times) > 1 else 0
    pred_duration = pred_times[-1] - pred_times[0] if len(pred_times) > 1 else 0
    duration_ratio = pred_duration / gt_duration if gt_duration > 0 else 0

    per_waypoint = []
    if matching == "legacy":
        pred_windows = _compute_temporal_windows(pred_times, time_tolerance_s)
        walker_pos_arr = np.array(walker_positions) if walker_positions else None

        hit_count_temporal = 0   # strict: within temporal window AND match radius
        hit_count = 0            # temporal hit OR spatial fallback within match radius
        spatial_fallback_hits = 0
        for i, (gt_px, gt_time) in enumerate(zip(gt_positions, gt_times)):
            matched_node, spatial_dist, temporal_dist = find_closest_temporal_match(
                gt_px, gt_time, pred_times, pred_nodes, node_positions,
                match_radius_px, time_tolerance_s, windows=pred_windows
            )
            if matched_node is not None:
                hit_count_temporal += 1
                hit_count += 1
                continue
            # Spatial fallback: did any prediction (any time) land within match_radius?
            if walker_pos_arr is not None and len(walker_pos_arr) > 0:
                dists = np.linalg.norm(walker_pos_arr - np.array(gt_px), axis=1)
                if float(np.min(dists)) <= match_radius_px:
                    hit_count += 1
                    spatial_fallback_hits += 1
        recall = hit_count / len(gt_positions)
        recall_temporal = hit_count_temporal / len(gt_positions)

        distance_errors = []
        graph_distance_errors = []
        graph_unavailable = 0
        fallback_count = 0
        for i, (gt_px, gt_time) in enumerate(zip(gt_positions, gt_times)):
            gt_node = find_nearest_node(gt_px, snap_positions)

            matched_node, spatial_dist, temporal_dist = find_closest_temporal_match(
                gt_px, gt_time, pred_times, pred_nodes, node_positions,
                float('inf'), time_tolerance_s, windows=pred_windows
            )

            if matched_node is not None:
                if continuous:
                    # Position along the committed path rather than snapped to a node: the
                    # walker occupies the edge between two commits, and snapping adds a
                    # quantisation error of up to half the node spacing, which differs from
                    # graph to graph. Evaluated over the same temporal window the snapped
                    # metric searches, so the two are comparable.
                    ts = np.arange(gt_time - time_tolerance_s, gt_time + time_tolerance_s + 1e-9, 0.2)
                    px = np.interp(ts, _pred_t_arr, _pred_xy_arr[:, 0])
                    py = np.interp(ts, _pred_t_arr, _pred_xy_arr[:, 1])
                    spatial_dist = float(np.min(np.linalg.norm(
                        np.column_stack([px, py]) - np.asarray(gt_px, dtype=float), axis=1)))
                distance_errors.append(spatial_dist)
                # compute graph-path distance (meters) between matched predicted node and the GT node
                hop_d, meter_d, _ = compute_graph_distance_and_path(matched_node, gt_node, edges, node_positions, resolution, max_depth=1000, node_types=node_types)
                if meter_d == float('inf'):
                    graph_unavailable += 1
                else:
                    graph_distance_errors.append(meter_d)
            else:
                # If no temporal match found, use closest spatial match as fallback
                fallback_count += 1
                distances = [np.linalg.norm(gt_px - pred_px) for pred_px in walker_positions]
                if not distances:
                    print(f"[WARN]: walker_positions is empty at GT point {i} — skipping fallback distance.")
                    graph_unavailable += 1
                    continue
                distance_errors.append(min(distances))
                # find index of closest predicted position and derive its node id
                # uses valid_pred_nodes (not pred_nodes) to avoid index mismatch 
                try:
                    idx = int(np.argmin([np.linalg.norm(gt_px - pred_px) for pred_px in walker_positions]))
                    fallback_node = valid_pred_nodes[idx]
                    hop_d, meter_d, _ = compute_graph_distance_and_path(fallback_node, gt_node, edges, node_positions, resolution, max_depth=1000, node_types=node_types)
                    if meter_d == float('inf'):
                        graph_unavailable += 1
                    else:
                        graph_distance_errors.append(meter_d)
                except Exception:
                    graph_unavailable += 1
    
        if fallback_count > 0:
            print(f"[WARN]: {fallback_count}/{len(gt_positions)} GT point(s) had no temporal match "
                  f"and used unconstrained spatial fallback; distance_errors mixes two different matching strategies.")
    else:
        # Reports in time order; each holds until the next one.
        _valid = [(t_, n_) for n_, t_ in zip(pred_nodes, pred_times) if n_ in node_positions]
        _valid.sort(key=lambda x: x[0])
        node_t = np.array([t_ for t_, _ in _valid], dtype=float)
        node_ids = [n_ for _, n_ in _valid]
        node_xy = np.array([node_positions[n_] for n_ in node_ids], dtype=float)
        # Straight-line error is measured on what the system reports: its own continuous
        # trace when it has one, the committed path when `continuous`, else the nodes.
        if positions_csv is not None:
            _raw = pd.read_csv(positions_csv).sort_values("seconds_elapsed", kind="stable")
            line_t = _raw["seconds_elapsed"].values.astype(float)
            line_xy = _raw[["x_px", "y_px"]].values.astype(float)
        elif continuous:
            line_t, line_xy = node_t, node_xy
        else:
            line_t = line_xy = None

        hit_count = 0
        distance_errors, graph_distance_errors = [], []
        graph_unavailable = 0
        spatial_fallback_hits = 0
        _gdist = {}
        for gt_px, gt_time in zip(gt_positions, gt_times):
            p = np.asarray(gt_px, dtype=float)
            lo, hi = gt_time - time_tolerance_s, gt_time + time_tolerance_s
            j, d = closest_held(node_t, node_xy, p, lo, hi)
            if line_t is not None:
                d = closest_on_polyline(line_t, line_xy, p, lo, hi)
            distance_errors.append(d)
            hit_count += int(d <= match_radius_px)
            # graph path error from the closest node held in the same window
            key = (node_ids[j], find_nearest_node(p, snap_positions))
            if key not in _gdist:
                _gdist[key] = compute_graph_distance_and_path(
                    key[0], key[1], edges, node_positions, resolution, max_depth=1000,
                    node_types=node_types)[1]
            g = _gdist[key]
            if g == float('inf'):
                graph_unavailable += 1
            else:
                graph_distance_errors.append(g)
            per_waypoint.append({"time": float(gt_time), "err_m": d * resolution,
                                 "graph_err_m": None if g == float('inf') else float(g)})
        recall = recall_temporal = hit_count / len(gt_positions)

    if not distance_errors:
        print("[ERROR]: distance_errors is empty. no GT points were matched. "
              "mean/RMSE/median/max distance metrics cannot be computed.")
        mean_dist = median_dist = max_dist = rmse_dist = float('nan')
    else:
        mean_dist = np.mean(distance_errors) * resolution
        median_dist = np.median(distance_errors) * resolution
        max_dist = np.max(distance_errors) * resolution
        rmse_dist = np.sqrt(np.mean(np.array(distance_errors) ** 2)) * resolution

    # Graph-path-based metrics (already in meters)
    if len(graph_distance_errors) > 0:
        mean_graph_dist = float(np.mean(graph_distance_errors))
        median_graph_dist = float(np.median(graph_distance_errors))
        max_graph_dist = float(np.max(graph_distance_errors))
        rmse_graph_dist = float(np.sqrt(np.mean(np.array(graph_distance_errors) ** 2)))
    else:
        mean_graph_dist = -1.0
        median_graph_dist = -1.0
        max_graph_dist = -1.0
        rmse_graph_dist = -1.0

    def total_path_length(px_sequence):
        return np.sum([np.linalg.norm(px_sequence[i+1] - px_sequence[i])
                       for i in range(len(px_sequence)-1)])
    gt_len = total_path_length(gt_positions) * resolution
    pred_len = total_path_length(np.array(walker_positions)) * resolution
    path_length_ratio = pred_len / gt_len if gt_len > 0 else 0


    # -- Reporting
    print("\n=== Evaluation Report ===")
    print(f"End Match (graph, <={end_threshold_m:g} m):   {int(end_match)}")
    print(f"End Match (straight-line):     {int(end_match_euclid)}")
    print(f"End Match (room cluster, ref): {int(end_match_room_cluster)}")
    print(f"End Node Distance (path):      {end_hop_dist if end_hop_dist != float('inf') else 'No path'} hops, {end_path_meters:.3f}m")
    print(f"End Error (straight-line):     {end_spatial_meters:.3f}m")
    if end_shortest_path and len(end_shortest_path) > 1:
        print(f"End Path: {' -> '.join(end_shortest_path)}")
    print(f"Within-{match_radius_m:g} m Rate:            {recall_temporal:.3f}  ({matching} matching, +-{time_tolerance_s:g} s)")
    print(f"Mean Distance Error:           {mean_dist:.3f} meters")
    print(f"RMSE Distance Error:           {rmse_dist:.3f} meters")
    print(f"Median Distance Error:         {median_dist:.3f} meters")
    print(f"Max Distance Error:            {max_dist:.3f} meters")
    print(f"Mean Graph-Path Distance:      {mean_graph_dist:.3f} meters")
    print(f"Median Graph-Path Distance:    {median_graph_dist:.3f} meters")
    print(f"Max Graph-Path Distance:       {max_graph_dist:.3f} meters")
    print(f"RMSE Graph-Path Distance:      {rmse_graph_dist:.3f} meters")
    print(f"Path Length:         GT {gt_len:.1f}m, Pred {pred_len:.1f}m (ratio: {path_length_ratio:.3f})")
    print(f"Duration:            GT {gt_duration:.1f}s, Pred {pred_duration:.1f}s (ratio: {duration_ratio:.3f})")

    # Save results to file
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "evaluation_results.txt")

    with open(results_path, "w") as f:
        f.write("=== Evaluation Report ===\n")
        f.write(f"  End Match (graph, <={end_threshold_m:g} m):   {int(end_match)}\n")
        f.write(f"  End Match (straight-line):     {int(end_match_euclid)}\n")
        f.write(f"  End Match (room cluster, ref): {int(end_match_room_cluster)}\n")
        f.write(f"  End Node Distance (path):      {end_hop_dist if end_hop_dist != float('inf') else 'No path'} hops, {end_path_meters:.3f}m\n")
        f.write(f"  End Error (straight-line):     {end_spatial_meters:.3f}m\n")
        if end_shortest_path and len(end_shortest_path) > 1:
            f.write(f"  End Path: {' -> '.join(end_shortest_path)}\n")
        f.write(f"  Within-{match_radius_m:g} m Rate:            {recall_temporal:.3f}  ({matching} matching, +-{time_tolerance_s:g} s)\n")
        f.write(f"  Mean Distance Error:           {mean_dist:.3f} meters\n")
        f.write(f"  RMSE Distance Error:           {rmse_dist:.3f} meters\n")
        f.write(f"  Median Distance Error:         {median_dist:.3f} meters\n")
        f.write(f"  Max Distance Error:            {max_dist:.3f} meters\n")
        f.write(f"  Mean Graph-Path Distance:      {mean_graph_dist:.3f} meters\n")
        f.write(f"  Median Graph-Path Distance:    {median_graph_dist:.3f} meters\n")
        f.write(f"  Max Graph-Path Distance:       {max_graph_dist:.3f} meters\n")
        f.write(f"  RMSE Graph-Path Distance:      {rmse_graph_dist:.3f} meters\n")
        f.write(f"  Path Length:         GT {gt_len:.1f}m, Pred {pred_len:.1f}m (ratio: {path_length_ratio:.3f})\n")
        f.write(f"  Duration:            GT {gt_duration:.1f}s, Pred {pred_duration:.1f}s (ratio: {duration_ratio:.3f})\n")

    print(f"    [SAVED] Evaluation report saved to: {results_path}")
    # Prepare results dict
    results = {
        "end_match": end_match,
        "end_match_5m": end_match_5m,
        "end_match_room": end_match_room,
        "end_match_room_cluster": end_match_room_cluster,
        "end_match_euclid": end_match_euclid,
        "end_node_distance_hops": end_hop_dist if end_hop_dist != float('inf') else -1,
        "end_node_distance_meters": end_path_meters if end_path_meters != float('inf') else -1,
        "end_spatial_distance_meters": end_spatial_meters,
        "end_shortest_path": end_shortest_path,
        # Within-1 m rate. Under "held" matching recall == recall_temporal; under "legacy"
        # recall also counts waypoints hit by the any-time fallback.
        "within_1m_rate": recall_temporal,
        "recall": recall,
        "recall_temporal": recall_temporal,
        "recall_ceiling": recall_ceiling,
        # graph-path (shortest-path) error, and how many waypoints had no traversable
        # path at all -- those are excluded from the mean, so the count matters
        "mean_graph_dist_error_m": mean_graph_dist,
        "median_graph_dist_error_m": median_graph_dist,
        "rmse_graph_dist_error_m": rmse_graph_dist,
        "graph_distance_unavailable": graph_unavailable,
        "num_gt_points": len(gt_positions),
        "spatial_fallback_hits": spatial_fallback_hits,
        "mean_dist_error_m": mean_dist,
        "rmse_dist_error_m": rmse_dist,
        "median_dist_error_m": median_dist,
        "max_dist_error_m": max_dist,
        "time_tolerance_s": time_tolerance_s,
        "matching": matching,
        # per-waypoint errors (time, err_m, graph_err_m); kept out of the CSV
        "per_waypoint": per_waypoint,
        # Path-level metrics
        "path_length_gt_m": gt_len,
        "path_length_pred_m": pred_len,
        "path_length_ratio": path_length_ratio,
        "duration_gt_s": gt_duration,
        "duration_pred_s": pred_duration,
        "duration_ratio": duration_ratio,
    }

    # Also save CSV summary of the results 
    try:
        csv_path = os.path.join(results_dir, "evaluation_results.csv")
        # Flatten any non-scalar values for CSV
        flat = {}
        for k, v in results.items():
            if k == "per_waypoint":
                continue
            if isinstance(v, (list, tuple)):
                flat[k] = json.dumps(v)
            else:
                flat[k] = v

        try:
            import pandas as _pd
            _pd.DataFrame([flat]).to_csv(csv_path, index=False)
        except Exception:
            # Fallback to csv module if pandas fails
            import csv as _csv
            with open(csv_path, 'w', newline='') as _f:
                writer = _csv.DictWriter(_f, fieldnames=list(flat.keys()))
                writer.writeheader()
                writer.writerow(flat)

        print(f"    [SAVED] Evaluation CSV saved to: {csv_path}")
    except Exception as e:
        print(f"[WARN] Failed to save evaluation CSV: {e}")

    return results
