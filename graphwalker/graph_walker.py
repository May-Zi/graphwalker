"""GraphWalker base class: graph loading, start resolution, beam utilities
(drift rotation, hallway neighbours, trajectory similarity) and plotting.
The online walker in graph_walker_online.py builds on it."""

import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from . import paths

# Metric-only control for lattice graphs. A corridor lattice lets a hypothesis cut a 90-degree corner diagonally, which costs
# less graph distance than the walk a person actually makes. With EDGE_METRIC_ALPHA > 0
# the length of a corridor-corridor edge is blended toward its L1 (axis-aligned) length:
#     len = (1 - alpha) * L2 + alpha * L1
# alpha = 0 (default) is the unmodified graph;
# alpha = 1 charges every diagonal what walking it around the corner would cost.
# It changes nothing on axis-aligned edges, where L1 == L2.
EDGE_METRIC_ALPHA = 0.0

# Valid node-type transitions in the building graph.
# Any transition not listed here gets type_weight=0.0 (beam killed).
VALID_TRANSITIONS = {
    'room':     {'room': 1.0, 'door': 1.0},
    'door':     {'room': 1.0, 'corridor': 1.0},
    'corridor': {'door': 1.0, 'corridor': 1.0},
}

_STEP_LOG_FIELDS = [
    "step", "segment", "action", "node", "neighbor", "current_type", "neighbor_type",
    "distance", "segment_distance", "score", "alignment", "alignment_before_rotation",
    "rotation_applied", "rotation_angle_deg", "new_rotation_angle_deg",
    "trajectory_similarity", "type_weight", "move_score", "new_score",
    "path_length", "path", "pdr_idx", "cumulative_dist",
]
_BEAM_LOG_FIELDS = [
    "step", "segment", "beam_rank", "score", "rotation_deg", "path_length",
    "current_node", "path", "recent_path", "pdr_idx", "current_time",
    "num_total_beams", "num_candidates", "num_pruned",
]
_BEAM_GEN_LOG_FIELDS = [
    "segment", "step", "origin", "status", "parent_current_node", "neighbor",
    "parent_score", "parent_path_length", "beam_full_path",
    "missing_distance", "available_pdr_distance",
    "edge_distance", "segment_distance", "alignment", "alignment_before_rotation",
    "rotation_applied", "parent_rotation_angle_deg", "new_rotation_angle_deg",
    "pdr_dir_original", "pdr_dir_rotated", "trajectory_similarity",
    "type_weight", "new_score", "new_normalized_score", "new_path_length",
]

class GraphWalker:
    def __init__(self, graph_json_path, pdr_csv_path, start_input):
        self.graph_json_path = graph_json_path
        self.pdr_csv_path = pdr_csv_path
        self.start_input = start_input  
        self.nodes = {}
        self.edges = {}
        self.trajectory = None
        self.node_path = []
        self.node_times = []  
        self.segment_log = []
        self.pdr_times = None
        self.hallway_neighbors = {}  # Pre-computed hallway neighbor cache
        self.distance_cache = {}  # Cache for computed distances
        self.error_over_time_log = []  # GT error tracking over time

        self.load_graph()
        self.load_pdr()
        self.start_node = self.resolve_start_node()

    def edge_length(self, src, tgt, euclid=None):
        """Edge length in pixels, with the corridor-diagonal correction applied."""
        v = self.nodes[tgt]['pos'] - self.nodes[src]['pos']
        l2 = float(np.linalg.norm(v)) if euclid is None else float(euclid)
        alpha = getattr(self, 'edge_metric_alpha', EDGE_METRIC_ALPHA)
        if alpha <= 0.0:
            return l2
        if self.nodes[src]['type'] != 'corridor' or self.nodes[tgt]['type'] != 'corridor':
            return l2
        return (1.0 - alpha) * l2 + alpha * float(abs(v[0]) + abs(v[1]))

    def load_graph(self):
        with open(self.graph_json_path, 'r') as f:
            data = json.load(f)

        for node in data.get('nodes', []):
            if 'id' in node and 'position' in node:
                self.nodes[node['id']] = {
                    'pos': np.array(node['position']),
                    'type': node.get('type', '').lower()
                }

        self.edge_distances = {}
        for edge in data.get('edges', []):
            src = edge['source']
            tgt = edge['target']
            # If edge has a 'distance' field, use it, else compute from node positions
            if 'distance' in edge:
                dist = edge['distance']
            else:
                dist = np.linalg.norm(self.nodes[tgt]['pos'] - self.nodes[src]['pos'])
            dist = self.edge_length(src, tgt, euclid=dist)
            self.edges.setdefault(src, []).append(tgt)
            self.edges.setdefault(tgt, []).append(src)
            self.edge_distances[(src, tgt)] = dist
            self.edge_distances[(tgt, src)] = dist

    def load_pdr(self):
        df = pd.read_csv(self.pdr_csv_path)
        self.trajectory = np.stack([df['x_px'], df['y_px']], axis=1)
        self.pdr_times = df['seconds_elapsed'].values

        # NOTE: step / cumulative distances are NOT computed here. An online
        # system cannot see future PDR samples, so we must not pre-aggregate
        # the whole trajectory before the walk starts. The arrays are filled
        # incrementally per segment inside walk() — and thus included in the
        # latency measurement — via _extend_pdr_cum_dist().
        n = len(self.trajectory)
        self.pdr_step_distances = np.zeros(n)
        self.pdr_cumulative_distances = np.zeros(n)
        self._cum_dist_high_water = 0  # highest index for which cum dist is valid

    def _extend_pdr_cum_dist(self, target_idx):
        """Extend pdr_cumulative_distances up to and including target_idx.

        Called at the start of each segment in walk() to mirror an online
        system that only knows PDR samples received so far. Each PDR index
        is processed exactly once across all calls, so total work is O(N)
        amortised over the whole trajectory — but the work is attributed
        to the segments that consume it.
        """
        n = len(self.trajectory)
        target_idx = min(int(target_idx), n - 1)
        while self._cum_dist_high_water < target_idx:
            i = self._cum_dist_high_water + 1
            step = float(np.linalg.norm(self.trajectory[i] - self.trajectory[i - 1]))
            self.pdr_step_distances[i] = step
            self.pdr_cumulative_distances[i] = self.pdr_cumulative_distances[i - 1] + step
            self._cum_dist_high_water = i

    def resolve_start_node(self):
        if isinstance(self.start_input, str) and self.start_input in self.nodes:
            return self.start_input
        elif isinstance(self.start_input, (tuple, list)) and len(self.start_input) == 2:
            anchor_px = np.array(self.start_input)
            closest = min(((nid, info) for nid, info in self.nodes.items()
                           if info['type'] in VALID_TRANSITIONS),
                          key=lambda item: np.linalg.norm(item[1]['pos'] - anchor_px))
            print(f"[INFO] Anchor mapped to closest node: {closest[0]}")
            return closest[0]
        else:
            raise ValueError("Invalid start input")

    def resolve_start_nodes(self, radius_px, max_nodes=8):
        """Candidate beam roots within `radius_px` of the start anchor.

        The initial pose carries error, so the single nearest node is not
        necessarily the right root: a metre of offset in a graph whose nodes sit
        ~0.9 m apart is enough to snap to a neighbour, and several metres can
        snap to the wrong corridor entirely. Returning every node inside the
        radius lets the beam search decide which root explains the trajectory.

        Returns [(node_id, distance_px), ...] nearest first. The nearest node is
        always included, so radius_px <= 0 reproduces resolve_start_node().
        """
        if isinstance(self.start_input, str) and self.start_input in self.nodes:
            return [(self.start_input, 0.0)]
        anchor_px = np.array(self.start_input, dtype=float)
        ranked = sorted(
            ((nid, float(np.linalg.norm(info['pos'] - anchor_px)))
             for nid, info in self.nodes.items()
             # roots only on node types the walker can move from (skips e.g. 'outside')
             if info['type'] in VALID_TRANSITIONS),
            key=lambda x: x[1])
        out = [r for r in ranked if r[1] <= radius_px][:max_nodes]
        if not out:
            out = ranked[:1]
        return out

    def merge_states(self, ranked, beam_width, mode="node", cell_m=1.0,
                     resolution=None, rot_bucket_deg=15.0, per_state=1, backfill=False):
        """Keep only the best-scoring hypothesis per state, then truncate.

        A beam of 50 on these graphs typically holds only ~4 spatially distinct
        interpretations: the rest are duplicates of the same place reached by slightly
        different node sequences, which is wasted capacity. Ranked must already be
        sorted by score, so the first hypothesis seen for a state is its best one.

            node       one hypothesis per graph node (classic beam-search state merging)
            node_prev  also keyed on the previous node, so a state reached from two
                       directions keeps both
            node_rot   also keyed on the drift estimate, bucketed
            cell       keyed on a position cell in metres and the bucketed drift, so
                       near-duplicate nodes of a dense lattice collapse together

        per_state caps how many hypotheses a state may keep rather than collapsing it to
        one. The score is a moving average over recent history, so two hypotheses at the
        same node are not interchangeable and the lower-scoring one sometimes wins later;
        a cap of 2-3 bounds the duplicates without discarding that hedge.

        backfill makes merging a re-ordering rather than a reduction: once the distinct
        states are in, any slots still free are refilled with the best hypotheses that
        were merged away. It matters because the beam is not always full -- candidates
        outnumber the slots on only 61% of pruning steps on a dense graph and 38% on a
        sparse one -- and on the steps where nothing would have been truncated, plain
        merging shrinks the beam and discards hedges for no gain.
        """
        kept, dropped, seen = [], [], {}
        for beam in ranked:
            path, _tidx, _score, rot = beam
            node = path[-1]
            if mode == "node_prev":
                key = (node, path[-2] if len(path) > 1 else None)
            elif mode == "node_rot":
                key = (node, int(round(np.degrees(rot) / rot_bucket_deg)))
            elif mode == "cell":
                p = self.nodes[node]['pos'] * (resolution or 1.0)
                key = (int(p[0] // cell_m), int(p[1] // cell_m),
                       int(round(np.degrees(rot) / rot_bucket_deg)))
            else:
                key = (node,)
            n = seen.get(key, 0)
            if n >= per_state:
                if backfill:
                    dropped.append(beam)
                continue
            seen[key] = n + 1
            kept.append(beam)
            if len(kept) >= beam_width:
                break
        if backfill and len(kept) < beam_width and dropped:
            kept.extend(dropped[:beam_width - len(kept)])
            kept.sort(key=lambda b: b[2], reverse=True)
        return kept

    def compute_beam_rotation(self, path, time_indices, lookback_distance=None, n_edges=1,
                              chord_m=None, resolution=None):
        """Per-hypothesis heading offset: the angle from the recent trajectory stretch to
        the corresponding chord of the committed path.

        The window is a count of edges (n_edges; the default configuration uses 5) or a
        physical chord length (chord_m). An edge count depends on how the graph was
        drawn: five edges span 2.0 m on a finely sampled graph and 12.3 m on a coarse
        one. chord_m walks back along the committed path until that many metres of it
        are covered, which keeps the window the same whatever the node spacing.
        """
        if len(path) < 2 or len(time_indices) < 2:
            return 0.0
        if chord_m is not None and resolution and getattr(self, 'chord_per_graph', False):
            # Metres as the stated parameter, edges as the mechanism: the count is fixed
            # once per graph from its own median edge length, so the window never wobbles
            # between 4, 5 and 6 edges from one expansion to the next. That wobble is not
            # a smaller effect than the parameterisation -- on the curated graphs a
            # per-step metre window matches the edge count on 50 of 152 sessions and
            # flips a pruning decision on a handful, one of which cost 21 m.
            if getattr(self, '_chord_edges', None) is None:
                lens = [float(np.linalg.norm(self.nodes[a_]['pos'] - self.nodes[b_]['pos']))
                        for a_, nbrs in self.edges.items() for b_ in nbrs
                        if a_ in self.nodes and b_ in self.nodes]
                med = float(np.median(lens)) * resolution if lens else 1.0
                self._chord_edges = max(2, int(round(chord_m / max(med, 1e-6))))
            n_edges = self._chord_edges
        elif chord_m is not None and resolution:
            target_px, acc, k = chord_m / resolution, 0.0, 0
            while k < min(len(path), len(time_indices)) - 1 and acc < target_px:
                a_, b_ = path[-1 - k], path[-2 - k]
                acc += float(np.linalg.norm(self.nodes[a_]['pos'] - self.nodes[b_]['pos']))
                k += 1
            n_edges = max(1, k)
        n_edges = min(n_edges, len(path) - 1, len(time_indices) - 1)
        
        # Get the last committed graph edge direction
        prev_node = path[-1 - n_edges]
        curr_node = path[-1]
        graph_edge = self.nodes[curr_node]['pos'] - self.nodes[prev_node]['pos']
        graph_edge_dist = np.linalg.norm(graph_edge)
        
        if graph_edge_dist < 1e-6:
            return 0.0
        
        graph_edge_dir = graph_edge / graph_edge_dist
        
        # Get the corresponding PDR segment (same distance as the graph edge)
        curr_pdr_idx = time_indices[-1]
        prev_pdr_idx = time_indices[-1 - n_edges]
        
        # PDR direction over this same segment
        pdr_edge = self.trajectory[curr_pdr_idx] - self.trajectory[prev_pdr_idx]
        pdr_edge_dist = np.linalg.norm(pdr_edge)
        
        if pdr_edge_dist < 1e-6:
            return 0.0
        
        pdr_edge_dir = pdr_edge / pdr_edge_dist
        
        # Calculate rotation angle from PDR direction to graph direction
        cos_theta_raw = np.dot(pdr_edge_dir, graph_edge_dir)
        sin_theta_raw = pdr_edge_dir[0] * graph_edge_dir[1] - pdr_edge_dir[1] * graph_edge_dir[0]
        
        # Use arctan2 for angle calculation
        theta = np.arctan2(sin_theta_raw, cos_theta_raw)
        
        return theta

    def apply_rotation(self, direction, rotation_angle):
        cos_theta = np.cos(rotation_angle)
        sin_theta = np.sin(rotation_angle)
        rotation_matrix = np.array([
            [cos_theta, -sin_theta],
            [sin_theta, cos_theta]
        ])
        return rotation_matrix @ direction

    def precompute_hallway_neighbors(self, radius_px=70.0):
        """Pre-compute hallway neighbors for all corridor nodes to avoid O(N) lookups. """
        print(f"[INFO] Pre-computing hallway neighbors with radius {radius_px:.1f}px...")
        
        corridor_nodes = [node_id for node_id, info in self.nodes.items() 
                         if info['type'] == 'corridor']
        
        for node_id in corridor_nodes:
            current_pos = self.nodes[node_id]['pos']
            neighbors = []
            
            for other_id in corridor_nodes:
                if other_id == node_id:
                    continue
                    
                distance = np.linalg.norm(self.nodes[other_id]['pos'] - current_pos)
                if distance <= radius_px:
                    neighbors.append(other_id)
            
            self.hallway_neighbors[node_id] = neighbors
        
        total_connections = sum(len(neighbors) for neighbors in self.hallway_neighbors.values())
        print(f"[INFO] Pre-computed {total_connections} hallway connections for {len(corridor_nodes)} corridor nodes")

    def get_hallway_neighbors(self, node_id):
        """Get pre-computed hallway neighbors for a node."""
        return self.hallway_neighbors.get(node_id, [])

    def compute_trajectory_similarity(self, node_path, time_indices, lookback_distance=50.0, use_full_trajectory=False,
                                      mode="mixed", short_value=1.0, eff_weight=0.6):
        """Compute similarity between PDR trajectory and graph path.
        
        Args:
            node_path: List of node IDs representing the path.
            time_indices: List of PDR trajectory indices corresponding to each node.
            lookback_distance: Distance in pixels to look back for comparison (ignored if use_full_trajectory=True).
            use_full_trajectory: If True, use the entire trajectory from start instead of lookback window.
            
        Returns:
            similarity_score: Float between 0 and 1, where 1 is perfect alignment.
        """
        
        if len(node_path) < 2 or len(time_indices) < 2:
            return short_value  # No trajectory to compare yet
            
        # Get the current PDR position and work backwards
        current_pdr_idx = time_indices[-1]
        current_pdr_pos = self.trajectory[current_pdr_idx]
        
        if use_full_trajectory:
            # Use the entire trajectory from the start
            pdr_start_idx = time_indices[0]
        else:
            # Adaptive lookback distance based on recent movement speed
            recent_pdr_movement = 0.0
            if len(time_indices) >= 3:
                recent_start_idx = time_indices[-3]
                recent_pdr_movement = self.pdr_cumulative_distances[current_pdr_idx] - self.pdr_cumulative_distances[recent_start_idx]
                # Scale lookback distance based on recent movement (more lookback for faster movement)
                adaptive_lookback = min(lookback_distance * 2.0, lookback_distance + recent_pdr_movement * 0.5)
                # adaptive_lookback = lookback_distance
            else:
                adaptive_lookback = lookback_distance
            
            # Find PDR indices within adaptive lookback distance
            pdr_start_idx = current_pdr_idx
            target_dist = self.pdr_cumulative_distances[current_pdr_idx] - adaptive_lookback
            
            while (pdr_start_idx > 0 and 
                   self.pdr_cumulative_distances[pdr_start_idx] > target_dist):
                pdr_start_idx -= 1
            
        if pdr_start_idx >= current_pdr_idx:
            return short_value  # Not enough PDR data
            
        # Extract PDR trajectory segment
        pdr_segment = self.trajectory[pdr_start_idx:current_pdr_idx+1]
        
        # Find corresponding graph path segment
        if use_full_trajectory:
            # Use the entire graph path
            graph_positions = [self.nodes[node_id]['pos'] for node_id in node_path if node_id in self.nodes]
        else:
            # Work backwards through the node path to cover similar distance
            graph_positions = []
            accumulated_dist = 0.0
            
            for i in range(len(node_path) - 1, -1, -1):
                node_id = node_path[i]
                if node_id in self.nodes:
                    graph_positions.insert(0, self.nodes[node_id]['pos'])
                    
                    # Calculate distance to previous node
                    if i > 0:
                        prev_node = node_path[i-1]
                        if prev_node in self.nodes:
                            dist = np.linalg.norm(self.nodes[node_id]['pos'] - self.nodes[prev_node]['pos'])
                            accumulated_dist += dist
                            
                            if accumulated_dist >= adaptive_lookback:
                                break
        
        if len(graph_positions) < 2:
            return short_value
            
        graph_positions = np.array(graph_positions)
        
        # Compute displacement vectors
        pdr_displacement = pdr_segment[-1] - pdr_segment[0]
        graph_displacement = graph_positions[-1] - graph_positions[0]
        
        # Compute cumulative distance vs displacement ratio for both trajectories
        pdr_cum_dist = np.sum(np.linalg.norm(pdr_segment[1:] - pdr_segment[:-1], axis=1))
        pdr_displacement_dist = np.linalg.norm(pdr_displacement)
        pdr_efficiency = pdr_displacement_dist / (pdr_cum_dist + 1e-6)
        
        graph_cum_dist = np.sum(np.linalg.norm(graph_positions[1:] - graph_positions[:-1], axis=1))
        graph_displacement_dist = np.linalg.norm(graph_displacement)
        graph_efficiency = graph_displacement_dist / (graph_cum_dist + 1e-6)
        
        # Efficiency similarity (penalizes loops and oscillations)
        efficiency_similarity = 1.0 - abs(pdr_efficiency - graph_efficiency)
        efficiency_similarity = max(0.0, efficiency_similarity)
        
        # Direction similarity (compare overall displacement directions)  
        direction_similarity = 1.0
        if pdr_displacement_dist > 1e-6 and graph_displacement_dist > 1e-6:
            pdr_dir = pdr_displacement / pdr_displacement_dist
            graph_dir = graph_displacement / graph_displacement_dist
            direction_similarity = (np.dot(pdr_dir, graph_dir) + 1.0) / 2.0  # Map [-1,1] to [0,1]
        
        # mode (experimental): "efficiency" or "direction" isolates one component
        if mode == "efficiency":
            similarity_score = efficiency_similarity
        elif mode == "direction":
            similarity_score = direction_similarity
        else:
            # eff_weight (default 0.6) is the efficiency share of sigma; the rest is direction
            similarity_score = eff_weight * efficiency_similarity + (1.0 - eff_weight) * direction_similarity
        
        return max(0.0, min(1.0, similarity_score))

    def plot_path(self, graph_name, traj_name, out_folder):
        print("\nPlotting GraphWalker result...")

        floorplan_path = paths.plan_image(graph_name)
        if not os.path.exists(floorplan_path):
            print(f"[WARN] Floorplan image not found at {floorplan_path}")
            return

        img = plt.imread(floorplan_path)
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(img)

        # === Draw edges first ===
        for src, targets in self.edges.items():
            for tgt in targets:
                if src not in self.nodes or tgt not in self.nodes:
                    continue
                if self.nodes[src]['type'] not in ["room", "door", "corridor"]:
                    continue
                if self.nodes[tgt]['type'] not in ["room", "door", "corridor"]:
                    continue
                x0, y0 = self.nodes[src]["pos"]
                x1, y1 = self.nodes[tgt]["pos"]
                ax.plot([x0, x1], [y0, y1], color='black', linewidth=0.5, alpha=0.3)

        # === Node type rendering ===
        type_colors = {"room": "red", "door": "blue", "corridor": "orange"}
        type_sizes = {"room": 6, "door": 4, "corridor": 2.5}
        for node_id, info in self.nodes.items():
            if info["type"] not in type_colors:
                continue
            x, y = info["pos"]
            ax.plot(x, y, 'o',
                    color=type_colors[info["type"]],
                    markersize=type_sizes[info["type"]],
                    alpha=0.8,
                    markeredgecolor='black',
                    markeredgewidth=0.3)

        # === Walked path highlighting ===
        path_color = "#6a0dad"      # distinct purple
        start_color = "#228B22"     # forest green
        end_color = "#008B8B"       # dark cyan

        if self.node_path and len(self.node_path) >= 1:
            # --- Draw path edges ---
            for i in range(len(self.node_path) - 1):
                n1 = self.node_path[i]
                n2 = self.node_path[i + 1]
                if n1 in self.nodes and n2 in self.nodes:
                    x1, y1 = self.nodes[n1]["pos"]
                    x2, y2 = self.nodes[n2]["pos"]
                    ax.plot([x1, x2], [y1, y2], color=path_color, linewidth=2.0, zorder=8)

            # --- Draw path nodes ---
            for idx, nid in enumerate(self.node_path):
                if nid not in self.nodes:
                    continue
                x, y = self.nodes[nid]["pos"]
                ntype = self.nodes[nid]["type"]
                base_size = type_sizes.get(ntype, 3)
                size = base_size + 1  # increment size

                if idx == 0:
                    ax.plot(x, y, 'o', color=start_color, markersize=7, zorder=10)
                elif idx == len(self.node_path) - 1:
                    ax.plot(x, y, 'o', color=end_color, markersize=7, zorder=10)
                else:
                    ax.plot(x, y, 'o', color=path_color, markersize=size, zorder=9)

        # === Legend ===
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', label='Room Node',
                markerfacecolor='red', markersize=6),
            Line2D([0], [0], marker='o', color='w', label='Door Node',
                markerfacecolor='blue', markersize=6),
            Line2D([0], [0], marker='o', color='w', label='Corridor Node',
                markerfacecolor='orange', markersize=6),
            Line2D([0], [0], marker='o', color='w', label='Start Node',
                markerfacecolor=start_color, markersize=6),
            Line2D([0], [0], marker='o', color='w', label='Path Node',
                markerfacecolor=path_color, markersize=6),
            Line2D([0], [0], marker='o', color='w', label='End Node',
                markerfacecolor=end_color, markersize=6),
        ]
        ax.legend(handles=legend_elements, fontsize=8, loc='lower center',
                bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)

        ax.set_title(f"GraphWalker Path on Graph: {graph_name}", fontsize=12)
        ax.axis('off')

        out_path = os.path.join(out_folder, "walker_plot.png")
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"    [SAVED] Path visualization saved to: {out_path}")





