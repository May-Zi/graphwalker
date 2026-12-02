#!/usr/bin/env python3
"""Run GraphWalker on the sessions listed in a session-list CSV.

The walker (GraphWalkerOnline) reads each session's raw SensorLogger IMU and
runs RoNIN in-process, 5 s at a time, aligning the odometry to the floor-plan
graph as it goes. Inputs come from the dataset (graphwalker/paths.py,
INDOOR_WALKS_DATA); outputs go to GRAPHWALKER_OUTPUT (default ./outputs):

    online/<graph>/<session>/    node paths, evaluation, latency, plot
    graph_visualization/         floor-plan and ground-truth plots
    batches/                     batch summary and optional composite image

Usage:
    python run_graphwalker.py batch_FF_1.csv run1 [graph.json] [--batch-plot]
    python run_graphwalker.py batch_FF_1.csv run1 --quiet --no-plots   # one line per session, no figures
"""
import argparse
import contextlib
import csv
import gc
import io
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from graphwalker import paths
from graphwalker.evaluate_path import evaluate_path
from graphwalker.graph_walker_online import GraphWalkerOnline
from graphwalker.utils import check_graph_files, get_all_nodes_with_positions
from graphwalker.visualize_graph import (generate_ground_truth_plots, visualize_graph,
                                         visualize_graph_with_labels)

ONLINE_RESULTS_ROOT = paths.output_dir("online")
GRAPH_VIZ_ROOT = paths.output_dir("graph_visualization")
BATCH_ROOT = paths.output_dir("batches")


def file_exists(path):
    return os.path.exists(path) and os.path.isfile(path)


def parse_input_value(input_value, all_nodes):
    input_value = input_value.strip()
    if input_value.startswith("(") and input_value.endswith(")"):
        parts = input_value.strip("()").split(",")
        return [int(p.strip()) for p in parts]
    elif input_value in all_nodes:
        return all_nodes[input_value]
    else:
        return input_value


def run_pipeline(graph_filename, trajectory_filename, start_input=None, facing_input=None, debug=False,
                 beam_width=None, segment_duration=None, hallway_radius_m=None,
                 trajectory_lookback_m=None, use_full_trajectory=None, plots=True):
    """Run and evaluate one session. Returns evaluate_path's results, or None on failure."""
    print("\n============================================")
    print(f"Running ONLINE pipeline for: {graph_filename} | {trajectory_filename}")
    print("============================================\n")

    graph_json_path = paths.graph_json(graph_filename)
    graph_base = os.path.splitext(os.path.basename(graph_filename))[0]
    traj_base = os.path.splitext(trajectory_filename)[0]
    raw_imu_dir = paths.imu_dir(traj_base)

    if not check_graph_files(graph_filename, trajectory_filename):
        return None
    if plots:
        generate_ground_truth_plots(trajectory_filename, graph_filename)

    if not os.path.isdir(raw_imu_dir):
        print(f"[ERROR] Raw IMU folder not found at: {raw_imu_dir}")
        return
    for required in ("TotalAcceleration.csv", "Gyroscope.csv", "Orientation.csv"):
        if not file_exists(os.path.join(raw_imu_dir, required)):
            print(f"[ERROR] Required IMU file missing: {required} in {raw_imu_dir}")
            return

    labeled_path = os.path.join(GRAPH_VIZ_ROOT, graph_base, f"{graph_base}_with_labels.png")
    if not plots:
        pass
    elif not file_exists(labeled_path):
        visualize_graph_with_labels(graph_filename)
    else:
        print(f"[INFO] Labeled graph plot already exists, skipping.")

    interactive_path = os.path.join(GRAPH_VIZ_ROOT, graph_base, f"{graph_base}_interactive.html")
    if not plots:
        pass
    elif not file_exists(interactive_path):
        try:
            from graphwalker.visualize_graph import visualize_graph_plotly
            interactive_path = visualize_graph_plotly(graph_filename)
            print(f"[INFO] Interactive graph available at: {interactive_path}")
        except Exception as e:
            print(f"[WARN] Interactive visualization failed: {e}")
    else:
        print(f"[INFO] Interactive graph already exists, skipping.")

    all_nodes = get_all_nodes_with_positions(graph_json_path)
    room_nodes = {k: v for k, v in all_nodes.items() if k.startswith("room")}

    # Anchor (start) point
    if start_input is None:
        print("\nYou can choose an anchor point in one of two ways:")
        print("  - Enter a node ID (e.g., 'room_2' or 'r2c_door_5') from the graph")
        print("  - OR enter pixel coordinates in the format: x,y (e.g., 530,405)")
        print("\n[INFO] Common room node IDs (for visual help):")
        print(", ".join(room_nodes.keys()))

        anchor_px = None
        while anchor_px is None:
            user_input = input("\nEnter node ID or x,y position as anchor: ").strip()
            if user_input in all_nodes:
                anchor_px = all_nodes[user_input]
                print(f"     [INPUT] Using anchor node: {user_input} at position {anchor_px}\n")
            else:
                try:
                    parts = [int(p.strip()) for p in user_input.split(",")]
                    if len(parts) == 2:
                        anchor_px = parts
                        print(f"     [INPUT] Using manual anchor point: {anchor_px}\n")
                    else:
                        print("     [ERROR] Invalid format. Use node ID or 'x,y'")
                except Exception:
                    print("     [ERROR] Invalid input. Try again with a valid node ID or x,y format.")
    else:
        parsed_start = parse_input_value(start_input, all_nodes)
        anchor_px = parsed_start if isinstance(parsed_start, list) else all_nodes.get(parsed_start, parsed_start)
        print(f"     [BATCH INPUT] Using anchor: {start_input} → {anchor_px}\n")

    # Facing point (direction anchor) — required for the first-segment global rotation
    if facing_input is None:
        print("\nTo estimate the correct orientation, please specify the direction you were facing at the start.")
        facing_point = None
        while facing_point is None:
            user_input = input("\nEnter node ID or x,y position you were facing: ").strip()
            if user_input in all_nodes:
                facing_point = all_nodes[user_input]
                print(f"     [INPUT] Facing node: {user_input} at {facing_point}\n")
            else:
                try:
                    parts = [int(p.strip()) for p in user_input.split(",")]
                    if len(parts) == 2:
                        facing_point = parts
                        print(f"     [INPUT] Manual facing direction: {facing_point}\n")
                    else:
                        print("     [ERROR] Invalid format. Use node ID or 'x,y'")
                except Exception:
                    print("     [ERROR] Invalid input. Try again with a valid node ID or x,y format.")
    else:
        parsed_facing = parse_input_value(facing_input, all_nodes)
        facing_point = parsed_facing if isinstance(parsed_facing, list) else all_nodes.get(parsed_facing, parsed_facing)
        print(f"     [BATCH INPUT] Using facing: {facing_input} → {facing_point}\n")

    graph_viz_path = os.path.join(GRAPH_VIZ_ROOT, graph_base, f"{graph_base}_viz.png")
    if not plots:
        pass
    elif not file_exists(graph_viz_path):
        try:
            print("\nVisualizing graph over floorplan...")
            visualize_graph(graph_filename)
        except Exception as e:
            print(f"Error during graph visualization: {e}")
            return
    else:
        print(f"[INFO] Graph viz already exists, skipping.")

    resolution = paths.resolution_for_graph(graph_filename)
    print(f"[INFO] Using resolution: {resolution}")

    results_dir = os.path.join(ONLINE_RESULTS_ROOT, graph_base, traj_base)
    os.makedirs(results_dir, exist_ok=True)

    try:
        print("\nRunning GraphWalkerOnline on raw IMU stream...")
        walker = GraphWalkerOnline(
            graph_json_path=graph_json_path,
            raw_imu_dir=raw_imu_dir,
            start_input=anchor_px,
            direction_anchor_px=facing_point,
            resolution=resolution,
        )
        gt_csv_path = paths.ground_truth_csv(traj_base)
        walk_kwargs = {
            "resolution": resolution,
            "gt_csv_path": gt_csv_path,
            "debug": debug,
            "save_folder": ONLINE_RESULTS_ROOT,
            "plot": plots,
        }
        if beam_width is not None:
            walk_kwargs["beam_width"] = beam_width
        if segment_duration is not None:
            walk_kwargs["segment_duration"] = segment_duration
        if hallway_radius_m is not None:
            walk_kwargs["hallway_radius_m"] = hallway_radius_m
        if trajectory_lookback_m is not None:
            walk_kwargs["trajectory_lookback_m"] = trajectory_lookback_m
        if use_full_trajectory is not None:
            walk_kwargs["use_full_trajectory"] = use_full_trajectory
        walker.walk(**walk_kwargs)
    except Exception as e:
        print(f"[WARN] GraphWalkerOnline failed: {e}")
        import traceback
        traceback.print_exc()
        return None

    print("\nRunning Path Evaluation...")
    try:
        results = evaluate_path(graph_filename, trajectory_filename, resolution,
                                results_dir=results_dir)
    except Exception as e:
        print(f"[WARN] evaluate_path failed: {e}")
        results = None

    print("\nPipeline completed for: ", graph_filename, "|", trajectory_filename)
    return results


def session_line(i, n, graph, session, results, log):
    """One summary line per session (--quiet); on failure, the log's error lines."""
    name = f"[{i}/{n}] {os.path.splitext(graph)[0]}/{os.path.splitext(session)[0]}"
    if results is None:
        errors = [l.strip() for l in log.splitlines() if "ERROR" in l or "WARN" in l]
        return f"{name}  failed: " + ("; ".join(errors[-3:]) or "see the full log (run without --quiet)")
    lat = parse_latency_file(os.path.join(ONLINE_RESULTS_ROOT, os.path.splitext(graph)[0],
                                          os.path.splitext(session)[0], "latency.txt")) or {}
    line = (f"{name}  mean error {results['mean_dist_error_m']:.2f} m, "
            f"end match {'yes' if results['end_match'] else 'no'}")
    if "Latency Ratio" in lat:
        line += f", latency ratio {lat['Latency Ratio']:.2f}"
    return line


def plot_batch(batch_list, batch_plot_name, max_per_plot=8, quality=85, max_height=600):
    print("\n[INFO] Batch plotting in progress...")

    valid_rows = []
    for (graph_filename, trajectory_filename) in batch_list:
        gt_img_path = os.path.join(GRAPH_VIZ_ROOT, trajectory_filename,
                                   f"{trajectory_filename}_ground_truth.png")
        out_img_path = os.path.join(ONLINE_RESULTS_ROOT, graph_filename, trajectory_filename, "walker_plot.png")

        if not file_exists(gt_img_path):
            print(f"[ERROR] Ground Truth image not found at: {gt_img_path}")
            continue
        if not file_exists(out_img_path):
            print(f"[ERROR] GraphWalkerOnline output image not found at: {out_img_path}")
            continue
        valid_rows.append((gt_img_path, out_img_path))

    if not valid_rows:
        print("[WARN] No images to combine.")
        return

    out_dir = BATCH_ROOT
    os.makedirs(out_dir, exist_ok=True)
    num_parts = (len(valid_rows) + max_per_plot - 1) // max_per_plot

    for part_idx in range(num_parts):
        chunk = valid_rows[part_idx * max_per_plot: (part_idx + 1) * max_per_plot]

        row_images = []
        for (gt_path, out_path) in chunk:
            gt_img = Image.open(gt_path).convert("RGB")
            out_img = Image.open(out_path).convert("RGB")

            target_height = min(max(gt_img.height, out_img.height), max_height)
            scaled = []
            for img in (gt_img, out_img):
                scale = target_height / img.height
                resized = img.resize((int(img.width * scale), target_height), Image.LANCZOS)
                img.close()
                scaled.append(resized)

            total_width = sum(img.width for img in scaled)
            row = Image.new('RGB', (total_width, target_height))
            x = 0
            for img in scaled:
                row.paste(img, (x, 0))
                x += img.width
                img.close()
            row_images.append(row)

        total_height = sum(r.height for r in row_images)
        max_width = max(r.width for r in row_images)
        final_img = Image.new('RGB', (max_width, total_height))
        y = 0
        for row in row_images:
            final_img.paste(row, (0, y))
            y += row.height
            row.close()

        out_filename = (
            f'{out_dir}/{batch_plot_name}_part{part_idx + 1}.jpg'
            if num_parts > 1 else
            f'{out_dir}/{batch_plot_name}.jpg'
        )
        final_img.save(out_filename, 'JPEG', quality=quality, optimize=True)
        final_img.close()
        print(f"   [SAVED] Batch plot saved to: {out_filename}")

    print(f"\n[INFO] Batch plotting completed. Created {num_parts} image(s).")


def parse_evaluation_file(filepath):
    metrics = {}
    if not os.path.exists(filepath):
        return None

    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("===") or not line:
                continue

            if ":" in line:
                parts = line.split(":", 1)
                key = parts[0].strip()
                rest = parts[1].strip()

                if "End Node Distance (path)" in key and "hops" in rest:
                    tokens = rest.split()
                    try:
                        hop_count = float(tokens[0]) if tokens[0] not in ["No", "path"] else float('inf')
                        metrics["End Node Distance (hops)"] = hop_count
                        if len(tokens) >= 3 and tokens[2].endswith('m'):
                            meter_dist = float(tokens[2].rstrip('m,'))
                            metrics["End Node Distance (path)"] = meter_dist
                    except (ValueError, IndexError):
                        continue
                elif "End Node Distance (direct)" in key:
                    tokens = rest.split()
                    try:
                        if tokens[0].endswith('m'):
                            meter_dist = float(tokens[0].rstrip('m'))
                            metrics["End Node Distance (direct)"] = meter_dist
                    except (ValueError, IndexError):
                        continue
                else:
                    tokens = rest.split()
                    try:
                        val = float(tokens[0])
                        metrics[key] = val
                    except ValueError:
                        continue

    return metrics if metrics else None


def parse_latency_file(filepath):
    latency_metrics = {}
    if not os.path.exists(filepath):
        return None

    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("==="):
                continue

            if ":" in line:
                parts = line.split(":", 1)
                key = parts[0].strip()
                rest = parts[1].strip()

                tokens = rest.split()
                try:
                    val = float(tokens[0])
                    latency_metrics[key] = val
                except ValueError:
                    continue

    return latency_metrics if latency_metrics else None


def evaluate_batch(batch_list, batch_plot_name):
    print("\n[INFO] Batch evaluation in progress...")
    all_metrics = {}
    all_latency_metrics = {}
    excluded_trajectories = []

    for (graph_base, trajectory_filename) in batch_list:
        traj_base = os.path.splitext(trajectory_filename)[0]
        eval_path = os.path.join(ONLINE_RESULTS_ROOT, graph_base, traj_base, "evaluation_results.txt")
        latency_path = os.path.join(ONLINE_RESULTS_ROOT, graph_base, traj_base, "latency.txt")

        metrics = parse_evaluation_file(eval_path)
        latency_metrics = parse_latency_file(latency_path)

        if metrics and "End Node Distance (hops)" in metrics:
            end_node_hops = metrics["End Node Distance (hops)"]
            if np.isinf(end_node_hops):
                excluded_trajectories.append(trajectory_filename)
                print(f"[EXCLUDE] Skipping {trajectory_filename} due to infinite End Node Distance (disconnected graph)")
                continue

        if metrics:
            for k, v in metrics.items():
                all_metrics.setdefault(k, []).append(v)
        else:
            print(f"[WARN] No evaluation metrics found for {trajectory_filename}")

        if latency_metrics:
            for k, v in latency_metrics.items():
                all_latency_metrics.setdefault(k, []).append(v)
        else:
            print(f"[WARN] No latency metrics found for {trajectory_filename}")

    if not all_metrics and not all_latency_metrics:
        print("[ERROR] No evaluation or latency results found in batch.")
        return

    print("\n=== Batch Evaluation Summary ===")
    batch_size = len(batch_list)
    summary_lines = [f"=== Batch Evaluation Summary (n = {batch_size}) ===\n"]

    units = {
        "Mean Distance Error": "meters",
        "RMSE Distance Error": "meters",
        "Median Distance Error": "meters",
        "Max Distance Error": "meters",
        "Path Length (GT)": "meters",
        "Path Length (Predicted)": "meters",
        "Path Length Ratio": "",
        "Ground Truth Recall": "(within 1m)",
        "Normalized Edit Distance": "",
        "Semantic Deviation Index (SDI)": "",
        "Topological Edit Distance": "",
        "Transition Match Ratio": "",
        "Start Node Match": "",
        "End Node Match": "",
        "Start Node Distance": "meters",
        "Start Node Distance (hops)": "hops",
        "End Node Distance (path)": "meters",
        "End Node Distance (direct)": "meters",
        "End Node Distance (hops)": "hops",
        "Execution Time": "seconds",
        "PDR Duration": "seconds",
        "IMU Duration": "seconds",
        "Latency Ratio": "",
    }
    for k, values in {**all_metrics, **all_latency_metrics}.items():
        arr = np.array(values)
        unit = units.get(k, "")
        unit_str = f" {unit}" if unit else ""
        if len(arr) == 1:
            line = f"{k:30s}: {arr[0]:.3f}{unit_str} (single run)"
        else:
            mean = np.mean(arr)
            std = np.std(arr)
            line = f"{k:30s}: {mean:.3f} ± {std:.3f}{unit_str} (mean ± std)"
        print(line)
        summary_lines.append(line)

    out_path = os.path.join(BATCH_ROOT, f"{batch_plot_name}_evaluation_summary.txt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(summary_lines))
    print(f"\n[INFO] Saved batch evaluation summary → {out_path}")


def main():
    parser = argparse.ArgumentParser(description="GraphWalkerOnline batch runner (raw IMU + RoNIN per 5s segment)")
    parser.add_argument("batch_file", help="Session-list CSV: a path, or a name in the dataset's sessions/ (e.g. batch_FF_1.csv)")
    parser.add_argument("plot_name", help="Name of the resulting batch plot (e.g., 'batch1_plot')")
    parser.add_argument("graph_name", nargs='?', default=None,
                        help="Optional graph JSON override (e.g., 'cs_cor.json'). Defaults to the CSV's JSON Name column.")
    parser.add_argument("--debug", action="store_true",
                        help="Save verbose debug CSVs (walker_debug, beam_debug, beam_generation_debug)")
    parser.add_argument("--beam-width", type=int, default=None)
    parser.add_argument("--segment-duration", type=float, default=None)
    parser.add_argument("--hallway-radius", type=float, default=None)
    parser.add_argument("--trajectory-lookback", type=float, default=None)
    parser.add_argument("--use-full-trajectory", action="store_true", default=None)
    parser.add_argument("--batch-plot", action="store_true",
                        help="Generate batch composite JPEG after all runs")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip all figures (graph, ground-truth and walker plots); much faster")
    parser.add_argument("--quiet", action="store_true",
                        help="Print one line per session instead of the full log")
    args = parser.parse_args()

    batch_plot_name = args.plot_name
    batch_filename = args.batch_file
    graph_filename = args.graph_name

    batch_csv_path = paths.session_list(batch_filename)
    if not os.path.isfile(batch_csv_path):
        batch_csv_path = None

    batch_list = []
    if batch_csv_path:
        print(f"[INFO] Batch CSV detected: {batch_csv_path}")
        with open(batch_csv_path, 'r') as f:
            rows = [r for r in csv.DictReader(f) if r['Include'].strip() == '1']
        for i, row in enumerate(rows, 1):
            row_graph = graph_filename or row['JSON Name'].strip()
            trajectory_filename = row['Trajectory Name'].strip()
            start_input = row['Starting Node Location'].strip()
            facing_input = row['Direction Anchor'].strip()

            batch_list.append((row_graph.replace(".json", ""),
                               trajectory_filename.replace(".npy", "")))

            run = lambda: run_pipeline(row_graph, trajectory_filename, start_input, facing_input,
                                       debug=args.debug,
                                       beam_width=args.beam_width,
                                       segment_duration=args.segment_duration,
                                       hallway_radius_m=args.hallway_radius,
                                       trajectory_lookback_m=args.trajectory_lookback,
                                       use_full_trajectory=args.use_full_trajectory,
                                       plots=not args.no_plots)
            if args.quiet:
                log = io.StringIO()
                with contextlib.redirect_stdout(log):
                    results = run()
                print(session_line(i, len(rows), row_graph, trajectory_filename, results,
                                   log.getvalue()), flush=True)
            else:
                run()
            gc.collect()
            plt.close('all')

        if args.batch_plot and args.no_plots:
            print("[INFO] --batch-plot needs the per-session figures; skipped with --no-plots.")
        elif args.batch_plot:
            plot_batch(batch_list, batch_plot_name)
        elif not args.quiet:
            print("[INFO] Skipping batch plot (use --batch-plot to enable).")

        if batch_list:
            evaluate_batch(batch_list, batch_plot_name)
        print("\n[INFO] Batch processing completed.")
    else:
        print(f"[ERROR] Batch CSV not found at {batch_filename}.")
        sys.exit(1)


if __name__ == "__main__":
    main()
