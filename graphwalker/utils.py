"""Small helpers for the runner: input checks and graph node positions."""
import json
import os

from . import paths


def check_graph_files(graph_filename, trajectory_filename):
    """True if the graph JSON and the session's ground-truth CSV both exist."""
    graph_path = paths.graph_json(graph_filename)
    ground_truth_path = paths.ground_truth_csv(os.path.splitext(trajectory_filename)[0])

    all_ok = True
    if not os.path.isfile(graph_path):
        print(f"[ERROR] Graph JSON not found at: {graph_path}")
        all_ok = False
    else:
        print(f"[INFO] Graph JSON found: {graph_path}")

    if not os.path.isfile(ground_truth_path):
        print(f"[ERROR] Ground truth CSV not found at: {ground_truth_path}")
        all_ok = False
    else:
        print(f"[INFO] Ground truth CSV found: {ground_truth_path}")
    return all_ok


def get_all_nodes_with_positions(graph_json_path):
    """{node_id: [x, y]} for every graph node that has a position."""
    with open(graph_json_path, 'r') as f:
        data = json.load(f)
    return {
        node["id"]: node["position"]
        for node in data.get("nodes", [])
        if "id" in node and "position" in node and isinstance(node["position"], list) and len(node["position"]) == 2
    }
