import os
import json
import matplotlib.pyplot as plt 
import pandas as pd
import numpy as np

from . import paths

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from PIL import Image
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("[WARNING] Plotly and/or PIL not available. Install with: pip install plotly pillow")

def generate_ground_truth_plots(trajectory_filename, graph_filename):
    # Resolve base names
    base_name = os.path.splitext(trajectory_filename)[0]
    graph_base_name = os.path.splitext(graph_filename)[0]

    ground_truth_path = paths.ground_truth_csv(base_name)
    graph_image_path = paths.plan_image(graph_base_name)

    # Safety checks
    if not os.path.isfile(ground_truth_path):
        raise FileNotFoundError(f"Ground truth CSV not found: {ground_truth_path}")
    if not os.path.isfile(graph_image_path):
        raise FileNotFoundError(f"Floorplan image not found: {graph_image_path}")

    # Load CSV
    df = pd.read_csv(ground_truth_path)
    if not {'time', 'xAxis', 'yAxis'}.issubset(df.columns):
        raise ValueError("CSV must contain 'time', 'xAxis', and 'yAxis' columns")

    times = df['time'].values
    xs = df['xAxis'].values
    ys = df['yAxis'].values

    # Normalize time for colormap
    norm = plt.Normalize(times.min(), times.max())
    cmap = plt.get_cmap('viridis')

    # Load background floorplan
    img = plt.imread(graph_image_path)
    fig, ax = plt.subplots()
    ax.imshow(img)

    # Draw point markers with color-coded time
    for x, y, t in zip(xs, ys, times):
        ax.plot(x, y, 'o', color=cmap(norm(t)), markersize=4)

    # Draw edges between consecutive points with time-based color
    for i in range(len(xs) - 1):
        x0, y0 = xs[i], ys[i]
        x1, y1 = xs[i+1], ys[i+1]
        t = times[i]
        ax.plot([x0, x1], [y0, y1], color=cmap(norm(t)), linewidth=1.0)

    # Add colorbar for time
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Time (s)")

    # Graph aesthetics
    ax.set_title(f"Ground Truth Trajectory: {base_name}", fontsize=10)
    ax.axis('off')
    plt.tight_layout()

    # Save output
    output_dir = paths.output_dir("graph_visualization", base_name)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{base_name}_ground_truth.png")

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"    [INFO] Ground truth trajectory with edges saved at: {output_path}")


def visualize_graph(graph_filename):
    graph_name = os.path.splitext(graph_filename)[0]
    graph_path = paths.graph_json(graph_filename)
    image_path = paths.plan_image(graph_name)

    # One output folder per graph under graph_visualization/
    save_dir = paths.output_dir("graph_visualization", graph_name)
    os.makedirs(save_dir, exist_ok=True)

    overlay_save_path = os.path.join(save_dir, f"{graph_name}_viz.png")
    plain_save_path = os.path.join(save_dir, f"{graph_name}_graph_only.png")

    # Load graph JSON
    with open(graph_path, 'r') as f:
        graph_data = json.load(f)

    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])

    # Build ID → node mapping
    node_dict = {}
    for node in nodes:
        node_id = node.get("id")
        pos = node.get("position")
        ntype = node.get("type", "").lower()

        if node_id and pos and len(pos) == 2 and ntype in ["room", "door", "corridor"]:
            node_dict[node_id] = {
                "type": ntype,
                "x": pos[0],
                "y": pos[1]
            }

    # ========== STYLING ==========
    style = {
        "room":     {"color": "red",    "size": 6},
        "door":     {"color": "blue",   "size": 5},
        "corridor": {"color": "orange", "size": 3}
    }

    # ======== VISUAL 1: Graph over floorplan ========
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"No matching .png file found for {graph_filename} in {paths.FLOOR_PLANS_DIR}.")

    img = plt.imread(image_path)
    fig, ax = plt.subplots()
    ax.imshow(img)

    # Draw edges
    for idx, edge in enumerate(edges):
        try:
            src_id = edge["source"]
            tgt_id = edge["target"]
            if src_id in node_dict and tgt_id in node_dict:
                src, tgt = node_dict[src_id], node_dict[tgt_id]
                ax.plot([src["x"], tgt["x"]], [src["y"], tgt["y"]], color='black', linewidth=0.5)
        except Exception as e:
            print(f"Error drawing edge at index {idx}: {e}")

    # Draw nodes
    for node in node_dict.values():
        ntype = node["type"]
        if ntype in style:
            props = style[ntype]
            ax.plot(node["x"], node["y"], 'o',
                    markersize=props["size"],
                    markerfacecolor=props["color"],
                    markeredgecolor='black',
                    markeredgewidth=0.5)

    ax.axis('off')
    plt.tight_layout()
    plt.savefig(overlay_save_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()
    print(f"    [PLOT] Graph + floorplan visualization saved to: {overlay_save_path}")

    # ======== VISUAL 2: Graph only (white background) ========
    fig, ax = plt.subplots()
    ax.set_facecolor("white")

    for idx, edge in enumerate(edges):
        try:
            src_id = edge["source"]
            tgt_id = edge["target"]
            if src_id in node_dict and tgt_id in node_dict:
                src, tgt = node_dict[src_id], node_dict[tgt_id]
                ax.plot([src["x"], tgt["x"]], [src["y"], tgt["y"]], color='black', linewidth=0.5)
        except Exception as e:
            print(f"Error drawing edge at index {idx}: {e}")

    for node in node_dict.values():
        ntype = node["type"]
        if ntype in style:
            props = style[ntype]
            ax.plot(node["x"], node["y"], 'o',
                    markersize=props["size"],
                    markerfacecolor=props["color"],
                    markeredgecolor='black',
                    markeredgewidth=0.5)

    ax.axis('off')
    plt.tight_layout()
    plt.savefig(plain_save_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()
    print(f"    [PLOT] Graph-only visualization saved to: {plain_save_path}")

def visualize_graph_plotly(graph_filename):
    """Interactive graph visualization using Plotly with hover labels"""
    if not PLOTLY_AVAILABLE:
        print("[ERROR] Plotly not available. Using matplotlib interactive instead.")
        return visualize_graph_interactive(graph_filename)
    
    graph_name = os.path.splitext(graph_filename)[0]
    graph_path = paths.graph_json(graph_filename)
    image_path = paths.plan_image(graph_name)

    with open(graph_path, 'r') as f:
        graph_data = json.load(f)

    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])
 
    # Include ALL node types
    node_dict = {
        node["id"]: node
        for node in nodes
        if "position" in node and node.get("type", "").lower() in ["room", "door", "corridor"]
    }

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Floorplan PNG not found: {image_path}")

    # Load background image
    img = Image.open(image_path)
    img_width, img_height = img.size

    # Create plotly figure
    fig = go.Figure()

    # Add background image
    fig.add_layout_image(
        dict(
            source=img,
            xref="x", yref="y",
            x=0, y=img_height,
            sizex=img_width, sizey=img_height,
            sizing="stretch",
            layer="below"
        )
    )

    # Draw edges first
    for edge in edges:
        src = edge.get("source")
        tgt = edge.get("target")
        src_node = node_dict.get(src)
        tgt_node = node_dict.get(tgt)

        if src_node and tgt_node:
            x0, y0 = src_node["position"]
            x1, y1 = tgt_node["position"]
            # Flip y-coordinate since image coordinate system is different
            y0, y1 = img_height - y0, img_height - y1
            
            fig.add_trace(go.Scatter(
                x=[x0, x1], y=[y0, y1],
                mode='lines',
                line=dict(color='black', width=1),
                showlegend=False,
                hoverinfo='skip'
            ))

    # Prepare node data by type
    node_types = {"room": [], "door": [], "corridor": []}
    colors = {"room": "red", "door": "blue", "corridor": "orange"}
    sizes = {"room": 12, "door": 10, "corridor": 8}

    for node_id, node in node_dict.items():
        x, y = node["position"]
        y = img_height - y  # Flip y-coordinate
        node_type = node.get("type", "").lower()
        
        if node_type in node_types:
            node_types[node_type].append({
                'x': x, 'y': y, 'id': node_id, 'type': node_type
            })

    # Add nodes by type for better legend
    for node_type, node_list in node_types.items():
        if not node_list:
            continue
            
        xs = [n['x'] for n in node_list]
        ys = [n['y'] for n in node_list]
        labels = [n['id'] for n in node_list]
        
        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode='markers',
            marker=dict(
                size=sizes[node_type],
                color=colors[node_type],
                line=dict(width=1, color='black')
            ),
            text=labels,
            hovertemplate='<b>%{text}</b><br>Type: ' + node_type + '<br>Position: (%{x}, %{y})<extra></extra>',
            name=f'{node_type.title()} nodes'
        ))

    # Configure layout
    fig.update_layout(
        title=f"Interactive Graph: {graph_name}<br><sub>Hover over nodes to see labels</sub>",
        xaxis=dict(range=[0, img_width], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[0, img_height], showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=True,
        width=1200,
        height=800
    )

    # Save as HTML for interactive viewing
    output_dir = paths.output_dir("graph_visualization", graph_name)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{graph_name}_interactive.html")
    
    fig.write_html(output_path)
    print(f"[INFO] Interactive Plotly visualization saved: {output_path}")
    print("      To view the interactive graph:")
    print(f"      1. Download: {output_path}")
    print(f"      2. Open in any web browser locally")
    print(f"      3. Or start web server: python3 -m http.server 8000")
    print(f"         Then visit: http://localhost:8000/{output_path}")
    
    return output_path

def visualize_graph_with_labels(graph_filename):
    graph_name = os.path.splitext(graph_filename)[0]
    graph_path = paths.graph_json(graph_filename)
    image_path = paths.plan_image(graph_name)

    with open(graph_path, 'r') as f:
        graph_data = json.load(f)

    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])
 
    node_dict = {
        node["id"]: node
        for node in nodes
        if "position" in node and node.get("type", "").lower() in ["room", "door"]
    }

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Floorplan PNG not found: {image_path}")

    img = plt.imread(image_path)
    fig, ax = plt.subplots()
    ax.imshow(img)
 
    for edge in edges:
        src = edge.get("source")
        tgt = edge.get("target")

        src_node = node_dict.get(src)
        tgt_node = node_dict.get(tgt)

        if src_node and tgt_node:
            src_type = src_node.get("type", "").lower()
            tgt_type = tgt_node.get("type", "").lower()

            if {"room", "door"} == {src_type, tgt_type}:  # one room, one door
                x0, y0 = src_node["position"]
                x1, y1 = tgt_node["position"]
                ax.plot([x0, x1], [y0, y1], color='black', linewidth=0.5)

    # Draw and label only room and door nodes
    # Dynamically set font size based on image size
    img_height, img_width = img.shape[0], img.shape[1]
    # Base font size on image width, clamp between 5 and 10
    font_size = max(2, min(5, img_width // 150))
    offset = max(3, img_width // 200)
    for node_id, node in node_dict.items():
        x, y = node["position"]
        node_type = node.get("type", "").lower()

        if node_type == "room":
            ax.plot(x, y, 'ro', markersize=4)
            ax.text(x + offset, y - offset, node_id, fontsize=font_size, color='red', alpha=0.8)
        elif node_type == "door":
            ax.plot(x, y, 'bo', markersize=4)
            ax.text(x + offset, y - offset, node_id, fontsize=font_size, color='blue', alpha=0.8)

    ax.axis('off')
    plt.tight_layout()

    output_dir = paths.output_dir("graph_visualization", graph_name)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{graph_name}_with_labels.png")

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"    [INFO] Graph with room and door labels saved: {output_path}")