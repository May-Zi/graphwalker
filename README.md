# GraphWalker

GraphWalker localizes a person indoors from a smartphone's inertial sensors and a
floor plan, with no infrastructure. It turns the phone's IMU stream into odometry
with RoNIN, then aligns that odometry to a navigable graph of the floor plan
(rooms, doors, corridors) with a beam search, online, a few seconds at a time.

```
raw IMU (SensorLogger) -> RoNIN odometry (in-process, every 5 s) -> beam search over the
floor-plan graph (drift correction per hypothesis) -> node path -> evaluation vs ground truth
```

The defaults are the configuration reported in the paper: 5 s update interval, beam
width 50, corridor radius 2.2 m, 12.6 m look-back, score weights 0.9/0.05/0.05, and
per-hypothesis drift correction over the last 5 edges, clamped at 30 degrees.

## Install

Python 3.10 or newer.

```bash
git clone <this repository> graphwalker && cd graphwalker
pip install -e .            # or: pip install -r requirements.txt
```

A CPU build of PyTorch is enough; CUDA is used when available. `plotly` is optional
(interactive graph view).

GraphWalker runs RoNIN through the
[ronin_for_sensorlogger](https://github.com/scilari/ronin_for_sensorlogger) fork
(GPL-3.0, not included here) and a pretrained RoNIN model. The RoNIN authors distribute
their models through [FRDR](https://doi.org/10.20383/102.0543) (download with Globus;
licensed for non-commercial research), so the model is a manual download. Then:

```bash
python setup_ronin.py --checkpoint <download>/ronin_resnet/checkpoint_gsn_latest.pt
```

This clones the fork into `third_party/` at the tested commit, copies the model into
place and checks that it loads. Run it without `--checkpoint` to clone and see what is
missing.

## Data

GraphWalker reads a dataset folder given by `INDOOR_WALKS_DATA`
(default `~/datasets/indoor-walks`):

```
raw_imu/<session>/          SensorLogger export: TotalAcceleration.csv, Gyroscope.csv,
                            Orientation.csv (other sensors are ignored)
ground_truth/<session>.csv  time, xAxis, yAxis (seconds; floor-plan pixels), for evaluation
floor_plans/<plan>.png      floor-plan image
graphs/<plan>.json          {"nodes": [{"id", "type": room|door|corridor, "position": [x, y]}],
                            "edges": [{"source", "target"}]}, in plan pixels
sessions/<list>.csv         which sessions to run (see below)
```

A session list has the columns `Include, JSON Name, Trajectory Name, Starting Node
Location, Direction Anchor` (further columns are ignored). Rows with `Include = 1`
run; `JSON Name` is the graph, `Trajectory Name` the session folder (a `.npy` suffix
is ignored), the start is an `(x,y)` pixel or a node id, and the direction anchor is
a point the walker faced at the start.

The floor-plan scale is set in `graphwalker/paths.py` (`resolution_for_graph`);
adapt it for your own plans.

## Run

```bash
python run_graphwalker.py batch_FF_1.csv run1 [graph.json] [--quiet] [--no-plots] [--batch-plot] [--debug]
```

The session list is a path or a file name in the dataset's `sessions/`. `--quiet`
prints one line per session (error, end match, latency) and the batch summary;
`--no-plots` skips all figures, which saves time on long lists. Optional overrides:
`--beam-width`, `--segment-duration`, `--hallway-radius`, `--trajectory-lookback`,
`--use-full-trajectory`. Nothing depends on the working directory.

Outputs go to `GRAPHWALKER_OUTPUT` (default `./outputs`):

```
online/<graph>/<session>/   walked_node_path.json (final path), immediate_node_path.json
                            (as first reported), evaluation_results.txt/.csv, latency.txt,
                            online_pdr.csv, error_over_time.csv, walker_plot.png
graph_visualization/        graph and ground-truth plots
batches/<run>_evaluation_summary.txt
```

## Python API

```python
from graphwalker import paths
from graphwalker.graph_walker_online import GraphWalkerOnline
from graphwalker.evaluate_path import evaluate_path

session, graph = "2026-04-15_04-43-42", "manual_2"
res = paths.resolution_for_graph(graph)
walker = GraphWalkerOnline(graph_json_path=paths.graph_json(graph),
                           raw_imu_dir=paths.imu_dir(session),
                           start_input=[887, 1349], direction_anchor_px=[871, 1428],
                           resolution=res)
walker.walk(resolution=res, gt_csv_path=paths.ground_truth_csv(session))   # plot=False: no figure
evaluate_path(graph + ".json", session, res,
              results_dir=paths.output_dir("online", graph, session))
```

## Configuration

| variable | default | |
|---|---|---|
| `INDOOR_WALKS_DATA` | `~/datasets/indoor-walks` | dataset root |
| `GRAPHWALKER_OUTPUT` | `<repo>/outputs` | output root |
| `GRAPHWALKER_RONIN` | `<repo>/third_party/ronin_for_sensorlogger` | RoNIN fork (source + checkpoint) |

## License

GPL-3.0 (see `LICENSE`), the same licence as the RoNIN fork GraphWalker runs. The
pretrained RoNIN model is not part of this repository and keeps its own licence.
