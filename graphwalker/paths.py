"""Where GraphWalker finds its inputs and writes its outputs.

The dataset lives outside the repository, as one shared copy. Its root is the
environment variable ``INDOOR_WALKS_DATA`` (default ``~/datasets/indoor-walks``):

    raw_imu/<session>/          SensorLogger CSVs (TotalAcceleration, Gyroscope,
                                Orientation, ...)
    ground_truth/<session>.csv  xAxis, yAxis (floor-plan pixels), time
    floor_plans/<plan>.png      floor-plan images
    graphs/<plan>.json          navigable graphs drawn on those plans
    graphs/variants/            alternative graphs (density and spacing studies)
    sessions/<list>.csv         session lists: graph, session, start, facing point
    derived/                    files computed from the raw data (e.g. RoNIN tracks)

Outputs go to ``GRAPHWALKER_OUTPUT`` (default ``<repo>/outputs``). The RoNIN
network (source and checkpoint) is read from ``GRAPHWALKER_RONIN`` (default
``<repo>/third_party/ronin_for_sensorlogger``).

Nothing here depends on the working directory.
"""
import os


def _env_dir(name, default):
    return os.path.abspath(os.path.expanduser(os.environ.get(name, default)))


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_ROOT = _env_dir("INDOOR_WALKS_DATA", "~/datasets/indoor-walks")
RAW_IMU_DIR = os.path.join(DATA_ROOT, "raw_imu")
GROUND_TRUTH_DIR = os.path.join(DATA_ROOT, "ground_truth")
FLOOR_PLANS_DIR = os.path.join(DATA_ROOT, "floor_plans")
GRAPHS_DIR = os.path.join(DATA_ROOT, "graphs")
GRAPH_VARIANTS_DIR = os.path.join(GRAPHS_DIR, "variants")
SESSIONS_DIR = os.path.join(DATA_ROOT, "sessions")
DERIVED_DIR = os.path.join(DATA_ROOT, "derived")
RONIN_TRACKS_DIR = os.path.join(DERIVED_DIR, "ronin", "tracks")
RONIN_PDR_DIR = os.path.join(DERIVED_DIR, "ronin", "pdr")

OUTPUT_ROOT = _env_dir("GRAPHWALKER_OUTPUT", os.path.join(REPO_ROOT, "outputs"))

RONIN_DIR = _env_dir("GRAPHWALKER_RONIN",
                     os.path.join(REPO_ROOT, "third_party", "ronin_for_sensorlogger"))
RONIN_SOURCE_DIR = os.path.join(RONIN_DIR, "source")
RONIN_CHECKPOINT = os.path.join(RONIN_DIR, "models", "ronin_resnet", "checkpoint_gsn_latest.pt")

# Floor-plan scale (metres per pixel). FF_p2 and FF_p3 (and graphs drawn on
# them) share one scale; manual_2 (floor part 1) and the rest use the finer one.
RES_FINE = 0.03155116388
RES_COARSE = 0.04490127515
_COARSE_PLANS = ("FF_p2", "FF_p3")


def _stem(name, *exts):
    base = os.path.basename(name)
    for ext in exts:
        if base.endswith(ext):
            return base[: -len(ext)]
    return base


def graph_json(name):
    """Path of a graph JSON from its name ('manual_2' or 'manual_2.json').
    An absolute path (e.g. a graph variant) is returned unchanged."""
    if os.path.isabs(name):
        return name
    if not name.endswith(".json"):
        name += ".json"
    return os.path.join(GRAPHS_DIR, name)


def plan_image(plan):
    """Floor-plan image for a plan or graph name."""
    return os.path.join(FLOOR_PLANS_DIR, _stem(plan, ".json", ".png") + ".png")


def ground_truth_csv(session):
    return os.path.join(GROUND_TRUTH_DIR, _stem(session, ".npy", ".csv") + ".csv")


def imu_dir(session):
    return os.path.join(RAW_IMU_DIR, _stem(session, ".npy"))


def session_list(name):
    """A session-list CSV: the path itself if it exists, else from sessions/."""
    if os.path.isfile(name):
        return name
    return os.path.join(SESSIONS_DIR, os.path.basename(name))


def output_dir(*parts):
    """A folder under OUTPUT_ROOT (not created)."""
    return os.path.join(OUTPUT_ROOT, *parts)


def resolution_for_graph(name):
    """Metres per pixel of the floor plan a graph is drawn on."""
    return RES_COARSE if _stem(name, ".json").startswith(_COARSE_PLANS) else RES_FINE
