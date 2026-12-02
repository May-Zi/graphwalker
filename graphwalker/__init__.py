"""GraphWalker: inertial indoor localization by aligning smartphone odometry
(RoNIN) to a navigable graph of the floor plan, online, with beam search.

Main entry points:
    graphwalker.graph_walker_online.GraphWalkerOnline   the localizer
    graphwalker.evaluate_path.evaluate_path              scoring against ground truth
    graphwalker.paths                                    where data and outputs live
"""
__version__ = "1.0.0"
