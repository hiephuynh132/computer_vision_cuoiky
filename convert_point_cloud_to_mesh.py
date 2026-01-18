from meshlib import mrmeshpy as mm
from pathlib import Path

wdir = Path(__file__).parent
pc = mm.loadPoints("points_3d_scan1.ply")
nefertiti_mesh = mm.triangulatePointCloud(pc)
mm.saveMesh(nefertiti_mesh, "./points_3d_scan1.ctm")