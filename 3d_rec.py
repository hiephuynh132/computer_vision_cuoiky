import numpy as np

def read_dtu_cam(cam_path):
    """
    Read DTU camera file
    Returns:
        K: (3,3) intrinsic
        R: (3,3)
        t: (3,1)
        P: (3,4) projection matrix
    """
    with open(cam_path, 'r') as f:
        lines = [l.strip() for l in f.readlines()]

    # -------- Extrinsic --------
    extrinsic = []
    for i in range(1, 5):
        extrinsic.append([float(x) for x in lines[i].split()])
    extrinsic = np.array(extrinsic)  # (4,4)

    R = extrinsic[:3, :3]
    t = extrinsic[:3, 3:4]

    # -------- Intrinsic --------
    intrinsic = []
    for i in range(7, 10):
        intrinsic.append([float(x) for x in lines[i].split()])
    K = np.array(intrinsic)

    # -------- Projection --------
    P = K @ np.hstack((R, t))

    return K, R, t, P

import cv2
import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_image_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = img.astype(np.float32) / 255.0
    return torch.from_numpy(img)[None, None].to(device)

from models.superpoint import SuperPoint
from models.superglue import SuperGlue

superpoint = SuperPoint({
    'nms_radius': 4,
    'keypoint_threshold': 0.005,
    'max_keypoints': 2048
}).to(device).eval()

superglue = SuperGlue({
    'weights': 'outdoor',
    'sinkhorn_iterations': 20,
    'match_threshold': 0.2
}).to(device).eval()

@torch.no_grad()
def match_images(img1, img2):
    sp1 = superpoint({'image': img1})
    sp2 = superpoint({'image': img2})

    data = {
        'keypoints0': sp1['keypoints'][0].unsqueeze(0),
        'keypoints1': sp2['keypoints'][0].unsqueeze(0),

        'descriptors0': sp1['descriptors'][0].unsqueeze(0),
        'descriptors1': sp2['descriptors'][0].unsqueeze(0),

        'scores0': sp1['scores'][0].unsqueeze(0),
        'scores1': sp2['scores'][0].unsqueeze(0),

        'image0': img1,
        'image1': img2,
    }

    matches = superglue(data)

    # --------- LẤY OUTPUT SAU ---------
    matches0 = matches['matches0'][0].cpu().numpy()

    kpts0 = sp1['keypoints'][0].cpu().numpy()
    kpts1 = sp2['keypoints'][0].cpu().numpy()

    valid = matches0 > -1
    pts0 = kpts0[valid]
    pts1 = kpts1[matches0[valid]]

    return pts0, pts1


def triangulate_points(P1, P2, pts1, pts2):
    pts1_h = pts1.T
    pts2_h = pts2.T

    points_4d = cv2.triangulatePoints(P1, P2, pts1_h, pts2_h)
    points_3d = (points_4d[:3] / points_4d[3]).T

    return points_3d

def save_ply(path, points):
    with open(path, 'w') as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        for p in points:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")

# -------- Paths --------
root = "dtu/scan1"
img0_path = f"{root}/images/00000000.jpg"
img1_path = f"{root}/images/00000001.jpg"

cam0_path = f"{root}/cams_1/00000000_cam.txt"
cam1_path = f"{root}/cams_1/00000001_cam.txt"

# -------- Load data --------
img0 = load_image_gray(img0_path)
img1 = load_image_gray(img1_path)

K0, R0, t0, P0 = read_dtu_cam(cam0_path)
K1, R1, t1, P1 = read_dtu_cam(cam1_path)

# -------- Matching --------
pts0, pts1 = match_images(img0, img1)
print("Matched points:", len(pts0))

# -------- Triangulation --------
points_3d = triangulate_points(P0, P1, pts0, pts1)
print("3D points:", points_3d.shape)

# -------- Save --------
save_ply("dtu_reconstruction.ply", points_3d)
print("Saved dtu_reconstruction.ply")
