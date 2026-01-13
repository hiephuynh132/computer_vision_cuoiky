import os
import cv2
import torch
import numpy as np

from models.matching import Matching
from models.utils import frame2tensor

# ======================
# CONFIG
# ======================
IMAGE_DIR = "/root/ai/hiep/cnn/SuperGluePretrainedNetwork/car/79_8257_17428/images"
OUT_PLY = "79_8257_17428_cloud.ply"

device = "cuda" if torch.cuda.is_available() else "cpu"

# Camera intrinsics (tạm, scale relative)
fx = fy = 1000
cx = cy = 512
K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0,  0,  1]
])

# ======================
# Load SuperGlue
# ======================
matching = Matching({
    'superpoint': {
        'nms_radius': 4,
        'keypoint_threshold': 0.005,
        'max_keypoints': 2048
    },
    'superglue': {
        'weights': 'outdoor',
        'sinkhorn_iterations': 20,
        'match_threshold': 0.2
    }
}).eval().to(device)


# ======================
# Utils
# ======================
def match_images(img0, img1):
    inp0 = frame2tensor(img0, device)
    inp1 = frame2tensor(img1, device)

    with torch.no_grad():
        pred = matching({'image0': inp0, 'image1': inp1})

    kpts0 = pred['keypoints0'][0].cpu().numpy()
    kpts1 = pred['keypoints1'][0].cpu().numpy()
    matches = pred['matches0'][0].cpu().numpy()

    valid = matches > -1
    return kpts0[valid], kpts1[matches[valid]]


def triangulate(P0, P1, pts0, pts1):

    # OpenCV REQUIRE: float64, shape (3,4) & (2,N)
    P0 = P0.astype(np.float64)
    P1 = P1.astype(np.float64)
    pts0 = pts0.astype(np.float64).T  # (2, N)
    pts1 = pts1.astype(np.float64).T  # (2, N)
    pts4d = cv2.triangulatePoints(P0, P1, pts0, pts1)
    pts3d = (pts4d[:3] / pts4d[3]).T
    return pts3d


def save_ply(points, path):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        for p in points:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")


# ======================
# Load images
# ======================
image_files = sorted([
    os.path.join(IMAGE_DIR, f)
    for f in os.listdir(IMAGE_DIR)
    if f.endswith((".jpg", ".png"))
])

images = [
    cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    for f in image_files
]

print(f"Loaded {len(images)} images")

# ======================
# INITIAL PAIR
# ======================
pts0, pts1 = match_images(images[0], images[1])

if len(pts0) < 20:
    raise RuntimeError("Too few matches in initial pair")

E, mask = cv2.findEssentialMat(
    pts0, pts1, K,
    method=cv2.RANSAC,
    threshold=1.0
)

_, R1, t1, mask_pose = cv2.recoverPose(E, pts0, pts1, K)

pts0 = pts0[mask_pose.ravel() == 1]
pts1 = pts1[mask_pose.ravel() == 1]

P0 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
P1 = K @ np.hstack((R1, t1))

points_3d = triangulate(P0, P1, pts0, pts1)
# filter invalid points
mask = np.isfinite(points_3d).all(axis=1)
points_3d = points_3d[mask]
camera_poses = {
    0: (np.eye(3), np.zeros((3, 1))),
    1: (R1, t1)
}

print(f"Init map: {len(points_3d)} points")

# ======================
# INCREMENTAL SFM
# ======================
for i in range(2, len(images)):
    print(f"Processing image {i}")

    pts2d, pts_ref = match_images(images[i-1], images[i])

    if len(pts2d) < 20:
        print("  Too few matches, skip")
        continue

    # use previous camera as reference
    R_ref, t_ref = camera_poses[i-1]

    P_ref = K @ np.hstack((R_ref, t_ref))
    P_cur_guess = P_ref.copy()

    # Estimate pose via Essential
    E, mask = cv2.findEssentialMat(
        pts_ref, pts2d, K,
        method=cv2.RANSAC,
        threshold=1.0
    )

    if E is None:
        print("  E failed")
        continue

    _, R, t, mask_pose = cv2.recoverPose(E, pts_ref, pts2d, K)

    camera_poses[i] = (R, t)

    P_cur = K @ np.hstack((R, t))

    pts_ref = pts_ref[mask_pose.ravel() == 1]
    pts2d = pts2d[mask_pose.ravel() == 1]

    new_pts = triangulate(P_ref, P_cur, pts_ref, pts2d)
    
    mask = np.isfinite(new_pts).all(axis=1)
    new_pts = new_pts[mask]
    

    points_3d = np.vstack((points_3d, new_pts))

    print(f"  Added {len(new_pts)} points")

# ======================
# SAVE RESULT
# ======================
save_ply(points_3d, OUT_PLY)
print("Saved:", OUT_PLY)
