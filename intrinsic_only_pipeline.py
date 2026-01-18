import os
import cv2
import numpy as np
import torch
from glob import glob
from tqdm import tqdm

from models.superpoint import SuperPoint
from models.superglue import SuperGlue


# =========================
# READ INTRINSIC ONLY
# =========================
def read_intrinsic(txt_path):
    with open(txt_path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]

    K = np.array([
        list(map(float, lines[i].split()))
        for i in range(3)
    ])

    print("[INFO] Loaded intrinsic matrix K")
    return K


# =========================
# LOAD SCENE
# =========================
def load_scene(image_dir, device):
    image_paths = sorted(glob(os.path.join(image_dir, "*.jpg")))

    images = []
    image_tensors = []

    print(f"[LOAD] Loading images from {image_dir}")

    for idx, img_path in enumerate(image_paths):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        assert img is not None, img_path

        img_t = torch.from_numpy(img / 255.).float()[None, None].to(device)

        images.append(img)
        image_tensors.append(img_t)

        print(f"[LOAD] Image {idx:03d}: {os.path.basename(img_path)}")

    return images, image_tensors


# =========================
# FEATURE EXTRACTION
# =========================
@torch.no_grad()
def extract_features(superpoint, image_tensors):
    feats = []

    print("[FEAT] Extracting SuperPoint features...")

    for i, img in enumerate(image_tensors):
        out = superpoint({'image': img})
        feats.append({
            'keypoints': out['keypoints'][0],
            'descriptors': out['descriptors'][0],
            'scores': out['scores'][0],
        })
        print(f"[FEAT] Image {i:03d}: {len(out['keypoints'][0])} keypoints")

    print("[FEAT] Feature extraction DONE")
    return feats


# =========================
# MATCHING
# =========================
@torch.no_grad()
def match_pair(superglue, f0, f1, img0, img1):
    data = {
        'keypoints0': f0['keypoints'][None],
        'keypoints1': f1['keypoints'][None],
        'descriptors0': f0['descriptors'][None],
        'descriptors1': f1['descriptors'][None],
        'scores0': f0['scores'][None],
        'scores1': f1['scores'][None],
        'image0': img0,
        'image1': img1,
    }
    return superglue(data)


# =========================
# POSE ESTIMATION (ROBUST)
# =========================
def estimate_pose_opencv(pts0, pts1, K):
    if len(pts0) < 8:
        return None, None, None

    E, mask = cv2.findEssentialMat(
        pts0, pts1, K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0   # pixel threshold
    )

    if E is None:
        return None, None, None

    inliers, R, t, mask_pose = cv2.recoverPose(
        E, pts0, pts1, K
    )

    if inliers < 20:
        return None, None, None

    mask_pose = mask_pose.ravel().astype(bool)

    pts0_in = pts0[mask_pose]
    pts1_in = pts1[mask_pose]

    return R, t.reshape(3), (pts0_in, pts1_in)


# =========================
# REPROJECTION ERROR
# =========================
def reprojection_error(X, P, x):
    Xh = np.append(X, 1.0)
    x_proj = P @ Xh
    x_proj /= x_proj[2]
    return np.linalg.norm(x_proj[:2] - x)


# =========================
# EXPORT
# =========================
def export_obj(points, path):
    with open(path, "w") as f:
        for p in points:
            f.write(f"v {p[0]} {p[1]} {p[2]}\n")
    print(f"[OK] Saved OBJ to {path}")


def export_ply(points, path):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        for p in points:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")
    print(f"[OK] Saved PLY to {path}")


# =========================
# MAIN
# =========================
def reconstruct():
    print("=" * 70)
    print("START SfM RECONSTRUCTION")
    print("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    K = read_intrinsic(
        "/root/ai/hiep/cnn/SuperGluePretrainedNetwork/dtu/scan1/cam_matrix.txt"
    )

    superpoint = SuperPoint({
        'nms_radius': 4,
        'keypoint_threshold': 0.005,
        'max_keypoints': 2048
    }).to(device).eval()

    superglue = SuperGlue({
        'weights': 'outdoor',
        'sinkhorn_iterations': 20,
        'match_threshold': 0.8
    }).to(device).eval()

    images, image_tensors = load_scene("./dtu/test/images", device)
    feats = extract_features(superpoint, image_tensors)

    print(f"[RECON] Total images: {len(images)}")
    print("[RECON] Start pairwise matching & triangulation")

    points_3d = []

    for i in tqdm(range(len(images) - 1)):
        for j in range(i + 1, len(images)):

            print(f"\n[PAIR {i:03d}-{j:03d}] processing...")

            pred = match_pair(
                superglue,
                feats[i], feats[j],
                image_tensors[i], image_tensors[j]
            )

            matches = pred['matches0'][0].cpu().numpy()
            valid = matches > -1
            print(f"[PAIR {i:03d}-{j:03d}] matches: {valid.sum()}")

            if valid.sum() < 50:
                print(f"[PAIR {i:03d}-{j:03d}] SKIP (too few matches)")
                continue

            pts0 = feats[i]['keypoints'][valid].cpu().numpy()
            pts1 = feats[j]['keypoints'][matches[valid]].cpu().numpy()

            R, t, inlier_pts = estimate_pose_opencv(pts0, pts1, K)
            if R is None:
                print(f"[POSE {i:03d}-{j:03d}] FAILED")
                continue

            pts0, pts1 = inlier_pts
            print(
                f"[POSE {i:03d}-{j:03d}] baseline={np.linalg.norm(t):.4f}, "
                f"inliers={len(pts0)}"
            )

            P_i = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
            P_j = K @ np.hstack([R, t.reshape(3, 1)])

            added = 0
            for p0, p1 in zip(pts0, pts1):
                X_h = cv2.triangulatePoints(
                    P_i, P_j,
                    p0.reshape(2, 1),
                    p1.reshape(2, 1)
                )
                X = (X_h[:3] / X_h[3]).ravel()

                err_i = reprojection_error(X, P_i, p0)
                err_j = reprojection_error(X, P_j, p1)

                if err_i < 2.0 and err_j < 2.0:
                    points_3d.append(X)
                    added += 1

            print(f"[TRI {i:03d}-{j:03d}] added {added} points")

    points_3d = np.array(points_3d)

    export_obj(points_3d, "points_3d.obj")
    export_ply(points_3d, "points_3d.ply")

    print("=" * 70)
    print(f"[SUMMARY] TOTAL reconstructed points: {len(points_3d)}")
    print("=" * 70)


# =========================
if __name__ == "__main__":
    reconstruct()
