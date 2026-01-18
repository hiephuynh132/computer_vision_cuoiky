import os
import cv2
import numpy as np
import torch
from glob import glob

from models.superpoint import SuperPoint
from models.superglue import SuperGlue

from tqdm import tqdm

# =========================
# READ CAMERA FILE
# =========================
def read_camera_file(txt_path):
    with open(txt_path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]

    e_idx = lines.index("extrinsic")
    E = np.array([
        list(map(float, lines[e_idx + i + 1].split()))
        for i in range(4)
    ])

    k_idx = lines.index("intrinsic")
    K = np.array([
        list(map(float, lines[k_idx + i + 1].split()))
        for i in range(3)
    ])

    return K, E[:3, :3], E[:3, 3]


# =========================
# LOAD SCENE
# =========================
def load_scene(image_dir, cam_dir, device):
    image_paths = sorted(glob(os.path.join(image_dir, "*.jpg")))

    images = []
    image_tensors = []
    Ks, Rs, ts = [], [], []

    for img_path in image_paths:
        name = os.path.basename(img_path).replace(".jpg", "")
        cam_path = os.path.join(cam_dir, f"{name}_cam.txt")

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        assert img is not None, img_path

        K, R, t = read_camera_file(cam_path)

        img_t = torch.from_numpy(img / 255.).float()[None, None].to(device)

        images.append(img)
        image_tensors.append(img_t)
        Ks.append(K)
        Rs.append(R)
        ts.append(t)

    return images, image_tensors, Ks, Rs, ts


# =========================
# TRIANGULATION (MULTI-VIEW)
# =========================
def triangulate_point_multiview(Ps, xs):
    A = []
    for P, (u, v) in zip(Ps, xs):
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])

    A = np.stack(A)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    X /= X[3]
    return X[:3]


# =========================
# SUPERPOINT FEATURE EXTRACTION
# =========================
@torch.no_grad()
def extract_features(superpoint, image_tensors):
    feats = []
    for img in image_tensors:
        out = superpoint({'image': img})
        feats.append({
            'keypoints': out['keypoints'][0],      # (N,2)
            'descriptors': out['descriptors'][0],  # (256,N)
            'scores': out['scores'][0],             # (N,)
        })
    return feats


# =========================
# SUPERGLUE MATCHING
# =========================
@torch.no_grad()
def match_pair(superglue, f0, f1, img0, img1):
    data = {
        'keypoints0': f0['keypoints'][None],       # (1,N,2)
        'keypoints1': f1['keypoints'][None],
        'descriptors0': f0['descriptors'][None],   # (1,256,N)
        'descriptors1': f1['descriptors'][None],
        'scores0': f0['scores'][None],              # (1,N)
        'scores1': f1['scores'][None],
        'image0': img0,                             # (1,1,H,W)
        'image1': img1,
    }
    return superglue(data)


def export_ply(points, path="points_3d.ply"):
    """
    points: (N,3) numpy array
    """
    points = np.asarray(points)
    assert points.ndim == 2 and points.shape[1] == 3

    with open(path, "w") as f:
        # Header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")

        # Data
        for p in points:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")

    print(f"[OK] Saved PLY to {path}")


# =========================
# MAIN RECONSTRUCTION
# =========================
def reconstruct():
    device = "cuda" if torch.cuda.is_available() else "cpu"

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

    images, image_tensors, Ks, Rs, ts = load_scene(
        "./dtu/test/images",
        "./dtu/test/cams_1",
        device
    )

    feats = extract_features(superpoint, image_tensors)

    Ps = [
        K @ np.hstack([R, t.reshape(3, 1)])
        for K, R, t in zip(Ks, Rs, ts)
    ]

    points_3d = []

    for i in tqdm(range(len(images) - 1)):
        for j in range(i + 1, len(images)):

            pred = match_pair(
                superglue,
                feats[i], feats[j],
                image_tensors[i], image_tensors[j]
            )

            matches = pred['matches0'][0].cpu().numpy()
            valid = matches > -1

            pts0 = feats[i]['keypoints'][valid].cpu().numpy()
            pts1 = feats[j]['keypoints'][matches[valid]].cpu().numpy()

            for p0, p1 in zip(pts0, pts1):
                X = triangulate_point_multiview(
                    [Ps[i], Ps[j]],
                    [p0, p1]
                )

                # cheirality check
                if (Rs[i][2] @ X + ts[i][2] > 0) and \
                   (Rs[j][2] @ X + ts[j][2] > 0):
                    points_3d.append(X)

    points_3d = np.array(points_3d)

    # np.save("points_3d_scan1.npy", points_3d)
    # export_obj(points_3d, "points_3d_scan1.obj")
    points_3d = np.array(points_3d)

    export_obj(points_3d, "points_3d_scan1.obj")
    export_ply(points_3d, "points_3d_scan1.ply")


    print(f"Reconstructed {len(points_3d)} 3D points")

def export_obj(points, path="points_3d.obj"):
    """
    points: (N,3) numpy array
    """
    with open(path, "w") as f:
        for p in points:
            f.write(f"v {p[0]} {p[1]} {p[2]}\n")

    print(f"[OK] Saved OBJ to {path}")


# =========================
if __name__ == "__main__":
    reconstruct()
