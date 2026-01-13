import os
import glob
import cv2
import torch
import numpy as np
import open3d as o3d

from models.superpoint import SuperPoint
from models.superglue import SuperGlue

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ==========================
# LOAD MODELS
# ==========================
superpoint = SuperPoint({
    'nms_radius': 4,
    'keypoint_threshold': 0.005,
    'max_keypoints': 1024
}).to(device).eval()

superglue = SuperGlue({
    'weights': 'outdoor',
    'sinkhorn_iterations': 20,
    'match_threshold': 0.2
}).to(device).eval()

# ==========================
# LOAD IMAGES
# ==========================
def load_images(img_dir):
    paths = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
    images = []

    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        img = torch.from_numpy(img / 255.).float()[None, None].to(device)
        images.append(img)

    return paths, images

# ==========================
# SUPERPOINT
# ==========================
@torch.no_grad()
def extract_features(images):
    feats = []
    for img in images:
        out = superpoint({'image': img})
        feats.append({
            'keypoints': out['keypoints'][0],
            'descriptors': out['descriptors'][0],
            'scores': out['scores'][0]
        })
    return feats

# ==========================
# SUPERGLUE
# ==========================
@torch.no_grad()
def match_pair(f0, f1, img0, img1):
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

# ==========================
# FUNDAMENTAL MATRIX
# ==========================
def estimate_projective_pose(pts0, pts1):
    F, mask = cv2.findFundamentalMat(
        pts0, pts1,
        method=cv2.FM_RANSAC,
        ransacReprojThreshold=1.0,
        confidence=0.999
    )
    return F, mask

# ==========================
# PROJECTIVE CAMERAS
# ==========================
def projective_cameras_from_F(F):
    """
    Hartley-Zisserman canonical cameras
    """
    P0 = np.hstack([np.eye(3), np.zeros((3, 1))])

    U, S, Vt = np.linalg.svd(F)
    e = Vt[-1]
    e = e / e[-1]

    ex = np.array([
        [0, -e[2], e[1]],
        [e[2], 0, -e[0]],
        [-e[1], e[0], 0]
    ])

    P1 = np.hstack([ex @ F, e.reshape(3, 1)])
    return P0, P1

# ==========================
# TRIANGULATION
# ==========================
def triangulate(P0, P1, pts0, pts1):
    pts4d = cv2.triangulatePoints(
        P0, P1,
        pts0.T, pts1.T
    )
    pts3d = (pts4d[:3] / pts4d[3]).T
    return pts3d

# ==========================
# MAIN
# ==========================
def main(img_dir, out_ply):
    print('[1] Load images')
    paths, images = load_images(img_dir)

    print('[2] Extract features')
    feats = extract_features(images)

    all_points = []

    print('[3] Multi-view (sequential) triangulation')
    for i in range(len(feats) - 1):
        print(f'  Pair {i} → {i+1}')

        matches = match_pair(
            feats[i], feats[i+1],
            images[i], images[i+1]
        )

        idx0 = matches['matches0'][0].cpu().numpy()
        valid = idx0 > -1

        if valid.sum() < 30:
            print('    ⚠️ Too few matches')
            continue

        pts0 = feats[i]['keypoints'][valid].cpu().numpy()
        pts1 = feats[i+1]['keypoints'][idx0[valid]].cpu().numpy()

        F, mask = estimate_projective_pose(pts0, pts1)
        mask = mask.ravel() == 1

        pts0 = pts0[mask]
        pts1 = pts1[mask]

        if len(pts0) < 20:
            continue

        P0, P1 = projective_cameras_from_F(F)
        pts3d = triangulate(P0, P1, pts0, pts1)
        all_points.append(pts3d)

    all_points = np.vstack(all_points)

    print('[4] Save PLY')
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    o3d.io.write_point_cloud(out_ply, pcd)

    print('✅ DONE:', out_ply)

# ==========================
# RUN
# ==========================
if __name__ == '__main__':
    main(
        img_dir='/root/ai/hiep/cnn/SuperGluePretrainedNetwork/car/79_8257_17428/images',
        out_ply='79_8257_17428_noK.ply'
    )
