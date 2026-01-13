import os
import glob
import cv2
import torch
import numpy as np
import open3d as o3d

from models.superpoint import SuperPoint
from models.superglue import SuperGlue

device = 'cuda' if torch.cuda.is_available() else 'cpu'



K = np.array([
    [2892.33, 0.0, 823.205],
    [0.0, 2883.18, 619.071],
    [0.0, 0.0, 1.0]
])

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
# SUPERGLUE MATCHING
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
        'image0': img0,   # 🔥 BẮT BUỘC
        'image1': img1,   # 🔥 BẮT BUỘC
    }
    return superglue(data)


# ==========================
# POSE ESTIMATION
# ==========================
def estimate_pose(kpts0, kpts1):
    E, _ = cv2.findEssentialMat(
        kpts0, kpts1, K,
        method=cv2.RANSAC,
        threshold=1.0,
        prob=0.999
    )
    _, R, t, _ = cv2.recoverPose(E, kpts0, kpts1, K)
    return R, t

# ==========================
# TRIANGULATION
# ==========================
def triangulate(P0, P1, pts0, pts1):
    pts4d = cv2.triangulatePoints(P0, P1, pts0.T, pts1.T)
    pts3d = (pts4d[:3] / pts4d[3]).T
    return pts3d

# ==========================
# MAIN
# ==========================
def main(img_dirm, out_obj):
    print('[1] Loading images...')
    paths, images = load_images(img_dir)

    print('[2] Extracting SuperPoint features...')
    features = extract_features(images)

    poses = [(np.eye(3), np.zeros((3, 1)))]
    all_points = []

    print('[3] Sequential matching & triangulation...')
    for i in range(len(features) - 1):
        print(f'  Pair {i} -> {i+1}')

        f0, f1 = features[i], features[i+1]
        matches = match_pair(
            features[i],
            features[i+1],
            images[i],
            images[i+1]
        )

        idx0 = matches['matches0'][0].cpu().numpy()
        valid = idx0 > -1

        if valid.sum() < 20:
            print('   ⚠️ Too few matches, skip')
            poses.append(poses[-1])
            continue

        kpts0 = f0['keypoints'][valid].cpu().numpy()
        kpts1 = f1['keypoints'][idx0[valid]].cpu().numpy()

        R, t = estimate_pose(kpts0, kpts1)

        R_prev, t_prev = poses[-1]
        R_new = R @ R_prev
        t_new = R @ t_prev + t
        poses.append((R_new, t_new))

        P0 = K @ np.hstack([R_prev, t_prev])
        P1 = K @ np.hstack([R_new, t_new])

        pts3d = triangulate(P0, P1, kpts0, kpts1)
        all_points.append(pts3d)

    all_points = np.vstack(all_points)

    print('[4] Saving OBJ...')
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    # o3d.io.write_point_cloud(OUT_PLY, pcd)
    points = np.asarray(pcd.points)
    write_obj_points(out_obj, points)
    
    print('✅ DONE:', out_obj)

def write_obj_points(filename, points):
    with open(filename, 'w') as f:
        for p in points:
            f.write(f"v {p[0]} {p[1]} {p[2]}\n")

def write_obj_points_with_color(filename, points, colors):
    with open(filename, 'w') as f:
        for p, c in zip(points, colors):
            f.write(
                f"v {p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]}\n"
            )

def get_colors_from_image(img_path, kpts):
    img = cv2.imread(img_path)
    h, w, _ = img.shape

    colors = []
    for x, y in kpts:
        x = int(np.clip(x, 0, w - 1))
        y = int(np.clip(y, 0, h - 1))
        b, g, r = img[y, x]
        colors.append([r/255, g/255, b/255])

    return np.array(colors)


if __name__ == '__main__':
    # ==========================
    # CONFIG
    # ==========================
    # for src_path in glob.glob("./dtu/*"):
    #     print(src_path)
    #     vid = src_path.split("/")[-1]
    vid = "meta_1"
    img_dir = f'/root/ai/hiep/cnn/SuperGluePretrainedNetwork/car/421_58413_112559/images'
    out_obj = f'{vid}_reconstruction.obj'
    main(img_dir, out_obj)
