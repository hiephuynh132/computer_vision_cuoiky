import os
import cv2
import numpy as np
import torch
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import zipfile
import shutil
from glob import glob
import io
import base64

from models.superpoint import SuperPoint
from models.superglue import SuperGlue

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max
app.config['ALLOWED_EXTENSIONS'] = {'jpg', 'jpeg', 'png', 'txt', 'zip'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables for models
device = None
superpoint = None
superglue = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def init_models():
    global device, superpoint, superglue
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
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

def load_scene(image_dir, cam_dir):
    image_paths = sorted(glob(os.path.join(image_dir, "*.jpg"))) + \
                  sorted(glob(os.path.join(image_dir, "*.jpeg"))) + \
                  sorted(glob(os.path.join(image_dir, "*.png")))

    images = []
    image_tensors = []
    Ks, Rs, ts = [], [], []

    for img_path in image_paths:
        name = os.path.basename(img_path).rsplit('.', 1)[0]
        cam_path = os.path.join(cam_dir, f"{name}_cam.txt")

        if not os.path.exists(cam_path):
            continue

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        K, R, t = read_camera_file(cam_path)
        img_t = torch.from_numpy(img / 255.).float()[None, None].to(device)

        images.append(img)
        image_tensors.append(img_t)
        Ks.append(K)
        Rs.append(R)
        ts.append(t)

    return images, image_tensors, Ks, Rs, ts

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

@torch.no_grad()
def extract_features(image_tensors):
    feats = []
    for img in image_tensors:
        out = superpoint({'image': img})
        feats.append({
            'keypoints': out['keypoints'][0],
            'descriptors': out['descriptors'][0],
            'scores': out['scores'][0],
        })
    return feats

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

def export_obj(points, path="points_3d.obj"):
    with open(path, "w") as f:
        for p in points:
            f.write(f"v {p[0]} {p[1]} {p[2]}\n")

def reconstruct_scene(upload_id):
    image_dir = os.path.join(app.config['UPLOAD_FOLDER'], upload_id, 'images')
    cam_dir = os.path.join(app.config['UPLOAD_FOLDER'], upload_id, 'cams')
    
    images, image_tensors, Ks, Rs, ts = load_scene(image_dir, cam_dir)
    
    if len(images) < 2:
        return None, "Need at least 2 images with camera files"

    feats = extract_features(image_tensors)

    Ps = [
        K @ np.hstack([R, t.reshape(3, 1)])
        for K, R, t in zip(Ks, Rs, ts)
    ]

    points_3d = []
    total_pairs = (len(images) * (len(images) - 1)) // 2

    for i in range(len(images) - 1):
        for j in range(i + 1, len(images)):
            pred = match_pair(feats[i], feats[j], image_tensors[i], image_tensors[j])
            
            matches = pred['matches0'][0].cpu().numpy()
            valid = matches > -1

            pts0 = feats[i]['keypoints'][valid].cpu().numpy()
            pts1 = feats[j]['keypoints'][matches[valid]].cpu().numpy()

            for p0, p1 in zip(pts0, pts1):
                X = triangulate_point_multiview([Ps[i], Ps[j]], [p0, p1])

                if (Rs[i][2] @ X + ts[i][2] > 0) and \
                   (Rs[j][2] @ X + ts[j][2] > 0):
                    points_3d.append(X)

    if len(points_3d) == 0:
        return None, "No valid 3D points reconstructed"

    points_3d = np.array(points_3d)
    output_path = os.path.join(app.config['UPLOAD_FOLDER'], upload_id, 'result.obj')
    export_obj(points_3d, output_path)

    return output_path, f"Successfully reconstructed {len(points_3d)} 3D points"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    if 'files' not in request.files:
        return jsonify({'error': 'No files provided'}), 400

    files = request.files.getlist('files')
    upload_id = os.urandom(16).hex()
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], upload_id)
    image_dir = os.path.join(upload_path, 'images')
    cam_dir = os.path.join(upload_path, 'cams')
    
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(cam_dir, exist_ok=True)

    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            
            if filename.endswith('.zip'):
                zip_path = os.path.join(upload_path, filename)
                file.save(zip_path)
                
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    for item in zip_ref.namelist():
                        if item.endswith(('.jpg', '.jpeg', '.png')):
                            zip_ref.extract(item, image_dir)
                        elif item.endswith('_cam.txt'):
                            zip_ref.extract(item, cam_dir)
            else:
                if filename.endswith('_cam.txt'):
                    file.save(os.path.join(cam_dir, filename))
                else:
                    file.save(os.path.join(image_dir, filename))

    num_images = len(glob(os.path.join(image_dir, '*.*')))
    num_cams = len(glob(os.path.join(cam_dir, '*.txt')))

    return jsonify({
        'upload_id': upload_id,
        'num_images': num_images,
        'num_cams': num_cams
    })

@app.route('/reconstruct/<upload_id>', methods=['POST'])
def reconstruct(upload_id):
    try:
        output_path, message = reconstruct_scene(upload_id)
        
        if output_path is None:
            return jsonify({'error': message}), 400

        return jsonify({
            'success': True,
            'message': message,
            'download_url': f'/download/{upload_id}'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download/<upload_id>')
def download(upload_id):
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], upload_id, 'result.obj')
    if os.path.exists(file_path):
        return send_file(file_path, as_attachment=True, download_name='reconstruction.obj')
    return jsonify({'error': 'File not found'}), 404

@app.route('/status')
def status():
    device_info = "CUDA" if torch.cuda.is_available() else "CPU"
    return jsonify({
        'device': device_info,
        'models_loaded': superpoint is not None and superglue is not None
    })

if __name__ == '__main__':
    print("Initializing models...")
    init_models()
    print(f"Models loaded on {device}")
    app.run(debug=True, host='0.0.0.0', port=5000)