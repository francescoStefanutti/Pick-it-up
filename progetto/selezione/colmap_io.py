import numpy as np
from PIL import Image

def qvec_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def read_cameras(path):
    cameras = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            cam_id, model = int(parts[0]), parts[1]
            params = [float(p) for p in parts[4:]]
            if model.startswith("SIMPLE"):
                fx = fy = params[0]
                cx, cy = params[1], params[2]
            else:
                fx, fy, cx, cy = params[:4]
            cameras[cam_id] = {
                "width": int(parts[2]),
                "height": int(parts[3]),
                "K": np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]),
            }
    return cameras


def read_images(path):
    images = {}
    with open(path) as f:
        lines = [line for line in f if not line.startswith("#")]
    for header in lines[0::2]:
        parts = header.split()
        if not parts:
            continue
        images[int(parts[0])] = {
            "R": qvec_to_rotmat([float(v) for v in parts[1:5]]),
            "t": np.array([float(v) for v in parts[5:8]]),
            "camera_id": int(parts[8]),
            "name": " ".join(parts[9:]),
        }
    return images


def read_points3d(path):
    xyz, rgb = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            xyz.append([float(v) for v in parts[1:4]])
            rgb.append([int(v) for v in parts[4:7]])
    return np.array(xyz), np.array(rgb)


class Camera:
    def __init__(self, params):
        self.A = np.array([params[0:3], params[4:7], params[8:11]])
        self.b = np.array(params[3:12:4])

    def center(self):
        return -np.dot(np.linalg.inv(self.A), self.b)

    def proj(self, p):
        return np.dot(p, self.A.T) + self.b


def camera_from_colmap(K, R, t):
    P = K @ np.hstack([R, t[:, None]])
    return Camera(P.ravel())


def load_views(scene, image_dir="images_4", colmap_dir="sparse_txt", prefisso=""):
    cameras = read_cameras(f"{scene}/{colmap_dir}/cameras.txt")
    images = read_images(f"{scene}/{colmap_dir}/images.txt")

    first = images[min(images)]
    height, width = np.array(Image.open(f"{scene}/{image_dir}/{first['name']}")).shape[:2]

    views = []
    for image_id in sorted(images):
        image = images[image_id]
        if not image['name'].startswith(prefisso):
            continue
        camera = cameras[image["camera_id"]]
        K = camera["K"].copy()
        K[:2] *= width / camera["width"]
        views.append({
            "name": image["name"],
            "path": f"{scene}/{image_dir}/{image['name']}",
            "camera": camera_from_colmap(K, image["R"], image["t"]),
            "width": width,
            "height": height,
        })
    return views