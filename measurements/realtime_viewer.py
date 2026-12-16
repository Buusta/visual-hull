"""Two RealSense cameras -> live color to Godot.
Commands from Godot:
  B = record empty-scene background      C = capture object, merge, hull
  N = manual offset for cam B (6 floats) S = save current alignment to extrinsics.npy
  R = reset manual offset                I = ICP refine alignment
pip install pyrealsense2 opencv-python numpy scipy
"""
import json
import select
import socket
import struct
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

HOST, PORT = "127.0.0.1", 9000
W, H, FPS = 640, 480, 30

EXTRINSICS_FILE = Path(__file__).resolve().parent / "extrinsics.npy"  # 4x4, cam B -> cam A frame
CROP_MIN = np.array([-0.3, -0.3, 0.2])  # camera A frame, meters (x right, y down, z forward)
CROP_MAX = np.array([0.3, 0.3, 1.0])
VOXEL = 0.004
SETTLE_FRAMES = 15
BG_MARGIN = 0.02
EDGE_MAX = 0.03             # drop pixels whose 3x3 neighborhood spans more depth than this (m)
OUTLIER_RADIUS = 0.012      # neighbor search radius (m)
OUTLIER_MIN_NEIGHBORS = 8   # points with fewer neighbors are removed

MSG_HULL, MSG_POINTS_A, MSG_POINTS_B = 2, 3, 4  # 0 and 1 are the color streams
ARG_SIZE = {ord("B"): 0, ord("C"): 0, ord("N"): 24, ord("S"): 0, ord("R"): 0, ord("I"): 0}
FLIP = np.diag([1.0, -1.0, -1.0])  # RealSense <-> Godot axes

# Each B -> C sequence is saved as a reusable offline dataset.
CAPTURE_ROOT = Path(__file__).resolve().parent / "captures"
ACTIVE_CAPTURE_DIR = None
CAMERA_SERIALS = []
FORMAT_VERSION = 1


def send(conn, t, payload):
    conn.sendall(struct.pack("<BI", t, len(payload)) + payload)


def _save_jpeg(path, image):
    """Save the same JPEG format/quality that is streamed to Godot."""
    if image is None:
        return False
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        return False
    path.write_bytes(encoded.tobytes())
    return True


def _write_metadata(folder, updates):
    path = folder / "metadata.json"
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            data = {}
    else:
        data = {}
    data.update(updates)
    path.write_text(json.dumps(data, indent=2) + "\n")


def _new_capture_dir(cams, rig, save_background_images=False):
    """Start a dataset folder and persist the current background/alignment."""
    global ACTIVE_CAPTURE_DIR
    CAPTURE_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    folder = CAPTURE_ROOT / stamp
    suffix = 1
    while folder.exists():
        folder = CAPTURE_ROOT / f"{stamp}_{suffix:02d}"
        suffix += 1
    folder.mkdir()
    ACTIVE_CAPTURE_DIR = folder

    np.save(folder / "extrinsics.npy", rig.base)
    bg_saved = []
    for i, cam in enumerate(cams):
        label = "a" if i == 0 else "b"
        if cam.bg_z is not None:
            np.save(folder / f"camera_{label}_background_z.npy", cam.bg_z)
            bg_saved.append(True)
        else:
            bg_saved.append(False)
        if save_background_images:
            _save_jpeg(folder / f"camera_{label}_background.jpg", cam.color)

    _write_metadata(folder, {
        "format_version": FORMAT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "width": W,
        "height": H,
        "fps": FPS,
        "camera_serials": CAMERA_SERIALS,
        "background_captured": all(bg_saved),
        "object_captured": False,
        "coordinate_system": "RealSense point-cloud XYZ in meters; x right, y down, z forward",
        "points_description": "camera_*_points.npy contains background-filtered XYZ points captured by the live script",
    })
    print(f"Dataset started: {folder}")
    return folder


def _save_object_snapshot(cams, raw_points, filtered_points, rig):
    """Save a scene's RGB JPEGs and both raw/filtered XYZ point clouds."""
    global ACTIVE_CAPTURE_DIR
    if ACTIVE_CAPTURE_DIR is None:
        _new_capture_dir(cams, rig)
    folder = ACTIVE_CAPTURE_DIR
    counts = {}
    for i, (cam, raw, filtered) in enumerate(zip(cams, raw_points, filtered_points)):
        label = "a" if i == 0 else "b"
        _save_jpeg(folder / f"camera_{label}_color.jpg", cam.color)
        np.save(folder / f"camera_{label}_raw_points.npy", raw.astype(np.float32, copy=False))
        np.save(folder / f"camera_{label}_points.npy", filtered.astype(np.float32, copy=False))
        counts[label] = {"raw_points": int(len(raw)), "filtered_points": int(len(filtered))}

    # Preserve the effective transform, including any manual offset currently set
    # in Godot, so replay starts from the same alignment that was visible at capture.
    np.save(folder / "extrinsics.npy", rig.effective())
    _write_metadata(folder, {
        "object_captured": True,
        "background_captured": all(cam.bg_z is not None for cam in cams),
        "point_counts": counts,
        "object_capture_at": datetime.now().astimezone().isoformat(),
    })
    print(f"Saved offline dataset: {folder}")


def apply(p, T):
    return p @ T[:3, :3].T + T[:3, 3]


def to_godot(p):
    return (p * np.array([1, -1, -1])).astype(np.float32)


def voxel_down(p, s):
    if len(p) == 0:
        return p
    k = np.floor(p / s).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return p[idx]


def in_box(p):
    return np.all((p > CROP_MIN) & (p < CROP_MAX), axis=1)


def prep(p):
    """Crop + voxel downsample."""
    return voxel_down(p[in_box(p)], VOXEL)


def clean(p):
    """Remove sparse outliers, then keep only the largest connected blob."""
    if len(p) < 50:
        return p
    pairs = cKDTree(p).query_pairs(OUTLIER_RADIUS, output_type="ndarray")
    p = p[np.bincount(pairs.ravel(), minlength=len(p)) >= OUTLIER_MIN_NEIGHBORS]
    if len(p) < 50:
        return p
    pairs = cKDTree(p).query_pairs(OUTLIER_RADIUS, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(p), len(p)))
    _, lab = connected_components(g, directed=False)
    return p[lab == np.bincount(lab).argmax()]


def build_hull(p):
    """(n,3,3) float32 triangles, clockwise from outside (Godot front face)."""
    hull = ConvexHull(p)
    tri = p[hull.simplices].copy()
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", cross, hull.equations[:, :3]) > 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri.astype(np.float32)


def icp(src, dst, iters=40, max_d=0.02):
    """Point-to-point ICP, returns 4x4 that moves src onto dst."""
    tree = cKDTree(dst)
    T = np.eye(4)
    cur = src.copy()
    for _ in range(iters):
        d, idx = tree.query(cur)
        m = d < max_d
        if m.sum() < 20:
            break
        a, b = cur[m], dst[idx[m]]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        t = cb - R @ ca
        cur = cur @ R.T + t
        Ti = np.eye(4)
        Ti[:3, :3], Ti[:3, 3] = R, t
        T = Ti @ T
    return T


class Cam:
    def __init__(self, serial):
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
        cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
        self.pipe.start(cfg)
        self.pc = rs.pointcloud()
        self.color = None
        self.bg_z = None

    def poll(self):
        f = self.pipe.poll_for_frames()
        if not f:
            return False
        c = f.get_color_frame()
        if c:
            self.color = np.asanyarray(c.get_data())
            return True
        return False

    def _grab(self):
        tf = rs.temporal_filter()
        depth = None
        for _ in range(SETTLE_FRAMES):
            d = self.pipe.wait_for_frames().get_depth_frame()
            if d:
                depth = tf.process(d).as_depth_frame()
        pts = self.pc.calculate(depth)
        return np.asanyarray(pts.get_vertices()).view(np.float32).reshape(-1, 3).copy()

    def capture_background(self):
        self.bg_z = self._grab()[:, 2].reshape(H, W)

    def filter_points(self, v):
        """Apply edge and optional background filtering to an already-grabbed cloud."""
        z = np.ascontiguousarray(v[:, 2].reshape(H, W))
        valid = z > 0
        k = np.ones((3, 3), np.uint8)
        valid &= (cv2.dilate(z, k) - cv2.erode(z, k)) < EDGE_MAX  # drop flying pixels at depth edges
        if self.bg_z is not None:
            valid &= (self.bg_z == 0) | (self.bg_z - z > BG_MARGIN)
            valid = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
        return v[valid.ravel()]

    def capture_points(self):
        return self.filter_points(self._grab())


class Rig:
    """Holds the cam B -> A transform plus a manual offset applied about the object's center."""

    def __init__(self, base):
        self.base = base
        self.off = np.zeros(6)  # tx,ty,tz (m), rx,ry,rz (deg), in Godot axes
        self.pa = self.pb = None
        self.c = np.zeros(3)

    def _center(self):
        """Center of the merged object: bounding-box center of cropped A + base-aligned B."""
        pts = [p for p in (prep(self.pa), prep(apply(self.pb, self.base))) if len(p)]
        if not pts:
            return np.zeros(3)
        both = np.vstack(pts)
        return (both.min(0) + both.max(0)) / 2

    def set_cloud(self, pa, pb):
        self.pa = clean(prep(pa))
        # crop B using the base alignment, clean it in its own frame
        self.pb = clean(voxel_down(pb[in_box(apply(pb, self.base))], VOXEL)) if len(pb) else pb
        self.c = self._center()

    def effective(self):
        R = FLIP @ Rotation.from_euler("xyz", self.off[3:], degrees=True).as_matrix() @ FLIP
        t = FLIP @ self.off[:3]
        Toff = np.eye(4)
        Toff[:3, :3], Toff[:3, 3] = R, self.c - R @ self.c + t
        return Toff @ self.base

    def set_base(self, T):
        self.base = T
        self.off[:] = 0
        if self.pa is not None:
            self.c = self._center()


def publish(conn, rig):
    if rig.pa is None:
        return
    a, b = prep(rig.pa), prep(apply(rig.pb, rig.effective()))
    send(conn, MSG_POINTS_A, to_godot(a).tobytes())
    send(conn, MSG_POINTS_B, to_godot(b).tobytes())
    both = np.vstack([a, b])
    if len(both) >= 4:
        try:
            send(conn, MSG_HULL, build_hull(to_godot(both)).tobytes())
        except Exception as e:
            print("Hull failed:", e)
    else:
        print("Too few points after background removal + crop")
    print(f"A: {len(a)} pts, B: {len(b)} pts")


def handle(cmd, arg, conn, cams, rig):
    global ACTIVE_CAPTURE_DIR
    if cmd == ord("B"):
        for c in cams:
            c.capture_background()
        _new_capture_dir(cams, rig, save_background_images=True)
        print("Background captured and saved. Now place the object and press Capture.")
    elif cmd == ord("C"):
        if cams[0].bg_z is None or cams[1].bg_z is None:
            print("WARNING: no background recorded, using crop box only")
        # Save the raw point cloud as well as the filtered cloud so processing can
        # be inspected/reworked later without connecting the cameras again.
        raw = [c._grab() for c in cams]
        filtered = [c.filter_points(v) for c, v in zip(cams, raw)]
        if ACTIVE_CAPTURE_DIR is None:
            _new_capture_dir(cams, rig)
        _save_object_snapshot(cams, raw, filtered, rig)
        rig.set_cloud(filtered[0], filtered[1])
        publish(conn, rig)
    elif cmd == ord("N"):
        rig.off = np.array(struct.unpack("<6f", arg), dtype=float)
        publish(conn, rig)
    elif cmd == ord("R"):
        rig.off[:] = 0
        publish(conn, rig)
    elif cmd == ord("S"):
        T = rig.effective()
        np.save(EXTRINSICS_FILE, T)
        if ACTIVE_CAPTURE_DIR is not None:
            np.save(ACTIVE_CAPTURE_DIR / "extrinsics.npy", T)
        rig.set_base(T)
        print(f"Saved {EXTRINSICS_FILE}" + (f" and {ACTIVE_CAPTURE_DIR / 'extrinsics.npy'}" if ACTIVE_CAPTURE_DIR else ""))
    elif cmd == ord("I") and rig.pa is not None:
        T = rig.effective()
        a, b = prep(rig.pa), prep(apply(rig.pb, T))
        if len(a) > 50 and len(b) > 50:
            rig.set_base(icp(b, a) @ T)
            print("ICP done (press Save to keep it)")
            publish(conn, rig)


def main():
    global CAMERA_SERIALS
    serials = sorted(d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices())
    if len(serials) < 2:
        raise RuntimeError(f"Need 2 cameras, found {len(serials)}")
    CAMERA_SERIALS = serials[:2]
    print("Cameras (A, B):", CAMERA_SERIALS)
    cams = [Cam(s) for s in CAMERA_SERIALS]

    try:
        base = np.load(EXTRINSICS_FILE)
        print(f"Loaded {EXTRINSICS_FILE}")
    except OSError:
        print(f"WARNING: {EXTRINSICS_FILE} not found, using identity")
        base = np.eye(4)
    rig = Rig(base)

    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(1)
    try:
        while True:
            print("Waiting for Godot...")
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            rx = bytearray()
            try:
                while True:
                    got = False
                    for i, cam in enumerate(cams):
                        if cam.poll():
                            ok, jpg = cv2.imencode(".jpg", cam.color, [cv2.IMWRITE_JPEG_QUALITY, 75])
                            if ok:
                                send(conn, i, jpg.tobytes())
                                got = True
                    if select.select([conn], [], [], 0)[0]:
                        data = conn.recv(4096)
                        if not data:
                            break
                        rx += data
                    while rx:
                        cmd = rx[0]
                        if cmd not in ARG_SIZE:
                            del rx[0]
                            continue
                        need = 1 + ARG_SIZE[cmd]
                        if len(rx) < need:
                            break
                        arg = bytes(rx[1:need])
                        del rx[:need]
                        handle(cmd, arg, conn, cams, rig)
                    if not got:
                        time.sleep(0.002)
            except (ConnectionError, BrokenPipeError):
                pass
            finally:
                conn.close()
    finally:
        for c in cams:
            c.pipe.stop()


if __name__ == "__main__":
    main()
