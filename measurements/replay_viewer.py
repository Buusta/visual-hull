"""Replay a saved two-camera RealSense dataset to the existing Godot client.

This server intentionally does not import pyrealsense2 or require connected cameras.
Run it with a capture directory created by realtime_viewer.py, for example:
    python replay_viewer.py captures/20261215_154500

The TCP protocol and commands match realtime_viewer.py / read_cam.gd:
    B = report the already-recorded background
    C = load/publish the saved point clouds and hull
    N = manual offset for camera B (6 floats)
    S = save the current alignment to this dataset's extrinsics.npy
    R = reset manual offset
    I = ICP refine alignment
"""
import argparse
import json
import select
import socket
import struct
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

HOST, PORT = "127.0.0.1", 9000
FPS = 30
SCRIPT_DIR = Path(__file__).resolve().parent
CAPTURE_ROOT = SCRIPT_DIR / "captures"
EXTRINSICS_FILE = SCRIPT_DIR / "extrinsics.npy"
CROP_MIN = np.array([-0.3, -0.3, 0.2])
CROP_MAX = np.array([0.3, 0.3, 1.0])
VOXEL = 0.004
OUTLIER_RADIUS = 0.012
OUTLIER_MIN_NEIGHBORS = 8
MSG_HULL, MSG_POINTS_A, MSG_POINTS_B = 2, 3, 4
ARG_SIZE = {ord("B"): 0, ord("C"): 0, ord("N"): 24, ord("S"): 0, ord("R"): 0, ord("I"): 0}
FLIP = np.diag([1.0, -1.0, -1.0])


def send(conn, msg_type, payload):
    conn.sendall(struct.pack("<BI", msg_type, len(payload)) + payload)


def apply(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]


def to_godot(points):
    return (points * np.array([1.0, -1.0, -1.0])).astype(np.float32)


def voxel_down(points, size):
    if len(points) == 0:
        return points
    keys = np.floor(points / size).astype(np.int64)
    _, indices = np.unique(keys, axis=0, return_index=True)
    return points[indices]


def in_box(points):
    return np.all((points > CROP_MIN) & (points < CROP_MAX), axis=1)


def prep(points):
    return voxel_down(points[in_box(points)], VOXEL)


def clean(points):
    """Remove sparse outliers and keep the largest connected point cluster."""
    if len(points) < 50:
        return points
    pairs = cKDTree(points).query_pairs(OUTLIER_RADIUS, output_type="ndarray")
    if len(pairs) == 0:
        return points[:0]
    degree = np.bincount(pairs.ravel(), minlength=len(points))
    points = points[degree >= OUTLIER_MIN_NEIGHBORS]
    if len(points) < 50:
        return points
    pairs = cKDTree(points).query_pairs(OUTLIER_RADIUS, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
        shape=(len(points), len(points)),
    )
    _, labels = connected_components(graph, directed=False)
    return points[labels == np.bincount(labels).argmax()]


def build_hull(points):
    """Return float32 triangle vertices, ordered for Godot's front-face convention."""
    hull = ConvexHull(points)
    triangles = points[hull.simplices].copy()
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    flip = np.einsum("ij,ij->i", cross, hull.equations[:, :3]) > 0
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    return triangles.astype(np.float32)


def icp(src, dst, iters=40, max_d=0.02):
    """Point-to-point ICP; return a 4x4 transform that moves src toward dst."""
    if len(src) == 0 or len(dst) == 0:
        return np.eye(4)
    tree = cKDTree(dst)
    transform = np.eye(4)
    current = src.copy()
    for _ in range(iters):
        distances, indices = tree.query(current)
        mask = distances < max_d
        if mask.sum() < 20:
            break
        a, b = current[mask], dst[indices[mask]]
        ca, cb = a.mean(0), b.mean(0)
        u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1] *= -1
            rotation = vt.T @ u.T
        translation = cb - rotation @ ca
        current = current @ rotation.T + translation
        incremental = np.eye(4)
        incremental[:3, :3], incremental[:3, 3] = rotation, translation
        transform = incremental @ transform
    return transform


class Rig:
    """Cam B -> A transform plus a manual offset around the merged object's center."""

    def __init__(self, base):
        self.base = base
        self.off = np.zeros(6)
        self.pa = None
        self.pb = None
        self.c = np.zeros(3)

    def _center(self):
        clouds = [p for p in (prep(self.pa), prep(apply(self.pb, self.base))) if len(p)]
        if not clouds:
            return np.zeros(3)
        both = np.vstack(clouds)
        return (both.min(0) + both.max(0)) / 2

    def set_cloud(self, pa, pb):
        self.pa = clean(prep(pa))
        self.pb = clean(voxel_down(pb[in_box(apply(pb, self.base))], VOXEL)) if len(pb) else pb
        self.c = self._center()

    def effective(self):
        rotation = FLIP @ Rotation.from_euler("xyz", self.off[3:], degrees=True).as_matrix() @ FLIP
        translation = FLIP @ self.off[:3]
        offset = np.eye(4)
        offset[:3, :3] = rotation
        offset[:3, 3] = self.c - rotation @ self.c + translation
        return offset @ self.base

    def set_base(self, transform):
        self.base = transform
        self.off[:] = 0
        if self.pa is not None:
            self.c = self._center()


def publish(conn, rig):
    if rig.pa is None:
        return
    a = prep(rig.pa)
    b = prep(apply(rig.pb, rig.effective()))
    send(conn, MSG_POINTS_A, to_godot(a).tobytes())
    send(conn, MSG_POINTS_B, to_godot(b).tobytes())
    both = np.vstack([a, b])
    if len(both) >= 4:
        try:
            send(conn, MSG_HULL, build_hull(to_godot(both)).tobytes())
        except Exception as exc:
            print("Hull failed:", exc)
    else:
        print("Too few points after crop/cleanup")
    print(f"Published A: {len(a)} pts, B: {len(b)} pts")


def handle(cmd, arg, conn, dataset, rig):
    if cmd == ord("B"):
        if dataset["background_captured"]:
            print("This dataset already contains the recorded background; replay cannot record a new one.")
        else:
            print("This dataset has no recorded background; replay cannot capture one without the cameras.")
    elif cmd == ord("C"):
        if dataset["points_a"] is None or dataset["points_b"] is None:
            print("Dataset is missing camera_a_points.npy or camera_b_points.npy")
            return
        rig.set_cloud(dataset["points_a"], dataset["points_b"])
        publish(conn, rig)
    elif cmd == ord("N"):
        rig.off = np.array(struct.unpack("<6f", arg), dtype=float)
        publish(conn, rig)
    elif cmd == ord("R"):
        rig.off[:] = 0
        publish(conn, rig)
    elif cmd == ord("S"):
        transform = rig.effective()
        np.save(dataset["path"] / "extrinsics.npy", transform)
        rig.set_base(transform)
        print(f"Saved replay alignment to {dataset['path'] / 'extrinsics.npy'}")
    elif cmd == ord("I") and rig.pa is not None:
        transform = rig.effective()
        a, b = prep(rig.pa), prep(apply(rig.pb, transform))
        if len(a) > 50 and len(b) > 50:
            rig.set_base(icp(b, a) @ transform)
            print("ICP done (press Save to keep it in this dataset)")
            publish(conn, rig)


def _read_image(path, fallback):
    if path.exists():
        return path.read_bytes()
    ok, encoded = cv2.imencode(".jpg", fallback, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return encoded.tobytes() if ok else b""


def load_dataset(folder):
    folder = folder.expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {folder}")
    try:
        metadata = json.loads((folder / "metadata.json").read_text())
    except (OSError, json.JSONDecodeError):
        metadata = {}

    def load_points(name):
        path = folder / name
        if not path.exists():
            return None
        points = np.load(path, allow_pickle=False)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"Expected an (N, 3) point array in {path}, got {points.shape}")
        return np.asarray(points, dtype=np.float32)

    points_a = load_points("camera_a_points.npy")
    points_b = load_points("camera_b_points.npy")
    fallback = np.zeros((480, 640, 3), dtype=np.uint8)
    colors = [
        _read_image(folder / "camera_a_color.jpg", fallback),
        _read_image(folder / "camera_b_color.jpg", fallback),
    ]
    return {
        "path": folder,
        "metadata": metadata,
        "background_captured": bool(metadata.get("background_captured", (folder / "camera_a_background_z.npy").exists() and (folder / "camera_b_background_z.npy").exists())),
        "points_a": points_a,
        "points_b": points_b,
        "colors": colors,
    }


def list_datasets():
    if not CAPTURE_ROOT.is_dir():
        return []
    return sorted(
        (p for p in CAPTURE_ROOT.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def choose_dataset(argument):
    if argument:
        candidate = Path(argument).expanduser()
        if candidate.is_absolute() or candidate.exists():
            return candidate
        beside_script = SCRIPT_DIR / candidate
        if beside_script.exists():
            return beside_script
        # A bare folder name is interpreted as a child of ./captures.
        if len(candidate.parts) == 1:
            under_captures = CAPTURE_ROOT / candidate
            if under_captures.exists():
                return under_captures
        return candidate
    candidates = [p for p in list_datasets() if (p / "camera_a_points.npy").exists() and (p / "camera_b_points.npy").exists()]
    if not candidates:
        raise FileNotFoundError(
            f"No completed captures found in {CAPTURE_ROOT}. Capture a dataset with realtime_viewer.py first."
        )
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description="Replay a saved two-camera dataset to Godot without RealSense hardware.")
    parser.add_argument("dataset", nargs="?", help="Capture folder; defaults to the newest completed capture")
    parser.add_argument("--list", action="store_true", help="List available capture folders and exit")
    args = parser.parse_args()

    if args.list:
        datasets = list_datasets()
        if not datasets:
            print(f"No captures found in {CAPTURE_ROOT}")
        for folder in datasets:
            marker = "ready" if (folder / "camera_a_points.npy").exists() and (folder / "camera_b_points.npy").exists() else "incomplete"
            print(f"{marker:10} {folder}")
        return

    dataset = load_dataset(choose_dataset(args.dataset))
    folder = dataset["path"]
    if (folder / "extrinsics.npy").exists():
        base = np.load(folder / "extrinsics.npy")
        print(f"Loaded dataset alignment: {folder / 'extrinsics.npy'}")
    elif EXTRINSICS_FILE.exists():
        base = np.load(EXTRINSICS_FILE)
        print(f"Dataset has no extrinsics.npy; using {EXTRINSICS_FILE}")
    else:
        base = np.eye(4)
        print("WARNING: no extrinsics.npy found; using identity alignment")

    print(f"Replaying: {folder}")
    print(f"Saved points: A={0 if dataset['points_a'] is None else len(dataset['points_a'])}, "
          f"B={0 if dataset['points_b'] is None else len(dataset['points_b'])}")
    rig = Rig(base)

    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)
    try:
        while True:
            print(f"Waiting for Godot on {HOST}:{PORT}...")
            conn, address = server.accept()
            print(f"Godot connected from {address}")
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            rx = bytearray()
            try:
                while True:
                    # Re-send the static images at the same nominal cadence as the live server.
                    for i, jpeg in enumerate(dataset["colors"]):
                        if jpeg:
                            send(conn, i, jpeg)
                    ready, _, _ = select.select([conn], [], [], 1.0 / FPS)
                    if ready:
                        data = conn.recv(4096)
                        if not data:
                            break
                        rx.extend(data)
                    while rx:
                        cmd = rx[0]
                        if cmd not in ARG_SIZE:
                            del rx[0]
                            continue
                        needed = 1 + ARG_SIZE[cmd]
                        if len(rx) < needed:
                            break
                        arg = bytes(rx[1:needed])
                        del rx[:needed]
                        handle(cmd, arg, conn, dataset, rig)
            except (ConnectionError, BrokenPipeError, OSError) as exc:
                print(f"Godot disconnected: {exc}")
            finally:
                conn.close()
    finally:
        server.close()


if __name__ == "__main__":
    main()
