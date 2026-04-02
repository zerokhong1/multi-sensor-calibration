"""Offline data collection helpers (image folders, numpy archives, ROS2 bags)."""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Iterator, Tuple
import json


# ------------------------------------------------------------------ #
# Image-folder loader                                                  #
# ------------------------------------------------------------------ #

class ImageFolderLoader:
    """Load calibration images from a directory."""

    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}

    def __init__(self, folder: str,
                 extensions: Optional[List[str]] = None,
                 sort: bool = True):
        self.folder = Path(folder)
        exts = extensions or list(self.IMAGE_EXTS)
        exts = {(e if e.startswith(".") else f".{e}").lower() for e in exts}

        candidates = [p for p in self.folder.iterdir()
                      if p.suffix.lower() in exts]
        self.paths = sorted(candidates) if sort else candidates

    def __len__(self) -> int:
        return len(self.paths)

    def __iter__(self) -> Iterator[Tuple[np.ndarray, str]]:
        for p in self.paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            yield img, str(p)

    def load_all(self) -> List[Tuple[np.ndarray, str]]:
        return list(self)


# ------------------------------------------------------------------ #
# Stereo-pair folder loader                                            #
# ------------------------------------------------------------------ #

class StereoPairLoader:
    """Load synchronised stereo pairs from two directories."""

    def __init__(self, left_folder: str, right_folder: str,
                 extensions: Optional[List[str]] = None):
        self.left_loader  = ImageFolderLoader(left_folder, extensions)
        self.right_loader = ImageFolderLoader(right_folder, extensions)
        assert len(self.left_loader) == len(self.right_loader), (
            f"Folder size mismatch: {len(self.left_loader)} left vs "
            f"{len(self.right_loader)} right"
        )

    def __len__(self) -> int:
        return len(self.left_loader)

    def __iter__(self) -> Iterator[Tuple[np.ndarray, np.ndarray, str, str]]:
        for (l_img, l_path), (r_img, r_path) in zip(
                self.left_loader, self.right_loader):
            yield l_img, r_img, l_path, r_path


# ------------------------------------------------------------------ #
# Point-cloud loader (numpy .npy or .npz)                              #
# ------------------------------------------------------------------ #

class PointCloudLoader:
    """Load point clouds stored as .npy / .npz files."""

    def __init__(self, folder: str):
        self.folder = Path(folder)
        self.paths  = sorted(self.folder.glob("*.np[yz]"))

    def __len__(self) -> int:
        return len(self.paths)

    def load(self, idx: int) -> np.ndarray:
        """Return (N, 3+) array for cloud *idx*."""
        p = self.paths[idx]
        if p.suffix == ".npy":
            return np.load(str(p))
        data = np.load(str(p))
        key  = list(data.keys())[0]
        return data[key]

    def __iter__(self) -> Iterator[Tuple[np.ndarray, str]]:
        for p in self.paths:
            yield self.load(self.paths.index(p)), str(p)


# ------------------------------------------------------------------ #
# Camera-LiDAR paired dataset                                          #
# ------------------------------------------------------------------ #

class CameraLiDARDataset:
    """
    Paired dataset: image + point cloud per observation.

    Expected folder layout::

        data_dir/
          sample_0000/
            image.png
            cloud.npy      # (N, 3) or (N, 4) float32
            metadata.json  # optional timestamps etc.
          sample_0001/
            ...
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.samples  = sorted(
            [d for d in self.data_dir.iterdir() if d.is_dir()]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s   = self.samples[idx]
        img = cv2.imread(str(s / "image.png"))

        cloud_path = s / "cloud.npy"
        cloud = np.load(str(cloud_path)) if cloud_path.exists() else None

        meta_path = s / "metadata.json"
        meta = (json.loads(meta_path.read_text())
                if meta_path.exists() else {})

        return img, cloud, meta

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


# ------------------------------------------------------------------ #
# Hand-eye dataset                                                     #
# ------------------------------------------------------------------ #

class HandEyeDataset:
    """
    Dataset of (robot_pose_4x4, camera_image) pairs for hand-eye calibration.

    The robot pose T_base_gripper can be given as:
      - a 4×4 numpy matrix
      - a dict with keys 'R' (3×3) and 't' (3,)
    """

    def __init__(self, data_dir: str):
        self.data_dir  = Path(data_dir)
        self.samples   = sorted(
            [d for d in self.data_dir.iterdir() if d.is_dir()]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s   = self.samples[idx]
        img = cv2.imread(str(s / "image.png"))

        T_path = s / "robot_pose.npy"
        T_robot = np.load(str(T_path)) if T_path.exists() else np.eye(4)

        meta_path = s / "metadata.json"
        meta = (json.loads(meta_path.read_text())
                if meta_path.exists() else {})

        return img, T_robot, meta

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]
