"""Read/write calibration YAML files in a unified schema."""

import yaml
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


class CalibrationYAML:
    """
    Unified YAML read/write for calibration results.

    Schema::

        version: "1.0"
        date: "..."
        sensors:
          camera:
            K: [[...]]
            D: [...]
            image_size: [w, h]
            rms_error: ...
          stereo:
            R: [[...]]
            T: [...]
            baseline: ...
          camera_lidar:
            T_CL: [[...]]   # 4x4
            rms_error: ...
          hand_eye:
            T_X: [[...]]
            method: ...
    """

    VERSION = "1.0"

    # ------------------------------------------------------------------ #
    # Write                                                                #
    # ------------------------------------------------------------------ #

    @classmethod
    def save(cls, results: Dict[str, Any], output_path: str,
             comment: str = ""):
        """Save calibration results to YAML."""
        doc: Dict[str, Any] = {
            "version": cls.VERSION,
            "date"   : datetime.now().isoformat(timespec="seconds"),
        }
        if comment:
            doc["comment"] = comment

        sensors: Dict[str, Any] = {}

        for key, val in results.items():
            sensors[key] = cls._serialise(val)

        doc["sensors"] = sensors

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            yaml.dump(doc, f, default_flow_style=False, sort_keys=False)
        print(f"[CalibrationYAML] Saved → {output_path}")

    # ------------------------------------------------------------------ #
    # Read                                                                 #
    # ------------------------------------------------------------------ #

    @classmethod
    def load(cls, input_path: str) -> Dict[str, Any]:
        """Load calibration YAML and convert arrays back to numpy."""
        with open(input_path) as f:
            doc = yaml.safe_load(f)
        results = {}
        for key, val in doc.get("sensors", {}).items():
            results[key] = cls._deserialise(val)
        return results

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @classmethod
    def _serialise(cls, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: cls._serialise(v) for k, v in obj.items()
                    if not callable(v) and k not in ("T_CL", "T_LI",
                                                      "T_CI", "X", "T_LR")}
        if isinstance(obj, (list, tuple)):
            return [cls._serialise(v) for v in obj]
        if hasattr(obj, "to_matrix"):          # SE3 objects
            return obj.to_matrix().tolist()
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        return obj

    @classmethod
    def _deserialise(cls, obj: Any) -> Any:
        if isinstance(obj, list):
            arr = np.array(obj)
            if arr.ndim >= 2:
                return arr
            return arr
        if isinstance(obj, dict):
            return {k: cls._deserialise(v) for k, v in obj.items()}
        return obj
