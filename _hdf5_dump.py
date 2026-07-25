"""Dump the structure of one g.tec HDF5 file (datasets, shapes, attrs, XML headers)."""
import sys
import h5py
import numpy as np

path = sys.argv[1]


def walk(name, obj):
    if isinstance(obj, h5py.Dataset):
        try:
            shape = obj.shape; dt = obj.dtype
        except Exception:
            shape, dt = "?", "?"
        print(f"  DATASET {name}  shape={shape} dtype={dt}")
    else:
        print(f"  GROUP   {name}")


with h5py.File(path, "r") as f:
    print("FILE:", path)
    print("=== tree ===")
    f.visititems(walk)
    print("=== root keys ===", list(f.keys()))
    # Try the standard g.tec locations
    for key in ["RawData/Samples", "RawData/AcquisitionTaskDescription",
                "RawData/DAQDeviceCapabilities", "RawData/SessionDescription",
                "AsynchronData/Time", "AsynchronData/TypeID", "AsynchronData/Value",
                "AsynchronData/AsynchronSignalTypes", "Version"]:
        if key in f:
            d = f[key]
            if isinstance(d, h5py.Dataset):
                arr = d[()]
                if arr.dtype.kind in ("S", "O", "u", "i") and arr.size < 5000 and (arr.dtype.kind in ("S", "O")):
                    txt = arr.tobytes().decode("utf-8", "replace") if arr.dtype.kind in ("S",) else str(arr)
                    print(f"\n--- {key} (len {arr.size}) ---\n{txt[:3000]}")
                else:
                    a = np.asarray(arr).ravel()
                    print(f"\n--- {key} shape={np.asarray(arr).shape} dtype={arr.dtype} "
                          f"first20={a[:20].tolist() if a.size else []}")
