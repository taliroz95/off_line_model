# from nback_pipeline_tamar_26082025 import main_n_back_py  # must be in the same folder as this file
# import h5py
#
# file_path = r"C:\Users\USER\Desktop\thesis\Data_CogLoad\Tamar\Tamar_eeg_n_back_test2025.08.18_16.09.55.hdf5"
#
# with h5py.File(file_path, "r") as f:
#     def print_hdf5(name, obj):
#         if isinstance(obj, h5py.Dataset):
#             print(f"DATASET: {name} shape={obj.shape} dtype={obj.dtype}")
#         elif isinstance(obj, h5py.Group):
#             print(f"GROUP:   {name}")
#     f.visititems(print_hdf5)
#
#
#
#
# results = main_n_back_py(r"C:\Users\USER\Desktop\thesis\Data_CogLoad\Tamar\Tamar_eeg_n_back_test2025.08.18_16.09.55.hdf5")  # adjust path if needed
# for k, v in results.items():
#     print(f"{k}: {v}")

from quite_successful_pipeline_diagnostic_21082025 import main_n_back_py  # must be in the same folder as this file
import h5py

file_path = r"C:\Users\USER\Desktop\thesis\Data_CogLoad\Adi\adi_n_back2025.10.09_15.12.55.hdf5"

with h5py.File(file_path, "r") as f:
    def print_hdf5(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(f"DATASET: {name} shape={obj.shape} dtype={obj.dtype}")
        elif isinstance(obj, h5py.Group):
            print(f"GROUP:   {name}")
    f.visititems(print_hdf5)




results = main_n_back_py(r"C:\Users\USER\Desktop\thesis\Data_CogLoad\Adi\adi_n_back2025.10.09_15.12.55.hdf5")  # adjust path if needed
for k, v in results.items():
    print(f"{k}: {v}")
