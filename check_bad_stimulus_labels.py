import mne
raw = mne.io.read_raw_fif(r"C:\Users\USER\Desktop\thesis\Anaysis\Data_CogLoad\preprocessed_data\sub-001\ses-a\eeg\sub-001_ses-a_task-color_run-01_desc-preprocessed_eeg.fif", preload=False)
print(sorted(set(raw.annotations.description)))
