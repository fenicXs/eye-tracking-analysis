import eoglearn
import mne
from pathlib import Path

# This will download one dots-task file from EEGEyeNet (OpenNeuro EDF)
fpath = eoglearn.datasets.fetch_eegeyenet()
print(fpath)

# Double-check the file actually exists on disk
print(Path(fpath).exists())
