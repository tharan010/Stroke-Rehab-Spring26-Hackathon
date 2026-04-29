import numpy as np
import scipy.io as sio
import mne
from pathlib import Path
import gc

DATA_PATH = Path('.')
SAVE_DIR = Path('preprocessed')
SAVE_DIR.mkdir(exist_ok=True)

subjects = ['P1', 'P2', 'P3']
sessions = ['pre', 'post']
runs = ['training', 'test']

ch_names = [
    'FC3','FCz','FC4','C5','C3','C1','Cz','C2','C4','C6',
    'CP3','CP1','CPz','CP2','CP4','Pz'
]

event_id = {'left': 1, 'right': 2}


def load_raw(filepath):
    mat = sio.loadmat(filepath)
    y = mat['y']
    fs = int(mat['fs'][0][0])
    trig = mat['trig'].flatten()

    info = mne.create_info(ch_names=ch_names, sfreq=fs, ch_types='eeg')
    raw = mne.io.RawArray(y.T.astype('float64'), info)

    raw.set_montage(mne.channels.make_standard_montage('standard_1020'),
                    on_missing='ignore')

    return raw, trig


def get_events(trig):
    events = []
    for i in range(1, len(trig)):
        if trig[i] != 0 and trig[i-1] == 0:
            if trig[i] == 1:
                events.append([i, 0, 1])
            elif trig[i] == -1:
                events.append([i, 0, 2])
    return np.array(events)


for subj in subjects:
    for sess in sessions:
        for run in runs:

            fname = f"{subj}_{sess}_{run}.mat"
            fpath = DATA_PATH / fname
            if not fpath.exists():
                print(f"[skip] {fname} not found")
                continue

            print(f"\nProcessing: {subj} {sess} {run}")
            raw, trig = load_raw(fpath)

            # Automatic bad channel detection via variance
            data_arr = raw.get_data()
            ch_var = np.var(data_arr, axis=1)
            median_var = np.median(ch_var)
            bad_mask = (ch_var > 5 * median_var) | (ch_var < median_var / 5)
            bads = [ch_names[i] for i in range(len(ch_names)) if bad_mask[i]]
            raw.info['bads'] = bads
            if bads:
                print(f"  Auto-detected bad channels: {bads}")
                raw.interpolate_bads(reset_bads=True)

            raw.set_eeg_reference('average')
            # 4th-order Butterworth bandpass 1-40 Hz
            raw.filter(1., 40., method='iir',
                       iir_params=dict(order=4, ftype='butter'))
            events = get_events(trig)
            print(f"  Trials detected: {len(events)}")

            epochs = mne.Epochs(
                raw,
                events,
                event_id=event_id,
                tmin=2.0,
                tmax=8.0,
                baseline=None,
                detrend=1,
                preload=True,
                verbose=False
            )

            # Automatic epoch rejection: drop trials whose peak-to-peak
            # amplitude exceeds 3x the median across all epochs
            data_ep = epochs.get_data()                       # (n, ch, t)
            ptp = np.ptp(data_ep, axis=2).max(axis=1)        # max p2p per trial
            threshold = 3 * np.median(ptp)
            bad_idx = np.where(ptp > threshold)[0].tolist()
            if bad_idx:
                epochs.drop(bad_idx, reason='auto_ptp', verbose=False)

            print(f"  Kept: {len(epochs)} / {len(events)} epochs  "
                  f"(rejected {len(bad_idx)} by peak-to-peak threshold)")

            key = f"{subj}_{sess}_{run}"
            epo_path = SAVE_DIR / f"{key}-epo.fif"
            epochs.save(epo_path, overwrite=True)
            print(f"  Saved: {epo_path}")

            del raw, epochs
            gc.collect()

print("\nAll preprocessing complete.")
