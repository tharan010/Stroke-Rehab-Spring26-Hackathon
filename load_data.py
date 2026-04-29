import numpy as np
import mne
import scipy.io as sio
from pathlib import Path

PREPROCESSED_DIR = Path(__file__).parent / 'preprocessed'
RAW_DIR = Path(__file__).parent
SUBJECTS = ['P1', 'P2', 'P3']
SESSIONS = ['pre', 'post']
RUNS = ['training', 'test']
FREQ_LOW, FREQ_HIGH = 8, 30

CH_NAMES = [
    'FC3', 'FCz', 'FC4', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6',
    'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'Pz'
]
EVENT_ID = {'left': 1, 'right': 2}


def _get_events(trig):
    """Detect event onsets from trigger channel."""
    events = []
    for i in range(1, len(trig)):
        if trig[i] != 0 and trig[i - 1] == 0:
            if trig[i] == 1:
                events.append([i, 0, 1])
            elif trig[i] == -1:
                events.append([i, 0, 2])
    return np.array(events)


def load_all():
    mne.set_log_level('WARNING')
    data = {}

    for subj in SUBJECTS:
        for sess in SESSIONS:
            for run in RUNS:
                path = PREPROCESSED_DIR / f"{subj}_{sess}_{run}-epo.fif"
                if not path.exists():
                    print(f"[skip] {path.name} not found")
                    continue

                epochs = mne.read_epochs(path, preload=True, verbose=False)
                epochs.filter(FREQ_LOW, FREQ_HIGH, verbose=False)

                data[(subj, sess, run)] = {
                    'X': epochs.get_data(),
                    'y': epochs.events[:, -1],
                    'info': epochs.info,
                    'sfreq': epochs.info['sfreq'],
                }
                n = len(epochs)
                print(f"  loaded {path.name:30s}  ->  {n} trials")

    print(f"\nTotal entries: {len(data)}")
    return data

def load_all_singlepass(tmin=3.5, tmax=8.0, use_laplacian=True):

    mne.set_log_level('WARNING')
    data = {}

    for subj in SUBJECTS:
        for sess in SESSIONS:
            for run in RUNS:
                mat_path = RAW_DIR / f"{subj}_{sess}_{run}.mat"
                epo_path = PREPROCESSED_DIR / f"{subj}_{sess}_{run}-epo.fif"

                if not mat_path.exists():
                    print(f"[skip] {mat_path.name} not found")
                    continue

                # --- load raw .mat ---
                mat = sio.loadmat(str(mat_path))
                y_eeg = mat['y']
                fs = int(mat['fs'][0][0])
                trig = mat['trig'].flatten()

                info = mne.create_info(
                    ch_names=CH_NAMES, sfreq=fs, ch_types='eeg')
                raw = mne.io.RawArray(
                    y_eeg.T.astype('float64'), info, verbose=False)
                raw.set_montage(
                    mne.channels.make_standard_montage('standard_1020'),
                    on_missing='ignore')

                # --- reference ---
                if not use_laplacian:
                    raw.set_eeg_reference('average', verbose=False)

                # --- single-pass bandpass filter ---
                raw.filter(FREQ_LOW, FREQ_HIGH, verbose=False)

                # --- surface Laplacian (CSD) ---
                if use_laplacian:
                    raw.set_eeg_reference('average', verbose=False)
                    epochs_for_csd = mne.Epochs(
                        raw, _get_events(trig), event_id=EVENT_ID,
                        tmin=tmin, tmax=tmax,
                        baseline=None, detrend=1,
                        preload=True, verbose=False)
                    epochs_csd = mne.preprocessing.compute_current_source_density(
                        epochs_for_csd, verbose=False)

                # --- epoch (non-Laplacian path) ---
                if use_laplacian:
                    epochs = epochs_csd
                else:
                    events = _get_events(trig)
                    epochs = mne.Epochs(
                        raw, events, event_id=EVENT_ID,
                        tmin=tmin, tmax=tmax,
                        baseline=None, detrend=1,
                        preload=True, verbose=False,
                    )

                # --- keep only trials that survived manual rejection ---
                if epo_path.exists():
                    clean = mne.read_epochs(
                        epo_path, preload=False, verbose=False)
                    kept = set(clean.selection)
                    drop_idx = [i for i, sel in enumerate(epochs.selection)
                                if sel not in kept]
                    if drop_idx:
                        epochs.drop(drop_idx, reason='rejected_in_preproc',
                                    verbose=False)

                key = f"{subj}_{sess}_{run}"
                ref_label = "CSD" if use_laplacian else "CAR"
                data[(subj, sess, run)] = {
                    'X': epochs.get_data(),
                    'y': epochs.events[:, -1],
                    'info': epochs.info,
                    'sfreq': fs,
                }
                n = len(epochs)
                print(f"  loaded {key:30s}  ->  {n} trials  ({ref_label})")

    print(f"\nTotal entries: {len(data)}")
    return data



def _concat(entries):
    """Stack X and y from a list of data dicts."""
    X = np.concatenate([e['X'] for e in entries])
    y = np.concatenate([e['y'] for e in entries])
    return X, y


def get_subject_data(data, subject, session=None, run=None):
    """Get concatenated (X, y) for one subject, optionally filtered."""
    entries = [
        v for (s, sess, r), v in data.items()
        if s == subject
        and (session is None or sess == session)
        and (run is None or r == run)
    ]
    return _concat(entries)


def get_session_data(data, session):
    """Get concatenated (X, y) for a session ('pre' or 'post'), all subjects."""
    entries = [v for (_, sess, _), v in data.items() if sess == session]
    return _concat(entries)


def get_pooled_data(data):
    """Get all trials concatenated across every subject/session/run."""
    return _concat(list(data.values()))


def get_train_test(data, subject, session):
    """Get (X_train, y_train, X_test, y_test) for one subject+session."""
    X_tr, y_tr = get_subject_data(data, subject, session, run='training')
    X_te, y_te = get_subject_data(data, subject, session, run='test')
    return X_tr, y_tr, X_te, y_te


if __name__ == '__main__':
    print("=== Singlepass loader (recommended) ===")
    data = load_all_singlepass()
    print()
    for key, val in data.items():
        subj, sess, run = key
        n, ch, t = val['X'].shape
        left = np.sum(val['y'] == 1)
        right = np.sum(val['y'] == 2)
        print(f"  {subj} {sess:4s} {run:8s}  |  "
              f"{n} trials ({left}L / {right}R)  |  "
              f"{ch} ch x {t} samples  |  {val['sfreq']:.0f} Hz")
