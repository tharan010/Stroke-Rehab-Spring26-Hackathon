"""
CSP + LDA classifier for Left vs Right motor imagery.

Loads preprocessed MNE epochs from the preprocessed/ directory,
applies a 8-30 Hz bandpass (mu/beta range), extracts CSP features,
and classifies with LDA.

Two evaluation modes per subject/session:
  1. 10-fold cross-validation on the training run
  2. Train on training run, evaluate on test run
"""

import numpy as np
import mne
from pathlib import Path
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

# ── Settings ────────────────────────────────────────────────────────
PREPROCESSED_DIR = Path('preprocessed')
SUBJECTS = ['P1', 'P2', 'P3']
SESSIONS = ['pre', 'post']
N_CSP_COMPONENTS = 5          # first 2 + last 2 spatial filters
FREQ_LOW, FREQ_HIGH = 8, 30   # mu/beta band
CV_FOLDS = 10


def load_epochs(subj, sess, run):
    """Load a preprocessed epoch file and return (X, y)."""
    path = PREPROCESSED_DIR / f"{subj}_{sess}_{run}-epo.fif"
    if not path.exists():
        return None, None
    epochs = mne.read_epochs(path, preload=True, verbose=False)
    # Narrow the band to 8-30 Hz for CSP (preprocessing used 1-40 Hz)
    epochs.filter(FREQ_LOW, FREQ_HIGH, verbose=False)
    X = epochs.get_data()            # (n_trials, n_channels, n_times)
    y = epochs.events[:, -1]         # 1 = left, 2 = right
    return X, y


def run_classification():
    """Run CSP+LDA for every subject and session."""
    results = []

    for subj in SUBJECTS:
        for sess in SESSIONS:
            print(f"\n{'='*55}")
            print(f"  {subj}  |  {sess}")
            print(f"{'='*55}")

            X_train, y_train = load_epochs(subj, sess, 'training')
            X_test, y_test   = load_epochs(subj, sess, 'test')

            pipe = Pipeline([
                ('csp', CSP(n_components=N_CSP_COMPONENTS, log=True,
                             reg='ledoit_wolf')),
                ('lda', LDA()),
            ])

            # 10-fold CV 
            cv_scores = cross_val_score(pipe, X_train, y_train,
                                        cv=CV_FOLDS, scoring='accuracy')
            cv_mean = cv_scores.mean() * 100
            cv_std  = cv_scores.std() * 100

            results.append({
                'subject': subj, 'session': sess,
                'mode': 'CV', 'accuracy': cv_mean,
            })

            # ── Train → Test evaluation ─────────────────────────────
            if X_test is not None:
                pipe.fit(X_train, y_train)
                test_acc = pipe.score(X_test, y_test) * 100
                print(f"  Train→Test accuracy:   {test_acc:.1f} %")
                results.append({
                    'subject': subj, 'session': sess,
                    'mode': 'train→test', 'accuracy': test_acc,
                })
            else:
                print(f"  [skip] test file not found")

    # ── Summary table ───────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  SUMMARY")
    print(f"{'='*55}")
    print(f"  {'Subject':<9} {'Session':<9} {'Mode':<13} {'Accuracy':>8}")
    print(f"  {'-'*42}")
    for r in results:
        print(f"  {r['subject']:<9} {r['session']:<9} "
              f"{r['mode']:<13} {r['accuracy']:>7.1f} %")


if __name__ == '__main__':
    mne.set_log_level('WARNING')
    run_classification()
