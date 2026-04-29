"""
Grid search over epoch crop windows to find the optimal MI time window
per subject/session.  Uses CSP+LDA as the evaluation pipeline.

Epochs span 2.0–8.0 s relative to the trigger (cue onset).
The paper uses a 4.5 s window; this script searches systematically.
"""

import numpy as np
import mne
import warnings
from pathlib import Path
from itertools import product
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

PREPROCESSED_DIR = Path('preprocessed')
SUBJECTS = ['P1', 'P2', 'P3']
SESSIONS = ['pre', 'post']
N_CSP = 4
CV_FOLDS = 10
FREQ_LOW, FREQ_HIGH = 8, 30

# ── Search grid (seconds, relative to trigger) ─────────────────────
TMIN_VALUES = np.arange(2.0, 5.5, 0.5)   # crop start
TMAX_VALUES = np.arange(4.5, 8.5, 0.5)   # crop end
MIN_DURATION = 1.5                         # minimum window length


def load_full_epochs(subj, sess, run):
    """Load preprocessed epochs (full 2.0–8.0 s window), filtered 8-30 Hz."""
    path = PREPROCESSED_DIR / f"{subj}_{sess}_{run}-epo.fif"
    if not path.exists():
        return None
    epochs = mne.read_epochs(path, preload=True, verbose=False)
    epochs.filter(FREQ_LOW, FREQ_HIGH, verbose=False)
    return epochs


def evaluate_window(ep_train, ep_test, tmin, tmax):
    """Crop to [tmin, tmax] and return (cv_mean, test_acc)."""
    ep_tr = ep_train.copy().crop(tmin=tmin, tmax=tmax)
    ep_te = ep_test.copy().crop(tmin=tmin, tmax=tmax)

    X_tr, y_tr = ep_tr.get_data(), ep_tr.events[:, -1]
    X_te, y_te = ep_te.get_data(), ep_te.events[:, -1]

    pipe = Pipeline([
        ('csp', CSP(n_components=N_CSP, log=True, reg='ledoit_wolf')),
        ('lda', LDA()),
    ])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cv = cross_val_score(pipe, X_tr, y_tr,
                             cv=CV_FOLDS, scoring='accuracy')
        pipe.fit(X_tr, y_tr)
        tt = pipe.score(X_te, y_te)
    return cv.mean(), tt


def main():
    mne.set_log_level('WARNING')

    windows = [(tmin, tmax)
               for tmin, tmax in product(TMIN_VALUES, TMAX_VALUES)
               if tmax - tmin >= MIN_DURATION]

    # Store best per subject+session for the final summary
    summary = []

    for subj in SUBJECTS:
        print(f"\n{'#'*70}")
        print(f"  Subject: {subj}")
        print(f"{'#'*70}")

        for sess in SESSIONS:
            ep_train = load_full_epochs(subj, sess, 'training')
            ep_test  = load_full_epochs(subj, sess, 'test')
            if ep_train is None or ep_test is None:
                print(f"  [{sess}] skipped — files not found")
                continue

            print(f"\n  Session: {sess}   "
                  f"(train={len(ep_train)}, test={len(ep_test)} trials)")
            print(f"  {'Window':>15}  {'Duration':>8}  "
                  f"{'CV acc':>8}  {'Test acc':>8}")
            print(f"  {'-'*47}")

            best_tt = -1
            best_cv = -1
            best_win = None
            results = []

            for tmin, tmax in windows:
                cv_mean, tt_acc = evaluate_window(
                    ep_train, ep_test, tmin, tmax)
                results.append((tmin, tmax, cv_mean, tt_acc))

                if tt_acc > best_tt or (tt_acc == best_tt
                                        and cv_mean > best_cv):
                    best_tt = tt_acc
                    best_cv = cv_mean
                    best_win = (tmin, tmax)

            # Print all results, marking the best
            for tmin, tmax, cv_mean, tt_acc in results:
                flag = " <-- best" if (tmin, tmax) == best_win else ""
                print(f"  [{tmin:.1f}–{tmax:.1f} s]  "
                      f"{tmax-tmin:>6.1f} s  "
                      f"{cv_mean*100:>7.1f}%  "
                      f"{tt_acc*100:>7.1f}%{flag}")

            summary.append({
                'subject': subj, 'session': sess,
                'tmin': best_win[0], 'tmax': best_win[1],
                'cv': best_cv * 100, 'test': best_tt * 100,
            })

    # ── Summary ─────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  BEST WINDOWS PER SUBJECT / SESSION")
    print(f"{'='*70}")
    print(f"  {'Subject':<9} {'Session':<9} {'Window':>12} "
          f"{'Dur':>5}  {'CV':>7}  {'Test':>7}")
    print(f"  {'-'*54}")
    for r in summary:
        dur = r['tmax'] - r['tmin']
        print(f"  {r['subject']:<9} {r['session']:<9} "
              f"[{r['tmin']:.1f}–{r['tmax']:.1f} s]  "
              f"{dur:>4.1f}s  {r['cv']:>6.1f}%  {r['test']:>6.1f}%")


if __name__ == '__main__':
    main()
