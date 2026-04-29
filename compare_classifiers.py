"""
Compare CSP+LDA vs CSP+SVM on MI data.
"""

import numpy as np
import warnings
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from mne.decoding import CSP

from load_data import load_all_singlepass, get_train_test, SUBJECTS, SESSIONS

N_CSP = 4
CV_FOLDS = 10

def make_pipelines():
    return {
        'CSP+LDA': Pipeline([
            ('csp', CSP(n_components=N_CSP, log=True, reg='ledoit_wolf')),
            ('lda', LDA()),
        ]),
        'CSP+SVM': Pipeline([
            ('csp', CSP(n_components=N_CSP, log=True, reg='ledoit_wolf')),
            ('svm', SVC(kernel='rbf')),
        ]),
    }

# ── Main comparison ────────────────────────────────────────────────

COL_W = 14

def run_comparison():
    data = load_all_singlepass()
    names = list(make_pipelines().keys())

    cv_results = {}
    tt_results = {}

    for subj in SUBJECTS:
        cv_results[subj] = {}
        tt_results[subj] = {}

        for sess in SESSIONS:
            cv_results[subj][sess] = {}
            tt_results[subj][sess] = {}

            X_tr, y_tr, X_te, y_te = get_train_test(data, subj, sess)

            print(f"\n{'='*70}")
            print(f"  {subj} | {sess}  "
                  f"(train={len(y_tr)}, test={len(y_te)})")
            print(f"{'='*70}")
            print(f"  {'Pipeline':<{COL_W}} {'CV acc':>10}  {'Train->Test':>11}")
            print(f"  {'-'* (COL_W + 24)}")

            for name, pipe in make_pipelines().items():
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    cv = cross_val_score(pipe, X_tr, y_tr,
                                         cv=CV_FOLDS, scoring='accuracy')
                cv_mean = cv.mean() * 100

                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    pipe.fit(X_tr, y_tr)
                    tt_acc = pipe.score(X_te, y_te) * 100

                cv_results[subj][sess][name] = cv_mean
                tt_results[subj][sess][name] = tt_acc

                print(f"  {name:<{COL_W}} {cv_mean:>9.1f}%  {tt_acc:>10.1f}%")

    # ── Grand summary ───────────────────────────────────────────────
    print(f"\n{'='*90}")
    print("  GRAND SUMMARY  --  Train->Test accuracy (%)")
    print(f"{'='*90}")

    col_hdrs = [f"{s}_{ss}" for s in SUBJECTS for ss in SESSIONS]
    print(f"  {'Pipeline':<{COL_W}}", end='')
    for h in col_hdrs:
        print(f" {h:>9}", end='')
    print(f" {'  Mean':>7}")
    print(f"  {'-'* (COL_W + 10*len(col_hdrs) + 7)}")

    for name in names:
        accs = []
        print(f"  {name:<{COL_W}}", end='')
        for subj in SUBJECTS:
            for sess in SESSIONS:
                a = tt_results[subj][sess].get(name, np.nan)
                accs.append(a)
                print(f" {a:>8.1f}%", end='')
        print(f" {np.nanmean(accs):>6.1f}%")

    # ── Per-subject average ─────────────────────────────────────────
    print(f"\n  PER-SUBJECT AVERAGE (Train->Test)")
    print(f"  {'Pipeline':<{COL_W}}", end='')
    for subj in SUBJECTS:
        print(f" {subj:>9}", end='')
    print()
    print(f"  {'-'* (COL_W + 10*len(SUBJECTS))}")

    for name in names:
        print(f"  {name:<{COL_W}}", end='')
        for subj in SUBJECTS:
            vals = [tt_results[subj][ss][name] for ss in SESSIONS]
            print(f" {np.mean(vals):>8.1f}%", end='')
        print()


if __name__ == '__main__':
    run_comparison()
