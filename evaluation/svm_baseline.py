"""M0: TF-IDF + LinearSVC reference, using the shared representation factory.

Kept as a module rather than inlined so that task_calibration.py,
shortcut_diagnosis.py, the student pilot and the formal matrix all measure the
SVM the same way - the divergence between them was exactly the n-gram bug.
"""
from __future__ import annotations

import numpy as np
from sklearn.svm import LinearSVC

from evaluation.metrics import classification_report_dict
from utils.config import CFG
from utils.tfidf import make_vectorizer, tokenise_many

CAL = CFG["calibration"]


def fit_and_eval(texts_train, y_train, texts_eval, y_eval, labels,
                 seed: int = 42):
    """Fit on the training texts, score the evaluation texts.

    The vocabulary is fitted on the training texts ONLY; `labels` is the fixed
    class order so the confusion matrix aligns with the TextCNN groups.
    """
    tr = tokenise_many(list(texts_train))
    ev = tokenise_many(list(texts_eval))
    vec = make_vectorizer(max_features=int(CAL["tfidf_max_features"]),
                          ngram_min=int(CAL["tfidf_ngram_min"]),
                          ngram_max=int(CAL["tfidf_ngram_max"]))
    Xtr = vec.fit_transform(tr)
    Xev = vec.transform(ev)
    ytr = np.asarray(y_train)
    yev = np.asarray(y_eval)
    clf = LinearSVC(C=float(CAL["svm_C"]), max_iter=int(CAL["svm_max_iter"]),
                    random_state=seed)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xev)
    rep = classification_report_dict(yev, pred, labels)
    rep.update({
        "pred": pred, "y": yev, "seed": seed,
        "n_features": int(Xtr.shape[1]),
        "params": None,
        "note": "TF-IDF word 1-2gram (lowercase=False) + LinearSVC; vocabulary "
                "fitted on the training texts only; deterministic given data",
    })
    return rep