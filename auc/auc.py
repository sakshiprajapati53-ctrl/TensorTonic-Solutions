import numpy as np

import numpy as np

def auc(fpr: list, tpr: list) -> float:
    """Returns the area under the ROC curve as a float."""
    fpr = np.asarray(fpr, dtype=float)
    tpr = np.asarray(tpr, dtype=float)

    area = 0.0
    for i in range(len(fpr) - 1):
        w = fpr[i + 1] - fpr[i]
        h = (tpr[i] + tpr[i + 1]) / 2.0
        area += w * h

    return float(area)
