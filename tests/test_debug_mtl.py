"""Checks for modeling/mtl.py: output shapes and the masked multi-task loss."""

import numpy as np
import pandas as pd
import torch

from breast_cancer_mlp.modeling.mtl import (
    MultiTaskLoss,
    MultiTaskMLP,
    encode_labels,
    imbalance_weights,
    masked_task_loss,
    task_specs,
    to_probabilities,
)

# 4 toy tumors: Ki67 unknown for all of them, other labels partly missing
LABELS = pd.DataFrame(
    {
        "er": [1, 0, np.nan, 1],
        "pgr": [1, 0, 1, np.nan],
        "her2": [0, 1, 0, 0],
        "ki67": [np.nan] * 4,
        "grade": [1, 2, 3, np.nan],
        "pam50": ["LumA", "Basal", "Her2", None],
    }
)


def test_shapes_and_finite_loss_with_an_unlabelled_target():
    torch.manual_seed(0)
    tasks = task_specs(grade_head="ordinal", pam50=True)
    model = MultiTaskMLP(n_inputs=20, tasks=tasks)
    logits, z = model(torch.randn(4, 20))
    assert {t: v.shape[1] for t, v in logits.items()} == {
        "er": 1,
        "pgr": 1,
        "her2": 1,
        "ki67": 1,
        "grade": 2,
        "pam50": 5,
    }
    assert z.shape == (4, 100)

    y = encode_labels(LABELS, tasks)
    pw, cw = imbalance_weights(
        {t: v for t, v in y.items() if t != "ki67"},
        {t: s for t, s in tasks.items() if t != "ki67"},
    )
    total, parts = MultiTaskLoss(tasks, pos_weight=pw, class_weight=cw)(logits, y)
    assert torch.isfinite(total)  # no NaN even though Ki67 has no labels at all
    assert parts["ki67"] == 0.0
    total.backward()  # gradients flow
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_missing_labels_do_not_affect_the_loss():
    y = torch.tensor([1.0, float("nan"), 0.0])
    a = masked_task_loss("binary", torch.tensor([[2.0], [5.0], [-1.0]]), y)
    b = masked_task_loss(
        "binary", torch.tensor([[2.0], [-9.0], [-1.0]]), y
    )  # only the NaN row changed
    assert torch.isclose(a, b)


def test_ordinal_probabilities_sum_to_one():
    probs = to_probabilities({"grade": torch.randn(6, 2)}, {"grade": ("ordinal", 2)})["grade"]
    assert probs.shape == (6, 3)
    assert np.allclose(probs.sum(1), 1)
