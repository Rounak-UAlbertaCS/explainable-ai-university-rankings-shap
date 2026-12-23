import numpy as np

from rankings.analysis import leave_one_out, mean_baseline_mae
from rankings.data import load, per_student, repair


def test_table_is_consistent():
    x, y = load()
    assert x.shape == (16, 39) and y.is_monotonic_increasing and not x.isna().any().any()
    assert (x["male_students"] + x["female_students"] == x["total_students"]).all()
    assert (x[["students_within_state", "students_outside_state", "students_outside_country"]].sum(axis=1) == x["total_students"]).all()


def test_repair_changes_only_the_copied_value():
    x, _ = load()
    changed = repair(x) != x
    assert changed.to_numpy().sum() == 1 and changed["spend_library_inr"].sum() == 1


def test_per_student_removes_size():
    x = repair(load()[0])
    np.testing.assert_allclose(per_student(x * 2).drop(columns="median_salary_inr"), per_student(x).drop(columns="median_salary_inr"))


def test_held_out_shap_adds_up_to_the_prediction():
    x, y = load()
    prediction, base, values = leave_one_out(repair(x), y.to_numpy(float), trees=20)
    np.testing.assert_allclose(base + values.sum(axis=1), prediction, rtol=1e-6)


def test_prediction_does_not_use_its_own_rank():
    x, y = load()
    changed = y.to_numpy(float).copy()
    changed[3] = 500
    a, _, _ = leave_one_out(repair(x), y.to_numpy(float), trees=10)
    b, _, _ = leave_one_out(repair(x), changed, trees=10)
    assert a[3] == b[3]


def test_mean_baseline():
    assert mean_baseline_mae(np.array([1.0, 3.0])) == 2.0
