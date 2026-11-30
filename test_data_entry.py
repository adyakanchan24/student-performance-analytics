"""Tests for manual data entry (TC-16 ... TC-21)."""
import pandas as pd
import pytest

from modules import data_entry as de
from modules.data_loader import REQUIRED_COLUMNS


@pytest.fixture
def base():
    return pd.DataFrame(
        [["STU001", 1, "Mathematics", 70, 90]], columns=REQUIRED_COLUMNS
    )


def rows(*recs):
    return pd.DataFrame(list(recs), columns=REQUIRED_COLUMNS)


def test_valid_row_added_and_student_id_normalised(base):
    r = de.prepare_new_records(rows([" stu002 ", 1, "mathematics", 55, 80]), base, de.empty_records_df())
    assert len(r.added) == 1
    assert r.added.iloc[0]["student_id"] == "STU002"
    assert r.added.iloc[0]["subject"] == "Mathematics"  # reuses existing spelling


def test_invalid_marks_and_attendance_rejected(base):
    r = de.prepare_new_records(
        rows(["STU002", 1, "Physics", 150, 80], ["STU002", 1, "Chemistry", 60, -5]),
        base, de.empty_records_df())
    assert r.added.empty and len(r.rejected) == 2


def test_missing_value_rejected(base):
    r = de.prepare_new_records(rows(["STU002", 1, "Physics", None, 80]), base, de.empty_records_df())
    assert r.added.empty and len(r.rejected) == 1


def test_duplicate_skipped_unless_overwrite(base):
    dup = rows(["STU001", 1, "Mathematics", 99, 99])
    skipped = de.prepare_new_records(dup, base, de.empty_records_df(), overwrite=False)
    assert skipped.added.empty and len(skipped.skipped_duplicates) == 1
    over = de.prepare_new_records(dup, base, de.empty_records_df(), overwrite=True)
    assert len(over.added) == 1 and over.replaced_count == 1


def test_compose_lets_manual_override_base(base):
    manual = rows(["STU001", 1, "Mathematics", 99, 99], ["STU003", 2, "Physics", 40, 60])
    out = de.compose_dataset(base, manual)
    assert len(out) == 2
    assert out[out.student_id == "STU001"].iloc[0]["marks"] == 99


def test_merge_replaces_same_key():
    a = rows(["STU009", 1, "Physics", 50, 70])
    b = rows(["STU009", 1, "Physics", 65, 72])
    assert de.merge_manual_records(a, b).iloc[0]["marks"] == 65


def test_new_dataset_from_empty():
    r = de.prepare_new_records(rows(["STU001", 1, "Maths", 80, 90]), None, de.empty_records_df())
    assert len(r.added) == 1


def test_empty_input_graceful(base):
    r = de.prepare_new_records(rows([None, None, None, None, None]), base, de.empty_records_df())
    assert r.added.empty and r.notes


def test_quick_entry_skips_untouched_subjects():
    tmpl = de.build_quick_entry_template(["Maths", "Physics"])
    tmpl.loc[0, ["marks", "attendance"]] = [70, 85]
    out = de.quick_entry_to_rows(tmpl, "STU010", 2)
    assert len(out) == 1 and out.iloc[0]["student_id"] == "STU010"


def test_persistence_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(de, "ADDED_RECORDS_PATH", tmp_path / "added.csv")
    df = rows(["STU001", 1, "Maths", 80, 90])
    de.save_records(df)
    assert len(de.load_saved_records()) == 1
    de.save_records(de.empty_records_df())
    assert de.load_saved_records().empty
