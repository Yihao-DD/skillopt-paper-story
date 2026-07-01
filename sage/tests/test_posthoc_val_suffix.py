"""Regression test for the val18/val60 posthoc cache-collision footgun.

Background
----------
``tools/posthoc_select.py`` caches a trajectory skill's held-out VAL score under an
out-tag. Before this guard, that tag was ``posthoc_<tag>_<skill>_val`` — it did NOT
encode WHICH val split produced the score. Running the val18-vs-val60 eval-power
ablation with the same run tag would make the val18 request silently read the cached
val60 score (``eval_summary.json`` reuse), fabricating a "val18 == val60" null result
— the same class of bug that produced the earlier SSB -6.1 posthoc artifact.

The fix is two-layered and tested here:
  1. ``val_out_tag`` puts the val-split suffix in the cache dir name (val18 != val60).
  2. ``split_meta_mismatch`` is the hard backstop: a cache records the (split, dir)
     it was computed on, and reusing it for a different split must be refused.
"""
from __future__ import annotations

import json

from tools.sage_select_report import load_id_subset, parse_skill_name
from tools.sage_eval_versions import split_meta_mismatch, val_out_tag


def test_val_out_tag_separates_val18_and_val60():
    # The footgun: val18 and val60 evals of the SAME skill must NOT share a cache dir.
    t18 = val_out_tag("lm_selA_v18_s1", "skill_v0003", "val18")
    t60 = val_out_tag("lm_selA_v18_s1", "skill_v0003", "val60")
    assert t18 != t60
    assert t18.endswith("_val18")
    assert t60.endswith("_val60")


def test_val_out_tag_default_is_backcompat():
    # Default suffix preserves the pre-existing 'posthoc_<tag>_<skill>_val' layout so
    # already-paid-for val60 caches remain readable as the val60 side (--val-suffix val).
    assert val_out_tag("t", "skill_v0001") == "posthoc_t_skill_v0001_val"


def test_split_meta_mismatch_refuses_cross_split_reuse():
    meta60 = {"split": "valid_seen", "split_dir": "data/lm_sel_v60"}
    # exact match -> safe to reuse
    assert split_meta_mismatch(meta60, "valid_seen", "data/lm_sel_v60") is False
    # val18 requested but val60 cached (the footgun) -> MUST flag
    assert split_meta_mismatch(meta60, "valid_seen", "data/lm_sel_v18") is True
    # different split name on the same dir -> flag
    assert split_meta_mismatch(meta60, "valid_unseen", "data/lm_sel_v60") is True


def test_split_meta_mismatch_backcompat_when_meta_absent():
    # A pre-guard cache (no sidecar) makes no claim -> never raises (back-compat).
    assert split_meta_mismatch(None, "valid_seen", "data/lm_sel_v60") is False
    assert split_meta_mismatch({}, "valid_seen", "data/lm_sel_v60") is False


def test_parse_skill_name_roundtrips_with_suffix():
    # post-hoc_ship must extract the skill stem for the matching suffix family.
    assert parse_skill_name("posthoc_lm_s1_skill_v0003_val18", "lm_s1", "val18") == "skill_v0003"
    assert parse_skill_name("posthoc_lm_s1_skill_v0012_val60", "lm_s1", "val60") == "skill_v0012"
    assert parse_skill_name("posthoc_t_skill_v0001_val", "t", "val") == "skill_v0001"


def test_tag_and_parse_are_inverse():
    # val_out_tag (writer) and parse_skill_name (reader) must agree across suffixes.
    for suffix in ("val", "val18", "val60"):
        tag = val_out_tag("run_s2", "skill_v0007", suffix)
        assert parse_skill_name(tag, "run_s2", suffix) == "skill_v0007"


def test_load_id_subset_reads_items_json(tmp_path):
    # items.json form: a list of dicts with an "id" field (the SkillOpt split layout).
    p = tmp_path / "items.json"
    p.write_text(json.dumps([{"id": "202511:17", "q": "a"}, {"id": "202601:8", "q": "b"}]),
                 encoding="utf-8")
    assert load_id_subset(str(p)) == {"202511:17", "202601:8"}


def test_load_id_subset_accepts_bare_list_and_wrapped(tmp_path):
    # bare list of ids
    p1 = tmp_path / "ids.json"
    p1.write_text(json.dumps(["1", 2, "x:3"]), encoding="utf-8")  # ints are stringified
    assert load_id_subset(str(p1)) == {"1", "2", "x:3"}
    # wrapped under "items"
    p2 = tmp_path / "wrapped.json"
    p2.write_text(json.dumps({"items": [{"id": "a"}, {"id": "b"}]}), encoding="utf-8")
    assert load_id_subset(str(p2)) == {"a", "b"}


def test_load_id_subset_reads_csv_uid_column(tmp_path):
    # OfficeQA split layout: val.csv with a 'uid' column (no 'id').
    p = tmp_path / "val.csv"
    p.write_text("uid,question,answer\nUID0156,q1,a1\nUID0157,q2,a2\n", encoding="utf-8")
    assert load_id_subset(str(p)) == {"UID0156", "UID0157"}
