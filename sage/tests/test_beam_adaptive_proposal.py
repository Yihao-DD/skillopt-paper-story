"""Zero-API unit tests for beam_proposal='adaptive' (Adaptive Dual-Proposal).

Covers the only NEW logic that isn't an existing-path no-op: the pure suffix
builder ``_beam_contrastive_suffix``. The sequential dispatch + reflect-kwarg
injection reuse the already-tested structured-role plumbing
(error_system / success_system kwargs through ``adapter.reflect``), and
beam_proposal in {seed, structured} + beam_width==1 are unchanged (covered by
the existing beam tests). Importing the symbol also smoke-tests that the patched
trainer module still imports cleanly.
"""
from skillopt.engine.trainer import _beam_contrastive_suffix


def test_empty_or_contentless_returns_blank():
    # Arrange / Act / Assert: nothing to contrast against -> "" so the caller
    # falls back to the default analyst prompts (== plain seed proposal).
    assert _beam_contrastive_suffix([]) == ""
    assert _beam_contrastive_suffix(None) == ""
    assert _beam_contrastive_suffix([None, {}]) == ""  # falsy entries are skipped


def test_renders_prior_edits_and_contrastive_instruction():
    # Arrange
    prior = [{"k": 0, "ranked_items": [{"operation": "add", "content": "guard NaNs"}]}]
    # Act
    suffix = _beam_contrastive_suffix(prior)
    # Assert: contrastive lens header + the explicit "different/complementary"
    # instruction + the rendered prior edit, keyed by proposal number.
    assert "COMPLEMENTARY / CONTRASTIVE" in suffix
    assert "DIFFERENT and COMPLEMENTARY" in suffix
    assert "Proposal #0" in suffix
    assert "guard NaNs" in suffix


def test_candidate_without_edits_still_blocks():
    # A truthy candidate that selected no edits is still surfaced (so candidate 1
    # is told "the other proposal changed nothing concrete").
    suffix = _beam_contrastive_suffix([{"k": 0, "ranked_items": []}])
    assert "Proposal #0" in suffix
    assert "(no concrete edits)" in suffix


def test_long_edit_is_truncated():
    big = {"operation": "add", "content": "X" * 2000}
    suffix = _beam_contrastive_suffix([{"k": 0, "ranked_items": [big]}])
    assert "…" in suffix                 # ellipsis marks truncation
    assert "X" * 2000 not in suffix      # not the full payload
    # rendered line is capped (500 chars + ellipsis), not the raw 2000-char edit
    assert len(suffix) < 1500


def test_non_serializable_edit_falls_back_to_str_without_raising():
    # json.dumps would raise on a set; the builder must degrade to str(), never crash.
    suffix = _beam_contrastive_suffix([{"k": 0, "ranked_items": [{"x": {1, 2, 3}}]}])
    assert "Proposal #0" in suffix       # produced output, no exception


def test_multiple_priors_all_rendered():
    prior = [
        {"k": 0, "ranked_items": [{"operation": "add", "content": "A"}]},
        {"k": 1, "ranked_items": [{"operation": "delete", "content": "B"}]},
    ]
    suffix = _beam_contrastive_suffix(prior)
    assert "Proposal #0" in suffix
    assert "Proposal #1" in suffix
