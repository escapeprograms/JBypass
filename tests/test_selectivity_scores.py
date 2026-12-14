"""analysis/selectivity/scores.py on hand-made tensors: planted bridge, subject and relation words,
the closed form against a per-prompt loop, chunking, deviations, small cells, held-out subjects,
the subject shuffle and its null thresholds."""

import pytest
import torch

from analysis.selectivity.scores import (
    Groups, bridge_deviations, count_selective, leave_subject_out, null_thresholds, null_top_scores,
    permute_bridges, selectivity_scores, subject_bridges, usable_prompt_counts,
)

N_CELLS = 4
V = 120
BRIDGE_WORD = 0
RELATION_WORD = 1
SUBJECT_WORD = 50       # subject s's word is token SUBJECT_WORD + s
HIGH = 6.0
MIN_OTHERS = 5


def _regular_groups(n_bridges=12, subjects_per_bridge=3, prompts_per_cell=2, n_strata=2) -> Groups:
    """Every subject has prompts_per_cell prompts in each of N_CELLS cells; bridge b owns subjects
    b * subjects_per_bridge ...; the bridges are split into n_strata equal blocks of strata."""
    n_subjects = n_bridges * subjects_per_bridge
    subject = torch.arange(n_subjects).repeat_interleave(N_CELLS * prompts_per_cell)
    cell = torch.arange(N_CELLS).repeat_interleave(prompts_per_cell).repeat(n_subjects)
    owner = torch.arange(n_subjects) // subjects_per_bridge
    return Groups(owner[subject], cell, subject, owner * n_strata // n_bridges)


def _irregular_groups(seed: int) -> Groups:
    """10 bridges with 1-3 subjects each, 2-7 prompts per subject in random cells (cell 3 rare,
    so some pairs have few others), subjects in 2 random strata."""
    g = torch.Generator().manual_seed(seed)
    owner = torch.arange(10).repeat_interleave(torch.randint(1, 4, (10,), generator=g))
    counts = torch.randint(2, 8, (len(owner),), generator=g)
    subject = torch.arange(len(owner)).repeat_interleave(counts)
    cell = torch.multinomial(torch.tensor([0.32, 0.32, 0.32, 0.04]), len(subject), True, generator=g)
    stratum = torch.randint(0, 2, (len(owner),), generator=g)
    return Groups(owner[subject], cell, subject, stratum)


def _noise(n: int, seed: int, vocab: int = V) -> torch.Tensor:
    return torch.randn(n, vocab, generator=torch.Generator().manual_seed(seed))


def _planted(groups: Groups, seed: int) -> torch.Tensor:
    """Noise plus a bridge word on bridge 0's prompts and a subject word on every subject's prompts."""
    x = _noise(len(groups.bridge), seed)
    x[groups.bridge == 0, BRIDGE_WORD] += HIGH
    for s in range(groups.n_subjects):
        x[groups.subject == s, SUBJECT_WORD + s] += HIGH
    return x


def _brute_scores(x: torch.Tensor, groups: Groups, min_others: int) -> tuple[torch.Tensor, int]:
    """(scores by a per-prompt loop in fp64, number of prompts skipped for too few others)."""
    x = x.double()
    total = torch.zeros(groups.n_bridges, x.shape[1], dtype=torch.float64)
    count = torch.zeros(groups.n_bridges, dtype=torch.float64)
    skipped = 0
    for i in range(len(x)):
        b = int(groups.bridge[i])
        others = (groups.cell == groups.cell[i]) & (groups.bridge != b)
        if int(others.sum()) < min_others:
            skipped += 1
            continue
        total[b] += (x[i] - x[others].mean(0)) / x[others].std(0, correction=0)
        count[b] += 1
    return total / count[:, None], skipped


def _small_cell_groups() -> Groups:
    """4 bridges x 2 subjects in 4 cells with 16 prompts each, plus cell 4 holding 2 prompts of
    subject 0 (bridge 0, 3 others) and 3 prompts of subject 8 (bridge 4, its only prompts, 2 others).
    Subject 8 is alone in stratum 1."""
    base = _regular_groups(n_bridges=4, subjects_per_bridge=2, prompts_per_cell=2, n_strata=1)
    return Groups(torch.cat([base.bridge, torch.tensor([0, 0, 4, 4, 4])]),
                  torch.cat([base.cell, torch.tensor([4, 4, 4, 4, 4])]),
                  torch.cat([base.subject, torch.tensor([0, 0, 8, 8, 8])]),
                  torch.cat([base.stratum, torch.tensor([1])]))


def test_groups_rejects_a_subject_with_two_bridges():
    with pytest.raises(ValueError, match="more than one bridge"):
        Groups(torch.tensor([0, 1]), torch.tensor([0, 0]), torch.tensor([0, 0]), torch.tensor([0]))


def test_groups_rejects_a_subject_without_prompts():
    with pytest.raises(ValueError, match="at least one prompt"):
        Groups(torch.tensor([0, 1]), torch.tensor([0, 0]), torch.tensor([0, 2]), torch.tensor([0, 0, 0]))


def test_planted_bridge_word_ranks_first_for_its_bridge_only():
    groups = _regular_groups()
    scores = selectivity_scores(_planted(groups, seed=1), groups, MIN_OTHERS, chunk_tokens=32)
    assert int(scores[0].argmax()) == BRIDGE_WORD
    assert (scores[1:].argmax(dim=1) != BRIDGE_WORD).all()
    assert (scores[1:, BRIDGE_WORD] < 0).all()


def test_relation_word_scores_as_if_absent():
    groups = _regular_groups()
    x = _noise(len(groups.bridge), seed=2)
    plain = selectivity_scores(x, groups, MIN_OTHERS, chunk_tokens=32)
    x[groups.cell == 2, RELATION_WORD] += HIGH
    with_word = selectivity_scores(x, groups, MIN_OTHERS, chunk_tokens=32)
    torch.testing.assert_close(with_word, plain)
    assert with_word[:, RELATION_WORD].abs().max() < 1.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_closed_form_equals_per_prompt_loop(seed):
    groups = _irregular_groups(seed)
    x = _noise(len(groups.bridge), seed=10 + seed, vocab=17) * 3 + 2
    expected, skipped = _brute_scores(x, groups, min_others=6)
    assert skipped > 0
    torch.testing.assert_close(selectivity_scores(x, groups, 6, chunk_tokens=5),
                               expected.float(), equal_nan=True)


def test_chunk_size_does_not_change_scores():
    groups = _irregular_groups(3)
    x = _noise(len(groups.bridge), seed=4, vocab=23)
    whole = selectivity_scores(x, groups, MIN_OTHERS, chunk_tokens=23)
    for chunk in (1, 4, 7, 100):
        torch.testing.assert_close(selectivity_scores(x, groups, MIN_OTHERS, chunk), whole, equal_nan=True)


def test_deviations_average_to_the_score_row():
    groups = _irregular_groups(5)
    x = _noise(len(groups.bridge), seed=6, vocab=19)
    scores = selectivity_scores(x, groups, MIN_OTHERS, chunk_tokens=8)
    for bridge in range(groups.n_bridges):
        rows, e = bridge_deviations(x, groups, bridge, MIN_OTHERS, chunk_tokens=8)
        assert (groups.bridge[rows] == bridge).all()
        if len(rows):
            torch.testing.assert_close(e.mean(dim=0), scores[bridge])
        else:
            assert scores[bridge].isnan().all()


def test_small_cells_are_skipped_and_a_bridge_with_only_small_cells_is_nan():
    groups = _small_cell_groups()
    x = _noise(len(groups.bridge), seed=7)
    scores = selectivity_scores(x, groups, MIN_OTHERS, chunk_tokens=32)
    assert scores[4].isnan().all() and not scores[:4].isnan().any()
    rows, _ = bridge_deviations(x, groups, 0, MIN_OTHERS, chunk_tokens=32)
    assert (groups.cell[rows] != 4).all() and len(rows) == 16
    x[groups.cell == 4] += 100.0
    torch.testing.assert_close(selectivity_scores(x, groups, MIN_OTHERS, 32), scores, equal_nan=True)
    assert not selectivity_scores(x, groups, 2, 32)[4].isnan().any()


def test_min_others_below_one_raises():
    groups = _regular_groups()
    with pytest.raises(ValueError, match="min_others"):
        selectivity_scores(_noise(len(groups.bridge), seed=0), groups, 0, 32)


def test_leave_subject_out_ignores_the_held_out_rows():
    e = _noise(5, seed=8, vocab=6)
    subjects = torch.tensor([3, 3, 1, 9, 9])
    held = leave_subject_out(e, subjects)
    assert sorted(held) == [1, 3, 9]
    torch.testing.assert_close(held[1], e[[0, 1, 3, 4]].mean(dim=0))
    changed = e.clone()
    changed[2] += 50.0
    torch.testing.assert_close(leave_subject_out(changed, subjects)[1], held[1])
    assert leave_subject_out(e, torch.tensor([7, 7, 7, 7, 7])) == {}


def test_permute_bridges_moves_whole_subjects_within_strata():
    groups = _regular_groups(n_strata=3)
    owner = subject_bridges(groups)
    moved = False
    for seed in range(5):
        shuffled = permute_bridges(groups, torch.Generator().manual_seed(seed))
        new_owner = subject_bridges(shuffled)      # raises if a subject were split
        assert torch.equal(shuffled.bridge, new_owner[groups.subject])
        assert torch.equal(shuffled.cell, groups.cell) and torch.equal(shuffled.subject, groups.subject)
        assert torch.equal(shuffled.stratum, groups.stratum)
        for s in torch.unique(groups.stratum):
            members = groups.stratum == s
            assert torch.equal(owner[members].sort().values, new_owner[members].sort().values)
        moved |= not torch.equal(new_owner, owner)
    assert moved


def test_identity_relabelling_null_equals_real_top_scores():
    groups = _small_cell_groups()
    alone = Groups(groups.bridge, groups.cell, groups.subject, torch.arange(groups.n_subjects))
    x = _noise(len(groups.bridge), seed=9)
    scores = selectivity_scores(x, alone, MIN_OTHERS, chunk_tokens=32)
    expected = torch.where(scores.isnan(), float("-inf"), scores).topk(4, dim=1).values
    null = null_top_scores(x, alone, 3, 4, MIN_OTHERS, 32, torch.Generator().manual_seed(0))
    assert null.shape == (3, groups.n_bridges, 4)
    for p in range(3):
        assert torch.equal(null[p], expected)
    assert (null[:, 4] == float("-inf")).all()


def test_bridge_word_passes_the_null_and_subject_words_do_not():
    groups = _regular_groups()
    x = _planted(groups, seed=3)
    scores = selectivity_scores(x, groups, MIN_OTHERS, chunk_tokens=32)
    null = null_top_scores(x, groups, 20, 3, MIN_OTHERS, 32, torch.Generator().manual_seed(0))
    thresholds = null_thresholds(null, rate=0.05)          # k = 1: the largest shuffled score
    own_subject_words = SUBJECT_WORD + torch.nonzero(subject_bridges(groups) == 0).squeeze(1)
    noise_tokens = torch.cat([torch.arange(1, SUBJECT_WORD), torch.arange(SUBJECT_WORD + 36, V)])
    assert (scores[0, own_subject_words] > scores[0, noise_tokens].max()).all()
    assert scores[0, BRIDGE_WORD] > thresholds[0]
    assert (scores[0, own_subject_words] <= thresholds[0]).all()
    assert count_selective(scores, thresholds)[0] == 1


def test_excluded_columns_never_enter_the_null():
    groups = _regular_groups()
    x = _planted(groups, seed=3)
    seeded = lambda: torch.Generator().manual_seed(0)
    full = null_top_scores(x, groups, 5, V, MIN_OTHERS, 32, seeded())
    without = null_top_scores(x, groups, 5, V, MIN_OTHERS, 32, seeded(), excluded=[BRIDGE_WORD, SUBJECT_WORD])
    assert torch.equal(null_top_scores(x, groups, 5, V, MIN_OTHERS, 32, seeded(), excluded=[]), full)
    assert (without[:, :, -2:] == float("-inf")).all()           # the two columns left out rank last
    assert (without[:, :, :-2] <= full[:, :, :-2]).all() and not torch.equal(without, full)


def test_usable_prompt_counts_are_the_prompts_in_usable_pairs():
    groups = _small_cell_groups()
    used = usable_prompt_counts(groups, MIN_OTHERS)
    scores = selectivity_scores(_noise(len(groups.bridge), seed=1), groups, MIN_OTHERS, chunk_tokens=32)
    assert torch.equal(used == 0, scores.isnan().all(dim=1))
    assert used.sum() <= len(groups.bridge) and used.dtype == torch.long


def test_null_thresholds_takes_the_kth_largest_pooled_score():
    null = torch.tensor([[[9.0, 5.0], [1.0, 0.0]],
                         [[7.0, 6.0], [3.0, 2.0]],
                         [[8.0, 1.0], [float("-inf"), float("-inf")]],
                         [[4.0, 2.0], [5.0, 4.0]]])     # [4 permutations, 2 bridges, top 2]
    assert torch.equal(null_thresholds(null, rate=0.5), torch.tensor([8.0, 4.0]))   # k = 2
    assert torch.equal(null_thresholds(null, rate=0.0), torch.tensor([9.0, 5.0]))   # k = 1


def test_null_thresholds_raises_when_too_few_scores_were_kept():
    with pytest.raises(ValueError, match="top_m"):
        null_thresholds(torch.zeros(10, 3, 2), rate=0.3)


def test_count_selective_ignores_nan():
    scores = torch.tensor([[1.0, float("nan"), 3.0], [float("nan")] * 3])
    assert torch.equal(count_selective(scores, torch.tensor([0.5, -1.0])), torch.tensor([2, 0]))
