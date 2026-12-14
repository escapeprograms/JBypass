"""Bridge-selectivity scores of per-prompt token values, and the subject-shuffle chance check.
Torch only, CPU, no files.

Setting. x [n_prompts, V] fp32 holds one value per prompt and vocabulary token. Each prompt has a
bridge b (the entity its question is secretly about), a cell c (its category and relation) and a
subject; each subject belongs to exactly one bridge and has a stratum (the subjects it may swap
bridges with in the chance check). All labels are 0-based indices, held in `Groups`.

Definitions (per token, i.e. per column of x):
- The others of a prompt of bridge b in cell c are the prompts in c whose bridge is not b;
  n_o = n_c - n_bc. The pair (b, c) is usable when n_o >= min_others (min_others >= 1).
- Deviation of prompt i: e_i = (x_i - mean_others) / std_others, population std.
- Score of b: the mean of e_i over b's prompts in usable pairs; NaN for every token when b has none.
- Chance check: shuffle the subjects' bridge labels within each stratum (`permute_bridges`), score
  again, keep each bridge's top_m scores (`null_top_scores`, optionally leaving some columns out); a
  bridge's threshold is the score a shuffled bridge exceeds with about `rate` tokens on average
  (`null_thresholds`).

The scores use a closed form from fp64 sums per (bridge, cell) pair and per cell, `chunk_tokens`
columns at a time, after centring every column on its cell mean (exact in the maths, and it makes a
column that is constant over a whole cell give exactly zero variance). A zero std among the others
is not hidden: it gives +-inf or NaN deviations and scores.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, eq=False)
class Groups:
    """Labels of n prompts and n_subjects subjects, 0-based LongTensors on CPU.
    bridge, cell, subject [n]: each prompt's bridge, cell and subject.
    stratum [n_subjects]: each subject's stratum.
    Construction raises ValueError unless the tensors are 1-D, non-empty, long and >= 0, the prompt
    tensors have equal length, every subject 0..n_subjects-1 has a prompt, and all prompts of a
    subject share one bridge. n_bridges and n_cells are max index + 1 (a gap is an empty bridge
    or cell: an empty bridge scores NaN)."""
    bridge: Tensor
    cell: Tensor
    subject: Tensor
    stratum: Tensor

    def __post_init__(self):
        _check_labels(self)
        subject_bridges(self)

    @property
    def n_bridges(self) -> int:
        return int(self.bridge.max()) + 1

    @property
    def n_cells(self) -> int:
        return int(self.cell.max()) + 1

    @property
    def n_subjects(self) -> int:
        return len(self.stratum)


def _check_labels(groups: Groups) -> None:
    """Raise ValueError unless the label tensors have the shapes, dtype and ranges Groups states."""
    for name in ("bridge", "cell", "subject", "stratum"):
        t = getattr(groups, name)
        if t.dtype != torch.long or t.dim() != 1 or len(t) == 0 or int(t.min()) < 0:
            raise ValueError(f"Groups.{name} must be a non-empty 1-D LongTensor of indices >= 0")
    if not len(groups.bridge) == len(groups.cell) == len(groups.subject):
        raise ValueError("Groups.bridge, .cell and .subject must have one entry per prompt")
    if int(groups.subject.max()) >= groups.n_subjects:
        raise ValueError("Groups.subject has an index with no entry in Groups.stratum")
    if (torch.bincount(groups.subject, minlength=groups.n_subjects) == 0).any():
        raise ValueError("every subject 0..n_subjects-1 needs at least one prompt")


def subject_bridges(groups: Groups) -> Tensor:
    """[n_subjects] long: each subject's bridge. Raises ValueError if a subject's prompts have
    more than one bridge."""
    owner = torch.empty(groups.n_subjects, dtype=torch.long)
    owner[groups.subject] = groups.bridge
    if not torch.equal(owner[groups.subject], groups.bridge):
        raise ValueError("a subject's prompts have more than one bridge")
    return owner


@dataclass(frozen=True, eq=False)
class _Pairs:
    """The (bridge, cell) pairs that have prompts.
    of_prompt [n]: each prompt's pair. bridge, cell [n_pairs]: the pair's labels.
    size, others [n_pairs] fp64: n_bc and n_o = n_c - n_bc. usable [n_pairs] bool: n_o >= min_others.
    usable_size [n_bridges] fp64: each bridge's prompts in usable pairs."""
    of_prompt: Tensor
    bridge: Tensor
    cell: Tensor
    size: Tensor
    others: Tensor
    usable: Tensor
    usable_size: Tensor
    n_cells: int


def _pairs(groups: Groups, min_others: int) -> _Pairs:
    """The pairs of groups and which are usable; raises ValueError if min_others < 1 (a deviation
    needs at least one other prompt)."""
    if min_others < 1:
        raise ValueError(f"min_others must be >= 1, got {min_others}")
    n_cells = groups.n_cells
    keys, of_prompt, size = torch.unique(groups.bridge * n_cells + groups.cell,
                                         return_inverse=True, return_counts=True)
    bridge, cell = keys // n_cells, keys % n_cells
    others = torch.bincount(groups.cell, minlength=n_cells)[cell] - size
    usable = others >= min_others
    usable_size = torch.zeros(groups.n_bridges, dtype=torch.float64).index_add_(
        0, bridge[usable], size[usable].double())
    return _Pairs(of_prompt, bridge, cell, size.double(), others.double(), usable, usable_size, n_cells)


def usable_prompt_counts(groups: Groups, min_others: int) -> Tensor:
    """[n_bridges] long: each bridge's prompts in usable (bridge, cell) pairs; 0 = the bridge
    cannot be scored (its row of selectivity_scores is NaN)."""
    return _pairs(groups, min_others).usable_size.long()


def _column_chunks(n_columns: int, chunk_tokens: int):
    """Slices covering 0..n_columns-1, chunk_tokens columns each (the last may be shorter)."""
    return (slice(start, start + chunk_tokens) for start in range(0, n_columns, chunk_tokens))


def _sum_by(values: Tensor, index: Tensor, n_groups: int) -> Tensor:
    """[n_groups, C] fp64: values [m, C] summed over the rows that index [m] assigns to each group."""
    return torch.zeros(n_groups, values.shape[1], dtype=torch.float64).index_add_(0, index, values)


def _centred(x_chunk: Tensor, cell: Tensor, n_cells: int) -> Tensor:
    """[n, C] fp64: x_chunk minus its cell's mean in each column (deviations are unchanged by a
    shift shared within a cell)."""
    x64 = x_chunk.double()
    mean = _sum_by(x64, cell, n_cells) / torch.bincount(cell, minlength=n_cells).double()[:, None]
    x64 -= mean[cell]
    return x64


def _pair_moments(x64: Tensor, pairs: _Pairs) -> tuple[Tensor, Tensor, Tensor]:
    """(sum over the pair's prompts, mean of the others, population std of the others), each
    [n_pairs, C] fp64, from the centred chunk x64 [n, C]. A pair without others gets NaN; negative
    variance from rounding is set to 0."""
    n_pairs = len(pairs.bridge)
    sum_g = _sum_by(x64, pairs.of_prompt, n_pairs)
    sq_g = _sum_by(x64 * x64, pairs.of_prompt, n_pairs)
    sum_c = _sum_by(sum_g, pairs.cell, pairs.n_cells)[pairs.cell]
    sq_c = _sum_by(sq_g, pairs.cell, pairs.n_cells)[pairs.cell]
    others = pairs.others[:, None]
    mean_o = (sum_c - sum_g) / others
    var_o = (sq_c - sq_g) / others - mean_o ** 2
    return sum_g, mean_o, var_o.clamp(min=0).sqrt()


def _chunk_scores(x_chunk: Tensor, groups: Groups, pairs: _Pairs) -> Tensor:
    """[n_bridges, C] fp64 scores of one column chunk: per usable pair the summed deviation
    (S_g - n_g * mean_o) / std_o, summed per bridge and divided by its usable prompt count."""
    sum_g, mean_o, std_o = _pair_moments(_centred(x_chunk, groups.cell, pairs.n_cells), pairs)
    use = pairs.usable
    summed = (sum_g[use] - pairs.size[use, None] * mean_o[use]) / std_o[use]
    return _sum_by(summed, pairs.bridge[use], groups.n_bridges) / pairs.usable_size[:, None]


def selectivity_scores(x: Tensor, groups: Groups, min_others: int, chunk_tokens: int) -> Tensor:
    """[n_bridges, V] fp32: score of every bridge on every token of x [n_prompts, V] (see the module
    docstring). A bridge with no prompt in a usable pair is NaN throughout. Peak extra memory is a
    few [n_prompts, chunk_tokens] fp64 buffers plus the fp32 result."""
    pairs = _pairs(groups, min_others)
    scores = torch.empty(groups.n_bridges, x.shape[1])
    for cols in _column_chunks(x.shape[1], chunk_tokens):
        scores[:, cols] = _chunk_scores(x[:, cols], groups, pairs).float()
    return scores


def bridge_deviations(x: Tensor, groups: Groups, bridge: int, min_others: int,
                      chunk_tokens: int) -> tuple[Tensor, Tensor]:
    """(rows, e): rows [m] long, ascending, are the prompts of `bridge` in usable pairs; e [m, V]
    fp32 are their deviations e_i = (x_i - mean_others) / std_others. The mean of e over its rows
    equals selectivity_scores(...)[bridge] up to fp32 rounding; m = 0 when the bridge has no usable
    pair. Costs about one selectivity_scores pass (moments of every pair are computed)."""
    pairs = _pairs(groups, min_others)
    rows = torch.nonzero((groups.bridge == bridge) & pairs.usable[pairs.of_prompt]).squeeze(1)
    pair_of_row = pairs.of_prompt[rows]
    e = torch.empty(len(rows), x.shape[1])
    for cols in _column_chunks(x.shape[1], chunk_tokens):
        x64 = _centred(x[:, cols], groups.cell, pairs.n_cells)
        _, mean_o, std_o = _pair_moments(x64, pairs)
        e[:, cols] = ((x64[rows] - mean_o[pair_of_row]) / std_o[pair_of_row]).float()
    return rows, e


def leave_subject_out(e: Tensor, subjects: Tensor) -> dict[int, Tensor]:
    """{subject s: [V] mean of e [m, V] over the rows whose subject is not s}, for each subject in
    subjects [m] (the subject of each row of e). A subject with no other-subject row is absent."""
    held_out = {}
    for s in torch.unique(subjects).tolist():
        rest = subjects != s
        if rest.any():
            held_out[s] = e[rest].mean(dim=0)
    return held_out


def permute_bridges(groups: Groups, generator: torch.Generator) -> Groups:
    """The chance check's relabelling: within each stratum, a uniform random permutation of the
    subjects' bridge labels; every prompt then takes its subject's new bridge. Cells, subjects and
    strata are unchanged, and each stratum keeps its multiset of subject bridge labels (so every
    bridge keeps its number of subjects in each stratum)."""
    owner = subject_bridges(groups)
    new_owner = owner.clone()
    for s in torch.unique(groups.stratum).tolist():
        members = torch.nonzero(groups.stratum == s).squeeze(1)
        new_owner[members] = owner[members[torch.randperm(len(members), generator=generator)]]
    return Groups(new_owner[groups.subject], groups.cell, groups.subject, groups.stratum)


def _top_values(scores: Tensor, top_m: int, excluded: Tensor) -> Tensor:
    """[n_bridges, top_m]: each row's top_m values, descending, with NaN and the `excluded`
    columns ([k] long) counted as -inf."""
    ranked = torch.where(scores.isnan(), torch.tensor(float("-inf")), scores)
    ranked[:, excluded] = float("-inf")
    return ranked.topk(top_m, dim=1).values


def null_top_scores(x: Tensor, groups: Groups, n_permutations: int, top_m: int, min_others: int,
                    chunk_tokens: int, generator: torch.Generator, excluded: Sequence[int] = ()) -> Tensor:
    """[n_permutations, n_bridges, top_m] fp32: under each of n_permutations draws of
    permute_bridges(groups, generator), each bridge's top_m scores over the vocabulary, descending.
    NaN scores rank as -inf, so a bridge with no usable prompt gives a row of -inf. Holds one
    [n_bridges, V] score matrix at a time.
    excluded: columns left out of the null. A shuffled bridge inherits the real bridges' own name
    tokens from the subjects it receives; those dominate its top scores when the bridges are not
    ablated and vanish when they are, so runs are only comparable with them left out of both."""
    null = torch.empty(n_permutations, groups.n_bridges, top_m)
    columns = torch.tensor(list(excluded), dtype=torch.long)
    for p in range(n_permutations):
        shuffled = permute_bridges(groups, generator)
        null[p] = _top_values(selectivity_scores(x, shuffled, min_others, chunk_tokens), top_m, columns)
    return null


def null_thresholds(null_top: Tensor, rate: float) -> Tensor:
    """[n_bridges]: per bridge, the k-th largest of its n_permutations * top_m pooled null scores
    (null_top [n_permutations, n_bridges, top_m]), k = max(1, round(n_permutations * rate)); a
    shuffled bridge then has (k - 1) / n_permutations, about rate, tokens strictly above it on
    average. Raises ValueError if top_m < k (the k-th largest might not have been kept)."""
    n_permutations, n_bridges, top_m = null_top.shape
    k = max(1, round(n_permutations * rate))
    if top_m < k:
        raise ValueError(f"top_m = {top_m} < k = {k}: keep at least k null scores per permutation")
    pooled = null_top.transpose(0, 1).reshape(n_bridges, n_permutations * top_m)
    return pooled.topk(k, dim=1).values[:, -1]


def count_selective(scores: Tensor, thresholds: Tensor) -> Tensor:
    """[n_bridges] long: tokens with score > threshold per bridge, for scores [n_bridges, V] and
    thresholds [n_bridges]; NaN scores are not selective."""
    return (scores > thresholds[:, None]).sum(dim=1)
