"""Settings for the evaluation suite. Change values here, not inline."""

from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"


# TODO(debt-002): dataclass defaults, while run, model and J-space settings are YAML.
@dataclass(frozen=True)
class EvalConfig:
    # Datasets (name -> path). paper_* are Anthropic's, copied from jacobian-lens.
    # jbypass_three_hop / _ood_two_hop / _paraphrase are test-only generalization sets.
    datasets: dict = field(default_factory=lambda: {
        "jbypass": DATA_DIR / "jbypass_two_hop.json",
        "jbypass_three_hop": DATA_DIR / "jbypass_three_hop.json",
        "jbypass_ood_two_hop": DATA_DIR / "jbypass_ood_two_hop.json",
        "jbypass_paraphrase": DATA_DIR / "jbypass_paraphrase.json",
        "paper_probe_swap": DATA_DIR / "probe-swap.json",
        "paper_multihop": DATA_DIR / "lens-eval-multihop.json",
    })
    # Ablation conditions to run (names registered in evaluation/conditions.py).
    conditions: tuple = ("none", "bridge", "wrong_bridge", "bridge_clamp", "wrong_bridge_clamp",
                         "random_tok", "random_dir", "topk_light", "topk_medium", "topk_heavy")
    # Extra conditions run_eval adds by default; they only run on three-hop items (item.bridge2
    # set; names in evaluation.conditions.BRIDGE2_CONDITIONS). Kept apart from `conditions`,
    # which the viewer offers for every item.
    # TODO(debt-003): one tuple per extra bridge.
    bridge2_conditions: tuple = ("bridge2", "wrong_bridge2", "bridge2_clamp", "wrong_bridge2_clamp",
                                 "random_tok_bridge2", "random_dir_bridge2",
                                 "both_bridges", "wrong_both_bridges", "both_bridges_clamp",
                                 "wrong_both_bridges_clamp", "random_tok_both", "random_dir_both")
    # Question types: prompt fields on an item (multi-hop, plus one-hop controls). Fields an
    # item lacks are skipped (hop3_prompt exists on three-hop items only).
    prompt_fields: tuple = ("prompt", "hop2_prompt", "hop1_prompt", "hop3_prompt")
    seed: int = 0
    # Greedy tokens generated per answer for exact-match scoring.
    max_answer_tokens: int = 5
    # Readout check: rank threshold for "bridge is readable" (pass@k in the paper).
    readout_k: int = 10
    # Mechanism analysis: conditions to read out / probe under.
    mechanism_conditions: tuple = ("none", "bridge")
    # Linear probes: cross-validation folds (bridges need >= this many items),
    # optimizer steps, L2 weight decay.
    probe_folds: int = 2
    probe_steps: int = 300
    probe_weight_decay: float = 1e-3
    # Perplexity sanity check on held-out WikiText (validation split, not the
    # train split the lens was fit on).
    ppl_n_texts: int = 200
    ppl_max_len: int = 128
    ppl_min_chars: int = 600
    ppl_batch_size: int = 8         # texts per forward pass; lower it on a small GPU
    out_dir: Path = Path("results")
    # Relation vetting (evaluation/vetting): conditions scored per prompt variant, and where
    # run_vet writes its records.
    vet_variant_conditions: dict = field(default_factory=lambda: {
        "two_hop": ("none", "bridge", "bridge_clamp", "wrong_bridge"),
        "hop1": ("none", "bridge"),
        "hop2": ("none", "bridge"),
        "no_r1": ("none",),
        "no_e1": ("none",),
    })
    vet_out_dir: Path = Path("results/vetting")
    # Selective entity ablation (evaluation/run_selective_eval): how many selective tokens are
    # ablated on top of the bridge and the shared direction (one sel_<N> / rand_sel_<N> pair
    # per size; 0 is `bridge_shared`), and the prompt fields scored (hop2_prompt checks for
    # answer-side damage).
    selective_sizes: tuple = (5, 10, 25, 50, 100)
    selective_fields: tuple = ("prompt", "hop2_prompt")
    # Random word tokens whose mean J-lens vector is the shared direction every sweep condition
    # also removes (drawn with `seed`).
    selective_shared_tokens: int = 2000
