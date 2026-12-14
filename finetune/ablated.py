"""Training under an eval condition: the text of a two-hop item, and an intervention
factory that applies the condition's builder to every row of a training batch."""

from evaluation.conditions import CONDITIONS, per_row_interventions
from evaluation.data_loading import TwoHopItem
from jspace import JSpace
from model.data import Batch
from model.inference import Encoded
from model.loading import LanguageModel
from model.training import InterventionFactory


def item_text(lm: LanguageModel, item: TwoHopItem) -> tuple[str, str]:
    """(prompt, completion): the raw `Fact: ...` prompt the lens was fit on and eval
    scores, and the first accepted answer after a space."""
    return item.prompt, " " + item.answers[0]


def condition_factory(js: JSpace, condition: str, seed) -> InterventionFactory:
    """Per batch: the condition's interventions for each row's item, each row seeded by
    item_rng(seed, item, condition) as in eval, wrapped in one PerRow
    (evaluation.conditions.per_row_interventions). Only CONDITIONS can be trained under."""
    CONDITIONS[condition]  # an unknown condition fails here, not at the first batch

    def factory(batch: Batch):
        enc = Encoded(batch.input_ids, batch.attention_mask)
        return [per_row_interventions(js, batch.examples, enc, condition, seed, CONDITIONS)]
    return factory
