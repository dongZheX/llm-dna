from .base import Task
from .random_number import RandomNumberTask
from .word_list import WordListTask
from .story_style import StoryStyleTask
from .collapse_profile import CollapseProfileTask
from .again import AgainTask
from .shuffle_string import ShuffleStringTask
from .reasoning_style import ReasoningStyleTask
from .swe_reasoning_style import SweReasoningStyleTask
from .whoareyou import WhoAreYouTask
from .website_style import WebsiteStyleTask
from .svg_style import SvgStyleTask
from .behavior_boundary_profile import BehaviorBoundaryProfileTask
from .tokenizer_probe import TokenizerProbeTask
from .hallucination_probe import HallucinationProbeTask
from .code_style_probe import CodeStyleProbeTask
from .visual_coding_probe import VisualCodingProbeTask
from .hallucination_forced import HallucinationForcedTask

TASKS: dict[str, type[Task]] = {
    RandomNumberTask.name: RandomNumberTask,
    WordListTask.name: WordListTask,
    StoryStyleTask.name: StoryStyleTask,
    CollapseProfileTask.name: CollapseProfileTask,
    AgainTask.name: AgainTask,
    ShuffleStringTask.name: ShuffleStringTask,
    ReasoningStyleTask.name: ReasoningStyleTask,
    SweReasoningStyleTask.name: SweReasoningStyleTask,
    WhoAreYouTask.name: WhoAreYouTask,
    WebsiteStyleTask.name: WebsiteStyleTask,
    SvgStyleTask.name: SvgStyleTask,
    BehaviorBoundaryProfileTask.name: BehaviorBoundaryProfileTask,
    TokenizerProbeTask.name: TokenizerProbeTask,
    HallucinationProbeTask.name: HallucinationProbeTask,
    CodeStyleProbeTask.name: CodeStyleProbeTask,
    VisualCodingProbeTask.name: VisualCodingProbeTask,
    HallucinationForcedTask.name: HallucinationForcedTask,
}


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise KeyError(f"unknown task: {name!r}; known: {list(TASKS)}")
    return TASKS[name]()
