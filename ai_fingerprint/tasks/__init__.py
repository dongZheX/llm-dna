from .base import Task
from .random_number import RandomNumberTask
from .word_list import WordListTask
from .story_style import StoryStyleTask
from .collapse_profile import CollapseProfileTask
from .again import AgainTask
from .reasoning_style import ReasoningStyleTask
from .swe_reasoning_style import SweReasoningStyleTask
from .whoareyou import WhoAreYouTask
from .website_style import WebsiteStyleTask

TASKS: dict[str, type[Task]] = {
    RandomNumberTask.name: RandomNumberTask,
    WordListTask.name: WordListTask,
    StoryStyleTask.name: StoryStyleTask,
    CollapseProfileTask.name: CollapseProfileTask,
    AgainTask.name: AgainTask,
    ReasoningStyleTask.name: ReasoningStyleTask,
    SweReasoningStyleTask.name: SweReasoningStyleTask,
    WhoAreYouTask.name: WhoAreYouTask,
    WebsiteStyleTask.name: WebsiteStyleTask,
}


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise KeyError(f"unknown task: {name!r}; known: {list(TASKS)}")
    return TASKS[name]()
