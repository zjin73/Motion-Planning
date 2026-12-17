"""Presentation-only arm numbering. Never rename simulator/data identifiers."""
import re
from matplotlib.text import Text


def numeric_label(value):
    if not isinstance(value, str):
        return value
    value = re.sub(r"\b(Arm|Base|Planned|Independent|Reference|Executed|Self|Environment) ([A-H])\b",
                   lambda m: f"{m[1]} {ord(m[2])-64}", value)
    value = re.sub(r"\b([A-H])([–−-])([A-H])\b",
                   lambda m: f"{ord(m[1])-64}{m[2]}{ord(m[3])-64}", value)
    value = re.sub(r"(?<=_\{)([A-H])(?=\})",lambda m:str(ord(m[1])-64),value)
    return value


def install():
    """Normalize rendered text before layout, including future animation frames."""
    if getattr(Text.set_text, "_numeric_arm_labels", False):
        return
    original = Text.set_text
    def set_text(self, value):
        normalized = numeric_label(value)
        if normalized != value:
            self._numeric_arm_label_changed = True
        return original(self, normalized)
    set_text._numeric_arm_labels = True
    Text.set_text = set_text
