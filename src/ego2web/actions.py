"""Web action space definitions for Ego2Web agents.

Action types from Figure 2: navigate, click, input, scroll.
Max steps per episode: 40 (Section 5.1).
"""

from __future__ import annotations

from dataclasses import dataclass

# Valid action types
ACTION_TYPES = {"navigate", "click", "input", "scroll"}

# Maximum steps per episode (Section 5.1)
MAX_STEPS = 40


@dataclass
class ActionSpec:
    """Specification for a web action type."""

    name: str
    requires_target: bool
    requires_value: bool
    description: str


ACTION_SPECS: dict[str, ActionSpec] = {
    "navigate": ActionSpec(
        name="navigate",
        requires_target=True,
        requires_value=False,
        description="Navigate to a URL",
    ),
    "click": ActionSpec(
        name="click",
        requires_target=True,
        requires_value=False,
        description="Click on a web element",
    ),
    "input": ActionSpec(
        name="input",
        requires_target=True,
        requires_value=True,
        description="Type text into a form field",
    ),
    "scroll": ActionSpec(
        name="scroll",
        requires_target=False,
        requires_value=False,
        description="Scroll the page",
    ),
}


def validate_action(action_type: str, target: str = "", value: str = "") -> list[str]:
    """Validate a web action.

    Returns list of validation errors (empty if valid).
    """
    errors = []
    if action_type not in ACTION_TYPES:
        errors.append(f"Unknown action type: {action_type}. Must be one of {ACTION_TYPES}")
        return errors

    spec = ACTION_SPECS[action_type]
    if spec.requires_target and not target:
        errors.append(f"Action '{action_type}' requires a target")
    if spec.requires_value and not value:
        errors.append(f"Action '{action_type}' requires a value")
    return errors


def parse_action_string(action_str: str) -> tuple[str, str, str]:
    """Parse a formatted action string.

    Formats:
        "navigate https://amazon.com"
        "click search_button"
        "input search_box 'blue headphones'"
        "scroll down"

    Returns: (action_type, target, value)
    """
    parts = action_str.strip().split(maxsplit=2)
    if not parts:
        return "", "", ""

    action_type = parts[0].lower()
    target = parts[1] if len(parts) > 1 else ""
    value = parts[2].strip("'\"") if len(parts) > 2 else ""
    return action_type, target, value
