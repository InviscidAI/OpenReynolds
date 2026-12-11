"""Words a person reads name what they see, not the program's internal parts."""
import json

from openreynolds import commands
from openreynolds.transcript import event_label


def test_an_unrecognised_event_is_a_note():
    assert event_label("The workspace synced 3 files.") == "note"
    assert event_label("study 20260101-000000-abcd\nbrief") == "briefing"


def test_no_command_help_names_the_harness():
    for surface in ("web", "terminal"):
        text = json.dumps(commands.as_json(surface)).lower()
        assert "harness" not in text, surface
