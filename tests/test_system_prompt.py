"""Unit tests for server/system_prompt.py."""

import system_prompt


def test_system_prompt_contains_core_voice_guidance():
    """Verify SYSTEM_PROMPT defines persona, script guidance, tool reference, and constraints."""
    prompt = system_prompt.SYSTEM_PROMPT
    assert isinstance(prompt, str)
    assert len(prompt.strip()) > 100
    assert "female" in prompt
    assert "Devanagari" in prompt
    assert "get_current_time" in prompt
    assert "Behavioral Constraints" in prompt


def test_system_prompt_supports_gender_substitution():
    """Verify gender substitution used by agent_live.py produces expected male prompt."""
    male_prompt = system_prompt.SYSTEM_PROMPT.replace("female", "male")
    assert "male voice assistant" in male_prompt
    assert "female" not in male_prompt
