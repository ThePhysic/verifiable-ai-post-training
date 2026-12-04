from verirl.learning.policy import render


def test_action_prompt_exposes_only_model_view():
    obs = {
        "instruction": "Reconcile",
        "context": "7 items",
        "actions": ["count", "release"],
        "hidden": "secret",
    }
    text = render(obs, guided=True)
    assert "A. count\nB. release" in text
    assert "secret" not in text
    assert render(obs, guided=False) != text
