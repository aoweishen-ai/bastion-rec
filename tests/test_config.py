import json

import pytest

from bastion.config import (Config, MenuEntry, apply_overrides, dataset_config, load_menu,
                            smoke_config)


def test_json_round_trip_rebuilds_dataclasses(tmp_path):
    config = smoke_config()
    path = tmp_path / "config.json"
    config.save(str(path))
    loaded = Config.load(str(path))
    assert type(loaded.data).__name__ == "DataConfig"
    assert type(loaded.tokenizer).__name__ == "TokenizerConfig"
    assert isinstance(loaded.menu[0], MenuEntry)
    assert loaded.tokenizer.encoder_widths == config.tokenizer.encoder_widths
    assert loaded.to_dict() == config.to_dict()


def test_unknown_fields_are_rejected():
    with pytest.raises(KeyError):
        Config.from_dict({"search": {"not_a_field": 1}})


def test_overrides():
    config = apply_overrides(Config(), ["search.voting_mode=off", "grpo.first_phase_steps=0",
                                        "search.level_verifier_enabled=false",
                                        "verifier.max_requests=100", "router.ips_weight=0"])
    assert config.search.voting_mode == "off"
    assert config.grpo.first_phase_steps == 0
    assert config.search.level_verifier_enabled is False
    assert config.verifier.max_requests == 100
    assert config.router.ips_weight == 0.0
    with pytest.raises(KeyError):
        apply_overrides(Config(), ["search.nope=1"])


def test_dataset_presets_follow_the_paper():
    assert dataset_config("amazon-beauty").amazon_category == "Beauty_and_Personal_Care"
    assert dataset_config("amazon-games").amazon_category == "Video_Games"
    assert dataset_config("amazon-all-beauty").amazon_category == "All_Beauty"
    assert dataset_config("amazon:Books").amazon_category == "Books"
    assert dataset_config("ml-25m").min_rating == 4.0
    assert dataset_config("ml-1m").max_history == 50


def test_load_menu(tmp_path):
    path = tmp_path / "menu.json"
    path.write_text(json.dumps({"menu": [{"name": "a1", "beam": 5, "samples": 1,
                                          "verification": 0, "cost_ms": 3.0, "p50_ms": 2.9}]}))
    menu = load_menu(str(path))
    assert menu[0].cost_ms == 3.0
