from src import config


def test_models_unique_and_cap():
    assert len(config.MODELS) >= 18
    assert len(set(config.MODELS)) == len(config.MODELS)
    assert {category for category, _, _ in config.MODELS} == {"cars", "suvs"}
    assert config.DETAIL_CAP == 200


def test_feature_tiers_cover_feature_lists():
    tiers = config.TIER1 + config.TIER2 + config.TIER3
    assert len(tiers) == len(set(tiers))
    assert set(tiers) == set(config.CAT_FEATURES + config.NUM_FEATURES)
