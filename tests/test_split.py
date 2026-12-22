from lumos_shift.data import make_pools


def test_every_patient_has_exactly_one_role(cfg, fake_meta):
    pools = make_pools(fake_meta, cfg["split"], cfg["seed"])
    assert len(pools) == 803
    assert pools["patient_id"].is_unique


def test_pool_sizes_and_stratification(cfg, fake_meta):
    pools = make_pools(fake_meta, cfg["split"], cfg["seed"])
    share = pools["pool"].value_counts(normalize=True)
    assert abs(share["reference"] - 0.5) < 0.01
    assert abs(share["target"] - 0.3) < 0.01
    overall = fake_meta["label"].value_counts(normalize=True)
    for _, grp in pools.groupby("pool"):
        mix = grp["label"].value_counts(normalize=True)
        assert (abs(mix - overall) < 0.03).all()


def test_split_is_reproducible(cfg, fake_meta):
    a = make_pools(fake_meta, cfg["split"], cfg["seed"])
    b = make_pools(fake_meta, cfg["split"], cfg["seed"])
    assert a.equals(b)


def test_roles(cfg, fake_meta):
    pools = make_pools(fake_meta, cfg["split"], cfg["seed"])
    assert set(pools.loc[pools.pool == "reference", "role"]) == {"train", "id_val", "id_test"}
    assert set(pools.loc[pools.pool == "target", "role"]) == {"ood_val", "ood_test"}
    assert set(pools.loc[pools.pool == "heldout", "role"]) == {"heldout"}
