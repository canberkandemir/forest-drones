from docs.report_preparation import build as b


def test_rebuild_evidence():
    b.core()
    for name, text in b.outputs.items():
        assert (b.E / name).read_text(encoding="utf8") == text


def test_report_coverage():
    ex, lit, negatives = b.history()
    assert len(ex) == 218 and len(negatives) == 98
    assert len(lit) == 291 and len({r["key"] for r in lit}) == 225
    assert sum(x["benchmark_family_rows"] for x in ex) == 7133
    assert b.owners["E214"] == 20
    assert b.owners["E031"] == 7


def test_claim_boundaries():
    claims, groups, rows = b.metrics()
    assert len(groups) == 24 and len(rows) == 49
    assert all(r["permission"] == "Prohibited" for r in claims[-3:])
    assert "0.425" in b.index(claims)["C09"]["wording"]
    assert "LOSO_FP25=0.46667" in rows["mr28_pipeline_comparison#8"]["values"]
    assert "moving_tp=13" in rows["mr30_final_candidate_comparison#5"]["values"]
    for g in groups:
        assert {rows[k]["domain"] for k in g["records"].split()} == {g["domain"]}


def test_preparation_scope():
    assert len(b.final("checkpoint_manifest")) == 11
    assert len(b.final("pipeline_routing")) == 20
    assert len(b.final("pipeline_profiles")) == 30
    assert len([r for r in b.objectives() if r["class"] == "A"]) == 25
