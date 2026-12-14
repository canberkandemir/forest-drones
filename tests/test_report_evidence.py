from docs.report_preparation import build as b


def test_rebuild_evidence():
    b.core()
    for name, text in b.outputs.items():
        assert (b.E / name).read_text(encoding="utf8") == text


def test_report_coverage():
    ex, lit, negatives = b.history()
    assert len(ex) == 218 and len(negatives) == 98
    assert len(lit) == 349 and len({r["key"] for r in lit}) == 225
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


def test_planning_and_dependencies():
    from docs.report_preparation import planning

    data = b.core()
    planning.generate(b, data)
    for name, text in b.outputs.items():
        assert (b.E / name).read_text(encoding="utf8") == text
    assert len(b.src("chapters")) == 29
    assert len(b.src("formulas")) == 48
    assert len(b.src("algorithms")) == 15
    claims = b.index(data[3])
    for link in data[1]:
        if link["claim"]:
            claim = claims[link["claim"]]
            assert link["artifact"] == claim["canonical"]
            assert link["key"] in claim["keys"].split()
    assert {x["claim"] for x in data[1] if x["claim"]} == {g["id"] for g in data[4]}


def test_no_private_figures_published():
    assert not list(b.E.rglob("*.png"))
    assert not list(b.E.rglob("*.pdf"))
    for row in b.src("assets"):
        assert not row["path"].startswith("/")
        assert row["experiment"] in b.registry
        assert int(row["width"]) > 0 and int(row["height"]) > 0


def test_reconciliation():
    assert len(b.read(b.L + "missing_unverified_references.csv")) == 11
    assert sum(x["role"] == "unverified" for x in b.old("wandb_reconciliation")) == 101
    for g in b.src("contrasts"):
        for i in g["statistics"].split():
            s = b.old("statistical_evidence")[int(i) - 2]
            assert float(s["low95"]) <= float(s["high95"])


def test_shared_baselines_preserve_all_comparisons():
    _, groups, metrics = b.metrics()
    assert metrics["mr24_sar_all_families#3"]["chapters"] == "7 9"
    assert metrics["mr28_pipeline_comparison#6"]["groups"] == "C06 C07 C08 C09 C24"
    for group in groups:
        for key in group["records"].split():
            row = metrics[key]
            assert group["id"] in row["groups"].split()
            native = b.read(row["source"])[int(row["row"]) - 2]
            for item in row["values"].split():
                field, value = item.split("=", 1)
                assert native[field] == value == row[field.replace("loso_", "LOSO_")]
