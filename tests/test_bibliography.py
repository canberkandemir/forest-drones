import json
import pytest
from docs.literature import validate as audit


def test_catalog_relations():
    audit.validate(audit.read("literature_inventory"))


def test_reproducible_exports():
    rows = audit.read("literature_inventory")
    assert audit.bib(rows) == (audit.ROOT / "references.bib").read_text(encoding="utf8")
    assert audit.summary(rows) == json.loads((audit.ROOT / "bibliography_summary.json").read_text())


def test_duplicate_rejected():
    rows = audit.read("literature_inventory")
    with pytest.raises(AssertionError):
        audit.validate(rows + rows[:1])


def test_latex_escaping():
    assert audit.escape("A&B_50% #1 $") == r"A\&B\_50\% \#1 \$"


def test_publication_and_deposits():
    records = {r["key"]: r for r in audit.read("literature_inventory")}
    assert records["reciprocal"]["doi"].lower() == "10.1109/lgrs.2024.3451486"
    for key in ["aosFusionFirst", "aosFusionLater"]:
        assert records[key]["related_paper"] == "singleIntegral"
    assert records["aosFusionFirst"]["doi"] != records["aosFusionLater"]["doi"]
