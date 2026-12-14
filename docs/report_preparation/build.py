"""Rebuild the Stage 10.2 evidence indexes from frozen repository snapshots."""

import argparse, csv, hashlib, json, re
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache

BASE = Path(__file__).resolve().parents[2]
E = Path(__file__).resolve().parent
R = "docs/benchmarks/mr13_consolidation_20261213/mr13_"
F = "docs/benchmarks/final_selection_20261213/final_"
L = "docs/literature/"
REG = "docs/experiment_registry/experiments.csv"
outputs = {}


@lru_cache(None)
def read(path):
    with (BASE / path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="|" if str(path).endswith(".psv") else ","))
    assert rows and all(None not in x and None not in x.values() for x in rows), path
    return rows


def src(k):
    return read(E / (k + ".psv"))


def old(k):
    return read(R + k + ".csv")


def final(k):
    return read(F + k + ".csv")


def unique(xs):
    return " ".join(dict.fromkeys(x for x in xs if x))


def index(rows, k="id"):
    d = {r[k]: r for r in rows}
    assert len(d) == len(rows)
    return d


def emit(name, rows):
    import io

    stream = io.StringIO()
    w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    outputs[name + ".csv"] = stream.getvalue()


def ids(s):
    for block in s.split():
        n = block.split("-")
        for i in range(int(n[0]), int(n[-1]) + 1):
            yield f"E{i:03}"


def digest(p):
    return hashlib.sha256((BASE / p).read_bytes()).hexdigest()


chs = dict(enumerate(src("chapters"), 1))
owners = {i: n for n, r in chs.items() for i in ids(r["registry"])}
assert len(owners) == sum(len(list(ids(x["registry"]))) for x in chs.values()) == 218
bibli = index(read(L + "literature_inventory.csv"), "key")
bench = index(old("normalized_benchmark"), "result_id")
registry = {f"E{i:03}": r for i, r in enumerate(read(REG)[:218], 1)}
prior = index(old("complete_experiment_inventory"))


def kind(e, r):
    s = r["status"].lower()
    if e in (
        "E001",
        "E003",
        "E005",
        "E006",
        "E099",
        "E101",
        "E105",
        "E152",
        "E163",
        "E165",
        "E186",
        "E211",
        "E012",
        "E214",
        "E215",
    ):
        return "combined study and evaluation"
    if "smoke" in r["experiment"].lower():
        return "smoke"
    for token, tag in [
        ("interrup", "interrupted or partial"),
        ("blocked", "blocked"),
        ("prepared", "preparation"),
        ("not_started", "deferred"),
        ("smoke", "smoke"),
        ("feasibility", "feasibility"),
        ("audit", "audit"),
    ]:
        if token in s:
            return tag
    if e in ("E216", "E217", "E218"):
        return "retrospective"
    if prior[e]["record_type"] == "support":
        return "support"
    if re.search(
        "audit|readiness|feasibility|handoff|consolidation|review|exploratory|infrastructure|acquisition|cleanup|verification",
        r["experiment"],
        re.I,
    ):
        return "study or review"
    return "research record"


def locate(pat, text):
    return unique(x for x in re.findall(pat, text) if (BASE / x).is_file())


def chapters_for(r):
    prefix = r["experiment_id"]
    key = {
        "phase3b": 172,
        "phase3c": 173,
        "mr08": 17,
        "mr18a": 18,
        "mr18b": 15,
        "mr18c": 14,
        "mr20a": 10,
        "mr20b": 9,
        "mr26b": 7,
        "phase16a": 191,
        "phase16b": 211,
        "phase1": 166,
        "phase4": 174,
        "phase5": 175,
        "phase7": 177,
        "phase8": 178,
        "phase8b": 179,
        "phase9": 180,
        "phase10": 181,
        "phase10b": 182,
        "phase10d": 184,
        "phase10e": 185,
        "phase11": 186,
        "phase12": 187,
        "phase13": 188,
        "phase14": 189,
        "phase15": 190,
    }.get(prefix)
    if not key:
        key = next(
            (i for i, x in enumerate(registry.values(), 1) if x["phase"].split("_")[0] == prefix), None
        )
    assert key, prefix
    return f"E{key:03}"


def history():
    links = defaultdict(list)
    hist = []
    ex = []
    lit = []
    negative = []
    for r in read(L + "literature_experiment_mapping.csv"):
        k = r["key"]
        b = bibli[k]
        e = r["id"]
        links[e].append(k)
        n = owners.get(e, 3)
        a = index(read(L + "literature_verification.csv"), "key")[k]["access"]
        if k == "visionTransformer":
            a = "Selected paper sections (tokenization and attention)"
        if k in ["lora", "fcos", "byteTrack"]:
            a = "Abstract inspected (arXiv)"
        if b["kind"] == "Dataset":
            a = "Dataset repository"
        if b["kind"] == "Technical":
            a = "Technical documentation"
        lookup = {
            "dinoMVR": "Method • Multi-View Readout and ablations",
            "dinov3": "Architecture, patch features and dense evaluation",
            "forestPersons": "Splits, visibility and detector evaluation",
            "dinoWM": "Latent prediction and planning assumptions",
            "dtss": "Temporal masking protocol",
        }.get(
            k,
            {
                "Dataset": "Release, licence, annotations and split definitions",
                "Technical": "Version, interface and supported inputs",
            }.get(b["kind"], "Methods, assumptions, evaluation split and limitations"),
        )
        lit.append(
            dict(
                **r,
                chapter=n,
                topic=b["category"],
                concept=b["title"],
                origin=b["origin"],
                access=a,
                scope=b["contribution"],
                inspect=lookup,
                approval=(
                    "Check original passage before a technical claim"
                    if b["kind"] == "Academic"
                    else "Resource identity and stated interface only"
                ),
                use=(
                    "Optional background"
                    if b["origin"] == "Supplementary" or not e
                    else "Candidate attribution only"
                ),
            )
        )
    # Each link ties a report concept to a specific project comparison.
    # The citation supplies provenance only. Measurements come from the project.
    template = {r["key"]: r for r in lit}
    for g in src("contrasts"):
        result = bench[g["file"] + "#" + g["rows"].split()[0]]
        e = chapters_for(result)
        for k in g["keys"].split():
            r = registry[e]
            links[e].append(k)
            lit.append(
                {
                    **template[k],
                    "id": e,
                    "phase": r["phase"],
                    "experiment": r["experiment"],
                    "status": r["status"],
                    "chapter": int(g["chapter"]),
                    "report": locate(r"docs/reports/[\w.-]+\.md", r["primary_outputs"])
                    or "docs/reports/mr13_final_benchmark_consolidation_2026-12-13.md",
                    "implementation": locate(r"(?:src|scripts)/[\w./-]+\.py", r["entry_point"]),
                    "artifact": result["source"],
                    "use": "Method or resource context only",
                    "claim": g["id"],
                    "evidence_rows": g["rows"],
                    "project_observation": g["claim"],
                }
            )
    for r in lit:
        for f in ("claim", "evidence_rows", "project_observation"):
            r.setdefault(f, "")
    routes = defaultdict(list)
    records = defaultdict(list)
    for r in bench.values():
        e = chapters_for(r)
        records[e].append(r)
        routes[(e, r["source"])].append(r["result_id"])
    for e, r in registry.items():
        n = owners[e]
        c = chs[n]
        t = " ".join(r.values())
        if e in prior:
            assert all(prior[e][k] == re.sub(r"/Users/[^/]+", "~", v) for k, v in r.items()), e
        paths = locate(r"docs/reports/[\w.-]+\.md", t)
        dates = sorted(set(re.findall(r"2026-?(1[012])-?([0-3]\d)", paths or r["primary_outputs"])))
        dates = ["2026-" + m + "-" + d for m, d in dates if 0 < int(d) <= 31]
        if e == "E218":
            dates = ["2026-12-14"]
        if e == "E025":
            dates = ["2026-12-09"]
        context = ""
        if 26 <= int(e[1:]) <= 45:
            context = "docs/reports/forestpersons_phase1_phase2_2026-10-12.md"
        if e == "E025":
            context = "docs/reports/phase16c1_paired_statistical_validation_2026-12-09.md"
        if e == "E092":
            context = "docs/reports/dtss_train5000_val600_training_readiness_2026-10-20.md"
        if e in ("E066", "E067"):
            context = "docs/audit/repository_audit_2026-10-12.md"
        if e == "E218":
            context = "docs/literature/bibliography_audit_report.md"
        assert not context or (BASE / context).is_file()

        hist.append(
            dict(
                id=e,
                first_artifact_date=min(dates, default=""),
                period_source=context,
                period_hint=(
                    "October, initial baselines and infrastructure"
                    if 26 <= int(e[1:]) <= 71
                    else "October DTSS series" if e == "E092" else ""
                ),
                phase=r["phase"],
                activity=r["experiment"],
                type=kind(e, r),
                status=r["status"],
                chapter=n,
                registry_row=int(e[1:]) + 1,
                reports=paths,
            )
        )
        notes = r["metrics_or_notes"]

        def extract(p):
            return " / ".join(s.strip() for s in notes.split(";") if re.search(p, s, re.I))

        rs = records[e]
        ex.append(
            dict(
                id=e,
                chapter=n,
                placement="main" if e in featured else "appendix",
                experiment=r["experiment"],
                type=kind(e, r),
                outcome=r["status"],
                question=c["question"],
                hypothesis=extract(r"hypothesis"),
                baseline=extract(r"baseline| versus | vs\.? "),
                architecture=r["checkpoint_or_model"],
                dataset=r["dataset"],
                protocol=extract(r"val\d|test\d|holdout|protocol|LOSO|split"),
                adaptation=extract(r"epoch|train|LoRA|frozen"),
                calibration=extract(r"calib|locked|threshold|cutoff"),
                metrics_results=notes,
                statistics=extract(r"bootstrap|CI95|95%|confidence interval"),
                reports=paths,
                code=locate(r"(?:src|scripts)/[\w./-]+\.py", t),
                config=locate(r"configs/[\w./-]+\.(?:json|ya?ml)", t),
                checkpoint=r["checkpoint_or_model"],
                runs=prior.get(e, {}).get("linked_runs", "")
                or {"E216": "za4goo6z", "E217": "iyz4y6n0"}.get(e, ""),
                benchmark_family_rows=len(rs),
                primary_outputs=prior.get(e, r)["primary_outputs"].replace("~/Desktop/LogXY/", ""),
                keys=unique(links[e]),
            )
        )
    for i, x in enumerate(old("negative_results"), 2):
        s = x["status"]
        v = x["evidence"]
        es = re.findall(r"E\d{3}", v)
        cat = "Review or scope limitation"
        for p, label in [
            ("blocked|license|incomplete_release", "Data or access restriction"),
            ("prepared|interrupted|not_started|partial", "Incomplete or deferred"),
            ("feasibility|hardware", "Feasibility"),
            ("no_go", "Negative decision"),
        ]:
            if re.search(p, s):
                cat = label
                break
        if i <= 19 and s == "completed":
            cat = "Trade-off" if i in (2, 5, 8, 17) else "Observed limitation"
        negative.append(
            dict(
                id=f"N{i:03}",
                **{
                    **x,
                    "objective": x["objective"] or chs[owners[es[0]]]["question"] if es else x["objective"],
                },
                chapter=owners[es[0]] if es else 24,
                classification=cat,
                alternative={
                    "Data or access restriction": "Model performance remains unknown",
                    "Incomplete or deferred": "A complete run could differ",
                    "Trade-off": "Operating threshold and ranking may change differentially",
                }.get(cat, "Check sample composition and calibration before causal attribution"),
                source_row=i,
            )
        )
    emit("negative_results_evidence_mapping", negative)
    emit(
        "complete_research_history",
        sorted(
            hist,
            key=lambda x: x["first_artifact_date"]
            or ("2026-10-20" if x["id"] == "E092" else "2026-10" if x["period_hint"] else "Z"),
        ),
    )
    emit("experiment_to_report_mapping", ex)
    emit("literature_to_evidence_mapping", lit)
    emit(
        "benchmark_index",
        [
            dict(
                family_anchor=e,
                chapter=owners[e],
                source=p,
                rows=len(v),
                first=v[0],
                last=v[-1],
                sha256=digest(p),
            )
            for (e, p), v in routes.items()
        ],
    )
    return ex, lit, negative


featured = set(
    ids(
        "1-3 5-15 17 19-25 31-32 35 40-41 45 47-48 61 64 71 74 78 79 81 85 98 104 114 118 128 157 161 168 174-179 184 187-189 196 198 208 211 214-217"
    )
)


def metrics():
    profiles = index(final("pipeline_profiles"))
    cal = index(final("calibration_manifest"))
    repro = index(final("reproducibility_manifest"))
    byresult = {x["result_id"]: x for x in final("model_selection")}
    arch = []
    claims = []
    metrics = {}
    groups = []
    for k, r in profiles.items():
        q = repro[k]
        m = byresult[q["result"]]
        assert (BASE / r["config"]).exists()
        if k != "selective":
            assert digest(q["source"]) == q["sha256"]
        arch.append(
            dict(
                **r,
                protocol=cal[k]["protocol"],
                threshold=cal[k]["threshold"],
                calibration=cal[k]["calibration"],
                limitation=m["limitation"],
                boundary=m["rationale"],
                routes=unique(
                    str(i) for i, x in enumerate(final("pipeline_routing"), 2) if k == x["profile"]
                ),
                checkpoint_manifest=F + "checkpoint_manifest.csv",
                result=q["result"],
                report=q["report"],
                run=q["run"],
                source=q["source"],
            )
        )
    emit("final_architecture_evidence_mapping", arch)
    prov = index(old("result_provenance"), "path")
    for p in {r["source"] for r in bench.values()}:
        assert digest(p) == prov[p]["sha256"], p
    for g in src("contrasts"):
        c = int(g["chapter"])
        keys = g["keys"]
        gid = g["id"]
        members = []
        values = []
        samples = []
        protocols = []
        for pos in g["rows"].split():
            key = g["file"] + "#" + pos
            r = bench[key]
            p = r["source"]
            assert pos == r["source_row"]
            raw = read(p)[int(pos) - 2]
            profile = byresult.get(key, {}).get("id", "")
            cond = cal.get(profile, {})
            sample = cond.get("protocol") or r["subset"] or r["dataset"]
            calibration = (
                cond.get("calibration")
                or r["calibration"]
                or {
                    "mr07": "AOS LOSO and pooled ranking",
                    "mr29": "Simulation calibration, fixed thresholds",
                    "mr30": "Simulation calibration, observed tracks only",
                }.get(r["experiment_id"], "See native protocol")
            )
            cutoff = cond.get("threshold") or r["confidence_threshold"] or raw.get("threshold", "")
            domain = "simulation" if "Synthetic" in r["dataset"] else "real imagery"
            if gid == "C18":
                sample = "Two simulated episodes of 10 frames at 2 Hz"
            if gid == "C10":
                sample = "Raw AOS, 30 positive references, 192 repeated GT"
            if gid == "C17":
                sample = "Six simulated worlds, 18 moving targets"
            if gid == "C15":
                sample = "16 views, evaluation grid"
            nums = {
                k: v
                for k, v in raw.items()
                if re.fullmatch(
                    r"(?i)(?:loso_|moving_|obs_|mr25_)?(?:AP|COCO_AP|AP25|AP50|AP75|AR100|R25|R50|R75|FP25|FP50|FP25_img|FP50_img|FP25_at_cal|R25_at_cal|FROC25_0425|FROC50_0425|FROC25|FROC50|empty_FP|empty_FP_at_sel_thr|recall|false_positives_per_image|IDF1|HOTA|MOTA|IDSW|FP_frame|ghost_count|tp|n_gt|oracle_blind_0|target_ray_occ)",
                    k,
                )
                and v
            }
            if g["file"] == "mr30_final_candidate_comparison":
                nums = {k: v for k, v in nums.items() if k.startswith("moving_")}
            assert nums, key
            checked = []
            for field, v in nums.items():
                f = field.replace("loso_", "LOSO_").replace("_img", "")
                if r.get(f):
                    assert float(v) == float(r[f]), (key, f, v, r[f])
                    checked.append(field)
            assert checked or gid in ("C15", "C18"), key
            sample += f" / images {r['observations'] or '—'} / annotations {r['person_annotations'] or '—'}"
            samples.append(sample)
            protocols.append(calibration)
            measures = " ".join(k + "=" + v for k, v in nums.items())
            values.append(pos + " " + measures)
            members.append(key)
            if key in metrics:
                assert metrics[key]["values"] == measures and metrics[key]["source"] == p
                continue
            metrics[key] = dict(
                result_id=key,
                chapter=c,
                profile=profile,
                domain=domain,
                dataset=r["dataset"],
                sample=sample,
                method=raw.get("method") or raw.get("method_label") or r["architecture"],
                conditions=r["conditions"],
                training=r["training"],
                calibration=calibration,
                threshold=cutoff,
                values=measures,
                normalized_match=unique(checked) or "Native extension with verified source digest",
                source=p,
                row=pos,
                sha256=prov[p]["sha256"],
                wandb=r["wandb"],
            )
        assert len({metrics[k]["domain"] for k in members}) == 1
        stats = [" ".join(old("statistical_evidence")[int(i) - 2].values()) for i in g["statistics"].split()]
        groups.append(
            dict(
                id=gid,
                title=g["title"],
                chapter=c,
                records=unique(members),
                baseline=members[0] if len(members) > 1 else "descriptive",
                domain=domain,
                restriction=g["restriction"],
                interval_rows=g["statistics"],
            )
        )
        claims.append(
            dict(
                id=gid,
                chapter=c,
                topic=g["title"],
                wording=g["claim"],
                confidence=g["classification"],
                permission="Within listed conditions only",
                canonical=p,
                rows=g["rows"],
                baseline=groups[-1]["baseline"],
                dataset=r["dataset"],
                sample=" / ".join(dict.fromkeys(samples)),
                calibration=" / ".join(dict.fromkeys(protocols)),
                metrics=" | ".join(values),
                definitions=R + "metric_definitions.csv",
                uncertainty=" | ".join(stats) or "No interval attached",
                keys=keys,
                table="T" + gid[1:],
                limits=g["restriction"],
            )
        )
    for i, (word, limit) in enumerate(
        [
            (
                "Color input requires decoding and calibration. Thermal fusion needs a separate registered sensor.",
                "Documentation only",
            ),
            ("Native L-BLAST performance has been validated.", "No native captures"),
            ("Real swarms reproduce simulation performance.", "No field replication"),
            ("The pipeline is operationally ready.", "No deployment validation"),
        ],
        25,
    ):
        claims.append(dict.fromkeys(claims[0], ""))
        claims[-1].update(
            id=f"C{i}",
            chapter=21 if i < 27 else 26,
            topic="Compatibility and external validity",
            wording=word,
            confidence="Documentation" if i == 25 else "Unsupported",
            permission="Conditional interface only" if i == 25 else "Prohibited",
            canonical=F + "camera_requirements.csv" if i < 27 else F + "scientific_limitations.csv",
            keys="lblastMAP quantumDesign" if i < 27 else "aosSwarm",
            table="T25" if i < 27 else "T26",
            limits=limit,
        )

    # Preserve the primary placement and every secondary comparison without
    # multiplying source rows. LOSO case varies across historical releases.
    def native_cells(row):
        return {
            k.replace("loso_", "LOSO_"): v for k, v in (item.split("=", 1) for item in row["values"].split())
        }

    fields = sorted({field for row in metrics.values() for field in native_cells(row)})
    for key, row in metrics.items():
        relevant = [g for g in groups if key in g["records"].split()]
        row["groups"] = unique(g["id"] for g in relevant)
        row["chapters"] = unique(str(g["chapter"]) for g in relevant)
        cells = native_cells(row)
        row.update({name: cells.get(name, "") for name in fields})
    emit("report_ready_metrics", list(metrics.values()))
    emit("report_comparability_groups", groups)
    emit("scientific_claims_ledger", claims)
    return claims, groups, metrics


def objectives():
    obj = []
    mapping = []
    for i, r in enumerate(src("objectives"), 1):
        es = list(ids(r["records"]))
        item = dict(
            id=f"O{i:02}",
            **r,
            activities=unique(registry[e]["experiment"] + " /" for e in es).rstrip(" /"),
            outcomes=unique(e + "=" + registry[e]["status"] for e in es),
        )
        if r["class"] == "A":
            obj.append(item)
        mapping.append(item)
    emit("research_objective_fulfillment", obj)
    emit("supervisor_research_mapping", mapping)
    return mapping


def core():
    ex, lit, neg = history()
    claims, groups, m = metrics()
    directions = objectives()
    for r in claims + directions + list(chs.values()):
        assert set(r.get("keys", r.get("citations", "")).split()) <= bibli.keys()
    assert (
        set(bibli)
        == {r["key"] for r in lit}
        == set(re.findall(r"@\w+\{(\w+),", (BASE / L / "references.bib").read_text()))
    )
    assert len(bench) == 7133 and sum(r["benchmark_family_rows"] for r in ex) == len(bench)
    assert set(registry) == set(owners)
    return ex, lit, neg, claims, groups, m, directions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Refresh the derived evidence files")
    args = parser.parse_args()
    import sys

    if __package__:
        from . import planning
    else:
        import planning
    data = core()
    planning.generate(sys.modules[__name__], data)
    for k, v in outputs.items():
        p = E / k
        assert not re.search(r"/(?:Users|home)/[^/]+/|hf_[A-Za-z0-9]{24,}|ghp_\w+", v), k
        if args.write:
            p.write_text(v, encoding="utf8")
        assert p.read_text(encoding="utf8") == v, k
    print("Validated", len(outputs), "generated files")


if __name__ == "__main__":
    main()
