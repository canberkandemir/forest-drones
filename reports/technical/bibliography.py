"""Number canonical records by first citation. Print IEEE-style short author lists."""

from pathlib import Path
import re, sys, json
from pybtex.database import parse_file

w = Path(sys.argv[1]).resolve()
source = Path(__file__).resolve().parents[2] / "docs/literature/references.bib"
bib = parse_file(source)
assert len(bib.entries) == 225
s = "\n".join(
    x.read_text()
    for sub in ["chapters", "appendices"]
    for x in sorted((w / sub).glob("*.tex"))
)
keys = list(
    dict.fromkeys(
        k for block in re.findall(r"\\cite\{([^}]+)\}", s) for k in block.split(",")
    )
)


def person(p):
    return " ".join(
        [
            (x if x.startswith("{") else x[0] + ".")
            for x in p.first_names + p.middle_names
        ]
        + p.prelast_names
        + p.last_names
    )


out = [r"\begingroup\small\raggedright\begin{thebibliography}{999}"]
for k in keys:
    e = bib.entries[k]
    d = e.fields
    names = [person(x) for x in e.persons["author"]]
    author = (
        names[0] + r" \textit{et al.}"
        if len(names) > 6
        else ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1]
    )
    venue = (
        d.get("journal")
        or d.get("booktitle")
        or d.get("howpublished")
        or d.get("publisher", "")
    )
    parts = [author, "“" + d["title"] + "”"]
    if venue:
        parts.append(r"\textit{" + venue + "}")
    for key, prefix in [
        ("volume", "vol. "),
        ("number", "no. "),
        ("pages", "pp. "),
        ("year", ""),
    ]:
        if key in d:
            parts.append(prefix + d[key])
    entry = ", ".join(parts) + "."
    if d.get("doi"):
        entry += (
            r" \href{https://doi.org/"
            + d["doi"]
            + "}{doi: "
            + d["doi"].replace("_", r"\_")
            + "}."
        )
    if d.get("url") and "doi.org" not in d["url"]:
        entry += r" \href{" + d["url"] + r"}{[Online source]}."
    out.append(r"\bibitem{" + k + "} " + entry)
out.append(r"\end{thebibliography}\endgroup")
(w / "shared/bibliography.tex").write_text("\n".join(out) + "\n")
(w / "citation_keys.json").write_text(json.dumps(keys, indent=2))
