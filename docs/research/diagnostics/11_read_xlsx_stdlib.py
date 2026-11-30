"""Minimal stdlib xlsx reader. No openpyxl, so the repo's controlled-engine
boundary is untouched. Treats the workbook as untrusted input: reads only, never
evaluates formulas or macros.

usage: python -I xlsx_read.py <path.xlsx> [sheet-name-substring]
"""

import re
import sys
import zipfile
from xml.etree import ElementTree as ET

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PKG_RNS = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def shared_strings(zf):
    try:
        root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    out = []
    for si in root.findall(f"{NS}si"):
        out.append("".join(t.text or "" for t in si.iter(f"{NS}t")))
    return out


def sheet_map(zf):
    wb = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels.findall(f"{PKG_RNS}Relationship")}
    out = []
    for sh in wb.iter(f"{NS}sheet"):
        rid = sh.get(f"{RNS}id")
        path = target.get(rid, "")
        if path and not path.startswith("/"):
            path = "xl/" + path.lstrip("/")
        out.append((sh.get("name"), path.replace("xl/xl/", "xl/")))
    return out


def col_index(ref):
    letters = re.match(r"([A-Z]+)", ref or "A").group(1)
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def rows(zf, path, strings, max_rows=400):
    root = ET.fromstring(zf.read(path))
    for i, row in enumerate(root.iter(f"{NS}row")):
        if i >= max_rows:
            return
        cells = {}
        for c in row.findall(f"{NS}c"):
            v = c.find(f"{NS}v")
            text = ""
            if c.get("t") == "s" and v is not None:
                idx = int(v.text)
                text = strings[idx] if 0 <= idx < len(strings) else ""
            elif c.get("t") == "inlineStr":
                t = c.find(f"{NS}is/{NS}t")
                text = t.text if t is not None else ""
            elif v is not None:
                text = v.text or ""
            if text.strip():
                cells[col_index(c.get("r"))] = text.strip()
        if cells:
            width = max(cells) + 1
            yield [cells.get(j, "") for j in range(width)]


def main():
    path = sys.argv[1]
    needle = sys.argv[2].lower() if len(sys.argv) > 2 else None
    with zipfile.ZipFile(path) as zf:
        strings = shared_strings(zf)
        sheets = sheet_map(zf)
        if needle is None:
            print(f"{len(sheets)} sheets:")
            for name, p in sheets:
                print(f"  {name!r:55s} {p}")
            return
        for name, p in sheets:
            if needle in name.lower():
                print("=" * 78)
                print("SHEET:", name)
                print("=" * 78)
                for r in rows(zf, p, strings):
                    print(" | ".join(r))


if __name__ == "__main__":
    main()
