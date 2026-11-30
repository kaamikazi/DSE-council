"""Parse the monthly treasury-bill yield table from Major Economic Indicators issues.

Each issue carries ~13 monthly rows ordered by fiscal year (July-June), so the rows
are anchored to calendar months by walking BACKWARDS from the issue month, which the
cover states. Overlapping months across issues are kept separately and compared, so
disagreement is visible rather than silently averaged.
"""

import io
import re
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pypdf import PdfReader

MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]
MONTH_NO = {m: i + 1 for i, m in enumerate(MONTHS)}

# Two cover formats: "Monthly Update (June, 2024)" and "Volume 06/2026 June 2026".
ISSUE = re.compile(
    r"Monthly Update\s*\(([A-Za-z]+)[,\s]+(\d{4})\)"
    r"|Volume\s+\d{2}/\d{4}\s+([A-Za-z]+)\s+(\d{4})"
)
ROW = re.compile(
    r"^(January|February|March|April|May|June|July|August|September|October|November|December)\s+(.+)$"
)


def issue_month_year(reader):
    for page in reader.pages[:3]:
        m = ISSUE.search(page.extract_text() or "")
        if m:
            if m.group(1):
                return m.group(1), int(m.group(2))
            return m.group(3), int(m.group(4))
    return None, None


def parse(path):
    reader = PdfReader(path)
    imonth, iyear = issue_month_year(reader)
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            continue
        if "Monthly weighted average yields" not in text:
            continue
        head = text[text.find("Monthly weighted average yields") :]
        # Column order varies by issue: some carry a 14-Day column before 91-Day,
        # which pushes 364-Day from the 3rd to the 4th position. Read the index off
        # the header rather than assuming it.
        idx364 = None
        for line in head.splitlines():
            if "364-Day" in line and "-Day" in line:
                labels = re.findall(r"\d{1,3}-(?:Day|Year)", line)
                if "364-Day" in labels:
                    idx364 = labels.index("364-Day")
                    break
        order = idx364
        rows = []
        for line in head.splitlines():
            m = ROW.match(line.strip())
            if not m:
                continue
            tokens = m.group(2).split()
            vals = []
            for t in tokens:
                if re.fullmatch(r"\d{1,2}\.\d{1,2}", t):
                    vals.append(float(t))
                elif re.fullmatch(r"-{2,}|NA", t):
                    vals.append(None)
                else:
                    break
            if idx364 is not None and len(vals) > idx364:
                rows.append((m.group(1), vals, idx364))
        if rows:
            return imonth, iyear, idx364, rows
    return imonth, iyear, False, []


observations = {}
for path in sys.argv[1:]:
    name = path.rsplit("/", 1)[-1]
    imonth, iyear, order_ok, rows = parse(path)
    print(f"--- {name}: issue {imonth} {iyear}, 364-Day at column index {order_ok}, {len(rows)} rows")
    if not rows or not imonth:
        continue

    # Anchor: the last parsed row is the issue month. Walk backwards.
    y, mo = iyear, MONTH_NO[imonth]
    dated = []
    for month_name, vals, i364 in reversed(rows):
        while MONTHS[mo - 1] != month_name:
            mo -= 1
            if mo == 0:
                mo, y = 12, y - 1
        dated.append(((y, mo), vals, i364))
        mo -= 1
        if mo == 0:
            mo, y = 12, y - 1
    for (yy, mm), vals, i364 in reversed(dated):
        key = f"{yy}-{mm:02d}"
        observations.setdefault(key, {})[name] = vals[i364] if len(vals) > i364 else None

print()
print("364-DAY T-BILL, MONTHLY WEIGHTED AVERAGE (percent per annum)")
print(f"{'month':9s} {'value':>7s}  {'agree?':8s} sources")
csv_lines = []
for key in sorted(observations):
    per_source = {k: v for k, v in observations[key].items() if v is not None}
    if not per_source:
        continue
    vals = set(round(v, 2) for v in per_source.values())
    agree = "OK" if len(vals) == 1 else "CONFLICT"
    shown = sorted(vals)[0]
    print(f"{key:9s} {shown:7.2f}  {agree:8s} {len(per_source)} issue(s)"
          + ("" if agree == "OK" else f" -> {sorted(vals)}"))
    if agree == "OK":
        csv_lines.append((key, shown, len(per_source)))

print()
print(f"clean monthly observations: {len(csv_lines)}")
if csv_lines:
    print("range:", csv_lines[0][0], "->", csv_lines[-1][0])
    vals = [v for _, v, _ in csv_lines]
    print(f"min {min(vals):.2f}%  max {max(vals):.2f}%  mean {sum(vals)/len(vals):.2f}%")
    print()
    print("CSV month,tbill_364d_weighted_avg_percent,n_issues_confirming")
    for k, v, n in csv_lines:
        print(f"{k},{v:.2f},{n}")
