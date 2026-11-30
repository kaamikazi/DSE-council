"""Extract Table XVIII (Monthly Average Call Money Market Rates) annual rows."""

import re
import sys
import zipfile

sys.path.insert(0, sys.argv[2])
import xlsx_read as X

rows_out = []
with zipfile.ZipFile(sys.argv[1]) as zf:
    strings = X.shared_strings(zf)
    for name, path in X.sheet_map(zf):
        if "XVIII" not in name:
            continue
        for row in X.rows(zf, path, strings, max_rows=800):
            if not row or not row[0]:
                continue
            label = row[0].strip()
            if not re.fullmatch(r"(19|20)\d\d", label):
                continue
            vals = []
            for cell in row[1:7]:
                try:
                    vals.append(round(float(cell), 2))
                except (TypeError, ValueError):
                    vals.append(None)
            rows_out.append((int(label), vals))

rows_out.sort()
print(f"{'year':6s} {'borrow_hi':>9s} {'borrow_lo':>9s} {'borrow_avg':>10s} {'lend_hi':>8s} {'lend_lo':>8s} {'lend_avg':>9s}")
for year, v in rows_out:
    if year < 2010:
        continue
    cells = "".join(f"{x:>10}" if x is not None else f"{'-':>10}" for x in v)
    print(f"{year:<6d}{cells}")

print()
print("CSV (year,call_money_weighted_avg_borrowing_percent):")
for year, v in rows_out:
    if year >= 2012 and v[2] is not None:
        print(f"{year},{v[2]}")
