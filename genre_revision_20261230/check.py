"""축약본 표 4·6·8·9의 집계 결과를 검산한다. Python 3 표준 라이브러리만 사용한다."""
from pathlib import Path
import csv
import math
from statistics import mean

root = Path(__file__).resolve().parent


def rows(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


reg = rows("regression.csv")
assert len(reg) == 112
groups = {}
for row in reg:
    key = row["표본"], row["모형"]
    group = groups.setdefault(key, {})
    assert row["관계"] not in group
    group[row["관계"]] = row
    n = (1206, 1215, 545) if key[0] == "공통" else (1451, 1461, 545)
    assert tuple(int(row[col]) for col in ("논문", "지도관계", "교수")) == n

for group in groups.values():
    assert len(group) == 7
    adjusted = 0
    for i, row in enumerate(sorted(group.values(), key=lambda r: float(r["p"]))):
        p = math.erfc(abs(float(row["계수"]) / float(row["표준오차"])) / math.sqrt(2))
        assert math.isclose(p, float(row["p"]), rel_tol=1e-8, abs_tol=1e-100)
        adjusted = min(1, max(adjusted, (7-i)*p))
        assert math.isclose(adjusted, float(row["Holm"]), rel_tol=1e-8, abs_tol=1e-100)
    diff = float(group["지도교수"]["계수"]) - float(group["계보밖같은대학"]["계수"])
    assert math.isclose(diff, float(group["지도교수"]["지도대대학차이"]), abs_tol=1e-12)

for key, value in [(("통제전", "bge"), "0.0269"), (("전체", "bge"), "0.0173"),
                   (("공통", "bge"), "0.0162"), (("공통", "body"), "0.0146")]:
    assert format(float(groups[key]["지도교수"]["계수"]), ".4f") == value

methods = {m for s, m in groups if s == "공통" and m != "body"}
assert len(methods) == 7
significant = set()
for method in methods:
    group = groups["공통", method]
    assert max(group, key=lambda k: float(group[k]["계수"])) == "지도교수"
    assert all(float(group[k]["Holm"]) < .05 for k in ["지도교수", "동문", "3촌"])
    if float(group["계보밖같은대학"]["Holm"]) < .05:
        significant.add(method)
assert significant == {"e5_large", "tfidf", "lsa300"}

runs = rows("clusters.csv")
models = sorted({x["모형"] for x in runs})
assert len(models) == 3 and len(runs) == 60
for model in models:
    assert sorted(int(x["시드"]) for x in runs if x["모형"] == model) == list(range(20))
for col, expected in zip(["지도일치", "대학일치", "지도", "동문", "대학"],
                         ["2.08~2.84", "0.79~0.85", "4.57~7.54", "2.40~2.95", "0.98~1.11"]):
    values = [mean(float(x[col]) for x in runs if x["모형"] == model) for model in models]
    assert f"{min(values):.2f}~{max(values):.2f}" == expected
    print(col, expected)
print("OK: 112 regression rows, 60 clustering runs")
