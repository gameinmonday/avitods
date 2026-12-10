"""Consolidate five-day reports from checked V9 and V10 experiments."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_v9"
EARLIER = ROOT / "results_all_days/report.json"
ROWS = [
    (9, "text/report.json", "Совпадение модели товара", "by_day", "score", "eligible"),
    (9, "fusion/audit.json", "Смешивание обратных рангов", "days", "ndcg", "n"),
    (9, "history/evaluation.json", "История pCTR объявления", "days", "candidate", "eligible"),
    (9, "boost/report.json", "Поправка LambdaRank", "days", "candidate", "eligible"),
    (9, "neural/report.json", "Нейросетевая поправка", None, "ndcg", "eligible"),
    (9, "pctr_gate/report.json", "Поправка pCTR при близких скорах", "day", "ndcg", "vs_blend99.n"),
    (10, "tiny_contacts/audit.json", "Вероятность открытия в смеси 99/1", "days", "ndcg", "n"),
    (10, "reliability/report.json", "Веса по согласию моделей", "days", "candidate", "eligible"),
    (10, "expected_ndcg/evaluation.json", "Ожидаемый вклад в NDCG из микромодели", "days", "expected_ndcg", "n"),
    (11, "short_glm/report.json", "Линейная поправка внутри топ-12", "days", "candidate", "eligible"),
    (12, "text_margin/report.json", "Номер модели при близких скорах", "days", "candidate", "n"),
    (12, "scope_norm/audit.json", "Нормировка скоров по топ-16", "days", "ndcg", "n"),
    (13, "accessory_gate/report.json", "Штраф за аксессуар в начале заголовка", "days", "candidate", "n"),
    (14, "text_tiny/report.json", "Текстовая поправка с согласием микромодели", "days", "candidate", "n"),
    (15, "duplicates/report.json", "Штраф за почти одинаковые объявления", "days", "candidate", "n"),
    (15, "history/report.json", "Подтверждённое снижение цены", "days", "candidate", "eligible"),
    (15, "text/report.json", "Уточнение версии устройства и памяти", "by_day", "candidate", "eligible"),
    (15, "boost/report.json", "Парная поправка для устройств", "days", "candidate", "n"),
    (15, "neural_swap/report.json", "Нейронная перестановка на позициях 8–12", "days", "candidate", "eligible"),
    (15, "metric/report.json", "Один обмен на границе топ-10", "days", "ndcg", "n"),
    (16, "contact_top1/report.json", "Поправка по контактам на первом месте", "days", "candidate", "n"),
    (16, "rare_term/report.json", "Редкое слово внутри выдачи", "days", "candidate", "n"),
    (17, "far_candidate/report.json", "Дополнительные претенденты с позиций 13–16", "days", "candidate", "n"),
    (18, "normalized_cutoff/report.json", "Ожидаемый вклад при расхождении вероятностей", "days", "candidate", "n"),
]


def read(path):
    return json.loads(path.read_text())


def field(row, dotted):
    for key in dotted.split("."):
        row = row[key]
    return row


def packed(label, version, values, n, anchor, v3):
    all_days = sum(a*b for a,b in zip(values,n)) / sum(n)
    later = sum(a*b for a,b in zip(values[1:],n[1:])) / sum(n[1:])
    return [version, label, *values, all_days, later, all_days-anchor, all_days-v3]


def main():
    old = read(EARLIER)
    n = [old["days"][str(d)]["positive_queries"] for d in range(5)]
    renames = lambda key: [old["days"][str(d)]["ndcg"][key] for d in range(5)]
    expected = old["aggregates"]["days0_4_mixed"]["ndcg"]
    baseline, clean = expected["blend_1pct"], expected["v3"]
    all_rows = [
        packed("Чистая V3", "V3", renames("v3"), n, baseline, clean),
        packed("99% V3 + 1% микромодели", "99/1", renames("blend_1pct"), n, baseline, clean),
    ]
    for version, address, label, days_key, value_key, n_key in ROWS:
        path = ROOT / f"results_v{version}" / address
        data = read(path)
        days = data if days_key is None else data[days_key]
        selected = days if isinstance(days,list) else [days[str(d)] for d in range(5)]
        assert len(selected)==5 and [field(day,n_key) for day in selected]==n, path
        values = [day[value_key] for day in selected]
        all_rows.append(packed(label,f"V{version}",values,n,baseline,clean))
    dest = OUT/"five_days_comparison.csv"
    with dest.open("w",encoding="utf-8-sig",newline="") as out:
        writer=csv.writer(out,delimiter=";")
        writer.writerow(["Раунд","Кандидат",*[f"День {d}" for d in range(5)],
                         "Итого дни 0–4","Итого дни 1–4","Δ к смеси 99/1","Δ к V3"])
        for v,label,*values in all_rows:
            writer.writerow([v,label,*[f"{a:.10f}".replace(".",",") for a in values]])
    print(dest)


if __name__=="__main__":
    main()
