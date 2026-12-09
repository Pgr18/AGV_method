"""Протокол решений: этап, правило, входные данные, вердикт (+ необязательные структурированные данные)."""
from dataclasses import dataclass, field


@dataclass
class Entry:
    stage: str
    rule: str
    inputs: str
    verdict: str
    data: dict | None = None       # числа записи для машинной обработки (API); в текст не выводятся


# Код вердикта для отображения (по началу текста вердикта); порядок важен: «НЕДОПУСТИМО» раньше «ДОПУСТИМО».
_CODES = (("НЕДОПУСТИМО", "fail"), ("НЕУСТОЙЧИВО", "fail"), ("НЕКОРРЕКТЕН", "fail"), ("прогон некорректен", "fail"),
          ("решение не найдено", "fail"), ("НЕ ОПРЕДЕЛЕНО", "undetermined"), ("не определено", "undetermined"),
          ("ДОПУСТИМО", "ok"), ("УСТОЙЧИВО", "ok"), ("устойчиво", "ok"), ("корректен", "ok"),
          ("нет данных", "nodata"), ("не выполнено", "warn"), ("минимальность", "warn"),
          ("верхняя граница N", "warn"), ("диапазон N расширить", "warn"), ("неустойчиво", "fail"),
          ("выполнено", "ok"), ("условие этапа", "ok"), ("N = ", "ok"))


def verdict_code(e):
    """ok / fail / undetermined / nodata / warn / info — для цветовой разметки протокола."""
    if e.data and "accepted" in e.data:
        return {True: "ok", False: "fail", None: "undetermined"}[e.data["accepted"]]
    if str(e.stage) == "8":
        return "requirement"
    for prefix, code in _CODES:
        if e.verdict.startswith(prefix):
            return code
    return "info"


@dataclass
class Trace:
    entries: list = field(default_factory=list)

    def add(self, stage, rule, inputs, verdict, data=None):
        self.entries.append(Entry(str(stage), rule, inputs, verdict, data))

    def render(self):
        out = []
        for e in self.entries:
            out.append(f"[Этап {e.stage}] {e.rule}\n    вход: {e.inputs}\n    → {e.verdict}")
        return "\n".join(out)

    def to_dicts(self):
        """Протокол как список словарей (JSON): код правила выделен из текста правила."""
        out = []
        for i, e in enumerate(self.entries):
            head = e.rule.split(" ", 1)[0]
            rid = head if head[:1].isdigit() and "." in head else None   # «2.2», «2.2'», «6.1», «3.x»
            out.append({"n": i + 1, "stage": e.stage, "rule_id": rid, "rule": e.rule,
                        "inputs": e.inputs, "verdict": e.verdict, "code": verdict_code(e), "data": e.data})
        return out
