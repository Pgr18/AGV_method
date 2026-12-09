"""Адаптеры к пакету файлов контракта: чтение результатов и ручной режим (прогоны запускаются вручную в среде моделирования)."""
import csv
import os

from ..contract import CHARACTERISTICS, read_bundle
from .base import Capabilities, NotAvailable, StoreAdapter, StoreOptimizer


class ContractFileAdapter(StoreAdapter):
    """Результаты любой среды, сохранённые в формате контракта (meta.json, replications.csv, records.csv)."""

    def __init__(self, bundle_dir, name="пакет файлов контракта"):
        exps, runs = read_bundle(bundle_dir)
        super().__init__(exps, runs, Capabilities(name, offline=True, data_levels="R, A, P, S"))
        self.optimizer = StoreOptimizer(runs)


class ManualAdapter(ContractFileAdapter):
    """Ручной режим: недостающие прогоны записываются в план, пользователь выполняет их
    в своей среде, выгружает результаты в пакет контракта и повторяет запуск алгоритма."""

    def __init__(self, bundle_dir):
        if os.path.exists(os.path.join(bundle_dir, "meta.json")):
            super().__init__(bundle_dir, "ручной режим")
        else:
            StoreAdapter.__init__(self, [], [], Capabilities("ручной режим", offline=True))
            self.optimizer = StoreOptimizer([])
        self.requests = []

    def run(self, point, n_reps, seed_policy, series=None):
        try:
            return super().run(point, n_reps, seed_policy, series)
        except NotAvailable:
            req = (series or "", point, n_reps, seed_policy)
            if req not in self.requests:
                self.requests.append(req)
            raise NotAvailable("прогон внесён в план ручного выполнения")

    def write_plan(self, path):
        """План прогонов: что выполнить в среде моделирования и выгрузить в пакет контракта."""
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["series", "n_agv", *CHARACTERISTICS, "n_reps", "seed_policy"])
            for series, p, n, sp in self.requests:
                w.writerow([series, p.n_agv, *[("" if p.get(c) is None else p.get(c)) for c in CHARACTERISTICS], n, sp])
        return len(self.requests)
