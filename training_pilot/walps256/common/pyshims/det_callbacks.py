"""
det_callbacks.py -- small Lightning callback that measures training speed and GPU memory.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/pyshims/det_callbacks.py   (on PYTHONPATH for det_201907 jobs)
Used : training config -> diagnostics.callbacks:
         - _target_: det_callbacks.PerfMonitor
           every_n_steps: 10
           csv_path: <run output>/perf.csv
       anemoi instantiates it as PerfMonitor(config, **kwargs)
       (anemoi/training/diagnostics/callbacks/__init__.py:227).

WHAT IT MEASURES (per training step, written every `every_n_steps` steps)
  compute_s    : on_train_batch_start -> on_train_batch_end (forward + loss + backward + optimiser),
                 with torch.cuda.synchronize() so GPU work is really finished
  data_wait_s  : previous on_train_batch_end -> this on_train_batch_start
                 = time the GPU waited for the data loader (+ host->device copy)
  iter_s       : compute_s + data_wait_s  (wall time of one step)
  samples_per_s: batch_size / iter_s
  mem_alloc_GB, max_mem_alloc_GB, max_mem_reserved_GB : torch.cuda memory counters (HIP on LUMI)
Outputs
  - CSV file (csv_path) with one row per logged step
  - the same numbers to the Lightning loggers (mlflow) as perf_* metrics
  - <csv_path>.summary.json at the end of training (medians after the warm-up steps, peaks), from rank 0;
    multi-GPU runs also write <csv_path>.summary_rank<r>.json per GPU (2026-11-26, for the full-domain memtest)
  - validation wall time per epoch (val_epoch_s) in CSV rows with phase=val
"""
import csv, json, time, statistics
from pathlib import Path

import torch
from pytorch_lightning.callbacks import Callback


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class PerfMonitor(Callback):
    def __init__(self, config=None, every_n_steps: int = 10, csv_path: str | None = None, warmup_steps: int = 20):
        super().__init__()
        self.every = int(every_n_steps)
        self.warmup = int(warmup_steps)
        self.csv_path = Path(csv_path) if csv_path else None
        self.bs = int(config.dataloader.batch_size.training) if config is not None else 1
        self._t_end = None
        self._rows = []
        self._iter = []
        self._wait = []

    # ---------------- training ----------------
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        _sync()
        self._t0 = time.perf_counter()
        self._wait_s = (self._t0 - self._t_end) if self._t_end is not None else float("nan")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        _sync()
        t1 = time.perf_counter()
        compute = t1 - self._t0
        it = compute + (self._wait_s if self._wait_s == self._wait_s else 0.0)
        self._t_end = t1
        step = trainer.global_step
        if step > self.warmup:
            self._iter.append(it)
            if self._wait_s == self._wait_s:
                self._wait.append(self._wait_s)
        if step % self.every == 0:
            gb = 1024 ** 3
            row = dict(phase="train", step=step, epoch=trainer.current_epoch, compute_s=round(compute, 4),
                       data_wait_s=round(self._wait_s, 4), iter_s=round(it, 4),
                       samples_per_s=round(self.bs / it, 3),
                       mem_alloc_GB=round(torch.cuda.memory_allocated() / gb, 3) if torch.cuda.is_available() else 0,
                       max_mem_alloc_GB=round(torch.cuda.max_memory_allocated() / gb, 3) if torch.cuda.is_available() else 0,
                       max_mem_reserved_GB=round(torch.cuda.max_memory_reserved() / gb, 3) if torch.cuda.is_available() else 0,
                       loss=float(outputs["loss"]) if isinstance(outputs, dict) and "loss" in outputs else float("nan"),
                       wall=time.time())
            self._write(row)
            pl_module.log_dict({f"perf_{k}": float(v) for k, v in row.items()
                                if k in ("compute_s", "data_wait_s", "iter_s", "samples_per_s", "max_mem_alloc_GB")},
                               on_step=True, on_epoch=False, logger=True, prog_bar=False, rank_zero_only=True)

    # ---------------- validation ----------------
    def on_validation_epoch_start(self, trainer, pl_module):
        _sync()
        self._tv = time.perf_counter()

    def on_validation_epoch_end(self, trainer, pl_module):
        _sync()
        self._write(dict(phase="val", step=trainer.global_step, epoch=trainer.current_epoch,
                         val_epoch_s=round(time.perf_counter() - self._tv, 2), wall=time.time()))
        self._t_end = None  # do not count validation time as data wait of the next train step

    def on_train_end(self, trainer, pl_module):
        if self.csv_path is None:
            return
        rank = int(getattr(trainer, "global_rank", 0))
        gb = 1024 ** 3
        summ = dict(
            n_steps_measured=len(self._iter),
            median_iter_s=statistics.median(self._iter) if self._iter else None,
            p90_iter_s=sorted(self._iter)[int(0.9 * len(self._iter))] if self._iter else None,
            median_data_wait_s=statistics.median(self._wait) if self._wait else None,
            median_samples_per_s=(self.bs / statistics.median(self._iter)) if self._iter else None,
            peak_max_mem_alloc_GB=torch.cuda.max_memory_allocated() / gb if torch.cuda.is_available() else None,
            peak_max_mem_reserved_GB=torch.cuda.max_memory_reserved() / gb if torch.cuda.is_available() else None,
            gpu_total_GB=torch.cuda.get_device_properties(0).total_memory / gb if torch.cuda.is_available() else None,
            batch_size=self.bs, warmup_steps_excluded=self.warmup,
        )
        summ["rank"] = rank
        # one summary per GPU rank (multi-GPU runs: memory per GCD); rank 0 also writes the old file name
        Path(str(self.csv_path) + ".summary_rank%d.json" % rank).write_text(json.dumps(summ, indent=1))
        if rank == 0:
            Path(str(self.csv_path) + ".summary.json").write_text(json.dumps(summ, indent=1))

    def setup(self, trainer, pl_module, stage=None):
        # only global rank 0 writes the CSV (in multi-GPU runs every rank has its own copy of this callback)
        self._is_rank0 = int(getattr(trainer, "global_rank", 0)) == 0

    def _write(self, row):
        if self.csv_path is None or not getattr(self, "_is_rank0", True):
            return
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.csv_path.exists()
        keys = ["phase", "step", "epoch", "compute_s", "data_wait_s", "iter_s", "samples_per_s", "mem_alloc_GB",
                "max_mem_alloc_GB", "max_mem_reserved_GB", "loss", "val_epoch_s", "wall"]
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in keys})
