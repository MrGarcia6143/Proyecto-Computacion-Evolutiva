"""
Finishes the three MOEA/D runs of Strategy B whose searches ran on Colab: for each seed it selects the 3 architectures
from the search checkpoint when that step is missing, trains them for 100 epochs on the full CIFAR-10 training set and
writes final_summary.csv and final_curves.csv to results_strategy_b_moead/seed_<n>/. The data pipeline, training
recipe and knee-and-boundary selection are copied unchanged from the MOEA/D notebook, which shares them with NSGA-II.

Run it from any folder. The main process only supervises: it keeps the laptop awake, waits for stable AC power and
relaunches a worker process that does the GPU work and resumes from a checkpoint saved after every epoch. With
--prepare it only writes the missing selections and exits. Everything is appended to runs/queue_b_moead.log.
"""
import ctypes
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parent.parent                       # CGPNAS folder
RESULTS = ROOT / "results_strategy_b_moead"
LIVE_ROOT = Path.home() / "cgpnas_checkpoints" / "strategy_b_moead"  # per-epoch checkpoints, outside OneDrive
LOG = ROOT / "runs" / "queue_b_moead.log"
SEEDS = (1, 2, 3)

STAGE_EPOCHS = [10]               # the search proxy: 10 epochs on the data subset
LAST = "err_e1"                   # archive column with the proxy validation error
FINAL_EPOCHS = 100
FINAL_BATCH = 96
AUX_WEIGHT = 0.4                  # auxiliary head loss weight
CUTOUT = 16                       # Cutout patch size, final training only
USE_AMP = True                    # fp16 mixed precision
DATA_ROOT = ROOT / "data" / "cifar-10"

ON_BATTERY_EXIT = 3               # worker exit code: stopped cleanly because the laptop is on battery
AC_STABLE_MINUTES = 5             # returning to AC with a live CUDA context crashed the NVIDIA driver twice
MAX_FAILURES = 3                  # consecutive failed attempts without a new epoch before giving up


def log(message):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass                                                    # OneDrive can lock the log; losing a line is harmless


def on_battery():
    battery = psutil.sensors_battery()
    return battery is not None and not battery.power_plugged


# ----------------------------------------------------------------------------------------------------------------
# Selection of the 3 architectures (notebook sections 6, 7)
# ----------------------------------------------------------------------------------------------------------------

class SearchProblem:
    """Stand-in for the notebook's SubsetNNEval: only its archive, n_calls and gen are read back."""


class CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("__main__", "SubsetNNEval"):
            return SearchProblem
        return super().find_class(module, name)


def archive_frame(archive):
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("cell", "ckpt", "net_list")} for r in archive])
    df["err"] = df[[f"err_e{s + 1}" for s in range(len(STAGE_EPOCHS))]].ffill(axis=1).iloc[:, -1]
    return df


def hypervolume_2d(F, ref):
    F = F[np.all(F < ref, axis=1)]
    F = F[np.argsort(F[:, 0])]                     # points sorted by the first objective
    hv, ceiling = 0.0, ref[1]                      # accumulated area and current bound of the second objective
    for x, y in F:
        if y < ceiling:
            hv += (ref[0] - x) * (ceiling - y)
            ceiling = y
    return hv


def select_three(full):
    """
    Knee and boundary selection (Garcia-Garcia et al., Fig. 11) on the Pareto front of the last-stage evaluations.

    Args:
        full: Archive rows evaluated at the last stage (index = archive position).
    """
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    cand = full.drop_duplicates("arch")                       # unique architectures
    rank = np.empty(len(cand), dtype=int)                     # non-dominated front of each candidate
    for r, idx in enumerate(NonDominatedSorting().do(cand[[LAST, "macs"]].to_numpy())):
        rank[idx] = r
    cand = cand.assign(rank=rank)
    front = cand.loc[cand["rank"] == 0, [LAST, "macs"]]       # objectives of the Pareto front
    heavy, light = front[LAST].idxmin(), front.macs.idxmin()  # boundary heavy and boundary light
    scaled = (front - front.min()) / (front.max() - front.min()).replace(0, 1)   # front in [0, 1]; ideal point = origin
    dist = np.hypot(scaled[LAST], scaled.macs).drop([heavy, light], errors="ignore")   # distance to the ideal point
    roles = {heavy: "boundary heavy"}                         # archive index -> role
    if len(dist):
        roles[dist.idxmin()] = "knee"
    roles.setdefault(light, "boundary light")
    for i in cand.sort_values(["rank", LAST]).index:          # fill when the front has fewer than 3 points
        if len(roles) >= 3:
            break
        roles.setdefault(i, f"front {cand.loc[i, 'rank'] + 1}")
    return cand.loc[list(roles)].assign(role=list(roles.values()))


def prepare(seed):
    """
    Write the search archive, hypervolume and selection of a seed from its search checkpoint, if they are missing.

    Args:
        seed: Seed of the run.
    """
    out_dir = RESULTS / f"seed_{seed}"
    if (out_dir / "selected_cells.pkl").exists():
        return
    with open(out_dir / "search_checkpoint.pkl", "rb") as f:
        problem = CheckpointUnpickler(f).load()["problem"]
    df = archive_frame(problem.archive)
    df.to_csv(out_dir / "search_archive.csv", index_label="archive_id")
    ok = df[~df.failed]                                       # architectures evaluated without errors
    full = ok[ok.stage == len(STAGE_EPOCHS)]                  # every successfully evaluated architecture

    scale = np.array([100.0, 1.1 * full.macs.max()])          # normalization of (error, MACs), as in the notebook
    hypervolume = pd.Series({g: hypervolume_2d(full.loc[full.gen <= g, [LAST, "macs"]].to_numpy() / scale, np.ones(2))
                             for g in range(1, problem.gen + 1)}, name="normalized_hypervolume")
    hypervolume.rename_axis("gen").to_csv(out_dir / "hypervolume.csv")

    selected = select_three(full)
    selected.insert(0, "label", [f"A{k + 1}" for k in range(len(selected))])
    selected.to_csv(out_dir / "selected_architectures.csv", index_label="archive_id")
    cells = {row["label"]: problem.archive[i]["cell"] for i, row in selected.iterrows()}   # label -> CellCgpW
    with open(out_dir / "selected_cells.pkl", "wb") as f:
        pickle.dump(cells, f)
    log(f"seed {seed}: selection written from the checkpoint ({len(df)} architectures): " +
        ", ".join(f"{row['label']} {row['role']} {row[LAST]:.2f}% {row.macs:.0f} MMACs" for _, row in selected.iterrows()))


# ----------------------------------------------------------------------------------------------------------------
# Final training (notebook sections 2, 3, 8, 9), run inside the worker process
# ----------------------------------------------------------------------------------------------------------------

def run_worker():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision
    from torchprofile import profile_macs
    from Evolution.CgpTonn_nW import CgpNetW
    from Evolution.TrainCnn_nW import init_weights

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    kernel32 = ctypes.windll.kernel32
    this_process = ctypes.c_void_p(-1)                                     # pseudo-handle of the current process
    kernel32.SetPriorityClass(this_process, 0x20)                          # NORMAL_PRIORITY_CLASS
    throttling = (ctypes.c_ulong * 3)(1, 0x1, 0)                           # version 1, control execution speed, off
    kernel32.SetProcessInformation(this_process, 4, throttling, ctypes.sizeof(throttling))   # ProcessPowerThrottling

    def load_split(train):
        ds = torchvision.datasets.CIFAR10(DATA_ROOT, train=train, download=False)
        return (torch.tensor(ds.data).permute(0, 3, 1, 2).contiguous().to(device),
                torch.tensor(ds.targets).to(device))

    X_FULL, Y_FULL = load_split(train=True)     # 50k training images (uint8, NCHW) and labels
    X_TEST, Y_TEST = load_split(train=False)    # 10k test images and labels
    MEAN = torch.tensor((0.4914, 0.4822, 0.4465), device=device).view(1, 3, 1, 1)
    STD = torch.tensor((0.2470, 0.2434, 0.2615), device=device).view(1, 3, 1, 1)

    def normalize(x_u8):
        return (x_u8.float() / 255 - MEAN) / STD

    def augment(x_u8, cutout=0):
        n = x_u8.size(0)                                             # batch size
        offsets = torch.arange(32, device=device)                    # pixel offsets 0..31
        padded = F.pad(x_u8, (4, 4, 4, 4))                           # zero padding, as RandomCrop on the raw image
        rows = torch.randint(0, 9, (n, 1), device=device) + offsets  # row indices of each crop
        cols = torch.randint(0, 9, (n, 1), device=device) + offsets  # column indices of each crop
        flip = torch.rand(n, 1, device=device) < 0.5                 # samples flipped horizontally
        cols = torch.where(flip, cols.flip(1), cols)                 # a flip reads the crop columns backwards
        x = padded[torch.arange(n, device=device)[:, None, None, None],
                   torch.arange(3, device=device)[None, :, None, None],
                   rows[:, None, :, None], cols[:, None, None, :]]
        x = normalize(x)
        if cutout:
            half = cutout // 2                                       # half side of the Cutout square
            cy = torch.randint(0, 32, (n, 1), device=device)         # Cutout centre row
            cx = torch.randint(0, 32, (n, 1), device=device)         # Cutout centre column
            in_rows = (offsets >= cy - half) & (offsets < cy + half)  # masked rows of each sample
            in_cols = (offsets >= cx - half) & (offsets < cx + half)  # masked columns of each sample
            x = x * ~(in_rows[:, :, None] & in_cols[:, None, :])[:, None]
        return x

    def build_model(net_list, aux_head=False):
        model = CgpNetW(net_list, 3, 10, 32, aux_head)
        init_weights(model, "kaiming")
        return model.to(device)

    def count_macs(model):
        model.eval()
        return profile_macs(model, torch.zeros(1, 3, 32, 32, device=device)) / 1e6

    def count_params(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

    def train_one_epoch(model, optimizer, scaler, X, Y, batch_size, aux_head=False, cutout=0):
        model.train()
        loss_sum = torch.zeros((), device=device)   # accumulated loss, kept on the GPU to avoid syncs
        correct = torch.zeros((), device=device)    # accumulated correct predictions
        for idx in torch.randperm(len(Y), device=device).split(batch_size):
            xb, yb = augment(X[idx], cutout), Y[idx]     # augmented batch and its labels
            with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                out, aux = model(xb)                      # main and auxiliary logits
                loss = F.cross_entropy(out, yb)           # batch loss
                if aux_head:
                    loss = loss + AUX_WEIGHT * F.cross_entropy(aux, yb)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach() * len(yb)
            correct += (out.argmax(1) == yb).sum()
        return loss_sum.item() / len(Y), correct.item() / len(Y)

    @torch.no_grad()
    def accuracy(model, X, Y, batch_size=256):
        model.eval()
        correct = torch.zeros((), device=device)    # accumulated correct predictions
        for idx in torch.arange(len(Y), device=device).split(batch_size):
            with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                out, _ = model(normalize(X[idx]))     # logits of the batch
            correct += (out.argmax(1) == Y[idx]).sum()
        return correct.item() / len(Y)

    def train_final(cell, label, seed, out_dir):
        """
        Train one architecture for FINAL_EPOCHS on the full training set and evaluate it on the test set, resuming
        from the per-epoch checkpoint of an interrupted attempt.

        Args:
            cell: CellCgpW chosen from the search.
            label: Name used in the logs and output files (A1, A2, A3).
            seed: Seed of the run, also used to initialize the weights.
            out_dir: Results folder of the seed.
        """
        arch = str(cell.active_net_list())                             # identifies the architecture in every file
        inference = build_model(cell.active_net_list(AuxHead=False))   # deployed network, without auxiliary head
        macs, params = count_macs(inference), count_params(inference)
        del inference
        torch.manual_seed(seed)
        model = build_model(cell.active_net_list(AuxHead=True), aux_head=True)   # trained with the auxiliary head
        optimizer = torch.optim.SGD(model.parameters(), lr=0.025, momentum=0.9, weight_decay=3e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, FINAL_EPOCHS)
        scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
        history = []                                                   # one row per epoch
        train_seconds = 0.0                                            # training time, excluding interruptions

        partial = LIVE_ROOT / f"seed_{seed}" / f"{label}_partial.pt"   # state after the last finished epoch
        if partial.exists():
            state = torch.load(partial, map_location="cpu", weights_only=False)   # RNG states must stay on the CPU
            if state["arch"] == arch:
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                scaler.load_state_dict(state["scaler"])
                torch.set_rng_state(state["cpu_rng"])
                torch.cuda.set_rng_state(state["cuda_rng"])
                history, train_seconds = state["history"], state["train_seconds"]
                log(f"seed {seed} {label}: resuming after epoch {len(history)}")

        for epoch in range(len(history) + 1, FINAL_EPOCHS + 1):
            if on_battery():
                log(f"seed {seed} {label}: on battery before epoch {epoch}, stopping cleanly")
                sys.exit(ON_BATTERY_EXIT)
            epoch_start = time.time()                                  # wall-clock start of this epoch
            loss, train_acc = train_one_epoch(model, optimizer, scaler, X_FULL, Y_FULL, FINAL_BATCH,
                                              aux_head=True, cutout=CUTOUT)
            scheduler.step()
            test_err = (1 - accuracy(model, X_TEST, Y_TEST)) * 100    # test error after this epoch
            train_seconds += time.time() - epoch_start
            minutes = train_seconds / 60                               # training time so far
            history.append({"epoch": epoch, "loss": loss, "train_acc": train_acc, "test_err": test_err,
                            "minutes": minutes})
            log(f"seed {seed} {label} | epoch {epoch:3d}/{FINAL_EPOCHS} | loss {loss:.3f} | "
                f"train acc {train_acc:.4f} | test err {test_err:5.2f}% | {minutes:5.1f} min")
            partial.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"arch": arch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                        "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                        "history": history, "train_seconds": train_seconds}, str(partial) + ".tmp")
            os.replace(str(partial) + ".tmp", partial)

        torch.save(model.state_dict(), out_dir / f"{label}_weights.pt")
        result = {"label": label, "arch": arch, "test_err": history[-1]["test_err"], "params": params,
                  "params_aux": count_params(model), "macs": macs, "minutes": history[-1]["minutes"],
                  "history": history}
        del model, optimizer, scheduler, scaler
        torch.cuda.empty_cache()
        return result

    for seed in SEEDS:
        out_dir = RESULTS / f"seed_{seed}"
        prepare(seed)
        with open(out_dir / "selected_cells.pkl", "rb") as f:
            selected_cells = pickle.load(f)                            # label -> CellCgpW
        final_results = {}                                             # label -> final metrics and history
        for label, cell in selected_cells.items():
            path = out_dir / f"{label}_final.pkl"                      # saved result of this architecture
            if path.exists():
                with open(path, "rb") as f:
                    saved = pickle.load(f)
                if saved["arch"] == str(cell.active_net_list()):
                    final_results[label] = saved
                    continue
            log(f"seed {seed} {label}: final training starts")
            final_results[label] = train_final(cell, label, seed, out_dir)
            with open(path, "wb") as f:
                pickle.dump(final_results[label], f)
            (LIVE_ROOT / f"seed_{seed}" / f"{label}_partial.pt").unlink(missing_ok=True)
            log(f"=== seed {seed} {label} done: test error {final_results[label]['test_err']:.2f}% "
                f"in {final_results[label]['minutes']:.1f} min ===")

        selected = pd.read_csv(out_dir / "selected_architectures.csv", index_col="archive_id")
        stage_cols = [f"err_e{s + 1}" for s in range(len(STAGE_EPOCHS))]   # proxy error at each stage
        summary = pd.DataFrame([{k: v for k, v in r.items() if k not in ("history", "arch")}
                                for r in final_results.values()])
        summary = selected[["label", "role"] + stage_cols].merge(summary, on="label")
        summary.columns = ["label", "role"] + [f"val_err_E{s + 1}_{e}ep" for s, e in enumerate(STAGE_EPOCHS)] + \
                          [f"test_err_{FINAL_EPOCHS}ep", "params_M", "params_aux_M", "MACs_M", "train_min"]
        summary.to_csv(out_dir / "final_summary.csv", index=False)
        curves = pd.DataFrame({r["label"]: [h["test_err"] for h in r["history"]] for r in final_results.values()},
                              index=pd.RangeIndex(1, FINAL_EPOCHS + 1, name="epoch"))   # test error per epoch
        curves.to_csv(out_dir / "final_curves.csv")
        log(f"seed {seed}: final_summary.csv written | " +
            ", ".join(f"{r['label']} {r['role']} {r[f'test_err_{FINAL_EPOCHS}ep']:.2f}%" for _, r in summary.iterrows()))


# ----------------------------------------------------------------------------------------------------------------
# Supervisor
# ----------------------------------------------------------------------------------------------------------------

def epochs_done():
    """Progress marker: finished architectures and epochs saved so far, so a failed attempt can be told apart."""
    finished = len(list(RESULTS.glob("seed_*/A*_final.pkl")))         # architectures fully trained
    newest = max((p.stat().st_mtime for p in LIVE_ROOT.rglob("*.pt")), default=0.0)   # last per-epoch checkpoint
    return finished, newest


def wait_for_ac():
    if not on_battery():
        return
    log("on battery: waiting for stable AC power")
    stable_since = None                                         # when AC power came back; None while on battery
    while stable_since is None or time.time() - stable_since < AC_STABLE_MINUTES * 60:
        time.sleep(10)
        if on_battery():
            stable_since = None
        elif stable_since is None:
            stable_since = time.time()
    log("AC power stable")


def supervise():
    # Keep the laptop awake while this thread lives
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    log(f"QUEUE START pid {os.getpid()}")
    failures = 0                                                # consecutive failed attempts without progress
    while True:
        wait_for_ac()
        before = epochs_done()                                  # progress before this attempt
        with open(LOG, "a", encoding="utf-8") as errors:       # the worker logs by itself; only stderr goes here
            code = subprocess.call([sys.executable, str(Path(__file__).resolve()), "--worker"], cwd=ROOT,
                                   stdout=subprocess.DEVNULL, stderr=errors,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        if code == 0:
            log("QUEUE FINISHED")
            return 0
        if code == ON_BATTERY_EXIT:
            continue
        failures = 0 if epochs_done() != before else failures + 1
        log(f"worker failed with exit code {code} ({failures}/{MAX_FAILURES} without progress)")
        if failures >= MAX_FAILURES:
            log("QUEUE STOPPED: the worker keeps failing without progress")
            return 1
        time.sleep(60)


if __name__ == "__main__":
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    if "--worker" in sys.argv:
        try:
            run_worker()
        except SystemExit:
            raise
        except Exception:
            log(f"worker crashed:\n{traceback.format_exc()}")
            sys.exit(1)
    elif "--prepare" in sys.argv:
        for s in SEEDS:
            prepare(s)
    else:
        sys.exit(supervise())
