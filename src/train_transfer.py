"""FR-02 / T4: transfer-learning candidate (MobileNetV2 pre-trained on ImageNet).

Frozen backbone + new classifier head (optionally unfreeze the last blocks). Light enough for a
normal laptop CPU. Use --aug color to add lighting/colour augmentation (the mitigation for AT-03).

Run:  python -m src.train_transfer                       # plain
      python -m src.train_transfer --aug color           # colour/brightness augmentation
      python -m src.train_transfer --aug color --unfreeze-last --epochs 12
Add --weights none only for offline smoke tests (random weights, useless accuracy).
"""
import argparse
import random
import time

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from . import config
from .data_utils import load_table, log_experiment
from .models import build_mobilenet
from .preprocess import load_rgb, normalize_chw, resize_square


class WhiteBalanceJitter:
    """Random per-channel gain: simulates a camera with warmer/cooler colour response."""
    def __init__(self, strength=0.25):
        self.s = strength

    def __call__(self, img):
        g = np.random.uniform(1 - self.s, 1 + self.s, 3).astype(np.float32)
        return Image.fromarray(np.clip(np.asarray(img, np.float32) * g, 0, 255).astype(np.uint8))


def make_aug(kind):
    if kind == "none":
        return None
    base = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(20)]
    if kind == "color":
        base += [T.ColorJitter(0.5, 0.4, 0.4, 0.05), WhiteBalanceJitter(0.25),
                 T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3)]
    return T.Compose(base)


class LeafDS(Dataset):
    def __init__(self, df, class_to_idx, aug=None):
        self.paths, self.y, self.aug = df["abs_path"].tolist(), df["label"].map(class_to_idx).values, aug

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = resize_square(load_rgb(self.paths[i]))          # same preprocessing as inference
        if self.aug is not None:
            img = np.asarray(self.aug(Image.fromarray(img)))
        return torch.from_numpy(normalize_chw(img)), int(self.y[i])


def evaluate(net, loader, dev):
    net.eval(); ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps += net(x.to(dev)).argmax(1).cpu().tolist(); ys += y.tolist()
    return accuracy_score(ys, ps), f1_score(ys, ps, average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--aug", choices=["none", "basic", "color"], default="basic")
    ap.add_argument("--unfreeze-last", action="store_true")
    ap.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    ap.add_argument("--seed", type=int, default=config.SEED)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    df = load_table()
    classes = sorted(df["label"].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    tr, va = df[df.partition == "train"], df[df.partition == "val"]
    if tr.empty or va.empty:
        raise SystemExit("Empty train/val partition - check the split.")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dl_tr = DataLoader(LeafDS(tr, c2i, make_aug(a.aug)), batch_size=a.batch, shuffle=True)
    dl_va = DataLoader(LeafDS(va, c2i), batch_size=32)

    net = build_mobilenet(len(classes), pretrained=a.weights == "imagenet").to(dev)
    for p in net.features.parameters():
        p.requires_grad = False
    if a.unfreeze_last:
        for blk in list(net.features)[-2:]:
            for p in blk.parameters():
                p.requires_grad = True
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    counts = np.bincount(tr["label"].map(c2i), minlength=len(classes)).clip(min=1)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32).to(dev))

    best_f1, best_state, t0 = -1, None, time.time()
    for ep in range(1, a.epochs + 1):
        net.train()
        for m in net.features.modules():       # keep BatchNorm statistics of the frozen backbone fixed
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
        tot = 0.0
        for x, y in dl_tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); loss = loss_fn(net(x), y); loss.backward(); opt.step()
            tot += loss.item() * len(y)
        acc, f1 = evaluate(net, dl_va, dev)
        print(f"epoch {ep:2d}  train loss {tot / len(tr):.4f}  val acc {acc:.3f}  macro-F1 {f1:.3f}")
        if f1 > best_f1:
            best_f1, best_acc = f1, acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "classes": classes, "aug": a.aug, "args": vars(a)}, config.MODELS_DIR / "transfer.pt")
    log_experiment(dict(model=f"transfer/mobilenet_v2/{a.aug}{'/unfreeze' if a.unfreeze_last else ''}", n_train=len(tr), n_val=len(va),
                        seed=a.seed, settings=f"epochs={a.epochs} batch={a.batch} lr={a.lr} aug={a.aug} weights={a.weights} unfreeze_last={a.unfreeze_last}",
                        val_acc=round(best_acc, 4), val_macro_f1=round(best_f1, 4), seconds=round(time.time() - t0, 1)))
    print("Saved models/transfer.pt  (best val macro-F1 %.3f)" % best_f1)


if __name__ == "__main__":
    main()
