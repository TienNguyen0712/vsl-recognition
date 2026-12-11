import numpy as np
import torch
from torch import nn


@torch.no_grad()
def predict_logits(model, X, device="cpu", batch=256):
    model.eval()
    out = [model(torch.tensor(X[i:i + batch], dtype=torch.float32, device=device)).cpu().numpy()
           for i in range(0, len(X), batch)]
    return np.concatenate(out)


def fit(model, X_tr, y_tr, X_va, y_va, epochs=100, lr=1e-3, batch=64, patience=15, seed=42, device="cpu"):
    """Train, giữ trọng số có val top-1 tốt nhất (early stopping). Trả về lịch sử từng epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    Xtr = torch.tensor(X_tr, dtype=torch.float32)
    ytr = torch.tensor(y_tr, dtype=torch.long)

    best, best_state, wait, hist = -1.0, None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(Xtr)))
        total = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_acc = float((predict_logits(model, X_va, device).argmax(1) == y_va).mean())
        hist.append({"epoch": ep, "loss": total / len(perm), "val_acc": val_acc})
        if val_acc > best:
            best, wait = val_acc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return hist