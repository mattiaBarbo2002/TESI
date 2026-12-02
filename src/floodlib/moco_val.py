import os
import zipfile
from glob import glob

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


def scarica_dataset(project_data, dataset):
    """stesso blocco di train_moco_2D: scarica la cache e restituisce gli ID con sia SAR sia OPT, ordinati"""
    dataset_path = project_data.get_artifact(f"Floods_{dataset}_crop_norm").download("/data/dataset_floods")
    ids = {}
    for mod in ("SAR", "OPT"):
        cartella = f"/data/cache_{mod}"
        os.makedirs(cartella, exist_ok=True)
        part_files = sorted(glob(os.path.join(dataset_path, mod, "part*.zip")))
        if not part_files:
            raise Exception(f"nessun part*.zip in {dataset_path}/{mod}")
        for part_path in part_files:
            with zipfile.ZipFile(part_path, 'r') as z:
                z.extractall(cartella)
        ids[mod] = [f[:-4] for f in os.listdir(cartella) if f.endswith('.npy')]
        print(f"OK -> {mod} caricato: {len(ids[mod])} serie", flush=True)
    return sorted(set(ids["SAR"]) & set(ids["OPT"]))


@torch.no_grad()
def feature_encoder(encoder_q, encoder_k, loader, device):
    """uscite (N, C, 64, 64) degli encoder congelati per tutte le serie del loader, float16 su cpu"""
    encoder_q.eval()
    encoder_k.eval()
    f_q, f_k = [], []
    for im_q, im_k in tqdm(loader, desc="feature encoder"):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            f_q.append(encoder_q(im_q.to(device, non_blocking=True)).half().cpu())
            f_k.append(encoder_k(im_k.to(device, non_blocking=True)).half().cpu())
    f_q, f_k = torch.cat(f_q), torch.cat(f_k)
    if not torch.isfinite(f_q).all() or not torch.isfinite(f_k).all():
        raise Exception("NaN o inf nelle feature degli encoder (overflow float16?)")
    print(f"OK -> feature encoder: {len(f_q)} serie, {(f_q.nbytes + f_k.nbytes) / 1e9:.2f} GB in RAM", flush=True)
    return f_q, f_k


@torch.no_grad()
def testa(model, f_q, f_k, batch_size, device):
    """q e k normalizzati: stessi passaggi di contrastive_loss dopo gli encoder,
    ma senza shuffle, senza momentum update e senza coda. BatchNorm in eval (running stats)"""
    era_train = model.training
    model.eval()
    Q, K = [], []
    for i in range(0, len(f_q), batch_size):
        q = f_q[i:i + batch_size].to(device, non_blocking=True).float()
        k = f_k[i:i + batch_size].to(device, non_blocking=True).float()
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            if model.simple_proj:
                q = model.pool_q(q).flatten(1)
                k = model.pool_k(k).flatten(1)
            else:
                q = model.pool_q(model.conv_q(q)).flatten(1)
                k = model.pool_k(model.conv_k(k)).flatten(1)
            q = model.proj_q(q)
            k = model.proj_k(k)
        Q.append(nn.functional.normalize(q.float(), dim=1).cpu())
        K.append(nn.functional.normalize(k.float(), dim=1).cpu())
    if era_train:                                 # rimette lo stato del training loop
        model.train()
        model.encoder_q.eval()
        model.encoder_k.eval()
    return torch.cat(Q), torch.cat(K)


def infonce_val(Q, K, T, n_neg, n_rip=10, seed=0):
    """InfoNCE q -> k con negativi = chiavi di altre serie.
    loss / acc: gruppi casuali di n_neg + 1 serie, media su n_rip permutazioni
    loss_tutti / acc_tutti: ogni q contro tutte le N chiavi
    acc = quota di q la cui chiave più simile è la propria"""
    N = len(Q)
    if not len(K) == N:
        raise Exception(f"Q ha {N} righe, K ne ha {len(K)}")
    if not 0 < n_neg < N:
        raise Exception(f"n_neg = {n_neg} deve stare tra 1 e {N - 1}")
    if not torch.isfinite(Q).all() or not torch.isfinite(K).all():
        raise Exception("NaN o inf negli embedding")

    Q, K = Q.double(), K.double()
    rng = np.random.default_rng(seed)             # stesso seed e stesso N -> stessi gruppi per tutti i modelli
    g = n_neg + 1
    loss, acc = [], []
    for _ in range(n_rip):
        perm = torch.as_tensor(rng.permutation(N))
        for i in range(0, N - g + 1, g):          # l'avanzo che non riempie un gruppo è scartato
            idx = perm[i:i + g]
            logits = Q[idx] @ K[idx].T / T        # (g, g), diagonale = positivi
            target = torch.arange(g)
            loss.append(nn.functional.cross_entropy(logits, target).item())
            acc.append((logits.argmax(1) == target).double().mean().item())

    logits = Q @ K.T / T
    target = torch.arange(N)
    return {"loss": float(np.mean(loss)), "acc": float(np.mean(acc)),
            "loss_tutti": nn.functional.cross_entropy(logits, target).item(),
            "acc_tutti": (logits.argmax(1) == target).double().mean().item(),
            "N": N, "n_neg": n_neg}


def valuta_feature(model, f_q, f_k, n_neg, n_rip, batch_size, device):
    Q, K = testa(model, f_q, f_k, batch_size, device)
    return infonce_val(Q, K, model.T, n_neg, n_rip)
