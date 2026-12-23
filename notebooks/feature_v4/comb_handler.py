import os
import time
import numpy as np
import torch
import digitalhub as dh
from digitalhub_runtime_python import handler


def auroc_giri(S, y, fold, device):
    """AUROC di ogni score in ogni giro del k-fold.
    S (B, serie) score | y (serie,) 0 normale, 1 anomala | fold (ripetizioni, serie) = fold di ogni serie
    Restituisce (scelta, verifica, tutto): (B, giri), (B, giri), (B,)

    Per ogni anomala conto quante normali batte, fold per fold (pari merito = 0.5). Da questi conteggi:
      verifica del fold f = anomale di f contro normali di f
      scelta (senza f)    = totale - righe con anomale di f - righe con normali di f + anomale di f contro normali di f"""
    n_fold = int(fold.max()) + 1
    B = len(S)
    norm, anom = torch.nonzero(y == 0)[:, 0], torch.nonzero(y == 1)[:, 0]
    # (giri, serie): 1 se la serie è nel fold di quel giro
    dentro = torch.stack([fold[r] == f for r in range(len(fold)) for f in range(n_fold)]).float()
    Dn, Da = dentro[:, norm], dentro[:, anom]
    G = len(dentro)

    Sn, ordine = S[:, norm].sort(dim=1)
    Sa = S[:, anom].contiguous()
    sotto = torch.searchsorted(Sn, Sa, right=False)                       # normali con score < anomala
    fino_a = torch.searchsorted(Sn, Sa, right=True)                       # normali con score <=

    cum = torch.zeros(B, G, len(norm) + 1, device=device)
    cum[:, :, 1:] = Dn[:, ordine].permute(1, 0, 2).cumsum(2)              # normali di ogni fold, dallo score più basso
    prendi = lambda i: cum.gather(2, i[:, None, :].expand(B, G, len(anom)))
    battute = (prendi(sotto) + prendi(fino_a)) / 2                        # (B, giri, anomale)
    battute_tot = (sotto + fino_a).double() / 2                           # contro tutte le normali

    diag = (battute * Da).sum(2, dtype=torch.float64)                     # anomale di f contro normali di f
    colonna = battute.sum(2, dtype=torch.float64)                         # tutte le anomale contro normali di f
    riga = battute_tot @ Da.double().T                                    # anomale di f contro tutte le normali
    totale = battute_tot.sum(1)
    nn, na = Dn.sum(1).double(), Da.sum(1).double()
    N, A = len(norm), len(anom)
    return ((totale[:, None] - riga - colonna + diag) / ((N - nn) * (A - na)), diag / (nn * na), totale / (N * A))


def tutte_le_coppie(E, M, y, fold, pesi, blocco, device):
    """score = w * E[e] + (1 - w) * M[m] per ogni coppia (e, m) e ogni peso w.
    Per ogni coppia e giro tiene il peso migliore sui fold di scelta e il suo AUROC di verifica"""
    # float64: con float32 due score uguali potrebbero risultare diversi per arrotondamento, o viceversa
    E, M = (torch.as_tensor(x, device=device, dtype=torch.float64) for x in (E, M))
    y, fold = torch.as_tensor(y, device=device), torch.as_tensor(fold, device=device)
    w = torch.as_tensor(pesi, device=device, dtype=torch.float64)
    nE, nM, nW, G = len(E), len(M), len(w), len(fold) * (int(fold.max()) + 1)
    out = {"scelta": np.zeros((nE, nM, G), np.float32), "verifica": np.zeros((nE, nM, G), np.float32),
           "i_peso": np.zeros((nE, nM, G), np.int8),
           "tutto": np.zeros((nE, nM), np.float64), "i_peso_tutto": np.zeros((nE, nM), np.int8)}
    passo = max(1, blocco // nW)                                          # configurazioni moco per volta
    t0 = time.time()
    for e in range(nE):
        for i in range(0, nM, passo):
            m = M[i:i + passo]
            S = w[None, :, None] * E[e][None, None] + (1 - w)[None, :, None] * m[:, None]      # (moco, pesi, serie)
            sc, ve, tu = auroc_giri(S.reshape(-1, S.shape[2]), y, fold, device)
            sc, ve, tu = sc.view(len(m), nW, G), ve.view(len(m), nW, G), tu.view(len(m), nW)
            sc_max, iw = sc.max(dim=1)
            tu_max, iw_tu = tu.max(dim=1)
            out["scelta"][e, i:i + passo] = sc_max.cpu().numpy()
            out["verifica"][e, i:i + passo] = ve.gather(1, iw[:, None]).squeeze(1).cpu().numpy()
            out["i_peso"][e, i:i + passo] = iw.cpu().numpy()
            out["tutto"][e, i:i + passo] = tu_max.cpu().numpy()
            out["i_peso_tutto"][e, i:i + passo] = iw_tu.cpu().numpy()
        t = time.time() - t0
        print(f"encoder {e + 1}/{nE} | {t:.0f} s, mancano circa {t / (e + 1) * (nE - e - 1):.0f} s", flush=True)
    return out


@handler()
def combina_punti(
    job_name: str = "test",
    blocco: int = 1050,                     # score per volta sulla GPU: abbassalo se la memoria non basta
):
    """legge l'artifact comb_ingresso_<job_name> (creato dal notebook) e salva comb_risultati_<job_name>"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    project = dh.get_project("floods")
    os.makedirs("/data", exist_ok=True)
    f_in = project.get_artifact(f"comb_ingresso_{job_name}").download(f"/data/comb_ingresso_{job_name}.npz", overwrite=True)
    with np.load(f_in) as npz:
        d = {k: npz[k] for k in npz.files}
    if not (np.isfinite(d["E"]).all() and np.isfinite(d["M"]).all()):
        raise Exception("score non finiti in ingresso")
    print(f"device {device} | {len(d['E'])} encoder x {len(d['M'])} moco x {len(d['pesi'])} pesi", flush=True)

    out = tutte_le_coppie(d["E"], d["M"], d["y"], d["fold"], d["pesi"], int(blocco), device)
    f_out = f"/data/comb_risultati_{job_name}.npz"
    np.savez_compressed(f_out, impronta=d["impronta"], **out)
    project.log_artifact(name=f"comb_risultati_{job_name}", kind="artifact", source=f_out)
    return f"TERMINATO -> comb_risultati_{job_name}"
