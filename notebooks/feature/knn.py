import io, os, json, shutil, zipfile
import numpy as np
import torch
from sklearn.covariance import ledoit_wolf_shrinkage
from sklearn.metrics import roc_auc_score
from digitalhub_runtime_python import handler
import digitalhub as dh


# =====================================================================================
# parti comuni ai due handler
# =====================================================================================

CANALI = {"encoder": 16, "encoder_fine": 16, "pre_proj": 128, "pre_proj_fine": 128, "pre_proj_ms": 128}
GRUPPI = ("fit", "thr", "normal", "anom")
MODALITA = {"OPT": "q", "SAR": "k"}                 # nome -> suffisso della chiave nel npz
BLOCCHI = {"OPT": 1, "SAR": 1, "OPT+SAR": 2}        # blocco -> numero di modalità
VALIDE = {"euc", "coseno", "lw", "coseno_mod", "lw_blocchi"}
SOLO_CONCAT = {"coseno_mod", "lw_blocchi"}          # distanze che hanno senso solo su OPT+SAR


def lista(s):
    return [x.strip() for x in str(s).split(",") if x.strip()]


def carica_embedding(project, versione, sorgenti):
    """emb[punto] = {"X": {gruppo: {"OPT": array, "SAR": array}}, "C", "g"} e IDS[gruppo]"""
    zp = project.get_artifact(f"anomaly_results_ocsvm_{versione}").download(f"/data/vec_{versione}.zip", overwrite=True)
    emb, IDS = {}, None
    with zipfile.ZipFile(zp) as z:
        for pt, cart in sorgenti.items():
            nome = f"{cart}/embeddings.npz"
            if nome not in z.namelist():
                raise Exception(f"{nome} non presente in anomaly_results_ocsvm_{versione}")
            if cart not in CANALI:
                raise Exception(f"{cart}: numero di canali non presente in CANALI")
            with np.load(io.BytesIO(z.read(nome))) as npz:
                X = {gr: {mod: npz[f"{gr}_{s}"].astype(np.float32) for mod, s in MODALITA.items()} for gr in GRUPPI}
                ids = {gr: npz[f"{gr}_ids"].astype(str) for gr in GRUPPI}

            C = CANALI[cart]
            D = X["fit"]["OPT"].shape[1]
            g = int(round(np.sqrt(D / C)))
            if C * g * g != D:
                raise Exception(f"{pt}: {D} dimensioni non sono {C} canali x griglia quadrata")
            if IDS is None:
                IDS = ids
            elif any(not np.array_equal(ids[gr], IDS[gr]) for gr in GRUPPI):
                raise Exception(f"{pt}: serie diverse dagli altri punti")
            emb[pt] = {"X": X, "C": C, "g": g}
            print(f"{pt} (da {cart}): {C} canali, griglia {g}x{g}, {D} dimensioni per modalità", flush=True)
    os.remove(zp)
    return emb, IDS


def riduci_griglia(X, C, g, G):
    """(N, C*g*g) -> (N, C*G*G): media su blocchi fb x fb (colonne ordinate canale -> riga -> colonna)"""
    if G == g:
        return X
    if g % G:
        raise Exception(f"griglia {g}x{g} non riducibile a {G}x{G}")
    fb = g // G
    return X.reshape(len(X), C, G, fb, G, fb).mean(axis=(3, 5)).reshape(len(X), -1)


def unisci(Xg, gr, blocco):
    """vettori di un gruppo per un blocco: una modalità, oppure [OPT | SAR] affiancate"""
    if blocco in MODALITA:
        return Xg[gr][blocco]
    return np.concatenate([Xg[gr]["OPT"], Xg[gr]["SAR"]], axis=1)


def dim_lw_ok(D, N, max_dim_lw, rapporto_min_lw):
    return D <= min(max_dim_lw, N / rapporto_min_lw)


def standardizza(F):
    """trasformazione (X - mu) / sd con mu e sd stimati su F"""
    mu, sd = F.mean(0), F.std(0) + 1e-8
    return lambda X: ((X - mu) / sd).astype(np.float32)


def prepara(F, dist, Dm):
    """trasformazione stimata su fit_knn, dopo la quale la distanza è euclidea: (trasformazione, info).
    Dm = dimensioni di una modalità (per coseno_mod e lw_blocchi)"""
    nrm = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    if dist == "coseno":
        return (lambda X: nrm(X).astype(np.float32)), {}
    if dist == "coseno_mod":
        return (lambda X: np.concatenate([nrm(X[:, :Dm]), nrm(X[:, Dm:])], axis=1).astype(np.float32)), {}
    if dist == "lw_blocchi":
        t_o, i_o = prepara(F[:, :Dm], "lw", Dm)
        t_s, i_s = prepara(F[:, Dm:], "lw", Dm)
        return ((lambda X: np.concatenate([t_o(X[:, :Dm]), t_s(X[:, Dm:])], axis=1)),
                {"shrinkage_OPT": i_o["shrinkage"], "shrinkage_SAR": i_s["shrinkage"]})

    std = standardizza(F)
    if dist == "euc":
        return std, {}
    if dist == "lw":
        Z = std(F)
        sub = Z[np.random.default_rng(0).choice(len(Z), min(len(Z), 5000), replace=False)].astype(np.float64)
        alpha = float(ledoit_wolf_shrinkage(sub))
        Z64 = Z.astype(np.float64)
        lam, V = np.linalg.eigh(Z64.T @ Z64 / len(Z))
        lam = (1 - alpha) * lam + alpha * lam.mean()            # autovalori schiacciati verso la media
        W = (V / np.sqrt(lam)).astype(np.float32)
        return (lambda X: std(X) @ W), {"shrinkage": alpha, "autovalore_min": float(lam.min()),
                                         "autovalore_max": float(lam.max())}
    raise Exception(f"distanza non valida: {dist}")


def knn_multi(T, F, ks, blocco, device):
    """per ogni k: media delle distanze dai k vicini in F (su GPU, a blocchi)"""
    kmax = max(ks)
    Fg = torch.as_tensor(F, dtype=torch.float32, device=device)
    nF = (Fg ** 2).sum(1)
    div = torch.arange(1, kmax + 1, device=device, dtype=torch.float32)
    out = {k: [] for k in ks}
    for i in range(0, len(T), blocco):
        t = torch.as_tensor(T[i:i + blocco], dtype=torch.float32, device=device)
        d = ((t ** 2).sum(1, keepdim=True) + nF[None] - 2 * t @ Fg.T).clamp_min(0)
        v = torch.topk(d, kmax, dim=1, largest=False).values.sqrt()
        m = (torch.cumsum(v, 1) / div).cpu().numpy()
        for k in ks:
            out[k].append(m[:, k - 1])
    del Fg, nF
    if device == "cuda":
        torch.cuda.empty_cache()
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}


def knn_indici(T, F, k, blocco, device):
    """indici dei k vicini in F di ogni riga di T, (N, k)"""
    Fg = torch.as_tensor(F, dtype=torch.float32, device=device)
    nF = (Fg ** 2).sum(1)
    out = []
    for i in range(0, len(T), blocco):
        t = torch.as_tensor(T[i:i + blocco], dtype=torch.float32, device=device)
        d = (t ** 2).sum(1, keepdim=True) + nF[None] - 2 * t @ Fg.T
        out.append(torch.topk(d, k, dim=1, largest=False).indices.cpu().numpy())
    del Fg, nF
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out)


def contributi(T, F, idx, blocco, device):
    """per ogni riga di T: differenza al quadrato da ciascuno dei suoi vicini, colonna per colonna,
    mediata sui vicini, (N, D). La somma sulle colonne è la distanza al quadrato media dai vicini"""
    Fg = torch.as_tensor(F, dtype=torch.float32, device=device)
    out = []
    for i in range(0, len(T), blocco):
        t = torch.as_tensor(T[i:i + blocco], dtype=torch.float32, device=device)
        v = Fg[torch.as_tensor(idx[i:i + blocco], device=device)]          # (b, k, D)
        out.append(((t[:, None, :] - v) ** 2).mean(1).cpu().numpy())
    del Fg
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out)


def pubblica(project, nome_artifact, out_root):
    shutil.make_archive(out_root, "zip", out_root)
    project.log_artifact(name=nome_artifact, source=f"{out_root}.zip", kind="artifact")
    shutil.rmtree(out_root, ignore_errors=True)
    os.remove(f"{out_root}.zip")


# =====================================================================================
# handler 1: score kNN per punto, griglia, blocco, distanza e k
# =====================================================================================

@handler()
def knn_punteggi(
    job_name: str = "test",
    versione: str = "",
    sorgenti: str = "encoder=encoder_fine,pre_proj=pre_proj",   # nome del punto = cartella nello zip
    multigriglia: str = "encoder,pre_proj",                     # punti su cui provare anche le griglie più grossolane
    griglie: str = "16,8,4",                                    # griglie candidate (se più grossolane di quella del training)
    griglia_min: int = 4,                                       # nessun punto scende sotto questa griglia
    distanze: str = "euc,coseno,lw",                            # su OPT, SAR e OPT+SAR
    distanze_concat: str = "coseno_mod,lw_blocchi",             # solo su OPT+SAR
    ks: str = "1,2,5,10,20",
    max_dim_lw: int = 4096,                                     # limite di calcolo della lw
    rapporto_min_lw: float = 5.0,                               # almeno rapporto_min_lw serie di fit per dimensione
    blocco: int = 2000,                                         # serie per blocco nel calcolo delle distanze su GPU
):
    SORGENTI = dict(x.split("=") for x in lista(sorgenti))
    MULTIGRIGLIA = set(lista(multigriglia))
    GRIGLIE = [int(x) for x in lista(griglie)]
    DISTANZE, DISTANZE_CONCAT = lista(distanze), lista(distanze_concat)
    KS = sorted(int(x) for x in lista(ks))
    max_dim_lw, rapporto_min_lw, blocco, griglia_min = int(max_dim_lw), float(rapporto_min_lw), int(blocco), int(griglia_min)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if set(DISTANZE + DISTANZE_CONCAT) - VALIDE:
        raise Exception(f"distanze non valide: {set(DISTANZE + DISTANZE_CONCAT) - VALIDE}")
    print(f"device {device} | versione {versione} | sorgenti {SORGENTI} | griglie {GRIGLIE} su {sorted(MULTIGRIGLIA)} "
          f"(minima {griglia_min}x{griglia_min}) | distanze {DISTANZE} + {DISTANZE_CONCAT} (solo OPT+SAR) | k {KS}",
          flush=True)

    project = dh.get_project("floods")
    emb, IDS = carica_embedding(project, versione, SORGENTI)
    N_fit = len(IDS["fit"])
    y = np.r_[np.zeros(len(IDS["normal"])), np.ones(len(IDS["anom"]))]
    print(f"fit_knn {N_fit} | thr {len(IDS['thr'])} | test {len(y)} ({len(IDS['normal'])} normali, "
          f"{len(IDS['anom'])} anomale)", flush=True)

    # ---------- piano: quali componenti calcolare ----------
    def griglie_da_provare(pt, g):
        """griglia del training + quelle più grossolane in GRIGLIE che dividono g, mai sotto griglia_min"""
        if pt not in MULTIGRIGLIA:
            return [g]
        return sorted({g} | {G for G in GRIGLIE if griglia_min <= G < g and g % G == 0}, reverse=True)

    def piano(pt, C, g):
        out = []
        gr_prova = griglie_da_provare(pt, g)
        for nome_b, n_mod in BLOCCHI.items():
            for dist in DISTANZE + (DISTANZE_CONCAT if nome_b == "OPT+SAR" else []):
                if dist not in ("lw", "lw_blocchi"):
                    out += [(pt, G, nome_b, dist) for G in gr_prova]
                    continue
                n_sb = 1 if dist == "lw_blocchi" else n_mod        # lw_blocchi sbianca una modalità alla volta
                ok = [G for G in gr_prova if dim_lw_ok(n_sb * C * G * G, N_fit, max_dim_lw, rapporto_min_lw)]
                saltate = [G for G in gr_prova if G not in ok]
                if saltate:
                    print(f"{pt} {nome_b} {dist}: saltata a {', '.join(f'{G}x{G}' for G in saltate)} "
                          f"(troppe dimensioni)", flush=True)
                out += [(pt, G, nome_b, dist) for G in ok]
        return out

    # ---------- score ----------
    risultati, componenti = {}, []
    for pt, e in emb.items():
        C, g = e["C"], e["g"]
        comp = piano(pt, C, g)
        for G in sorted({c[1] for c in comp}, reverse=True):
            Xg = {gr: {mod: riduci_griglia(e["X"][gr][mod], C, g, G) for mod in MODALITA} for gr in GRUPPI}
            Dm = C * G * G
            for nome_b in BLOCCHI:
                dist_b = [c[3] for c in comp if c[1] == G and c[2] == nome_b]
                if not dist_b:
                    continue
                F, Th = unisci(Xg, "fit", nome_b), unisci(Xg, "thr", nome_b)
                T = np.concatenate([unisci(Xg, "normal", nome_b), unisci(Xg, "anom", nome_b)])   # normali, poi anomale

                for dist in dist_b:
                    tr, inf = prepara(F, dist, Dm)
                    Ft = tr(F)
                    s_thr, s_test = knn_multi(tr(Th), Ft, KS, blocco, device), knn_multi(tr(T), Ft, KS, blocco, device)
                    chiave = f"{pt}__g{G}__{nome_b}__{dist}"
                    for k in KS:
                        risultati[f"{chiave}__k{k}__thr"] = s_thr[k]
                        risultati[f"{chiave}__k{k}__test"] = s_test[k]
                    auc = float(roc_auc_score(y, s_test[KS[0]]))
                    componenti.append({"punto": pt, "griglia": G, "blocco": nome_b, "distanza": dist,
                                       "D": int(F.shape[1]), "N/D": N_fit / F.shape[1], **inf,
                                       f"AUROC k{KS[0]}": auc})
                    print(f"{pt} {G}x{G} {nome_b} {dist}: D {F.shape[1]} | AUROC k{KS[0]} {auc:.3f}"
                          + (f" | shrinkage {inf['shrinkage']:.3f}" if "shrinkage" in inf else ""), flush=True)
                    del Ft
                del F, Th, T
            del Xg
    print(f"totale {len(componenti)} componenti", flush=True)

    # ---------- salvataggio ----------
    out_root = f"/data/knn_punteggi_{job_name}"
    shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(out_root)
    np.savez_compressed(f"{out_root}/scores.npz", **{f"{gr}_ids": IDS[gr] for gr in GRUPPI}, **risultati)
    with open(f"{out_root}/componenti.json", "w") as f:
        json.dump(componenti, f, indent=2)
    with open(f"{out_root}/parametri.json", "w") as f:
        json.dump({"versione": versione, "sorgenti": SORGENTI, "multigriglia": sorted(MULTIGRIGLIA),
                   "griglie": GRIGLIE, "griglia_min": griglia_min, "distanze": DISTANZE,
                   "distanze_concat": DISTANZE_CONCAT, "ks": KS, "max_dim_lw": max_dim_lw,
                   "rapporto_min_lw": rapporto_min_lw, "n_fit_knn": N_fit, "device": device}, f, indent=2)
    pubblica(project, f"knn_punteggi_{job_name}", out_root)
    return f"TERMINATO -> knn_punteggi_{job_name} ({len(componenti)} componenti x {len(KS)} k)"


# =====================================================================================
# handler 2: da dove viene la distanza kNN (modalità, celle della griglia, canali)
# =====================================================================================

@handler()
def quota_modalita(
    job_name: str = "test",
    versione: str = "",
    sorgenti: str = "encoder=encoder_fine,pre_proj=pre_proj",
    punti_griglie: str = "encoder:8,encoder:4,pre_proj:4",      # punto:griglia da analizzare
    blocchi: str = "OPT,SAR,OPT+SAR",
    distanze: str = "euc,coseno,lw,coseno_mod,lw_blocchi",      # coseno_mod e lw_blocchi solo su OPT+SAR
    k: int = 1,                                                 # vicini su cui mediare i contributi
    max_dim_lw: int = 4096,
    rapporto_min_lw: float = 5.0,
    blocco: int = 500,                                          # serie per blocco su GPU (k x D valori per serie)
):
    """Per ogni componente e ogni serie di test: i k vicini in fit_knn (nello spazio della distanza) e la
    scomposizione della distanza al quadrato media dai vicini per modalità, cella della griglia e canale.
    - modalità: esatta per tutte le distanze tranne lw su OPT+SAR (lo sbiancamento mescola OPT e SAR)
    - celle e canali: esatti per euc, coseno, coseno_mod (trasformazioni colonna per colonna o riga per riga);
      per lw e lw_blocchi calcolati nello spazio standardizzato (approssimazione: ignorano le correlazioni)
    I vicini sono sempre quelli della distanza vera."""
    SORGENTI = dict(x.split("=") for x in lista(sorgenti))
    PG = [(x.split(":")[0], int(x.split(":")[1])) for x in lista(punti_griglie)]
    BL, DIST = lista(blocchi), lista(distanze)
    k, max_dim_lw, rapporto_min_lw, blocco = int(k), int(max_dim_lw), float(rapporto_min_lw), int(blocco)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if set(DIST) - VALIDE:
        raise Exception(f"distanze non valide: {set(DIST) - VALIDE}")
    if set(BL) - set(BLOCCHI):
        raise Exception(f"blocchi non validi: {set(BL) - set(BLOCCHI)}")
    print(f"device {device} | versione {versione} | punti {PG} | blocchi {BL} | distanze {DIST} | k {k}", flush=True)

    project = dh.get_project("floods")
    emb, IDS = carica_embedding(project, versione, SORGENTI)
    N_fit = len(IDS["fit"])

    risultati, componenti = {}, []
    for pt, G in PG:
        if pt not in emb:
            raise Exception(f"{pt} non presente in sorgenti")
        e = emb[pt]
        C, g = e["C"], e["g"]
        Xg = {gr: {mod: riduci_griglia(e["X"][gr][mod], C, g, G) for mod in MODALITA} for gr in GRUPPI}
        Dm = C * G * G

        for nome_b in BL:
            n_mod = BLOCCHI[nome_b]
            F = unisci(Xg, "fit", nome_b)
            T = np.concatenate([unisci(Xg, "normal", nome_b), unisci(Xg, "anom", nome_b)])   # normali, poi anomale

            for dist in DIST:
                if dist in SOLO_CONCAT and nome_b != "OPT+SAR":
                    continue
                n_sb = 1 if dist == "lw_blocchi" else n_mod
                if dist in ("lw", "lw_blocchi") and not dim_lw_ok(n_sb * C * G * G, N_fit, max_dim_lw, rapporto_min_lw):
                    print(f"{pt} {G}x{G} {nome_b} {dist}: saltata (troppe dimensioni)", flush=True)
                    continue

                # vicini nello spazio della distanza vera
                tr, _ = prepara(F, dist, Dm)
                Ft, Tt = tr(F), tr(T)
                idx = knn_indici(Tt, Ft, k, blocco, device)

                # spazio in cui scomporre per celle e canali: quello vero se conserva le colonne
                colonne_esatte = dist in ("euc", "coseno", "coseno_mod")
                if colonne_esatte:
                    Fc, Tc = Ft, Tt
                else:
                    std = standardizza(F)
                    Fc, Tc = std(F), std(T)
                cc = contributi(Tc, Fc, idx, blocco, device).reshape(len(T), n_mod, C, G, G)

                # modalità: dallo spazio vero quando le colonne di OPT e SAR restano separate
                mod_esatta = nome_b != "OPT+SAR" or dist != "lw"
                if colonne_esatte or not mod_esatta:
                    cmod = cc.sum(axis=(2, 3, 4))
                else:                                           # lw su un blocco singolo, lw_blocchi
                    cmod = contributi(Tt, Ft, idx, blocco, device).reshape(len(T), n_mod, -1).sum(2)

                # controllo: nello spazio vero la somma dei contributi è la distanza al quadrato media dai vicini
                if mod_esatta:
                    d2 = np.concatenate([((Tt[i:i + blocco, None, :] - Ft[idx[i:i + blocco]]) ** 2).sum(2).mean(1)
                                         for i in range(0, len(T), blocco)])
                    err = float(np.abs(cmod.sum(1) - d2).max() / (d2.max() + 1e-12))
                    if err > 1e-3:
                        raise Exception(f"{pt} {G}x{G} {nome_b} {dist}: scomposizione non torna (errore {err:.2e})")

                chiave = f"{pt}__g{G}__{nome_b}__{dist}"
                risultati[f"{chiave}__modalita"] = cmod.astype(np.float32)                    # (N, n_mod)
                risultati[f"{chiave}__celle"] = cc.sum(2).astype(np.float32)                  # (N, n_mod, G, G)
                risultati[f"{chiave}__canali"] = cc.sum(axis=(3, 4)).astype(np.float32)       # (N, n_mod, C)
                info = {"punto": pt, "griglia": G, "blocco": nome_b, "distanza": dist, "k": k,
                        "modalita_esatta": bool(mod_esatta), "celle_esatte": bool(colonne_esatte)}
                componenti.append(info)
                q = cmod[:, -1] / cmod.sum(1) if n_mod == 2 else None
                print(f"{pt} {G}x{G} {nome_b} {dist}: fatto" + (f" | quota SAR media {q.mean():.2f}" if q is not None else "")
                      + ("" if mod_esatta else " | modalità approssimata") + ("" if colonne_esatte else " | celle approssimate"),
                      flush=True)
                del Ft, Tt, Fc, Tc, cc, cmod
            del F, T
        del Xg
    print(f"totale {len(componenti)} componenti", flush=True)

    out_root = f"/data/quota_modalita_{job_name}"
    shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(out_root)
    np.savez_compressed(f"{out_root}/contributi.npz", normal_ids=IDS["normal"], anom_ids=IDS["anom"], **risultati)
    with open(f"{out_root}/componenti.json", "w") as f:
        json.dump(componenti, f, indent=2)
    with open(f"{out_root}/parametri.json", "w") as f:
        json.dump({"versione": versione, "sorgenti": SORGENTI, "punti_griglie": PG, "blocchi": BL, "distanze": DIST,
                   "k": k, "max_dim_lw": max_dim_lw, "rapporto_min_lw": rapporto_min_lw, "n_fit_knn": N_fit,
                   "device": device}, f, indent=2)
    pubblica(project, f"quota_modalita_{job_name}", out_root)
    return f"TERMINATO -> quota_modalita_{job_name} ({len(componenti)} componenti)"