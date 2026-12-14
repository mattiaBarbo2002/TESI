"""Split train/val condiviso tra i training (autoencoder, MoCo).

Il codice dei tre modi è copiato identico dal blocco dello split di train_val_moco_2D:
con gli stessi ID in ingresso (ordinati) e gli stessi parametri dà le stesse liste.
"""
import random

import numpy as np
import pandas as pd


def dividi(train_data_IDS, split_mode, project_work=None, blocco_deg=2.0, buffer_km=10.0):
    """train_data_IDS: ID ordinati delle serie complete SAR e OPT | ritorna train_ids, test_ids"""
    blocco_deg, buffer_km = float(blocco_deg), float(buffer_km)
    if not len(train_data_IDS) > 0:
        raise Exception("dividi: nessuna serie da dividere")

    # split 80/20: "random" = serie a caso, "eventi" = eventi interi, "spaziale" = celle di blocco_deg gradi + buffer
    if split_mode not in ("random", "eventi", "spaziale"):
        raise Exception(f"split_mode deve essere 'random', 'eventi' o 'spaziale', non {split_mode}")
    if not list(train_data_IDS) == sorted(train_data_IDS):
        raise Exception("train_data_IDS deve essere ordinato, altrimenti lo split cambia")

    if split_mode == "random":
        random.seed(42)
        shuffled_ids = list(train_data_IDS).copy()
        random.shuffle(shuffled_ids)
        split_idx = int(len(shuffled_ids) * 0.8)
        train_ids = shuffled_ids[:split_idx]
        test_ids = shuffled_ids[split_idx:]

    elif split_mode == "spaziale":
        if project_work is None:
            raise Exception("lo split spaziale richiede project_work per scaricare i metadati")
        p = project_work.get_artifact("metadati_normali_dataset").download("/data/metadati.csv", overwrite=True)
        meta = pd.read_csv(p)
        lat = meta.Lat_Centro_SAR.fillna(meta.Lat_Centro_OPT)          # 50 serie senza coordinate SAR
        lon = meta.Lon_Centro_SAR.fillna(meta.Lon_Centro_OPT)
        coord = dict(zip(meta.Nome_Serie, zip(lat, lon)))
        mancanti = [i for i in train_data_IDS if i not in coord or np.isnan(coord[i][0])]
        if mancanti:
            raise Exception(f"{len(mancanti)} serie senza coordinate, es. {mancanti[:3]}")

        def regione(la, lo):                                          # macro-regioni per la stratificazione
            if lo < -30: return "Americhe"
            if la > 35 and lo < 45: return "Europa"
            if lo < 60 and la <= 35: return "Africa/MO"
            if lo >= 110 and la < -10: return "Oceania"
            return "Asia"

        cella = {i: (int(coord[i][0] // blocco_deg), int(coord[i][1] // blocco_deg)) for i in train_data_IDS}
        serie_cella = {}
        for i in train_data_IDS:
            serie_cella.setdefault(cella[i], []).append(i)
        reg_cella = {c: regione(np.mean([coord[i][0] for i in s]), np.mean([coord[i][1] for i in s]))
                     for c, s in serie_cella.items()}

        # per ogni regione: celle in ordine casuale, in validazione finché c'è spazio nel 20% della regione
        rng = random.Random(42)
        celle_val = set()
        for r in sorted(set(reg_cella.values())):
            celle_r = sorted(c for c in serie_cella if reg_cella[c] == r)
            rng.shuffle(celle_r)
            obiettivo, n_val = 0.2 * sum(len(serie_cella[c]) for c in celle_r), 0
            for c in celle_r:
                if n_val + len(serie_cella[c]) <= obiettivo:
                    celle_val.add(c)
                    n_val += len(serie_cella[c])

        test_ids = [i for i in train_data_IDS if cella[i] in celle_val]
        train_ids = [i for i in train_data_IDS if cella[i] not in celle_val]

        # fascia di rispetto: tolte dal train le serie troppo vicine a una di validazione
        if buffer_km > 0:
            from sklearn.neighbors import BallTree
            albero = BallTree(np.radians([coord[i] for i in test_ids]), metric="haversine")
            d, _ = albero.query(np.radians([coord[i] for i in train_ids]), k=1)
            vicine = d[:, 0] * 6371 < buffer_km
            train_ids = [i for i, v in zip(train_ids, vicine) if not v]
            print(f"buffer {buffer_km} km: tolte dal train {int(vicine.sum())} serie", flush=True)

        if set(cella[i] for i in train_ids) & celle_val:
            raise Exception("una cella è sia in train sia in validazione")
        print(f"celle: {len(serie_cella) - len(celle_val)} train, {len(celle_val)} val | "
              f"quota serie in val {len(test_ids) / len(train_data_IDS):.1%}", flush=True)

    else:
        evento = {i: i.split("_")[0] for i in train_data_IDS}           # l'evento è il prefisso prima di "_"
        n_per_evento = {}
        for i in train_data_IDS:
            n_per_evento[evento[i]] = n_per_evento.get(evento[i], 0) + 1
        eventi = sorted(n_per_evento)
        random.Random(42).shuffle(eventi)

        # aggiunge eventi alla validazione finché non supera il 20% delle serie;
        # un evento che farebbe sforare resta in train e si prova il successivo
        obiettivo = 0.2 * len(train_data_IDS)
        eventi_val, n_val = set(), 0
        for ev in eventi:
            if n_val + n_per_evento[ev] <= obiettivo:
                eventi_val.add(ev)
                n_val += n_per_evento[ev]
        train_ids = [i for i in train_data_IDS if evento[i] not in eventi_val]
        test_ids = [i for i in train_data_IDS if evento[i] in eventi_val]

        if not len(eventi_val) > 0:
            raise Exception("nessun evento in validazione: un singolo evento supera il 20% delle serie?")
        if set(evento[i] for i in train_ids) & eventi_val:
            raise Exception("un evento è sia in train sia in validazione")
        print(f"eventi: {len(n_per_evento) - len(eventi_val)} train, {len(eventi_val)} val "
              f"| quota serie in val {len(test_ids) / len(train_data_IDS):.1%}", flush=True)

    if set(train_ids) & set(test_ids):
        raise Exception("serie in comune tra train e val")
    print(f"split {split_mode}: {len(train_ids)} train, {len(test_ids)} val", flush=True)
    return train_ids, test_ids
