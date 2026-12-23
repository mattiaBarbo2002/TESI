import os
import zipfile
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import digitalhub as dh
import numpy as np
import matplotlib
import time
import zipfile
import json
import random

from glob import glob
from tqdm import tqdm
from torch.utils.data import DataLoader
from digitalhub_runtime_python import handler

from floodlib.loader import Singlemodal_Loader

from floodlib.multimodal_3Dconv_attention import Singlemodal_CAE
from floodlib.multimodal_3Dconv_attention import Singlemodal_CAE_2d
from floodlib.multimodal_3Dconv_attention import Singlemodal_CAE_2d_ltae
from floodlib.multimodal_3Dconv_attention import Singlemodal_CAE_attn
from floodlib.split_dati import dividi


matplotlib.use("Agg")  


# notebook -> autoencoder_1D

@handler()
def train_autoencoder_1D(
    job_name: str = "check_sar_v1",
    dataset: str = "Test",
    sensor: str = "SAR",
    resume: bool = True,
    time_debug: bool = False,

    epochs: int = 1, 
    batch_size: int = 1, 
    lr: float = 1e-4, 
    weight_decay: float = 1e-4,
    patch_size: int = 256,
    n_images: int = 4,
    n_channels: int = 2,
    latent_space_vector_dim: int = 512,
    workers: int = 0,
    patience: int = 20,
    min_delta: float = 1e-4    
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device, flush=True)
 
    n_gpus = torch.cuda.device_count()
    print(f"GPU: {n_gpus}", "\n", flush=True)
 
    torch.backends.cudnn.benchmark = True
 
    # progetti digital hub
    project_work = dh.get_project("floods")
    project_data = dh.get_project("datasets")
 
    zip_map = {}
    zip_map = {}
    train_data_IDS = []
   
    # download dataset
    print(f"Download: {dataset}", flush=True)
    dataset_path = project_data.get_artifact(f"Floods_{dataset}_crop_norm").download("/data/dataset_floods")
    print("OK -> Download terminato\n")

    try:
        os.makedirs(f"/data/cache_{sensor}", exist_ok=True)
        part_files = sorted(glob(os.path.join(dataset_path, sensor, "part*.zip")))
        if part_files:
            for part_path in part_files:
                with zipfile.ZipFile(part_path, 'r') as z:
                    z.extractall(f"/data/cache_{sensor}")
            train_data_IDS = [f[:-4] for f in os.listdir(f"/data/cache_{sensor}") if f.endswith('.npy')]
            print(f"OK -> caricate {len(train_data_IDS)} serie {sensor}", flush=True)
    except Exception as e:
        print(f"EXC -> caricamento serie {sensor}: {e}", flush=True)     


    # TRAINING AUTOENCODER

    print(f"--- Training {sensor} ---", "\n", flush=True)
    model = Singlemodal_CAE(input_dim=n_channels, output_dim=latent_space_vector_dim, n_images=n_images).to(device)

    if n_gpus > 1:
        model = nn.DataParallel(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss().to(device)
    scaler = torch.cuda.amp.GradScaler()
    best_loss = float('inf')

    results = {'lr': [], 'train_loss': []}

    # resume = True, carica pesi e metriche vecchio train
    if resume:
        try:
            w_path = project_work.get_artifact(f"autoencoder_1D_{sensor}_weights_{job_name}").download("/data")
            state_dict = torch.load(w_path, map_location=device)
            (model.module if n_gpus > 1 else model).load_state_dict(state_dict)
            print(f"OK -> pesi {sensor} caricati: {job_name}", flush=True)
        except Exception as e:
            print(f"EXC -> nessun peso {sensor} trovato: inizializzazione casuale: {e}", flush=True)

        try:
            m_path = project_work.get_artifact(f"autoencoder_1D_{sensor}_metrics_{job_name}").download("/data")
            prev_df = pd.read_csv(m_path)
            best_loss = prev_df['train_loss'].min()
            results = {'lr': prev_df['lr'].tolist(), 'train_loss': prev_df['train_loss'].tolist()}
            print(f"OK -> metriche {sensor} caricate: best_loss={best_loss}", flush=True)
        except Exception as e:
            print(f"EXC -> nessuna metrica {sensor} trovata: {e}", flush=True)

        print("\n")    

    try:
        dataset = Singlemodal_Loader(
            listIDs=train_data_IDS, root=dataset_path, zip_map=zip_map,
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        for zip_path in set(zip_map.values()):
            if os.path.exists(zip_path):
                os.remove(zip_path)
        print(f"OK -> Zip {sensor} eliminati\n", flush=True)
    except Exception as e:
        print(f"EXC -> Loader {sensor}:", {e}, "\n", flush=True)

    # check per mse loss
    # calcolo della mse se l'autoencoder producesse sempre la media -> mean_mse_loss
    # train loss buona se inferiose alla mean_mse_loss
    try:
        sample_ids = train_data_IDS[:100]
        mean_values = None
        n = 0

        for ID in sample_ids:
            im = np.load(os.path.join(dataset.cache_dir, f"{ID}.npy"))
            if mean_values is None:
                mean_values = np.zeros_like(im, dtype=np.float64)
            mean_values += im
            n += 1
        mean_image = (mean_values / n).astype(np.float32)

        total_squared_error = 0.0
        total_values = 0
        for ID in sample_ids:
            im = np.load(os.path.join(dataset.cache_dir, f"{ID}.npy"))
            total_squared_error += np.sum((im - mean_image) ** 2)
            total_values += im.size

        mean_mse_loss = total_squared_error/total_values     

        print(f"mean mse loss {sensor}: {mean_mse_loss:.6f}", "\n", flush=True)
    except Exception as e:
        print(f"EXC -> mean mse loss {sensor}: {e}", "\n", flush=True)    

    try:
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True)
    except Exception as e:
        print(f"EXC -> DataLoader {sensor} {e}", flush=True)

    epochs_no_improve = 0

    # libreria time utilizzata per debug, tempo training
    try:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss, total_num, train_bar = 0.0, 0, tqdm(dataloader, mininterval=5.0)

            if time_debug:
                t_prev = time.time()

            for im in train_bar:
                if time_debug:
                    torch.cuda.synchronize()
                    t_data = time.time()

                im = im.to(non_blocking=True, device=device)

                if time_debug:
                    torch.cuda.synchronize()
                    t_transfer = time.time()

                with torch.cuda.amp.autocast():
                    output = model(im)
                    loss = loss_fn(output, im)

                if time_debug:
                    torch.cuda.synchronize()
                    t_forward = time.time()

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                if time_debug:
                    torch.cuda.synchronize()
                    t_backward = time.time()
                    print(f"dati: {t_data-t_prev:.3f}s | transfer: {t_transfer-t_data:.3f}s | "
                        f"forward: {t_forward-t_transfer:.3f}s | backward: {t_backward-t_forward:.3f}s", flush=True)
                    t_prev = time.time()

                total_num += dataloader.batch_size
                total_loss += loss.item() * dataloader.batch_size
                train_bar.set_description(f'{sensor} Epoch: [{epoch}/{epochs}], Loss: {loss.item():.4f}')

            epoch_loss = total_loss / total_num
            results['lr'].append(optimizer.param_groups[0]['lr'])
            results['train_loss'].append(epoch_loss)

            pd.DataFrame(results).to_csv(f'autoencoder_1D_{sensor}_log_{job_name}.csv', index_label='epoch')

            # refresh token e progetto 
            try:
                dh.refresh_token()
                print("OK -> refresh token", flush=True)
            except Exception as e:
                print(f"EXC -> refresh token: {e}", flush=True)

            try:
                project_work = dh.get_project("floods")
                print("OK -> get project\n", flush=True)
            except Exception as e:
                print(f"EXC -> get project: {e}", "\n", flush=True)

            # salvataggio metriche
            try:    
                project_work.log_artifact(name=f"autoencoder_1D_{sensor}_metrics_{job_name}", source=f'autoencoder_1D_{sensor}_log_{job_name}.csv', kind='artifact')
                print(f"OK -> metriche {sensor} salvate", flush=True)
            except Exception as e:
                print(f"EXC -> salvataggio metriche {sensor}: {e}", flush=True)                

            if epoch_loss < best_loss - min_delta:
                state_dict = model.module.state_dict() if n_gpus > 1 else model.state_dict()
                torch.save(state_dict, f'autoencoder_1D_{sensor}_model_best_{job_name}.pth')
                best_loss = epoch_loss
                epochs_no_improve = 0
                print(f"best loss epoch {epoch} (new): {best_loss}", flush=True)

                # salvataggio pesi
                try:
                    project_work.log_artifact(name=f"autoencoder_1D_{sensor}_weights_{job_name}", source=f'autoencoder_1D_{sensor}_model_best_{job_name}.pth', kind='artifact')
                    print(f"OK -> pesi {sensor} salvati\n", flush=True)
                except Exception as e:
                    print(f"EXC -> salvataggio pesi {sensor}: {e}", "\n", flush=True)

            else:
                epochs_no_improve += 1
                print(f"loss epoch {epoch}: {epoch_loss}", flush=True)
                print(f"best loss epoch {epoch} (old): {best_loss}", "\n", flush=True)

                if epochs_no_improve >= patience:
                    print(f"Early Stopping epoch {epoch} -> best loss: {best_loss}", "\n", flush=True)
                    break

    except Exception as e:
        print(f"EXC -> training {sensor}: {e}", "\n", flush=True)

    print(f"OK -> Terminato training {sensor}, LOSS (MSE): {best_loss}", "\n", flush=True)     
  
    return "TERMINATO -> training autoencoder 1D"


# notebook -> autoencoder_2D

@handler()
def train_autoencoder_2D(
    job_name: str = "nome_job",
    dataset: str = "Test",
    sensor: str = "SAR",
    ltae: bool = False,
    resume: bool = True,
    time_debug: bool = False,

    epochs: int = 1,
    batch_size: int = 1,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patch_size: int = 256,
    n_images: int = 4,
    n_channels: int = 2,
    num_channels_latent_space: int = 16,
    workers: int = 0,
    patience: int = 20,
    min_delta: float = 1e-4,
    
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device, flush=True)
 
    n_gpus = torch.cuda.device_count()
    print(f"GPU: {n_gpus}", "\n", flush=True)
 
    torch.backends.cudnn.benchmark = True
 
    # progetti digital hub
    project_work = dh.get_project("floods")
    project_data = dh.get_project("datasets")
 
    zip_map = {}
    zip_map = {}
    train_data_IDS = []
   
    # download dataset
    print(f"Download: {dataset}", flush=True)
    dataset_path = project_data.get_artifact(f"Floods_{dataset}_crop_norm").download("/data/dataset_floods")
    print("OK -> Download terminato\n")

    try:
        os.makedirs(f"/data/cache_{sensor}", exist_ok=True)
        part_files = sorted(glob(os.path.join(dataset_path, sensor, "part*.zip")))
        if part_files:
            for part_path in part_files:
                with zipfile.ZipFile(part_path, 'r') as z:
                    z.extractall(f"/data/cache_{sensor}")
            train_data_IDS = [f[:-4] for f in os.listdir(f"/data/cache_{sensor}") if f.endswith('.npy')]
            print(f"OK -> caricate {len(train_data_IDS)} serie {sensor}", flush=True)
    except Exception as e:
        print(f"EXC -> caricamento serie {sensor}: {e}", flush=True)    
 
    
    # TRAINING AUTOENCODER
    
    print(f"--- Training {sensor} ---", "\n", flush=True)
    model = Singlemodal_CAE_2d(input_dim=n_channels, output_dim=num_channels_latent_space, n_images=n_images, n_head=8, d_k=8, ltae=ltae).to(device)
    
    if n_gpus > 1:
        model= nn.DataParallel(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss().to(device)
    scaler = torch.cuda.amp.GradScaler()
    best_loss = float('inf')

    results = {'lr': [], 'train_loss': []}

    # resume = True, carica pesi e metriche vecchio train
    if resume:
        try:
            w_path = project_work.get_artifact(f"autoencoder_2D_{sensor}_weights_{job_name}").download("/data")
            state_dict = torch.load(w_path, map_location=device)
            (model.module if n_gpus > 1 else model).load_state_dict(state_dict)
            print(f"OK -> pesi {sensor} caricati -> {job_name}", flush=True)
        except Exception as e:
            print(f"EXC -> nessun peso {sensor} trovato: inizializzazione casuale: {e}", flush=True)

        try:
            m_path = project_work.get_artifact(f"autoencoder_2D_{sensor}_metrics_{job_name}").download("/data")
            prev_df = pd.read_csv(m_path)
            best_loss = prev_df['train_loss'].min()
            results = {'lr': prev_df['lr'].tolist(), 'train_loss': prev_df['train_loss'].tolist()}
            print(f"OK -> metriche {sensor} caricate: best_loss={best_loss}", flush=True)
        except Exception as e:
            print(f"EXC -> nessuna metrica {sensor} trovata: {e}", flush=True)

        print("\n")    

    try:
        dataset = Singlemodal_Loader(
            listIDs=train_data_IDS, root=dataset_path, zip_map=zip_map,
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        for zip_path in set(zip_map.values()):
            if os.path.exists(zip_path):
                os.remove(zip_path)
        print(f"OK -> Zip {sensor} eliminati\n", flush=True)
    except Exception as e:
        print(f"EXC -> Loader {sensor}:", {e}, "\n", flush=True)

    # check per mse loss
    # calcolo della mse se l'autoencoder producesse sempre la media -> mean_mse_loss
    # train loss buona se inferiose alla mean_mse_loss
    try:
        sample_ids = train_data_IDS[:100]
        mean_values = None
        n = 0

        for ID in sample_ids:
            im = np.load(os.path.join(dataset.cache_dir, f"{ID}.npy"))
            if mean_values is None:
                mean_values = np.zeros_like(im, dtype=np.float64)
            mean_values += im
            n += 1
        mean_image = (mean_values / n).astype(np.float32)

        total_squared_error = 0.0
        total_values = 0
        for ID in sample_ids:
            im = np.load(os.path.join(dataset.cache_dir, f"{ID}.npy"))
            total_squared_error += np.sum((im - mean_image) ** 2)
            total_values += im.size

        mean_mse_loss = total_squared_error/total_values     

        print(f"mean mse loss {sensor}: {mean_mse_loss:.6f}", "\n", flush=True)
    except Exception as e:
        print(f"EXC -> mean mse loss {sensor}: {e}", "\n", flush=True)


    try:
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True)
    except Exception as e:
        print(f"EXC -> DataLoader {sensor} {e}", flush=True)

    epochs_no_improve = 0

    # libreria time utilizzata per debug, tempo training
    try:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss, total_num, train_bar = 0.0, 0, tqdm(dataloader, mininterval=5.0)

            if time_debug:
                t_prev = time.time()

            for im in train_bar:
                if time_debug:
                    torch.cuda.synchronize()
                    t_data = time.time()

                im = im.to(non_blocking=True, device=device)

                if time_debug:
                    torch.cuda.synchronize()
                    t_transfer = time.time()

                with torch.cuda.amp.autocast():
                    output = model(im)
                    loss = loss_fn(output, im)

                if time_debug:
                    torch.cuda.synchronize()
                    t_forward = time.time()

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                if time_debug:
                    torch.cuda.synchronize()
                    t_backward = time.time()
                    print(f"data: {t_data-t_prev:.3f}s | transfer: {t_transfer-t_data:.3f}s | "
                        f"forward: {t_forward-t_transfer:.3f}s | backward: {t_backward-t_forward:.3f}s", flush=True)
                    t_prev = time.time()

                total_num += dataloader.batch_size
                total_loss += loss.item() * dataloader.batch_size
                train_bar.set_description(f'{sensor} Epoch: [{epoch}/{epochs}], Loss: {loss.item():.4f}')

            epoch_loss = total_loss / total_num
            results['lr'].append(optimizer.param_groups[0]['lr'])
            results['train_loss'].append(epoch_loss)

            # loss migliorata -> salva metriche e pesi
            pd.DataFrame(results).to_csv(f'autoencoder_2D_{sensor}_log_{job_name}.csv', index_label='epoch')

            # evitare scadenza token auth 
            try:
                dh.refresh_token()
                print("OK -> refresh token", flush=True)
            except Exception as e:
                print(f"EXC -> refresh token: {e}", flush=True)

            try:
                project_work = dh.get_project("floods")
                print("OK -> get project\n", flush=True)
            except Exception as e:
                print(f"EXC -> get project: {e}", "\n", flush=True)

            try:    
                project_work.log_artifact(name=f"autoencoder_2D_{sensor}_metrics_{job_name}", source=f'autoencoder_2D_{sensor}_log_{job_name}.csv', kind='artifact')
                print(f"OK -> metriche {sensor} salvate", flush=True)
            except Exception as e:
                print(f"EXC -> salvataggio metriche {sensor}: {e}", flush=True)                

            if epoch_loss < best_loss - min_delta:
                state_dict = model.module.state_dict() if n_gpus > 1 else model.state_dict()
                torch.save(state_dict, f'autoencoder_2D_{sensor}_model_best_{job_name}.pth')
                best_loss = epoch_loss
                epochs_no_improve = 0
                print(f"best loss epoch {epoch} (new): {best_loss}", flush=True)

                try:
                    project_work.log_artifact(name=f"autoencoder_2D_{sensor}_weights_{job_name}", source=f'autoencoder_2D_{sensor}_model_best_{job_name}.pth', kind='artifact')
                    print(f"OK -> pesi {sensor} salvati\n", flush=True)
                except Exception as e:
                    print(f"EXC -> salvataggio pesi {sensor}: {e}", "\n", flush=True)

            else:
                epochs_no_improve += 1
                print(f"loss epoch {epoch}: {epoch_loss}", flush=True)
                print(f"best loss epoch {epoch} (old): {best_loss}", "\n", flush=True)

                if epochs_no_improve >= patience:
                    print(f"Early Stopping epoch {epoch} -> best loss: {best_loss}", "\n", flush=True)
                    break


    except Exception as e:
        print(f"EXC -> training {sensor}: {e}", "\n", flush=True)

    print(f"OK -> Terminato training {sensor}, LOSS (MSE): {best_loss}",  "\n", flush=True) 
 
    return "TERMINATO -> Training autoencoder 2D"





@handler()
def train_autoencoder_attn(
    job_name: str = "nome_job",
    dataset: str = "Test",
    sensor: str = "SAR",
    ltae: bool = False,
    spac_net: bool = False,
    resume: bool = True,
    time_debug: bool = False,

    epochs: int = 1,
    batch_size: int = 1,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patch_size: int = 256,
    n_images: int = 4,
    n_channels: int = 2,
    num_channels_latent_space: int = 16,
    workers: int = 0,
    patience: int = 20,
    min_delta: float = 1e-4,
    
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device, flush=True)
 
    n_gpus = torch.cuda.device_count()
    print(f"GPU: {n_gpus}", "\n", flush=True)
 
    torch.backends.cudnn.benchmark = True
 
    # progetti digital hub
    project_work = dh.get_project("floods")
    project_data = dh.get_project("datasets")
 
    zip_map = {}
    zip_map = {}
    train_data_IDS = []
   
    # download dataset
    print(f"Download: {dataset}", flush=True)
    dataset_path = project_data.get_artifact(f"Floods_{dataset}_crop_norm").download("/data/dataset_floods")
    print("OK -> Download terminato\n")

    try:
        os.makedirs(f"/data/cache_{sensor}", exist_ok=True)
        part_files = sorted(glob(os.path.join(dataset_path, sensor, "part*.zip")))
        if part_files:
            for part_path in part_files:
                with zipfile.ZipFile(part_path, 'r') as z:
                    z.extractall(f"/data/cache_{sensor}")
            train_data_IDS = [f[:-4] for f in os.listdir(f"/data/cache_{sensor}") if f.endswith('.npy')]
            print(f"OK -> caricate {len(train_data_IDS)} serie {sensor}", flush=True)
    except Exception as e:
        print(f"EXC -> caricamento serie {sensor}: {e}", flush=True)    
 
    
    # TRAINING AUTOENCODER
    
    print(f"--- Training {sensor} ---", "\n", flush=True)
    model = Singlemodal_CAE_attn(input_dim=n_channels, output_dim=num_channels_latent_space, n_images=n_images, n_head=8, d_k=8, ltae=ltae, spac_net=spac_net).to(device)
    
    if n_gpus > 1:
        model= nn.DataParallel(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss().to(device)
    scaler = torch.cuda.amp.GradScaler()
    best_loss = float('inf')

    results = {'lr': [], 'train_loss': []}

    # resume = True, carica pesi e metriche vecchio train
    if resume:
        try:
            w_path = project_work.get_artifact(f"autoencoder_attn_{sensor}_weights_{job_name}").download("/data")
            state_dict = torch.load(w_path, map_location=device)
            (model.module if n_gpus > 1 else model).load_state_dict(state_dict)
            print(f"OK -> pesi {sensor} caricati -> {job_name}", flush=True)
        except Exception as e:
            print(f"EXC -> nessun peso {sensor} trovato: inizializzazione casuale: {e}", flush=True)

        try:
            m_path = project_work.get_artifact(f"autoencoder_attn_{sensor}_metrics_{job_name}").download("/data")
            prev_df = pd.read_csv(m_path)
            best_loss = prev_df['train_loss'].min()
            results = {'lr': prev_df['lr'].tolist(), 'train_loss': prev_df['train_loss'].tolist()}
            print(f"OK -> metriche {sensor} caricate: best_loss={best_loss}", flush=True)
        except Exception as e:
            print(f"EXC -> nessuna metrica {sensor} trovata: {e}", flush=True)

        print("\n")    

    try:
        dataset = Singlemodal_Loader(
            listIDs=train_data_IDS, root=dataset_path, zip_map=zip_map,
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        for zip_path in set(zip_map.values()):
            if os.path.exists(zip_path):
                os.remove(zip_path)
        print(f"OK -> Zip {sensor} eliminati\n", flush=True)
    except Exception as e:
        print(f"EXC -> Loader {sensor}:", {e}, "\n", flush=True)

    # check per mse loss
    # calcolo della mse se l'autoencoder producesse sempre la media -> mean_mse_loss
    # train loss buona se inferiose alla mean_mse_loss
    try:
        sample_ids = train_data_IDS[:100]
        mean_values = None
        n = 0

        for ID in sample_ids:
            im = np.load(os.path.join(dataset.cache_dir, f"{ID}.npy"))
            if mean_values is None:
                mean_values = np.zeros_like(im, dtype=np.float64)
            mean_values += im
            n += 1
        mean_image = (mean_values / n).astype(np.float32)

        total_squared_error = 0.0
        total_values = 0
        for ID in sample_ids:
            im = np.load(os.path.join(dataset.cache_dir, f"{ID}.npy"))
            total_squared_error += np.sum((im - mean_image) ** 2)
            total_values += im.size

        mean_mse_loss = total_squared_error/total_values     

        print(f"mean mse loss {sensor}: {mean_mse_loss:.6f}", "\n", flush=True)
    except Exception as e:
        print(f"EXC -> mean mse loss {sensor}: {e}", "\n", flush=True)


    try:
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True)
        print(f"OK -> Dataloader")
    except Exception as e:
        print(f"EXC -> DataLoader {sensor} {e}", flush=True)

    epochs_no_improve = 0

    # libreria time utilizzata per debug, tempo training
    try:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss, total_num, train_bar = 0.0, 0, tqdm(dataloader, mininterval=5.0)

            if time_debug:
                t_prev = time.time()

            for im in train_bar:
                if time_debug:
                    torch.cuda.synchronize()
                    t_data = time.time()

                im = im.to(non_blocking=True, device=device)

                if time_debug:
                    torch.cuda.synchronize()
                    t_transfer = time.time()

                with torch.cuda.amp.autocast():
                    output = model(im)
                    loss = loss_fn(output, im)

                if time_debug:
                    torch.cuda.synchronize()
                    t_forward = time.time()

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                if time_debug:
                    torch.cuda.synchronize()
                    t_backward = time.time()
                    print(f"data: {t_data-t_prev:.3f}s | transfer: {t_transfer-t_data:.3f}s | "
                        f"forward: {t_forward-t_transfer:.3f}s | backward: {t_backward-t_forward:.3f}s", flush=True)
                    t_prev = time.time()

                total_num += dataloader.batch_size
                total_loss += loss.item() * dataloader.batch_size
                train_bar.set_description(f'{sensor} Epoch: [{epoch}/{epochs}], Loss: {loss.item():.4f}')

            epoch_loss = total_loss / total_num
            results['lr'].append(optimizer.param_groups[0]['lr'])
            results['train_loss'].append(epoch_loss)

            # loss migliorata -> salva metriche e pesi
            pd.DataFrame(results).to_csv(f'autoencoder_attn_{sensor}_log_{job_name}.csv', index_label='epoch')

            # evitare scadenza token auth 
            try:
                dh.refresh_token()
                print("OK -> refresh token", flush=True)
            except Exception as e:
                print(f"EXC -> refresh token: {e}", flush=True)

            try:
                project_work = dh.get_project("floods")
                print("OK -> get project\n", flush=True)
            except Exception as e:
                print(f"EXC -> get project: {e}", "\n", flush=True)

            try:    
                project_work.log_artifact(name=f"autoencoder_attn_{sensor}_metrics_{job_name}", source=f'autoencoder_attn_{sensor}_log_{job_name}.csv', kind='artifact')
                print(f"OK -> metriche {sensor} salvate", flush=True)
            except Exception as e:
                print(f"EXC -> salvataggio metriche {sensor}: {e}", flush=True)                

            if epoch_loss < best_loss - min_delta:
                state_dict = model.module.state_dict() if n_gpus > 1 else model.state_dict()
                torch.save(state_dict, f'autoencoder_attn_{sensor}_model_best_{job_name}.pth')
                best_loss = epoch_loss
                epochs_no_improve = 0
                print(f"best loss epoch {epoch} (new): {best_loss}", flush=True)

                try:
                    project_work.log_artifact(name=f"autoencoder_attn_{sensor}_weights_{job_name}", source=f'autoencoder_attn_{sensor}_model_best_{job_name}.pth', kind='artifact')
                    print(f"OK -> pesi {sensor} salvati\n", flush=True)
                except Exception as e:
                    print(f"EXC -> salvataggio pesi {sensor}: {e}", "\n", flush=True)

            else:
                epochs_no_improve += 1
                print(f"loss epoch {epoch}: {epoch_loss}", flush=True)
                print(f"best loss epoch {epoch} (old): {best_loss}", "\n", flush=True)

                if epochs_no_improve >= patience:
                    print(f"Early Stopping epoch {epoch} -> best loss: {best_loss}", "\n", flush=True)
                    break


    except Exception as e:
        print(f"EXC -> training {sensor}: {e}", "\n", flush=True)

    print(f"OK -> Terminato training {sensor}, LOSS (MSE): {best_loss}",  "\n", flush=True) 
 
    return "TERMINATO -> Training autoencoder 2D attn"



# import aggiuntivi in cima a main.py (gli altri sono quelli che hai già):
# from split_dati import dividi


@handler()
def train_val_autoencoder_2D(
    job_name: str = "nome_job",
    dataset: str = "Test",
    sensor: str = "SAR",
    ltae: bool = False,
    resume: bool = True,
    time_debug: bool = False,

    epochs: int = 1,
    batch_size: int = 1,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patch_size: int = 256,
    n_images: int = 4,
    n_channels: int = 2,
    num_channels_latent_space: int = 16,
    workers: int = 0,
    patience: int = 20,
    min_delta: float = 1e-4,

    split_mode: str = "random",     # SPLIT: "random", "eventi" o "spaziale", stesso codice e stessi seed di MoCo
    blocco_deg: float = 2.0,        # SPLIT: split spaziale, lato della cella in gradi
    buffer_km: float = 10.0,        # SPLIT: split spaziale, fascia di rispetto
    select_on: str = "val",         # VAL: "val" -> pesi migliori ed early stopping sulla val_loss, "train" -> come prima
    val_batch_size: int = 8,        # VAL: solo forward, può essere più grande di batch_size
    calib_bn: bool = True,          # BN: ricalcola le statistiche di BatchNorm prima di ogni validazione
    calib_n: int = 2000,            # BN: serie di train usate per la ricalibrazione
):
    if select_on not in ("val", "train"):                                          # VAL
        raise Exception(f"select_on deve essere 'val' o 'train', non {select_on}")
    calib_bn = str(calib_bn).lower() == "true"                                     # BN
    calib_n = int(calib_n)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device, flush=True)

    n_gpus = torch.cuda.device_count()
    print(f"GPU: {n_gpus}", "\n", flush=True)

    torch.backends.cudnn.benchmark = True

    # progetti digital hub
    project_work = dh.get_project("floods")
    project_data = dh.get_project("datasets")

    zip_map = {}
    zip_map = {}
    train_data_IDS = []

    # download dataset
    print(f"Download: {dataset}", flush=True)
    dataset_path = project_data.get_artifact(f"{dataset}").download("/data/dataset_floods")
    print("OK -> Download terminato\n")

    try:
        os.makedirs(f"/data/cache_{sensor}", exist_ok=True)
        part_files = sorted(glob(os.path.join(dataset_path, sensor, "part*.zip")))
        if part_files:
            for part_path in part_files:
                with zipfile.ZipFile(part_path, 'r') as z:
                    z.extractall(f"/data/cache_{sensor}")
            train_data_IDS = [f[:-4] for f in os.listdir(f"/data/cache_{sensor}") if f.endswith('.npy')]
            print(f"OK -> caricate {len(train_data_IDS)} serie {sensor}", flush=True)
    except Exception as e:
        print(f"EXC -> caricamento serie {sensor}: {e}", flush=True)

    # SPLIT: stesse serie di partenza di MoCo (complete SAR e OPT, ordinate), lette dai nomi negli zip
    # senza estrarre l'altro sensore -> con lo stesso split_mode le liste coincidono con quelle di MoCo
    def ids_negli_zip(sens):
        ids = set()
        for part_path in sorted(glob(os.path.join(dataset_path, sens, "part*.zip"))):
            with zipfile.ZipFile(part_path, 'r') as z:
                ids.update(n[:-4] for n in z.namelist() if n.endswith('.npy'))
        return ids
    complete_IDS = sorted(ids_negli_zip("SAR") & ids_negli_zip("OPT"))
    print(f"{len(complete_IDS)} serie complete SAR e OPT", flush=True)

    train_ids, test_ids = dividi(complete_IDS, split_mode, project_work, blocco_deg, buffer_km)
    if not set(train_ids) | set(test_ids) <= set(train_data_IDS):
        raise Exception(f"serie dello split non presenti nella cache {sensor}")

    # SPLIT: liste salvate come per MoCo
    for nome, ids in (("trainIdsList", train_ids), ("testIdsList", test_ids)):
        with open(f'{nome}_{sensor}_{job_name}.json', 'w') as f:
            json.dump(ids, f)
        try:
            project_work.log_artifact(name=f"autoencoder_2D_{sensor}_{nome}_{job_name}",
                                      source=f'{nome}_{sensor}_{job_name}.json', kind='artifact')
        except Exception as e:
            print(f"EXC -> upload {nome}: {e}", flush=True)
    print("\n")


    # TRAINING AUTOENCODER

    print(f"--- Training {sensor} ---", "\n", flush=True)
    model = Singlemodal_CAE_2d(input_dim=n_channels, output_dim=num_channels_latent_space, n_images=n_images, n_head=8, d_k=8, ltae=ltae).to(device)

    if n_gpus > 1:
        model= nn.DataParallel(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss().to(device)
    scaler = torch.cuda.amp.GradScaler()
    best_loss = float('inf')

    results = {'lr': [], 'train_loss': [], 'val_loss': [], 'train_eval_loss': []}  # VAL: colonne in più

    # resume = True, carica pesi e metriche vecchio train
    if resume:
        try:
            w_path = project_work.get_artifact(f"autoencoder_2D_{sensor}_weights_{job_name}").download("/data")
            state_dict = torch.load(w_path, map_location=device)
            (model.module if n_gpus > 1 else model).load_state_dict(state_dict)
            print(f"OK -> pesi {sensor} caricati -> {job_name}", flush=True)
        except Exception as e:
            print(f"EXC -> nessun peso {sensor} trovato: inizializzazione casuale: {e}", flush=True)

        try:
            m_path = project_work.get_artifact(f"autoencoder_2D_{sensor}_metrics_{job_name}").download("/data")
            prev_df = pd.read_csv(m_path)
            for col in ('val_loss', 'train_eval_loss'):                            # VAL: metriche vecchie
                if col not in prev_df.columns:
                    prev_df[col] = float('nan')
            col_best = 'val_loss' if select_on == "val" else 'train_loss'          # VAL
            valid_losses = prev_df[col_best].dropna()
            best_loss = valid_losses.min() if len(valid_losses) > 0 else float('inf')
            results = {col: prev_df[col].tolist() for col in results}
            print(f"OK -> metriche {sensor} caricate: best {col_best}={best_loss}", flush=True)
        except Exception as e:
            print(f"EXC -> nessuna metrica {sensor} trovata: {e}", flush=True)

        print("\n")

    try:
        dataset = Singlemodal_Loader(
            listIDs=train_ids, root=dataset_path, zip_map=zip_map,                 # SPLIT: solo train
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        val_dataset = Singlemodal_Loader(                                          # VAL
            listIDs=test_ids, root=dataset_path, zip_map=zip_map,
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        for zip_path in set(zip_map.values()):
            if os.path.exists(zip_path):
                os.remove(zip_path)
        print(f"OK -> Zip {sensor} eliminati\n", flush=True)
    except Exception as e:
        print(f"EXC -> Loader {sensor}:", {e}, "\n", flush=True)
        raise

    # check per mse loss
    # calcolo della mse se l'autoencoder producesse sempre la media -> mean_mse_loss
    # train loss buona se inferiose alla mean_mse_loss
    try:
        sample_ids = train_ids[:100]                                               # SPLIT: dal train
        mean_values = None
        n = 0

        for ID in sample_ids:
            im = np.load(os.path.join(dataset.cache_dir, f"{ID}.npy"))
            if mean_values is None:
                mean_values = np.zeros_like(im, dtype=np.float64)
            mean_values += im
            n += 1
        mean_image = (mean_values / n).astype(np.float32)

        total_squared_error = 0.0
        total_values = 0
        for ID in sample_ids:
            im = np.load(os.path.join(dataset.cache_dir, f"{ID}.npy"))
            total_squared_error += np.sum((im - mean_image) ** 2)
            total_values += im.size

        mean_mse_loss = total_squared_error/total_values

        print(f"mean mse loss {sensor}: {mean_mse_loss:.6f}", "\n", flush=True)
    except Exception as e:
        print(f"EXC -> mean mse loss {sensor}: {e}", "\n", flush=True)


    try:
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False,      # VAL
                                num_workers=workers, pin_memory=True, drop_last=False)
        # DIAGNOSI: 500 serie di train misurate come la validazione (modello in eval)
        # se questa loss esplode come la val_loss, il problema è BatchNorm in eval e non l'overfitting
        train_eval_ids = sorted(random.Random(0).sample(train_ids, min(500, len(train_ids))))   # campione fisso, da tutti gli eventi
        train_eval_dataset = Singlemodal_Loader(
            listIDs=train_eval_ids, root=dataset_path, zip_map=zip_map,
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        train_eval_loader = DataLoader(train_eval_dataset, batch_size=val_batch_size, shuffle=False,
                                       num_workers=workers, pin_memory=True, drop_last=False)
        # BN: campione fisso di serie di train per ricalcolare le statistiche di BatchNorm
        calib_ids = sorted(random.Random(1).sample(train_ids, min(calib_n, len(train_ids))))
        calib_dataset = Singlemodal_Loader(
            listIDs=calib_ids, root=dataset_path, zip_map=zip_map,
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        calib_loader = DataLoader(calib_dataset, batch_size=val_batch_size, shuffle=True,
                                  num_workers=workers, pin_memory=True, drop_last=False)
    except Exception as e:
        print(f"EXC -> DataLoader {sensor} {e}", flush=True)

    # VAL: MSE media per serie, modello in eval (come quando gli encoder si usano dopo)
    def val_mse(loader, n_atteso):
        model.eval()
        totale, n_serie = 0.0, 0
        with torch.no_grad():
            for im in loader:
                im = im.to(non_blocking=True, device=device)
                with torch.cuda.amp.autocast():
                    output = model(im)
                err = (output.float() - im.float()) ** 2
                totale += err.mean(dim=tuple(range(1, err.dim()))).sum().item()
                n_serie += im.shape[0]
        if not n_serie == n_atteso:
            raise Exception(f"{n_serie} serie lette, attese {n_atteso}")
        return totale / n_serie

    # BN: statistiche di BatchNorm ricalcolate da zero con i pesi attuali, come media su tutto il campione
    # (in eval BatchNorm usa queste statistiche; durante il training restano indietro rispetto ai pesi)
    def ricalibra_bn(loader):
        bn = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        if not bn:
            raise Exception("ricalibrazione richiesta ma il modello non ha strati BatchNorm")
        momenti = [m.momentum for m in bn]
        for m in bn:
            m.reset_running_stats()
            m.momentum = None                     # media cumulativa invece di media mobile
        model.train()                             # in train BatchNorm aggiorna le statistiche
        with torch.no_grad():
            for im in loader:
                with torch.cuda.amp.autocast():
                    model(im.to(non_blocking=True, device=device))
        for m, mom in zip(bn, momenti):
            m.momentum = mom                      # il training riprende con il momentum originale

    epochs_no_improve = 0
    start_epoch = len(results['train_loss']) + 1                                   # VAL: numerazione continua col resume

    # libreria time utilizzata per debug, tempo training
    try:
        for epoch in range(start_epoch, start_epoch + epochs):
            model.train()
            total_loss, total_num, train_bar = 0.0, 0, tqdm(dataloader, mininterval=5.0)

            if time_debug:
                t_prev = time.time()

            for im in train_bar:
                if time_debug:
                    torch.cuda.synchronize()
                    t_data = time.time()

                im = im.to(non_blocking=True, device=device)

                if time_debug:
                    torch.cuda.synchronize()
                    t_transfer = time.time()

                with torch.cuda.amp.autocast():
                    output = model(im)
                    loss = loss_fn(output, im)

                if time_debug:
                    torch.cuda.synchronize()
                    t_forward = time.time()

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                if time_debug:
                    torch.cuda.synchronize()
                    t_backward = time.time()
                    print(f"data: {t_data-t_prev:.3f}s | transfer: {t_transfer-t_data:.3f}s | "
                        f"forward: {t_forward-t_transfer:.3f}s | backward: {t_backward-t_forward:.3f}s", flush=True)
                    t_prev = time.time()

                total_num += dataloader.batch_size
                total_loss += loss.item() * dataloader.batch_size
                train_bar.set_description(f'{sensor} Epoch: [{epoch}/{start_epoch + epochs - 1}], Loss: {loss.item():.4f}')

            epoch_loss = total_loss / total_num

            # BN: statistiche ricalcolate prima di validare (e quindi anche nei pesi salvati)
            if calib_bn:
                ricalibra_bn(calib_loader)

            # VAL: MSE sulla validazione con i pesi di fine epoca
            val_loss = val_mse(val_loader, len(test_ids))
            train_eval_loss = val_mse(train_eval_loader, len(train_eval_ids))           # DIAGNOSI
            print(f"epoch {epoch}: train_loss {epoch_loss:.6f} | train_eval_loss {train_eval_loss:.6f} | "
                  f"val_loss {val_loss:.6f}", flush=True)

            results['lr'].append(optimizer.param_groups[0]['lr'])
            results['train_loss'].append(epoch_loss)
            results['val_loss'].append(val_loss)                                   # VAL
            results['train_eval_loss'].append(train_eval_loss)                     # DIAGNOSI

            # VAL: metrica che decide pesi migliori ed early stopping
            metric = val_loss if select_on == "val" else epoch_loss

            # salva metriche ad ogni epoca
            pd.DataFrame(results).to_csv(f'autoencoder_2D_{sensor}_log_{job_name}.csv', index_label='epoch')

            # evitare scadenza token auth
            try:
                dh.refresh_token()
                print("OK -> refresh token", flush=True)
            except Exception as e:
                print(f"EXC -> refresh token: {e}", flush=True)

            try:
                project_work = dh.get_project("floods")
                print("OK -> get project\n", flush=True)
            except Exception as e:
                print(f"EXC -> get project: {e}", "\n", flush=True)

            try:
                project_work.log_artifact(name=f"autoencoder_2D_{sensor}_metrics_{job_name}", source=f'autoencoder_2D_{sensor}_log_{job_name}.csv', kind='artifact')
                print(f"OK -> metriche {sensor} salvate", flush=True)
            except Exception as e:
                print(f"EXC -> salvataggio metriche {sensor}: {e}", flush=True)

            if metric < best_loss - min_delta:                                     # VAL: metric al posto di epoch_loss
                state_dict = model.module.state_dict() if n_gpus > 1 else model.state_dict()
                torch.save(state_dict, f'autoencoder_2D_{sensor}_model_best_{job_name}.pth')
                best_loss = metric
                epochs_no_improve = 0
                print(f"best {select_on} loss epoch {epoch} (new): {best_loss}", flush=True)

                try:
                    project_work.log_artifact(name=f"autoencoder_2D_{sensor}_weights_{job_name}", source=f'autoencoder_2D_{sensor}_model_best_{job_name}.pth', kind='artifact')
                    print(f"OK -> pesi {sensor} salvati\n", flush=True)
                except Exception as e:
                    print(f"EXC -> salvataggio pesi {sensor}: {e}", "\n", flush=True)

            else:
                epochs_no_improve += 1
                print(f"{select_on} loss epoch {epoch}: {metric}", flush=True)
                print(f"best {select_on} loss epoch {epoch} (old): {best_loss}", "\n", flush=True)

                if epochs_no_improve >= patience:
                    print(f"Early Stopping epoch {epoch} -> best {select_on} loss: {best_loss}", "\n", flush=True)
                    break


    except Exception as e:
        print(f"EXC -> training {sensor}: {e}", "\n", flush=True)

    print(f"OK -> Terminato training {sensor}, best {select_on} LOSS (MSE): {best_loss}",  "\n", flush=True)

    return "TERMINATO -> Training autoencoder 2D"







@handler()
def train_val_autoencoder_2D_mask(
    job_name: str = "nome_job",
    dataset: str = "Test",
    sensor: str = "SAR",
    ltae: bool = False,
    resume: bool = True,
    time_debug: bool = False,

    epochs: int = 1,
    batch_size: int = 1,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patch_size: int = 256,
    n_images: int = 4,
    n_channels: int = 2,
    num_channels_latent_space: int = 16,
    workers: int = 0,
    patience: int = 20,
    min_delta: float = 1e-4,

    split_mode: str = "random",     
    blocco_deg: float = 2.0,        
    buffer_km: float = 10.0,        
    select_on: str = "val",        
    val_batch_size: int = 8,       
    calib_bn: bool = True,          
    calib_n: int = 2000,            

    mask_temp: bool = True,         
    n_mask: int = 1,                
    mask_valore: float = -1.0,      
    loss_su: str = "tutto",
    mask_prob: float = 1.0,

):
    if select_on not in ("val", "train"):                                          # VAL
        raise Exception(f"select_on deve essere 'val' o 'train', non {select_on}")
    calib_bn = str(calib_bn).lower() == "true"                                     # BN
    calib_n = int(calib_n)

    # nuovo mask
    mask_temp = str(mask_temp).lower() == "true"                                   
    n_mask = int(n_mask)
    mask_valore = float(mask_valore)
    if loss_su not in ("tutto", "mascherati"):
        raise Exception(f"valore anomalo loss_su")
    
    if mask_temp and not 1 <= n_mask < n_images:
        raise Exception(f"n_mask deve essere tra 1 e {n_images - 1}, non {n_mask}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device, flush=True)

    n_gpus = torch.cuda.device_count()
    print(f"GPU: {n_gpus}", "\n", flush=True)

    torch.backends.cudnn.benchmark = True

    # progetti digital hub
    project_work = dh.get_project("floods")
    project_data = dh.get_project("datasets")

    zip_map = {}
    zip_map = {}
    train_data_IDS = []

    # download dataset
    print(f"Download: {dataset}", flush=True)
    dataset_path = project_data.get_artifact(f"Floods_{dataset}_crop_norm").download("/data/dataset_floods")
    print("OK -> Download terminato\n")

    try:
        os.makedirs(f"/data/cache_{sensor}", exist_ok=True)
        part_files = sorted(glob(os.path.join(dataset_path, sensor, "part*.zip")))
        if part_files:
            for part_path in part_files:
                with zipfile.ZipFile(part_path, 'r') as z:
                    z.extractall(f"/data/cache_{sensor}")
            train_data_IDS = [f[:-4] for f in os.listdir(f"/data/cache_{sensor}") if f.endswith('.npy')]
            print(f"OK -> caricate {len(train_data_IDS)} serie {sensor}", flush=True)
    except Exception as e:
        print(f"EXC -> caricamento serie {sensor}: {e}", flush=True)

    # SPLIT: stesse serie di partenza di MoCo (complete SAR e OPT, ordinate), lette dai nomi negli zip
    # senza estrarre l'altro sensore -> con lo stesso split_mode le liste coincidono con quelle di MoCo
    def ids_negli_zip(sens):
        ids = set()
        for part_path in sorted(glob(os.path.join(dataset_path, sens, "part*.zip"))):
            with zipfile.ZipFile(part_path, 'r') as z:
                ids.update(n[:-4] for n in z.namelist() if n.endswith('.npy'))
        return ids
    complete_IDS = sorted(ids_negli_zip("SAR") & ids_negli_zip("OPT"))
    print(f"{len(complete_IDS)} serie complete SAR e OPT", flush=True)

    train_ids, test_ids = dividi(complete_IDS, split_mode, project_work, blocco_deg, buffer_km)
    if not set(train_ids) | set(test_ids) <= set(train_data_IDS):
        raise Exception(f"serie dello split non presenti nella cache {sensor}")

    # SPLIT: liste salvate come per MoCo
    for nome, ids in (("trainIdsList", train_ids), ("testIdsList", test_ids)):
        with open(f'{nome}_{sensor}_{job_name}.json', 'w') as f:
            json.dump(ids, f)
        try:
            project_work.log_artifact(name=f"autoencoder_2D_{sensor}_{nome}_{job_name}",
                                      source=f'{nome}_{sensor}_{job_name}.json', kind='artifact')
        except Exception as e:
            print(f"EXC -> upload {nome}: {e}", flush=True)
    print("\n")


    # TRAINING AUTOENCODER

    print(f"--- Training {sensor} ---", "\n", flush=True)
    model = Singlemodal_CAE_2d(input_dim=n_channels, output_dim=num_channels_latent_space, n_images=n_images, n_head=8, d_k=8, ltae=ltae).to(device)

    if n_gpus > 1:
        model= nn.DataParallel(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss().to(device)
    scaler = torch.cuda.amp.GradScaler()
    best_loss = float('inf')

    results = {'lr': [], 'train_loss': [], 'val_loss': [], 'train_eval_loss': [], 'train_eval_mask_loss': []}  # VAL: colonne in più

    # resume = True, carica pesi e metriche vecchio train
    if resume:
        try:
            w_path = project_work.get_artifact(f"autoencoder_2D_{sensor}_weights_{job_name}").download("/data")
            state_dict = torch.load(w_path, map_location=device)
            (model.module if n_gpus > 1 else model).load_state_dict(state_dict)
            print(f"OK -> pesi {sensor} caricati -> {job_name}", flush=True)
        except Exception as e:
            print(f"EXC -> nessun peso {sensor} trovato: inizializzazione casuale: {e}", flush=True)

        try:
            m_path = project_work.get_artifact(f"autoencoder_2D_{sensor}_metrics_{job_name}").download("/data")
            prev_df = pd.read_csv(m_path)
            for col in ('val_loss', 'train_eval_loss', 'train_eval_mask_loss'):    
                if col not in prev_df.columns:
                    prev_df[col] = float('nan')
            col_best = 'val_loss' if select_on == "val" else 'train_loss'          # VAL
            valid_losses = prev_df[col_best].dropna()
            best_loss = valid_losses.min() if len(valid_losses) > 0 else float('inf')
            results = {col: prev_df[col].tolist() for col in results}
            print(f"OK -> metriche {sensor} caricate: best {col_best}={best_loss}", flush=True)
        except Exception as e:
            print(f"EXC -> nessuna metrica {sensor} trovata: {e}", flush=True)

        print("\n")

    try:
        dataset = Singlemodal_Loader(
            listIDs=train_ids, root=dataset_path, zip_map=zip_map,                 # SPLIT: solo train
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        val_dataset = Singlemodal_Loader(                                          # VAL
            listIDs=test_ids, root=dataset_path, zip_map=zip_map,
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        for zip_path in set(zip_map.values()):
            if os.path.exists(zip_path):
                os.remove(zip_path)
        print(f"OK -> Zip {sensor} eliminati\n", flush=True)
    except Exception as e:
        print(f"EXC -> Loader {sensor}:", {e}, "\n", flush=True)
        raise

    # check per mse loss
    # calcolo della mse se l'autoencoder producesse sempre la media -> mean_mse_loss
    # train loss buona se inferiose alla mean_mse_loss
    try:
        sample_ids = train_ids[:100]                                               # SPLIT: dal train
        mean_values = None
        n = 0

        for ID in sample_ids:
            im = np.load(os.path.join(dataset.cache_dir, f"{ID}.npy"))
            if mean_values is None:
                mean_values = np.zeros_like(im, dtype=np.float64)
            mean_values += im
            n += 1
        mean_image = (mean_values / n).astype(np.float32)

        total_squared_error = 0.0
        total_values = 0
        for ID in sample_ids:
            im = np.load(os.path.join(dataset.cache_dir, f"{ID}.npy"))
            total_squared_error += np.sum((im - mean_image) ** 2)
            total_values += im.size

        mean_mse_loss = total_squared_error/total_values

        print(f"mean mse loss {sensor}: {mean_mse_loss:.6f}", "\n", flush=True)
    except Exception as e:
        print(f"EXC -> mean mse loss {sensor}: {e}", "\n", flush=True)


    try:
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False,      # VAL
                                num_workers=workers, pin_memory=True, drop_last=False)
        # DIAGNOSI: 500 serie di train misurate come la validazione (modello in eval)
        # se questa loss esplode come la val_loss, il problema è BatchNorm in eval e non l'overfitting
        train_eval_ids = sorted(random.Random(0).sample(train_ids, min(500, len(train_ids))))   # campione fisso, da tutti gli eventi
        train_eval_dataset = Singlemodal_Loader(
            listIDs=train_eval_ids, root=dataset_path, zip_map=zip_map,
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        train_eval_loader = DataLoader(train_eval_dataset, batch_size=val_batch_size, shuffle=False,
                                       num_workers=workers, pin_memory=True, drop_last=False)
        # BN: campione fisso di serie di train per ricalcolare le statistiche di BatchNorm
        calib_ids = sorted(random.Random(1).sample(train_ids, min(calib_n, len(train_ids))))
        calib_dataset = Singlemodal_Loader(
            listIDs=calib_ids, root=dataset_path, zip_map=zip_map,
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        calib_loader = DataLoader(calib_dataset, batch_size=val_batch_size, shuffle=True,
                                  num_workers=workers, pin_memory=True, drop_last=False)
    except Exception as e:
        print(f"EXC -> DataLoader {sensor} {e}", flush=True)

    # VAL: MSE media per serie, modello in eval (come quando gli encoder si usano dopo)
    def val_mse(loader, n_atteso):
        model.eval()
        totale, n_serie = 0.0, 0
        with torch.no_grad():
            for im in loader:
                im = im.to(non_blocking=True, device=device)
                with torch.cuda.amp.autocast():
                    output = model(im)
                err = (output.float() - im.float()) ** 2
                totale += err.mean(dim=tuple(range(1, err.dim()))).sum().item()
                n_serie += im.shape[0]
        if not n_serie == n_atteso:
            raise Exception(f"{n_serie} serie lette, attese {n_atteso}")
        return totale / n_serie

    def val_mse_mask(loader, n_atteso):
        model.eval()
        g = torch.Generator(device=device)
        g.manual_seed(0)
        totale, n_serie = 0.0, 0
        with torch.no_grad():
            for im in loader:
                im = im.to(non_blocking=True, device=device)
                im_in, mask = maschera_temporale(im, generator=g)
                with torch.cuda.amp.autocast():
                    output = model(im_in)
                err = (output.float() - im.float()) ** 2
                if loss_su == "mascherati":
                    inv = 1 - mask
                    n_val = inv.sum(dim=(1, 2, 3, 4)) * im.shape[1] * im.shape[3] * im.shape[4]   # valori mascherati per serie
                    totale += ((err * inv).sum(dim=(1, 2, 3, 4)) / n_val).sum().item()
                else:
                    totale += err.mean(dim=tuple(range(1, err.dim()))).sum().item()
                n_serie += im.shape[0]
        if not n_serie == n_atteso:
            raise Exception(f"{n_serie} serie lette, attese {n_atteso}")
        return totale / n_serie

    # BN: statistiche di BatchNorm ricalcolate da zero con i pesi attuali, come media su tutto il campione
    # (in eval BatchNorm usa queste statistiche; durante il training restano indietro rispetto ai pesi)
    def ricalibra_bn(loader):
        bn = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        if not bn:
            raise Exception("ricalibrazione richiesta ma il modello non ha strati BatchNorm")
        momenti = [m.momentum for m in bn]
        for m in bn:
            m.reset_running_stats()
            m.momentum = None                     # media cumulativa invece di media mobile
        model.train()                             # in train BatchNorm aggiorna le statistiche
        with torch.no_grad():
            for im in loader:
                with torch.cuda.amp.autocast():
                    model(im.to(non_blocking=True, device=device))
        for m, mom in zip(bn, momenti):
            m.momentum = mom                      # il training riprende con il momentum originale

    # nuovo maschera
    def maschera_temporale(im, generator=None):
        if not im.dim() == 5:
            raise Exception(f"attesa forma (B, C, T, H, W), ricevuta {tuple(im.shape)}")
        B, C, T, H, W = im.shape
        idx = torch.rand(B, T, device=im.device, generator=generator).argsort(dim=1)[:, :n_mask]
        mask = torch.ones(B, T, device=im.device, dtype=im.dtype)
        mask.scatter_(1, idx, 0)                                                # 0 sugli istanti scelti
        mask = mask.view(B, 1, T, 1, 1)

        # serie con attiva=0 -> mask tutta a 1 (serie completa); serie con attiva=1 -> mask invariata
        attiva = (torch.rand(B, device=im.device, generator=generator) < mask_prob).to(im.dtype).view(B, 1, 1, 1, 1)
        mask = 1 - attiva * (1 - mask)

        im_in = im * mask + mask_valore * (1 - mask)                            # mask=1 invariato, mask=0 -> mask_valore
        return im_in, mask

    epochs_no_improve = 0
    start_epoch = len(results['train_loss']) + 1                                   # VAL: numerazione continua col resume

    # libreria time utilizzata per debug, tempo training
    try:
        for epoch in range(start_epoch, start_epoch + epochs):
            model.train()
            total_loss, total_num, train_bar = 0.0, 0, tqdm(dataloader, mininterval=5.0)

            if time_debug:
                t_prev = time.time()

            for im in train_bar:
                if time_debug:
                    torch.cuda.synchronize()
                    t_data = time.time()

                im = im.to(non_blocking=True, device=device)

                if mask_temp:                                                      
                    im_in, mask = maschera_temporale(im)
                else:
                    im_in = im

                if time_debug:
                    torch.cuda.synchronize()
                    t_transfer = time.time()

                with torch.cuda.amp.autocast():
                    output = model(im_in)                                          

                if loss_su == "mascherati":                                        
                    inv = 1 - mask
                    err = (output.float() - im.float()) ** 2 * inv
                    loss = err.sum() / (inv.sum() * im.shape[1] * im.shape[3] * im.shape[4])
                else:
                    loss = loss_fn(output.float(), im.float())                     

                if time_debug:
                    torch.cuda.synchronize()
                    t_forward = time.time()

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                if time_debug:
                    torch.cuda.synchronize()
                    t_backward = time.time()
                    print(f"data: {t_data-t_prev:.3f}s | transfer: {t_transfer-t_data:.3f}s | "
                        f"forward: {t_forward-t_transfer:.3f}s | backward: {t_backward-t_forward:.3f}s", flush=True)
                    t_prev = time.time()

                total_num += dataloader.batch_size
                total_loss += loss.item() * dataloader.batch_size
                train_bar.set_description(f'{sensor} Epoch: [{epoch}/{start_epoch + epochs - 1}], Loss: {loss.item():.4f}')

            epoch_loss = total_loss / total_num

            # BN: statistiche ricalcolate prima di validare (e quindi anche nei pesi salvati)
            if calib_bn:
                ricalibra_bn(calib_loader)

            # VAL: MSE sulla validazione con i pesi di fine epoca
            val_loss = val_mse(val_loader, len(test_ids))
            train_eval_loss = val_mse(train_eval_loader, len(train_eval_ids))           # DIAGNOSI
            print(f"epoch {epoch}: train_loss {epoch_loss:.6f} | train_eval_loss {train_eval_loss:.6f} | "
                  f"val_loss {val_loss:.6f}", flush=True)

            # per controllo batch norm maschera
            train_eval_mask_loss = val_mse_mask(train_eval_loader, len(train_eval_ids)) if mask_temp else float('nan')
            print(f"epoch {epoch}: train_loss {epoch_loss:.6f} | train_eval_mask_loss {train_eval_mask_loss:.6f} | "
                  f"train_eval_loss {train_eval_loss:.6f} | val_loss {val_loss:.6f}", flush=True)
            results['train_eval_mask_loss'].append(train_eval_mask_loss)

            results['lr'].append(optimizer.param_groups[0]['lr'])
            results['train_loss'].append(epoch_loss)
            results['val_loss'].append(val_loss)                                   # VAL
            results['train_eval_loss'].append(train_eval_loss)                     # DIAGNOSI

            # VAL: metrica che decide pesi migliori ed early stopping
            metric = val_loss if select_on == "val" else epoch_loss

            # salva metriche ad ogni epoca
            pd.DataFrame(results).to_csv(f'autoencoder_2D_{sensor}_log_{job_name}.csv', index_label='epoch')

            # evitare scadenza token auth
            try:
                dh.refresh_token()
                print("OK -> refresh token", flush=True)
            except Exception as e:
                print(f"EXC -> refresh token: {e}", flush=True)

            try:
                project_work = dh.get_project("floods")
                print("OK -> get project\n", flush=True)
            except Exception as e:
                print(f"EXC -> get project: {e}", "\n", flush=True)

            try:
                project_work.log_artifact(name=f"autoencoder_2D_{sensor}_metrics_{job_name}", source=f'autoencoder_2D_{sensor}_log_{job_name}.csv', kind='artifact')
                print(f"OK -> metriche {sensor} salvate", flush=True)
            except Exception as e:
                print(f"EXC -> salvataggio metriche {sensor}: {e}", flush=True)

            if metric < best_loss - min_delta:                                     # VAL: metric al posto di epoch_loss
                state_dict = model.module.state_dict() if n_gpus > 1 else model.state_dict()
                torch.save(state_dict, f'autoencoder_2D_{sensor}_model_best_{job_name}.pth')
                best_loss = metric
                epochs_no_improve = 0
                print(f"best {select_on} loss epoch {epoch} (new): {best_loss}", flush=True)

                try:
                    project_work.log_artifact(name=f"autoencoder_2D_{sensor}_weights_{job_name}", source=f'autoencoder_2D_{sensor}_model_best_{job_name}.pth', kind='artifact')
                    print(f"OK -> pesi {sensor} salvati\n", flush=True)
                except Exception as e:
                    print(f"EXC -> salvataggio pesi {sensor}: {e}", "\n", flush=True)

            else:
                epochs_no_improve += 1
                print(f"{select_on} loss epoch {epoch}: {metric}", flush=True)
                print(f"best {select_on} loss epoch {epoch} (old): {best_loss}", "\n", flush=True)

                if epochs_no_improve >= patience:
                    print(f"Early Stopping epoch {epoch} -> best {select_on} loss: {best_loss}", "\n", flush=True)
                    break


    except Exception as e:
        print(f"EXC -> training {sensor}: {e}", "\n", flush=True)

    print(f"OK -> Terminato training {sensor}, best {select_on} LOSS (MSE): {best_loss}",  "\n", flush=True)

    return "TERMINATO -> Training autoencoder 2D"




@handler()
def train_val_autoencoder_2D_mask_ltae(
    job_name: str = "nome_job",
    dataset: str = "Test",
    sensor: str = "SAR",
    ltae: bool = False,
    resume: bool = True,
    time_debug: bool = False,
    seed: int = 0,

    epochs: int = 1,
    batch_size: int = 1,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patch_size: int = 256,
    n_images: int = 4,
    n_channels: int = 2,
    num_channels_latent_space: int = 16,
    workers: int = 0,
    patience: int = 20,
    min_delta: float = 1e-4,

    split_mode: str = "random",     
    blocco_deg: float = 2.0,        
    buffer_km: float = 10.0,        
    select_on: str = "val",        
    val_batch_size: int = 8,       
    calib_bn: bool = True,          
    calib_n: int = 2000,            

    mask_temp: bool = True,         
    n_mask: int = 1,                
    mask_valore: float = -1.0,      
    loss_su: str = "tutto",
    mask_prob: float = 1.0,

    canale_tempo: bool = False,
):
    
    if select_on not in ("val", "val_mask", "train"):
        raise Exception(f"select_on deve essere 'val', 'val_mask' o 'train', non {select_on}")
    calib_bn = str(calib_bn).lower() == "true"                                     # BN
    calib_n = int(calib_n)
    mask_temp = str(mask_temp).lower() == "true"                                   # MAE
    canale_tempo = str(canale_tempo).lower() == "true"
    n_mask = int(n_mask)
    if loss_su not in ("tutto", "mascherati"):
        raise Exception(f"loss_su deve essere 'tutto' o 'mascherati', non {loss_su}")
    if loss_su == "mascherati" and not mask_temp:
        raise Exception("loss_su='mascherati' richiede mask_temp=True")
    if select_on == "val_mask" and not mask_temp:
        raise Exception("select_on='val_mask' richiede mask_temp=True")
    if mask_temp and not 1 <= n_mask < n_images:
        raise Exception(f"n_mask deve essere tra 1 e {n_images - 1}, non {n_mask}")
    if mask_temp and not ltae and not canale_tempo:
        raise Exception("con la ConvLSTM, togliere istanti richiede canale_tempo=True")

    mask_prob = float(mask_prob)
    if mask_temp and not 0.0 < mask_prob <= 1.0:
        raise Exception(f"mask_prob deve essere in (0, 1], non {mask_prob}")
    if loss_su == "mascherati" and mask_prob < 1.0:
        raise Exception("loss_su='mascherati' richiede mask_prob=1.0: nei batch completi non ci sono istanti tolti")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device, flush=True)

    n_gpus = torch.cuda.device_count()
    print(f"GPU: {n_gpus}", "\n", flush=True)

    torch.backends.cudnn.benchmark = True

    # progetti digital hub
    project_work = dh.get_project("floods")
    project_data = dh.get_project("datasets")

    zip_map = {}
    zip_map = {}
    train_data_IDS = []

    # download dataset
    print(f"Download: {dataset}", flush=True)
    dataset_path = project_data.get_artifact(f"{dataset}").download("/data/dataset_floods")
    print("OK -> Download terminato\n")

    try:
        os.makedirs(f"/data/cache_{sensor}", exist_ok=True)
        part_files = sorted(glob(os.path.join(dataset_path, sensor, "part*.zip")))
        if part_files:
            for part_path in part_files:
                with zipfile.ZipFile(part_path, 'r') as z:
                    z.extractall(f"/data/cache_{sensor}")
            train_data_IDS = [f[:-4] for f in os.listdir(f"/data/cache_{sensor}") if f.endswith('.npy')]
            print(f"OK -> caricate {len(train_data_IDS)} serie {sensor}", flush=True)
    except Exception as e:
        print(f"EXC -> caricamento serie {sensor}: {e}", flush=True)

    # SPLIT: stesse serie di partenza di MoCo (complete SAR e OPT, ordinate), lette dai nomi negli zip
    # senza estrarre l'altro sensore -> con lo stesso split_mode le liste coincidono con quelle di MoCo
    def ids_negli_zip(sens):
        ids = set()
        for part_path in sorted(glob(os.path.join(dataset_path, sens, "part*.zip"))):
            with zipfile.ZipFile(part_path, 'r') as z:
                ids.update(n[:-4] for n in z.namelist() if n.endswith('.npy'))
        return ids
    complete_IDS = sorted(ids_negli_zip("SAR") & ids_negli_zip("OPT"))
    print(f"{len(complete_IDS)} serie complete SAR e OPT", flush=True)

    train_ids, test_ids = dividi(complete_IDS, split_mode, project_work, blocco_deg, buffer_km)
    if not set(train_ids) | set(test_ids) <= set(train_data_IDS):
        raise Exception(f"serie dello split non presenti nella cache {sensor}")

    # SPLIT: liste salvate come per MoCo
    for nome, ids in (("trainIdsList", train_ids), ("testIdsList", test_ids)):
        with open(f'{nome}_{sensor}_{job_name}.json', 'w') as f:
            json.dump(ids, f)
        try:
            project_work.log_artifact(name=f"autoencoder_2D_{sensor}_{nome}_{job_name}",
                                      source=f'{nome}_{sensor}_{job_name}.json', kind='artifact')
        except Exception as e:
            print(f"EXC -> upload {nome}: {e}", flush=True)
    print("\n")


    # TRAINING AUTOENCODER

    print(f"--- Training {sensor} ---", "\n", flush=True)

    seed = int(seed)
    random.seed(seed)                                   # togli_istanti con mask_prob, scelta dei batch
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = Singlemodal_CAE_2d_ltae(input_dim=n_channels, output_dim=num_channels_latent_space, n_images=n_images,
                               n_head=8, d_k=8, ltae=ltae, canale_tempo=canale_tempo).to(device)

    if n_gpus > 1:
        model= nn.DataParallel(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss().to(device)
    scaler = torch.cuda.amp.GradScaler()
    best_loss = float('inf')

    results = {'lr': [], 'train_loss': [], 'val_loss': [], 'train_eval_loss': [], 'val_mask_loss': [], 'train_eval_mask_loss': []}

    # resume = True, carica pesi e metriche vecchio train
    if resume:
        try:
            w_path = project_work.get_artifact(f"autoencoder_2D_{sensor}_weights_{job_name}").download("/data")
            state_dict = torch.load(w_path, map_location=device)
            (model.module if n_gpus > 1 else model).load_state_dict(state_dict)
            print(f"OK -> pesi {sensor} caricati -> {job_name}", flush=True)
        except Exception as e:
            print(f"EXC -> nessun peso {sensor} trovato: inizializzazione casuale: {e}", flush=True)

        try:
            m_path = project_work.get_artifact(f"autoencoder_2D_{sensor}_metrics_{job_name}").download("/data")
            prev_df = pd.read_csv(m_path)
            for col in ('val_loss', 'train_eval_loss', 'val_mask_loss', 'train_eval_mask_loss'):
                if col not in prev_df.columns:
                    prev_df[col] = float('nan')
            col_best = {"val": "val_loss", "val_mask": "val_mask_loss", "train": "train_loss"}[select_on]
            valid_losses = prev_df[col_best].dropna()
            best_loss = valid_losses.min() if len(valid_losses) > 0 else float('inf')
            results = {col: prev_df[col].tolist() for col in results}
            print(f"OK -> metriche {sensor} caricate: best {col_best}={best_loss}", flush=True)
        except Exception as e:
            print(f"EXC -> nessuna metrica {sensor} trovata: {e}", flush=True)

        print("\n")

    try:
        dataset = Singlemodal_Loader(
            listIDs=train_ids, root=dataset_path, zip_map=zip_map,                 # SPLIT: solo train
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        val_dataset = Singlemodal_Loader(                                          # VAL
            listIDs=test_ids, root=dataset_path, zip_map=zip_map,
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        for zip_path in set(zip_map.values()):
            if os.path.exists(zip_path):
                os.remove(zip_path)
        print(f"OK -> Zip {sensor} eliminati\n", flush=True)
    except Exception as e:
        print(f"EXC -> Loader {sensor}:", {e}, "\n", flush=True)
        raise

    # check per mse loss
    # calcolo della mse se l'autoencoder producesse sempre la media -> mean_mse_loss
    # train loss buona se inferiose alla mean_mse_loss
    try:
        sample_ids = train_ids[:100]                                               # SPLIT: dal train
        mean_values = None
        n = 0

        for ID in sample_ids:
            im = np.load(os.path.join(dataset.cache_dir, f"{ID}.npy"))
            if mean_values is None:
                mean_values = np.zeros_like(im, dtype=np.float64)
            mean_values += im
            n += 1
        mean_image = (mean_values / n).astype(np.float32)

        total_squared_error = 0.0
        total_values = 0
        for ID in sample_ids:
            im = np.load(os.path.join(dataset.cache_dir, f"{ID}.npy"))
            total_squared_error += np.sum((im - mean_image) ** 2)
            total_values += im.size

        mean_mse_loss = total_squared_error/total_values

        print(f"mean mse loss {sensor}: {mean_mse_loss:.6f}", "\n", flush=True)
    except Exception as e:
        print(f"EXC -> mean mse loss {sensor}: {e}", "\n", flush=True)


    try:
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False,      # VAL
                                num_workers=workers, pin_memory=True, drop_last=False)
        # DIAGNOSI: 500 serie di train misurate come la validazione (modello in eval)
        # se questa loss esplode come la val_loss, il problema è BatchNorm in eval e non l'overfitting
        train_eval_ids = sorted(random.Random(0).sample(train_ids, min(500, len(train_ids))))   # campione fisso, da tutti gli eventi
        train_eval_dataset = Singlemodal_Loader(
            listIDs=train_eval_ids, root=dataset_path, zip_map=zip_map,
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        train_eval_loader = DataLoader(train_eval_dataset, batch_size=val_batch_size, shuffle=False,
                                       num_workers=workers, pin_memory=True, drop_last=False)
        # BN: campione fisso di serie di train per ricalcolare le statistiche di BatchNorm
        calib_ids = sorted(random.Random(1).sample(train_ids, min(calib_n, len(train_ids))))
        calib_dataset = Singlemodal_Loader(
            listIDs=calib_ids, root=dataset_path, zip_map=zip_map,
            transform=None, patch_size=patch_size, n_images=n_images,
            n_channels=n_channels, data_type=sensor
        )
        calib_loader = DataLoader(calib_dataset, batch_size=val_batch_size, shuffle=True,
                                  num_workers=workers, pin_memory=True, drop_last=False)
    except Exception as e:
        print(f"EXC -> DataLoader {sensor} {e}", flush=True)

    # VAL: MSE media per serie, modello in eval (come quando gli encoder si usano dopo)
    def val_mse(loader, n_atteso):
        model.eval()
        totale, n_serie = 0.0, 0
        with torch.no_grad():
            for im in loader:
                im = im.to(non_blocking=True, device=device)
                with torch.cuda.amp.autocast():
                    output = model(im)
                err = (output.float() - im.float()) ** 2
                totale += err.mean(dim=tuple(range(1, err.dim()))).sum().item()
                n_serie += im.shape[0]
        if not n_serie == n_atteso:
            raise Exception(f"{n_serie} serie lette, attese {n_atteso}")
        return totale / n_serie

    def val_mse_mask(loader, n_atteso):
        model.eval()
        g = torch.Generator(device=device)
        g.manual_seed(0)
        totale, n_serie = 0.0, 0
        with torch.no_grad():
            for im in loader:
                im = im.to(non_blocking=True, device=device)
                im_in, mask = maschera_temporale(im, generator=g)
                with torch.cuda.amp.autocast():
                    output = model(im_in)
                err = (output.float() - im.float()) ** 2
                if loss_su == "mascherati":
                    inv = 1 - mask
                    n_val = inv.sum(dim=(1, 2, 3, 4)) * im.shape[1] * im.shape[3] * im.shape[4]   # valori mascherati per serie
                    totale += ((err * inv).sum(dim=(1, 2, 3, 4)) / n_val).sum().item()
                else:
                    totale += err.mean(dim=tuple(range(1, err.dim()))).sum().item()
                n_serie += im.shape[0]
        if not n_serie == n_atteso:
            raise Exception(f"{n_serie} serie lette, attese {n_atteso}")
        return totale / n_serie

    # BN: statistiche di BatchNorm ricalcolate da zero con i pesi attuali, come media su tutto il campione
    # (in eval BatchNorm usa queste statistiche; durante il training restano indietro rispetto ai pesi)
    def ricalibra_bn(loader):
        bn = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        if not bn:
            raise Exception("ricalibrazione richiesta ma il modello non ha strati BatchNorm")
        momenti = [m.momentum for m in bn]
        for m in bn:
            m.reset_running_stats()
            m.momentum = None                     # media cumulativa invece di media mobile
        model.train()                             # in train BatchNorm aggiorna le statistiche
        with torch.no_grad():
            for im in loader:
                with torch.cuda.amp.autocast():
                    model(im.to(non_blocking=True, device=device))
        for m, mom in zip(bn, momenti):
            m.momentum = mom                      # il training riprende con il momentum originale

    # nuovo maschera
    def maschera_temporale(im, generator=None):
        if not im.dim() == 5:
            raise Exception(f"attesa forma (B, C, T, H, W), ricevuta {tuple(im.shape)}")
        B, C, T, H, W = im.shape
        idx = torch.rand(B, T, device=im.device, generator=generator).argsort(dim=1)[:, :n_mask]
        mask = torch.ones(B, T, device=im.device, dtype=im.dtype)
        mask.scatter_(1, idx, 0)                                                # 0 sugli istanti scelti
        mask = mask.view(B, 1, T, 1, 1)

        # serie con attiva=0 -> mask tutta a 1 (serie completa); serie con attiva=1 -> mask invariata
        attiva = (torch.rand(B, device=im.device, generator=generator) < mask_prob).to(im.dtype).view(B, 1, 1, 1, 1)
        mask = 1 - attiva * (1 - mask)

        im_in = im * mask + mask_valore * (1 - mask)                            # mask=1 invariato, mask=0 -> mask_valore
        return im_in, mask

    epochs_no_improve = 0
    start_epoch = len(results['train_loss']) + 1                                   # VAL: numerazione continua col resume


    def togli_istanti(im, generator=None):
        if not im.dim() == 5:
            raise Exception(f"attesa forma (B, C, T, H, W), ricevuta {tuple(im.shape)}")
        B, C, T, H, W = im.shape
        perm = torch.rand(B, T, device=im.device, generator=generator).argsort(dim=1)
        vis = perm[:, n_mask:].sort(dim=1).values                                   # (B, T - n_mask)
        b = torch.arange(B, device=im.device)[:, None]
        im_vis = im.permute(0, 2, 1, 3, 4)[b, vis].permute(0, 2, 1, 3, 4).contiguous()   # (B, C, T - n_mask, H, W)
        return im_vis, vis

    # MAE: maschera (B, 1, T, 1, 1) con 1 sugli istanti tolti
    def maschera_tolti(vis, B, T):
        visibili = torch.zeros(B, T, device=vis.device)
        visibili.scatter_(1, vis, 1.0)
        return (1 - visibili).view(B, 1, T, 1, 1)

    # MAE: MSE solo sugli istanti tolti, un valore per serie
    def mse_tolti(output, im, inv):
        C, H, W = im.shape[1], im.shape[3], im.shape[4]
        err = (output.float() - im.float()) ** 2 * inv
        return err.sum(dim=(1, 2, 3, 4)) / (inv.sum(dim=(1, 2, 3, 4)) * C * H * W)    # (B,)

    # MAE: errore sugli istanti tolti in eval, con maschere fisse (seed 0)
    def val_mse_tolto(loader, n_atteso):
        model.eval()
        g = torch.Generator(device=device)
        g.manual_seed(0)
        totale, n_serie = 0.0, 0
        with torch.no_grad():
            for im in loader:
                im = im.to(non_blocking=True, device=device)
                im_vis, vis = togli_istanti(im, generator=g)
                with torch.cuda.amp.autocast():
                    output = model(im_vis, t_idx=vis)
                totale += mse_tolti(output, im, maschera_tolti(vis, im.shape[0], im.shape[2])).sum().item()
                n_serie += im.shape[0]
        if not n_serie == n_atteso:
            raise Exception(f"{n_serie} serie lette, attese {n_atteso}")
        return totale / n_serie

    def baseline_tolto(loader, n_atteso):
        g = torch.Generator(device=device)
        g.manual_seed(0)
        tot_media, tot_vicino, n_serie = 0.0, 0.0, 0
        with torch.no_grad():
            for im in loader:
                im = im.to(non_blocking=True, device=device).float()
                B, C, T, H, W = im.shape
                _, vis = togli_istanti(im, generator=g)                       # stessa sequenza di maschere della validazione
                inv = maschera_tolti(vis, B, T)                               # 1 sugli istanti tolti
                vis_m = 1 - inv

                # media degli istanti visibili, uguale per tutti gli istanti
                pred_media = ((im * vis_m).sum(dim=2, keepdim=True) / vis_m.sum(dim=2, keepdim=True)).expand_as(im)

                # istante visibile piu' vicino nel tempo (a parita' di distanza, quello precedente)
                t = torch.arange(T, device=device)
                dist = (t[None, :, None] - vis[:, None, :]).abs()             # (B, T, T visibili)
                piu_vicino = vis.gather(1, dist.argmin(dim=2))                # (B, T)
                b = torch.arange(B, device=device)[:, None]
                pred_vicino = im.permute(0, 2, 1, 3, 4)[b, piu_vicino].permute(0, 2, 1, 3, 4)

                tot_media += mse_tolti(pred_media, im, inv).sum().item()
                tot_vicino += mse_tolti(pred_vicino, im, inv).sum().item()
                n_serie += B
        if not n_serie == n_atteso:
            raise Exception(f"{n_serie} serie lette, attese {n_atteso}")
        return tot_media / n_serie, tot_vicino / n_serie    

    # libreria time utilizzata per debug, tempo training
    try:
        if mask_temp:
            b_media, b_vicino = baseline_tolto(val_loader, len(test_ids))
            print(f"BASELINE istante tolto (val): media dei visibili {b_media:.6f} | visibile piu' vicino {b_vicino:.6f}", flush=True)
            
        for epoch in range(start_epoch, start_epoch + epochs):
            model.train()
            total_loss, total_num, train_bar = 0.0, 0, tqdm(dataloader, mininterval=5.0)

            if time_debug:
                t_prev = time.time()

            for im in train_bar:
                if time_debug:
                    torch.cuda.synchronize()
                    t_data = time.time()

                im = im.to(non_blocking=True, device=device)

                if mask_temp and random.random() < mask_prob:                      # MAE: solo una parte dei batch
                    im_in, vis = togli_istanti(im)
                else:
                    im_in, vis = im, None

                if time_debug:
                    torch.cuda.synchronize()
                    t_transfer = time.time()

                with torch.cuda.amp.autocast():
                    output = model(im_in, t_idx=vis)

                if loss_su == "mascherati":                                        # MAE: solo sugli istanti tolti
                    loss = mse_tolti(output, im, maschera_tolti(vis, im.shape[0], im.shape[2])).mean()
                else:
                    loss = loss_fn(output.float(), im.float())                     

                if time_debug:
                    torch.cuda.synchronize()
                    t_forward = time.time()

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                if time_debug:
                    torch.cuda.synchronize()
                    t_backward = time.time()
                    print(f"data: {t_data-t_prev:.3f}s | transfer: {t_transfer-t_data:.3f}s | "
                        f"forward: {t_forward-t_transfer:.3f}s | backward: {t_backward-t_forward:.3f}s", flush=True)
                    t_prev = time.time()

                total_num += dataloader.batch_size
                total_loss += loss.item() * dataloader.batch_size
                train_bar.set_description(f'{sensor} Epoch: [{epoch}/{start_epoch + epochs - 1}], Loss: {loss.item():.4f}')

            epoch_loss = total_loss / total_num

            # BN: statistiche ricalcolate prima di validare (e quindi anche nei pesi salvati)
            if calib_bn:
                ricalibra_bn(calib_loader)

            # VAL: MSE sulla serie completa
            val_loss = val_mse(val_loader, len(test_ids))
            train_eval_loss = val_mse(train_eval_loader, len(train_eval_ids))                      # DIAGNOSI
            # MAE: errore sugli istanti tolti (stesso compito del training con loss_su="mascherati")
            if mask_temp:
                val_mask_loss = val_mse_tolto(val_loader, len(test_ids))
                train_eval_mask_loss = val_mse_tolto(train_eval_loader, len(train_eval_ids))
            else:
                val_mask_loss = train_eval_mask_loss = float('nan')
            print(f"epoch {epoch}: train_loss {epoch_loss:.6f} | train_eval_loss {train_eval_loss:.6f} | "
                  f"val_loss {val_loss:.6f} | train_eval_mask_loss {train_eval_mask_loss:.6f} | "
                  f"val_mask_loss {val_mask_loss:.6f}", flush=True)

            results['lr'].append(optimizer.param_groups[0]['lr'])
            results['train_loss'].append(epoch_loss)
            results['val_loss'].append(val_loss)
            results['train_eval_loss'].append(train_eval_loss)
            results['val_mask_loss'].append(val_mask_loss)
            results['train_eval_mask_loss'].append(train_eval_mask_loss)

            # metrica che decide pesi migliori ed early stopping
            metric = {"val": val_loss, "val_mask": val_mask_loss, "train": epoch_loss}[select_on]

            # salva metriche ad ogni epoca
            pd.DataFrame(results).to_csv(f'autoencoder_2D_{sensor}_log_{job_name}.csv', index_label='epoch')

            # evitare scadenza token auth
            try:
                dh.refresh_token()
                print("OK -> refresh token", flush=True)
            except Exception as e:
                print(f"EXC -> refresh token: {e}", flush=True)

            try:
                project_work = dh.get_project("floods")
                print("OK -> get project\n", flush=True)
            except Exception as e:
                print(f"EXC -> get project: {e}", "\n", flush=True)

            try:
                project_work.log_artifact(name=f"autoencoder_2D_{sensor}_metrics_{job_name}", source=f'autoencoder_2D_{sensor}_log_{job_name}.csv', kind='artifact')
                print(f"OK -> metriche {sensor} salvate", flush=True)
            except Exception as e:
                print(f"EXC -> salvataggio metriche {sensor}: {e}", flush=True)

            if metric < best_loss - min_delta:                                     # VAL: metric al posto di epoch_loss
                state_dict = model.module.state_dict() if n_gpus > 1 else model.state_dict()
                torch.save(state_dict, f'autoencoder_2D_{sensor}_model_best_{job_name}.pth')
                best_loss = metric

                model.eval()
                with torch.no_grad():
                    prova = next(iter(val_loader))[:2].to(device)
                    if not model(prova).shape == prova.shape:
                        raise Exception("output del modello con forma diversa dall'input (serie completa)")
                    if mask_temp:
                        p_vis, v_vis = togli_istanti(prova)
                        if not model(p_vis, t_idx=v_vis).shape == prova.shape:
                            raise Exception("output del modello con forma diversa dall'input (istanti tolti)")
                print("OK -> controllo forme", flush=True)

                epochs_no_improve = 0
                print(f"best {select_on} loss epoch {epoch} (new): {best_loss}", flush=True)

                try:
                    project_work.log_artifact(name=f"autoencoder_2D_{sensor}_weights_{job_name}", source=f'autoencoder_2D_{sensor}_model_best_{job_name}.pth', kind='artifact')
                    print(f"OK -> pesi {sensor} salvati\n", flush=True)
                except Exception as e:
                    print(f"EXC -> salvataggio pesi {sensor}: {e}", "\n", flush=True)

            else:
                epochs_no_improve += 1
                print(f"{select_on} loss epoch {epoch}: {metric}", flush=True)
                print(f"best {select_on} loss epoch {epoch} (old): {best_loss}", "\n", flush=True)

                if epochs_no_improve >= patience:
                    print(f"Early Stopping epoch {epoch} -> best {select_on} loss: {best_loss}", "\n", flush=True)
                    break


    except Exception as e:
        print(f"EXC -> training {sensor}: {e}", "\n", flush=True)

    print(f"OK -> Terminato training {sensor}, best {select_on} LOSS (MSE): {best_loss}",  "\n", flush=True)

    return "TERMINATO -> Training autoencoder 2D"






