# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-unsafe

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# COMPORTAMENTO MoCo
# 1. encoder_k calcola i suoi pesi partendo da encoder_q -> peso(k) = peso(k)*m + peso(q)*(1-m)
# 2. encoder_q prende i dim_batch tensori ottici (im_q) e ritorna matrice di vettori [dim_batch x dim]
# 3. encoder_k prende i dim_batch tensori sar (im_k) e ritorna matrice di vettori [dim_batch x dim]
# 4. infoNCE tra matrice_q e coda
# 5. sovrascrivo gli ultimi dim_batch vettori di coda con matrice_k
# 6. modifica pesi encoder_q

import torch
import torch.nn as nn
import math

from .multimodal_3Dconv_attention import spatialCBAM

from .bottleneck import MocoBottleneck
from .bottleneck import MocoBottleneckProj

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



class MoCo2encoders(nn.Module):
    """
    Build a MoCo model with: a query encoder, a key encoder, and a queuepre
    https://arxiv.org/abs/1911.05722
    """

    def __init__(
        self,
        base_encoder_q,
        base_encoder_k,
        dim: int = 128,             # dim vettore output
        K: int = 65536,             # queue size, k negativi
        m: float = 0.999,           # momentum
        T: float = 0.07,            # softmax temperature
        symmetric: bool = False,
        device='cuda',
    ) -> None:
        
        super(MoCo2encoders, self).__init__()

        self.K = K
        self.m = m
        self.T = T

        # due encoder diversi, non più uguali
        self.encoder_q = base_encoder_q             # self.encoder_q = base_encoder(output_dim=dim, device=device)
        self.encoder_k = base_encoder_k             # self.encoder_k = base_encoder(output_dim=dim, device=device)
        self.symmetric = symmetric

        # pesi encoder congelati, entrambi false, alleno solo MLP
        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_q.requires_grad = False
            param_k.requires_grad = False  

        # sostituzione layer fully connected con MLP per entrambi
        encoder_q_dim = self.encoder_q.fc.weight.shape[0]
        self.proj_q = nn.Sequential(
            nn.Linear(encoder_q_dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

        encoder_k_dim = self.encoder_k.fc.weight.shape[0]
        self.proj_k = nn.Sequential(
            nn.Linear(encoder_k_dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )


        # inizializzazione MLP q (predefinita pytorch), e copia pesi per k
        for param_proj_q, param_proj_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
            param_proj_k.data.copy_(param_proj_q.data)  # initialize
            param_proj_k.requires_grad = False  # not update by gradient

        # coda e indice
        # coda inizializzata con valore randomici distribuzione normale
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)                     # normalizzazione, ogni vettore = norma unitaria
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    # @no_grad: blocco che non calcola i gradienti, risparmio memoria
    # peso(k) = peso(k)*m + peso(q)*(1-m)
    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        """
        Momentum update of the key encoder
        """
        for param_q, param_k in zip(
            self.proj_q.parameters(), self.proj_k.parameters()
        ):
            param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)

    # aggiornamento coda con nuovi valori calcolati da momentum_encoder
    # la matrice dim*K non viene mai cancellata ma sovrascritta
    # se batch = 32 sovrascrivo i 32 vettori più vecchi della matrice
    # si sovrascrive da dove dice ptr
    # ptr = (ptr + batch_size) % self.K se la matrice finisce ptr torna a 0 -> coda circolare
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys) -> None:
        
        batch_size = keys.shape[0]

        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0 

        self.queue[:, ptr : ptr + batch_size] = keys.T
        # move pointer
        ptr = (ptr + batch_size) % self.K  

        self.queue_ptr[0] = ptr

    # disordino ordine chiavi k per non far barare batch_normalization
    # l'estrazione del dizionario viene gestito in loader.py in get_item
    # su una sola gpu non serve, di solito distribuisco il batch k su gpu diverse rispetto alla distribuzione del batch q
    @torch.no_grad()
    def _batch_shuffle_single_gpu(self, x):
    
        # idx_shuffle = torch.randperm(x.shape[0]).cuda()
        # idx_shuffle = torch.randperm(x['im1'].shape[0]).to(device=device)
        idx_shuffle = torch.randperm(x.shape[0]).to(device=device)

        # index for restoring
        idx_unshuffle = torch.argsort(idx_shuffle)

        x = x[idx_shuffle]
        # x['im2'] = x['im2'][idx_shuffle]

        return x, idx_unshuffle

    # riordine vettori, altrimenti non so confrontare coppie positive
    @torch.no_grad()
    def _batch_unshuffle_single_gpu(self, x, idx_unshuffle):
        
        return x[idx_unshuffle]

    # apprendimento
    # im_q, im_k = tensori 5D
    # q = matrice [dim_batch x dim (128)] di vettori del batch im_q processati da q_encoder
    def contrastive_loss(self, im_q, im_k):
        
        #print("im_q.type: ", type(im_q))
        # blocco no.grad non salvo valori per backpropagation
        with torch.no_grad():
            q = self.encoder_q(im_q)  
        q = nn.functional.normalize(self.proj_q(q), dim=1)  
        #print("contrastive_loss: q.shape:", q.shape)    

        # encoder_k mescola chiavi, processa batch, riordina chiavi 
        # no gradient
        with torch.no_grad():  
            
            im_k_, idx_unshuffle = self._batch_shuffle_single_gpu(im_k)
            k = self.encoder_k(im_k_)  
            k = nn.functional.normalize(self.proj_k(k), dim=1) 

            # riordina
            k = self._batch_unshuffle_single_gpu(k, idx_unshuffle)

        #print("contrastive_loss: k.shape:", k.shape)  

        # CALCOLO COSINE SIMILARITY
        # similarità positiva: moltiplica matrice q per colonna corretta k
        # vettori normalizzati quindi prodotto [-1,1]
        # output colonna dim_batch*1, ogni riga è il singolo punteggio della serie
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        
        # similarità negativa: moltiplica la matrice q per la coda
        # output matrice dim_batch*dim_coda
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])

        # CALCOLO INFONCE
        # aggiunge colonna positiva all'inizio della matrice negativa
        # output matrice dim_batch*(dim_coda+1)
        # divide per temperatura softmax, differenze minime esplodono
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T
        del l_pos, l_neg

        # labels = lista di 0 di dim_batch, indica che per ogni serie nel batch la coppia positiva è la prima colonna
        # si calcola loss tra matrice e vettore labels
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device=device)
        loss = nn.CrossEntropyLoss().to(device=device)(logits, labels)
        del logits, labels

        """
        fromn moco-paper: 
            'we encode the queries and their corresponding keys, which form the positive sample pairs. 
            The negative samples are from the queue'
        """
        #print("contrastive_loss()", "minibatch loss value", loss)

        return loss, q, k

    def forward(self, im1, im2):
        # forward -> scorrono i dati in avanti, no backpropagation qui
        """
        Input:
            im_q: a batch of query images
            im_k: a batch of key images
        Output:
            loss
        """
        # print("ModelMoCoDeeplab forward:", type(im1))
        # print("ModelMoCoDeeplab forward:", im1.shape)

        # 1. aggiornamento pesi encoder_k
        with torch.no_grad():  # no gradient to keys
            self._momentum_update_key_encoder()

        # 2. contrastive loss: im_q e im_k passati agli encoder    
        # caso simmetrico: somma loss sar->ottico e ottico->sar
        if self.symmetric:  
            loss_12, q1, k2 = self.contrastive_loss(im1, im2)
            loss_21, q2, k1 = self.contrastive_loss(im2, im1)
            loss = loss_12 + loss_21
            k = torch.cat([k1, k2], dim=0)

        # caso standard loss sar->ottico
        else:  
            loss, q, k = self.contrastive_loss(im1, im2)

        # 3. inserimento nuovi vettori in coda
        self._dequeue_and_enqueue(k)

        # print("ModelMoCoUnet(nn.Module)", "minibatch loss value", loss)

        return loss



class MoCo2encoders_2d(nn.Module):
    """
    Build a MoCo model with: a query encoder, a key encoder, and a queue
    https://arxiv.org/abs/1911.05722
    """
 
    def __init__(
        self,
        base_encoder_q,
        base_encoder_k,
        dim: int = 128,             # dim vettore output
        K: int = 4096,             # queue size, k negativi
        m: float = 0.999,           # momentum
        T: float = 0.07,            # softmax temperature
        symmetric: bool = False,
        hidden_channels_dim: int = 64,
        simple_proj: bool = True,
        pool_grid: int = 1,         
        device='cuda',
    ) -> None:
        
        super(MoCo2encoders_2d, self).__init__()
 
        self.K = K
        self.m = m
        self.T = T
 
        # due encoder diversi, non più uguali
        self.encoder_q = base_encoder_q             # self.encoder_q = base_encoder(output_dim=dim, device=device)
        self.encoder_k = base_encoder_k             # self.encoder_k = base_encoder(output_dim=dim, device=device)
        self.symmetric = symmetric
 
        self.simple_proj = simple_proj
        self.pool_grid = pool_grid   
 
        # pesi encoder congelati, entrambi false, alleno solo MLP
        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_q.requires_grad = False
            param_k.requires_grad = False  
 
        # dimensione spazio latente 2D
        encoder_q_dim = self.encoder_q.output_dim
        encoder_k_dim = self.encoder_k.output_dim
 
        # pooling (batch, channels, 64, 64) -> (batch, channels, pool_grid, pool_grid), poi flatten in contrastive_loss
        # pool_grid=1 e'GAP, con pool_grid>1 patch divisa in pool_grid quadrati, poi flatten -> vettore = 64(canali)*pool_grid
        self.pool_q = nn.AdaptiveAvgPool2d(pool_grid)
        self.pool_k = nn.AdaptiveAvgPool2d(pool_grid)
 
        if simple_proj:
 
            proj_in_q = encoder_q_dim * pool_grid * pool_grid   
            proj_in_k = encoder_k_dim * pool_grid * pool_grid   
 
            self.proj_q = nn.Sequential(
                nn.Linear(proj_in_q, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()   # prova tanh
            )
            
            self.proj_k = nn.Sequential(
                nn.Linear(proj_in_k, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh(),  # prova tanh
            )
 
            # inizializzazione MLP q (predefinita pytorch), e copia pesi per k
            for param_proj_q, param_proj_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_proj_k.data.copy_(param_proj_q.data)  
                param_proj_k.requires_grad = False 
 
        else:
            # hidden_channels_dim //2
            self.conv_q = nn.Sequential(
                nn.Conv2d(encoder_q_dim, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),                  # dim 64->32, c 16->128 
                nn.BatchNorm2d(hidden_channels_dim//2),
                nn.ReLU(),
                
                #nn.Conv2d(hidden_channels_dim//4, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),            # dim 32->16, c 128->128
                #nn.BatchNorm2d(hidden_channels_dim//2),
                #nn.ReLU(),

                nn.Conv2d(hidden_channels_dim//2, hidden_channels_dim, kernel_size=3, stride=1, padding=1),            # dim 32->16, c 128->128
                nn.BatchNorm2d(hidden_channels_dim),
                nn.ReLU(),

                #MocoBottleneck(hidden_channels_dim),

                #nn.Conv2d(hidden_channels_dim, 64, kernel_size=1),                                   
                #nn.BatchNorm2d(64),
                #nn.ReLU(),
    
            )
            self.conv_k = nn.Sequential(
                nn.Conv2d(encoder_k_dim, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(hidden_channels_dim//2),
                nn.ReLU(),
                
                #nn.Conv2d(hidden_channels_dim//4, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),
                #nn.BatchNorm2d(hidden_channels_dim//2),
                #nn.ReLU(),

                nn.Conv2d(hidden_channels_dim//2, hidden_channels_dim, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(hidden_channels_dim),
                nn.ReLU(),

                #MocoBottleneck(hidden_channels_dim),

                #nn.Conv2d(hidden_channels_dim, 64, kernel_size=1),                                   
                #nn.BatchNorm2d(64),
                #nn.ReLU(),
                
            )
 
            proj_in = hidden_channels_dim * pool_grid * pool_grid   
            #proj_in = 64 * pool_grid * pool_grid   

            self.proj_q = nn.Sequential(
                nn.Linear(proj_in, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()
            )
            self.proj_k = nn.Sequential(
                nn.Linear(proj_in, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()
            )
 
            for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
                param_k.data.copy_(param_q.data)
                param_k.requires_grad = False
 
            for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_k.data.copy_(param_q.data)
                param_k.requires_grad = False
 
        
        # coda e indice
        # coda inizializzata con valore randomici distribuzione normale
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)                     # normalizzazione, ogni vettore = norma unitaria
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
 
    # @no_grad: blocco che non calcola i gradienti, risparmio memoria
    # peso(k) = peso(k)*m + peso(q)*(1-m)
    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        """
        Momentum update of the key encoder
        """
        if self.simple_proj:
            for param_q, param_k in zip(
                self.proj_q.parameters(), self.proj_k.parameters()
            ):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
        else:
            for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
            for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
    # aggiornamento coda con nuovi valori calcolati da momentum_encoder
    # la matrice dim*K non viene mai cancellata ma sovrascritta
    # se batch = 32 sovrascrivo i 32 vettori più vecchi della matrice
    # si sovrascrive da dove dice ptr
    # ptr = (ptr + batch_size) % self.K se la matrice finisce ptr torna a 0 -> coda circolare
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys) -> None:
        
        batch_size = keys.shape[0]
 
        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0 
 
        self.queue[:, ptr : ptr + batch_size] = keys.T
        # move pointer
        ptr = (ptr + batch_size) % self.K  
 
        self.queue_ptr[0] = ptr
 
    # disordino ordine chiavi k per non far barare batch_normalization
    # l'estrazione del dizionario viene gestito in loader.py in get_item
    # su una sola gpu non serve, di solito distribuisco il batch k su gpu diverse rispetto alla distribuzione del batch q
    @torch.no_grad()
    def _batch_shuffle_single_gpu(self, x):
    
        # idx_shuffle = torch.randperm(x.shape[0]).cuda()
        # idx_shuffle = torch.randperm(x['im1'].shape[0]).to(device=device)
        idx_shuffle = torch.randperm(x.shape[0]).to(device=device)
 
        # index for restoring
        idx_unshuffle = torch.argsort(idx_shuffle)
 
        x = x[idx_shuffle]
        # x['im2'] = x['im2'][idx_shuffle]
 
        return x, idx_unshuffle
 
    # riordine vettori, altrimenti non so confrontare coppie positive
    @torch.no_grad()
    def _batch_unshuffle_single_gpu(self, x, idx_unshuffle):
        
        return x[idx_unshuffle]
 
    # apprendimento
    # im_q, im_k = tensori 5D
    # q = matrice [dim_batch x dim (128)] di vettori del batch im_q processati da q_encoder
    def contrastive_loss(self, im_q, im_k):
        
        #print("im_q.type: ", type(im_q))
        # blocco no.grad non salvo valori per backpropagation
        with torch.no_grad():
            q = self.encoder_q(im_q)  
 
        if self.simple_proj:
            q = self.pool_q(q).flatten(1)
        else:
            q = self.conv_q(q) 
            q = self.pool_q(q).flatten(1)
 
        q = nn.functional.normalize(self.proj_q(q), dim=1)  
        #print("contrastive_loss: q.shape:", q.shape)    
 
        # encoder_k mescola chiavi, processa batch, riordina chiavi 
        # no gradient
        with torch.no_grad():  
            
            im_k_, idx_unshuffle = self._batch_shuffle_single_gpu(im_k)
            k = self.encoder_k(im_k_) 
 
            if self.simple_proj:
                k = self.pool_k(k).flatten(1) 
            else:   
                k = self.conv_k(k)   
                k = self.pool_k(k).flatten(1)
 
            k = nn.functional.normalize(self.proj_k(k), dim=1) 
 
            # riordina
            k = self._batch_unshuffle_single_gpu(k, idx_unshuffle)
 
        #print("contrastive_loss: k.shape:", k.shape)  
 
        # CALCOLO COSINE SIMILARITY
        # similarità positiva: moltiplica matrice q per colonna corretta k
        # vettori normalizzati quindi prodotto [-1,1]
        # output colonna dim_batch*1, ogni riga è il singolo punteggio della serie
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        
        # similarità negativa: moltiplica la matrice q per la coda
        # output matrice dim_batch*dim_coda
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
 
        # CALCOLO INFONCE
        # aggiunge colonna positiva all'inizio della matrice negativa
        # output matrice dim_batch*(dim_coda+1)
        # divide per temperatura softmax, differenze minime esplodono
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T
        del l_pos, l_neg
 
        # labels = lista di 0 di dim_batch, indica che per ogni serie nel batch la coppia positiva è la prima colonna
        # si calcola loss tra matrice e vettore labels
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device=device)
        loss = nn.CrossEntropyLoss().to(device=device)(logits, labels)
        del logits, labels
 
        """
        fromn moco-paper: 
            'we encode the queries and their corresponding keys, which form the positive sample pairs. 
            The negative samples are from the queue'
        """
        #print("contrastive_loss()", "minibatch loss value", loss)
 
        return loss, q, k
 
    def forward(self, im1, im2):
        # forward -> scorrono i dati in avanti, no backpropagation qui
        """
        Input:
            im_q: a batch of query images
            im_k: a batch of key images
        Output:
            loss
        """
        # print("ModelMoCoDeeplab forward:", type(im1))
        # print("ModelMoCoDeeplab forward:", im1.shape)
 
        # 1. aggiornamento pesi encoder_k
        with torch.no_grad():  # no gradient to keys
            self._momentum_update_key_encoder()
 
        # 2. contrastive loss: im_q e im_k passati agli encoder    
        # caso simmetrico: somma loss sar->ottico e ottico->sar
        if self.symmetric:  
            loss_12, q1, k2 = self.contrastive_loss(im1, im2)
            loss_21, q2, k1 = self.contrastive_loss(im2, im1)
            loss = loss_12 + loss_21
            k = torch.cat([k1, k2], dim=0)
 
        # caso standard loss sar->ottico
        else:  
            loss, q, k = self.contrastive_loss(im1, im2)
 
        # 3. inserimento nuovi vettori in coda
        self._dequeue_and_enqueue(k)
 
        # print("ModelMoCoUnet(nn.Module)", "minibatch loss value", loss)
 
        return loss     



class MoCo2encoders_2d_ev(nn.Module):
    """
    Build a MoCo model with: a query encoder, a key encoder, and a queue
    https://arxiv.org/abs/1911.05722
    """
 
    def __init__(
        self,
        base_encoder_q,
        base_encoder_k,
        dim: int = 128,             # dim vettore output
        K: int = 4096,             # queue size, k negativi
        m: float = 0.999,           # momentum
        T: float = 0.07,            # softmax temperature
        symmetric: bool = False,
        hidden_channels_dim: int = 64,
        simple_proj: bool = True,
        pool_grid: int = 1,         
        device='cuda',

        peso_stesso_evento: float = 1.0,
        n_eventi: int = 0,              # CODA EV: numero di eventi (indici 0..n_eventi-1)
        coda_evento: int = 0,           # CODA EV: key tenute per ogni evento (M), 0 = disattivata

        unfreeze: bool = False,
    ) -> None:
        
        super(MoCo2encoders_2d_ev, self).__init__()
 
        self.K = K
        self.m = m
        self.T = T
 
        # due encoder diversi, non più uguali
        self.encoder_q = base_encoder_q             # self.encoder_q = base_encoder(output_dim=dim, device=device)
        self.encoder_k = base_encoder_k             # self.encoder_k = base_encoder(output_dim=dim, device=device)
        self.symmetric = symmetric
 
        self.simple_proj = simple_proj
        self.pool_grid = pool_grid  
        self.peso_stesso_evento = peso_stesso_evento 

        self.coda_evento = coda_evento
        if coda_evento < 0:
            raise Exception(f"coda_evento deve essere >= 0, non {coda_evento}")
        if coda_evento > 0 and not n_eventi > 0:
            raise Exception("coda_evento > 0: serve n_eventi")
        if coda_evento > 0 and peso_stesso_evento == 0:
            raise Exception("coda_evento > 0 con peso_stesso_evento = 0: la coda dell'evento sarebbe tutta esclusa")

        self.unfreeze = unfreeze
 
        # pesi encoder congelati, entrambi false, alleno solo MLP
        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_q.requires_grad = False
            param_k.requires_grad = False  
 
        # dimensione spazio latente 2D
        encoder_q_dim = self.encoder_q.output_dim
        encoder_k_dim = self.encoder_k.output_dim
 
        # pooling (batch, channels, 64, 64) -> (batch, channels, pool_grid, pool_grid), poi flatten in contrastive_loss
        # pool_grid=1 e'GAP, con pool_grid>1 patch divisa in pool_grid quadrati, poi flatten -> vettore = 64(canali)*pool_grid
        self.pool_q = nn.AdaptiveAvgPool2d(pool_grid)
        self.pool_k = nn.AdaptiveAvgPool2d(pool_grid)
 
        if simple_proj:
 
            proj_in_q = encoder_q_dim * pool_grid * pool_grid   
            proj_in_k = encoder_k_dim * pool_grid * pool_grid   
 
            self.proj_q = nn.Sequential(
                nn.Linear(proj_in_q, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()   # prova tanh
            )
            
            self.proj_k = nn.Sequential(
                nn.Linear(proj_in_k, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh(),  # prova tanh
            )
 
            # inizializzazione MLP q (predefinita pytorch), e copia pesi per k
            for param_proj_q, param_proj_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_proj_k.data.copy_(param_proj_q.data)  
                param_proj_k.requires_grad = False 
 
        else:
            # hidden_channels_dim //2
            self.conv_q = nn.Sequential(
                nn.Conv2d(encoder_q_dim, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),                  # dim 64->32, c 16->128 
                nn.BatchNorm2d(hidden_channels_dim//2),
                nn.ReLU(),
                
                #nn.Conv2d(hidden_channels_dim//4, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),            # dim 32->16, c 128->128
                #nn.BatchNorm2d(hidden_channels_dim//2),
                #nn.ReLU(),

                nn.Conv2d(hidden_channels_dim//2, hidden_channels_dim, kernel_size=3, stride=1, padding=1),            # dim 32->16, c 128->128
                nn.BatchNorm2d(hidden_channels_dim),
                nn.ReLU(),

                #MocoBottleneck(hidden_channels_dim),

                #nn.Conv2d(hidden_channels_dim, 64, kernel_size=1),                                   
                #nn.BatchNorm2d(64),
                #nn.ReLU(),
    
            )
            self.conv_k = nn.Sequential(
                nn.Conv2d(encoder_k_dim, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(hidden_channels_dim//2),
                nn.ReLU(),
                
                #nn.Conv2d(hidden_channels_dim//4, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),
                #nn.BatchNorm2d(hidden_channels_dim//2),
                #nn.ReLU(),

                nn.Conv2d(hidden_channels_dim//2, hidden_channels_dim, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(hidden_channels_dim),
                nn.ReLU(),

                #MocoBottleneck(hidden_channels_dim),

                #nn.Conv2d(hidden_channels_dim, 64, kernel_size=1),                                   
                #nn.BatchNorm2d(64),
                #nn.ReLU(),
                
            )
 
            proj_in = hidden_channels_dim * pool_grid * pool_grid   
            #proj_in = 64 * pool_grid * pool_grid   

            self.proj_q = nn.Sequential(
                nn.Linear(proj_in, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()
            )
            self.proj_k = nn.Sequential(
                nn.Linear(proj_in, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()
            )
 
            for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
                param_k.data.copy_(param_q.data)
                param_k.requires_grad = False
 
            for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_k.data.copy_(param_q.data)
                param_k.requires_grad = False
 
        
        # coda e indice
        # coda inizializzata con valore randomici distribuzione normale
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)                     # normalizzazione, ogni vettore = norma unitaria
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

        # NEG: evento di ogni key nella coda; -1 = sconosciuto mai escluso
        self.register_buffer("queue_evento", torch.full((K,), -1, dtype=torch.long))

        if coda_evento > 0:
            self.register_buffer("queue_ev", torch.zeros(n_eventi, dim, coda_evento))
            self.register_buffer("queue_ev_ptr", torch.zeros(n_eventi, dtype=torch.long))
            self.register_buffer("queue_ev_serie", torch.full((n_eventi, coda_evento), -1, dtype=torch.long))
 
    # @no_grad: blocco che non calcola i gradienti, risparmio memoria
    # peso(k) = peso(k)*m + peso(q)*(1-m)
    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        """
        Momentum update of the key encoder
        """
        if self.simple_proj:
            for param_q, param_k in zip(
                self.proj_q.parameters(), self.proj_k.parameters()
            ):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
        else:
            for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
            for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
    # aggiornamento coda con nuovi valori calcolati da momentum_encoder
    # la matrice dim*K non viene mai cancellata ma sovrascritta
    # se batch = 32 sovrascrivo i 32 vettori più vecchi della matrice
    # si sovrascrive da dove dice ptr
    # ptr = (ptr + batch_size) % self.K se la matrice finisce ptr torna a 0 -> coda circolare
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys, ev=None, idx=None) -> None:
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)

        if not self.K % batch_size == 0:
            raise Exception(f"coda ({self.K}) no multiplo del batch ({batch_size})")

        self.queue[:, ptr : ptr + batch_size] = keys.T

        if ev is not None:
            self.queue_evento[ptr : ptr + batch_size] = ev
        ptr = (ptr + batch_size) % self.K
        self.queue_ptr[0] = ptr

        # CODA EV: ogni key va anche nella coda del suo evento, sovrascrivendo la più vecchia
        if self.coda_evento > 0:
            if ev is None or idx is None:
                raise Exception("coda per evento: servono evento e indice di ogni serie")
            for j in range(batch_size):
                e = int(ev[j])
                p = int(self.queue_ev_ptr[e])
                self.queue_ev[e, :, p] = keys[j]
                self.queue_ev_serie[e, p] = idx[j]
                self.queue_ev_ptr[e] = (p + 1) % self.coda_evento
 
    # disordino ordine chiavi k per non far barare batch_normalization
    # l'estrazione del dizionario viene gestito in loader.py in get_item
    # su una sola gpu non serve, di solito distribuisco il batch k su gpu diverse rispetto alla distribuzione del batch q
    @torch.no_grad()
    def _batch_shuffle_single_gpu(self, x):
    
        # idx_shuffle = torch.randperm(x.shape[0]).cuda()
        # idx_shuffle = torch.randperm(x['im1'].shape[0]).to(device=device)
        idx_shuffle = torch.randperm(x.shape[0]).to(device=device)
 
        # index for restoring
        idx_unshuffle = torch.argsort(idx_shuffle)
 
        x = x[idx_shuffle]
        # x['im2'] = x['im2'][idx_shuffle]
 
        return x, idx_unshuffle
 
    # riordine vettori, altrimenti non so confrontare coppie positive
    @torch.no_grad()
    def _batch_unshuffle_single_gpu(self, x, idx_unshuffle):
        
        return x[idx_unshuffle]
 
    # apprendimento
    # im_q, im_k = tensori 5D
    # q = matrice [dim_batch x dim (128)] di vettori del batch im_q processati da q_encoder
    def contrastive_loss(self, im_q, im_k, ev=None, idx=None):
        
        #print("im_q.type: ", type(im_q))
        # blocco no.grad non salvo valori per backpropagation
        if self.unfreeze:
            q = self.encoder_q(im_q)
        else:    
            with torch.no_grad():
                q = self.encoder_q(im_q)  
 
        if self.simple_proj:
            q = self.pool_q(q).flatten(1)
        else:
            q = self.conv_q(q) 
            q = self.pool_q(q).flatten(1)
 
        q = nn.functional.normalize(self.proj_q(q), dim=1)  
        #print("contrastive_loss: q.shape:", q.shape)    
 
        # encoder_k mescola chiavi, processa batch, riordina chiavi 
        # no gradient
        with torch.no_grad():  
            
            im_k_, idx_unshuffle = self._batch_shuffle_single_gpu(im_k)
            k = self.encoder_k(im_k_) 
 
            if self.simple_proj:
                k = self.pool_k(k).flatten(1) 
            else:   
                k = self.conv_k(k)   
                k = self.pool_k(k).flatten(1)
 
            k = nn.functional.normalize(self.proj_k(k), dim=1) 
 
            # riordina
            k = self._batch_unshuffle_single_gpu(k, idx_unshuffle)
 
        #print("contrastive_loss: k.shape:", k.shape)  
 
        # CALCOLO COSINE SIMILARITY
        # similarità positiva: moltiplica matrice q per colonna corretta k
        # vettori normalizzati quindi prodotto [-1,1]
        # output colonna dim_batch*1, ogni riga è il singolo punteggio della serie
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
        l_ev = None

        if self.coda_evento > 0:
            if ev is None or idx is None:
                raise Exception("coda per evento: servono evento e indice di ogni serie")

            # coda globale: tolte le key dello stesso evento (arrivano già dalla coda dell'evento)
            stesso = ev[:, None] == self.queue_evento[None, :]
            l_neg = l_neg.masked_fill(stesso, float("-inf"))

            # coda dell'evento: fino a M negativi dello stesso evento per ogni query
            Q_ev = self.queue_ev[ev].clone().detach()                          # (N, dim, M)
            l_ev = torch.einsum('nc,ncm->nm', [q, Q_ev])                        # (N, M)
            serie_ev = self.queue_ev_serie[ev]                                  # (N, M)
            non_valide = (serie_ev == -1) | (serie_ev == idx[:, None])          # vuote o della serie stessa
            if self.peso_stesso_evento != 1.0:
                l_ev = l_ev + self.T * math.log(self.peso_stesso_evento)        # T*log: dopo /T resta log(peso)
            l_ev = l_ev.masked_fill(non_valide, float("-inf"))

        elif self.peso_stesso_evento != 1.0:
            # NEG: peso dei negativi dello stesso evento nella coda globale (0 = esclusi)
            if ev is None:
                raise Exception("peso_stesso_evento: serve l'indice dell'evento di ogni serie")
            stesso = ev[:, None] == self.queue_evento[None, :]
            if self.peso_stesso_evento == 0:
                l_neg = l_neg.masked_fill(stesso, float("-inf"))
            else:
                l_neg = l_neg + stesso.to(l_neg.dtype) * (self.T * math.log(self.peso_stesso_evento))   # CORRETTO

        # DEBUG: similarità del positivo, dei negativi globali e di quelli dello stesso evento
        self._n_debug = getattr(self, "_n_debug", 0) + 1
        if self._n_debug % 100 == 0:
            with torch.no_grad():
                s_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()]).float()
                msg = f"DEBUG pos {l_pos.float().mean().item():.3f} | neg {s_neg.mean().item():.3f}"
                if self.coda_evento > 0:
                    valide = ~non_valide
                    s_ev = torch.einsum('nc,ncm->nm', [q, Q_ev]).float()
                    msg += (f" | coda evento: {valide.sum(1).float().mean().item():.1f} valide per query, "
                            f"similarità {s_ev[valide].mean().item() if valide.any() else float('nan'):.3f}")
                elif ev is not None:
                    st = ev[:, None] == self.queue_evento[None, :]
                    msg += (f" | stesso evento: {st.sum(1).float().mean().item():.1f} per query, "
                            f"similarità {s_neg[st].mean().item() if st.any() else float('nan'):.3f}")
                print(msg, flush=True)

        # INFONCE: positivo in colonna 0, poi coda globale, poi (se c'è) coda dell'evento
        logits = torch.cat([l_pos, l_neg] if l_ev is None else [l_pos, l_neg, l_ev], dim=1)
        logits /= self.T
        del l_pos, l_neg, l_ev

        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device=device)
        loss = nn.CrossEntropyLoss().to(device=device)(logits, labels)
        del logits, labels

        return loss, q, k
 
    def forward(self, im1, im2, ev=None, idx=None):
        with torch.no_grad():
            self._momentum_update_key_encoder()

        if self.symmetric:
            loss_12, q1, k2 = self.contrastive_loss(im1, im2, ev, idx)
            loss_21, q2, k1 = self.contrastive_loss(im2, im1, ev, idx)
            loss = loss_12 + loss_21
            k = torch.cat([k1, k2], dim=0)
            ev_coda = torch.cat([ev, ev], dim=0) if ev is not None else None
            idx_coda = torch.cat([idx, idx], dim=0) if idx is not None else None
        else:
            loss, q, k = self.contrastive_loss(im1, im2, ev, idx)
            ev_coda, idx_coda = ev, idx

        self._dequeue_and_enqueue(k, ev_coda, idx_coda)
        return loss




class MoCo2encoders_Bot(nn.Module):
    """
    Build a MoCo model with: a query encoder, a key encoder, and a queue
    https://arxiv.org/abs/1911.05722
    """
 
    def __init__(
        self,
        base_encoder_q,
        base_encoder_k,
        dim: int = 128,             # dim vettore output
        K: int = 4096,             # queue size, k negativi
        m: float = 0.999,           # momentum
        T: float = 0.07,            # softmax temperature
        symmetric: bool = False,
        hidden_channels_dim: int = 64,
        simple_proj: bool = True,
        pool_grid: int = 1,         
        device='cuda',
    ) -> None:
        
        super(MoCo2encoders_Bot, self).__init__()
 
        self.K = K
        self.m = m
        self.T = T
 
        # due encoder diversi, non più uguali
        self.encoder_q = base_encoder_q             # self.encoder_q = base_encoder(output_dim=dim, device=device)
        self.encoder_k = base_encoder_k             # self.encoder_k = base_encoder(output_dim=dim, device=device)
        self.symmetric = symmetric
 
        self.simple_proj = simple_proj
        self.pool_grid = pool_grid   
 
        # pesi encoder congelati, entrambi false, alleno solo MLP
        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_q.requires_grad = False
            param_k.requires_grad = False  
 
        # dimensione spazio latente 2D
        encoder_q_dim = self.encoder_q.output_dim
        encoder_k_dim = self.encoder_k.output_dim
 
        # pooling (batch, channels, 64, 64) -> (batch, channels, pool_grid, pool_grid), poi flatten in contrastive_loss
        # pool_grid=1 e'GAP, con pool_grid>1 patch divisa in pool_grid quadrati, poi flatten -> vettore = 64(canali)*pool_grid
        self.pool_q = nn.AdaptiveAvgPool2d(pool_grid)
        self.pool_k = nn.AdaptiveAvgPool2d(pool_grid)
 
        if simple_proj:
 
            proj_in_q = encoder_q_dim * pool_grid * pool_grid   
            proj_in_k = encoder_k_dim * pool_grid * pool_grid   
 
            self.proj_q = nn.Sequential(
                nn.Linear(proj_in_q, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()   # prova tanh
            )
            
            self.proj_k = nn.Sequential(
                nn.Linear(proj_in_k, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh(),  # prova tanh
            )
 
            # inizializzazione MLP q (predefinita pytorch), e copia pesi per k
            for param_proj_q, param_proj_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_proj_k.data.copy_(param_proj_q.data)  
                param_proj_k.requires_grad = False 
 
        else:
            # hidden_channels_dim //2
            self.conv_q = nn.Sequential(
                MocoBottleneckProj(encoder_q_dim, hidden_channels_dim//2, reduction=2),
                MocoBottleneck(hidden_channels_dim//2, reduction=2),

                
                MocoBottleneckProj(hidden_channels_dim//2, hidden_channels_dim, reduction=4),
                MocoBottleneck(hidden_channels_dim),
                #MocoBottleneck(hidden_channels_dim),
    
            )
            self.conv_k = nn.Sequential(
                MocoBottleneckProj(encoder_k_dim, hidden_channels_dim//2, reduction=2),
                MocoBottleneck(hidden_channels_dim//2, reduction=2),

                MocoBottleneckProj(hidden_channels_dim//2, hidden_channels_dim, reduction=4),
                MocoBottleneck(hidden_channels_dim),
                #MocoBottleneck(hidden_channels_dim),
                
            )
 
            proj_in = hidden_channels_dim * pool_grid * pool_grid   
            #proj_in = 64 * pool_grid * pool_grid   

            self.proj_q = nn.Sequential(
                nn.Linear(proj_in, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()
            )
            self.proj_k = nn.Sequential(
                nn.Linear(proj_in, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()
            )
 
            for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
                param_k.data.copy_(param_q.data)
                param_k.requires_grad = False
 
            for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_k.data.copy_(param_q.data)
                param_k.requires_grad = False
 
        
        # coda e indice
        # coda inizializzata con valore randomici distribuzione normale
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)                     # normalizzazione, ogni vettore = norma unitaria
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
 
    # @no_grad: blocco che non calcola i gradienti, risparmio memoria
    # peso(k) = peso(k)*m + peso(q)*(1-m)
    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        """
        Momentum update of the key encoder
        """
        if self.simple_proj:
            for param_q, param_k in zip(
                self.proj_q.parameters(), self.proj_k.parameters()
            ):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
        else:
            for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
            for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
    # aggiornamento coda con nuovi valori calcolati da momentum_encoder
    # la matrice dim*K non viene mai cancellata ma sovrascritta
    # se batch = 32 sovrascrivo i 32 vettori più vecchi della matrice
    # si sovrascrive da dove dice ptr
    # ptr = (ptr + batch_size) % self.K se la matrice finisce ptr torna a 0 -> coda circolare
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys) -> None:
        
        batch_size = keys.shape[0]
 
        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0 
 
        self.queue[:, ptr : ptr + batch_size] = keys.T
        # move pointer
        ptr = (ptr + batch_size) % self.K  
 
        self.queue_ptr[0] = ptr
 
    # disordino ordine chiavi k per non far barare batch_normalization
    # l'estrazione del dizionario viene gestito in loader.py in get_item
    # su una sola gpu non serve, di solito distribuisco il batch k su gpu diverse rispetto alla distribuzione del batch q
    @torch.no_grad()
    def _batch_shuffle_single_gpu(self, x):
    
        # idx_shuffle = torch.randperm(x.shape[0]).cuda()
        # idx_shuffle = torch.randperm(x['im1'].shape[0]).to(device=device)
        idx_shuffle = torch.randperm(x.shape[0]).to(device=device)
 
        # index for restoring
        idx_unshuffle = torch.argsort(idx_shuffle)
 
        x = x[idx_shuffle]
        # x['im2'] = x['im2'][idx_shuffle]
 
        return x, idx_unshuffle
 
    # riordine vettori, altrimenti non so confrontare coppie positive
    @torch.no_grad()
    def _batch_unshuffle_single_gpu(self, x, idx_unshuffle):
        
        return x[idx_unshuffle]
 
    # apprendimento
    # im_q, im_k = tensori 5D
    # q = matrice [dim_batch x dim (128)] di vettori del batch im_q processati da q_encoder
    def contrastive_loss(self, im_q, im_k):
        
        #print("im_q.type: ", type(im_q))
        # blocco no.grad non salvo valori per backpropagation
        with torch.no_grad():
            q = self.encoder_q(im_q)  
 
        if self.simple_proj:
            q = self.pool_q(q).flatten(1)
        else:
            q = self.conv_q(q) 
            q = self.pool_q(q).flatten(1)
 
        q = nn.functional.normalize(self.proj_q(q), dim=1)  
        #print("contrastive_loss: q.shape:", q.shape)    
 
        # encoder_k mescola chiavi, processa batch, riordina chiavi 
        # no gradient
        with torch.no_grad():  
            
            im_k_, idx_unshuffle = self._batch_shuffle_single_gpu(im_k)
            k = self.encoder_k(im_k_) 
 
            if self.simple_proj:
                k = self.pool_k(k).flatten(1) 
            else:   
                k = self.conv_k(k)   
                k = self.pool_k(k).flatten(1)
 
            k = nn.functional.normalize(self.proj_k(k), dim=1) 
 
            # riordina
            k = self._batch_unshuffle_single_gpu(k, idx_unshuffle)
 
        #print("contrastive_loss: k.shape:", k.shape)  
 
        # CALCOLO COSINE SIMILARITY
        # similarità positiva: moltiplica matrice q per colonna corretta k
        # vettori normalizzati quindi prodotto [-1,1]
        # output colonna dim_batch*1, ogni riga è il singolo punteggio della serie
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        
        # similarità negativa: moltiplica la matrice q per la coda
        # output matrice dim_batch*dim_coda
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
 
        # CALCOLO INFONCE
        # aggiunge colonna positiva all'inizio della matrice negativa
        # output matrice dim_batch*(dim_coda+1)
        # divide per temperatura softmax, differenze minime esplodono
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T
        del l_pos, l_neg
 
        # labels = lista di 0 di dim_batch, indica che per ogni serie nel batch la coppia positiva è la prima colonna
        # si calcola loss tra matrice e vettore labels
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device=device)
        loss = nn.CrossEntropyLoss().to(device=device)(logits, labels)
        del logits, labels
 
        """
        fromn moco-paper: 
            'we encode the queries and their corresponding keys, which form the positive sample pairs. 
            The negative samples are from the queue'
        """
        #print("contrastive_loss()", "minibatch loss value", loss)
 
        return loss, q, k
 
    def forward(self, im1, im2):
        # forward -> scorrono i dati in avanti, no backpropagation qui
        """
        Input:
            im_q: a batch of query images
            im_k: a batch of key images
        Output:
            loss
        """
        # print("ModelMoCoDeeplab forward:", type(im1))
        # print("ModelMoCoDeeplab forward:", im1.shape)
 
        # 1. aggiornamento pesi encoder_k
        with torch.no_grad():  # no gradient to keys
            self._momentum_update_key_encoder()
 
        # 2. contrastive loss: im_q e im_k passati agli encoder    
        # caso simmetrico: somma loss sar->ottico e ottico->sar
        if self.symmetric:  
            loss_12, q1, k2 = self.contrastive_loss(im1, im2)
            loss_21, q2, k1 = self.contrastive_loss(im2, im1)
            loss = loss_12 + loss_21
            k = torch.cat([k1, k2], dim=0)
 
        # caso standard loss sar->ottico
        else:  
            loss, q, k = self.contrastive_loss(im1, im2)
 
        # 3. inserimento nuovi vettori in coda
        self._dequeue_and_enqueue(k)
 
        # print("ModelMoCoUnet(nn.Module)", "minibatch loss value", loss)
 
        return loss 


class MoCo2encoders_ms(nn.Module):
    """
    MoCo della v5 (testa a due conv) con Mean-Shifted Contrastive loss:
    la loss lavora sulle direzioni rispetto al centro delle feature normali, non rispetto all'origine.
    Reiss & Hoshen, "Mean-Shifted Contrastive Loss for Anomaly Detection", AAAI 2023
    """

    def __init__(
        self,
        base_encoder_q,
        base_encoder_k,
        dim: int = 128,                 # dim vettore output
        K: int = 4096,                  # dimensione della coda
        m: float = 0.999,               # momentum
        T: float = 0.07,                # temperatura
        hidden_channels_dim: int = 128, # canali in uscita dalle conv della testa
        pool_grid: int = 4,             # griglia del pooling
    ) -> None:

        super().__init__()

        self.K = K
        self.m = m
        self.T = T
        self.pool_grid = pool_grid
        self.simple_proj = False                    # per compatibilità con gli handler (embed usa model.simple_proj)

        # encoder congelati
        self.encoder_q = base_encoder_q             # ottico
        self.encoder_k = base_encoder_k             # sar
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_q.requires_grad = False
            param_k.requires_grad = False

        encoder_q_dim = self.encoder_q.output_dim
        encoder_k_dim = self.encoder_k.output_dim

        # pooling (B, c, 64, 64) -> (B, c, pool_grid, pool_grid)
        self.pool_q = nn.AdaptiveAvgPool2d(pool_grid)
        self.pool_k = nn.AdaptiveAvgPool2d(pool_grid)

        # testa convoluzionale (v5): 16 -> c/2 -> c, risoluzione 64x64 invariata
        self.conv_q = nn.Sequential(
            nn.Conv2d(encoder_q_dim, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_channels_dim//2),
            nn.ReLU(),

            nn.Conv2d(hidden_channels_dim//2, hidden_channels_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_channels_dim),
            nn.ReLU(),
        )
        self.conv_k = nn.Sequential(
            nn.Conv2d(encoder_k_dim, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_channels_dim//2),
            nn.ReLU(),

            nn.Conv2d(hidden_channels_dim//2, hidden_channels_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_channels_dim),
            nn.ReLU(),
        )

        # proiettori
        proj_in = hidden_channels_dim * pool_grid * pool_grid
        self.proj_q = nn.Sequential(
            nn.Linear(proj_in, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.proj_k = nn.Sequential(
            nn.Linear(proj_in, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

        # rami k: stessi pesi iniziali dei rami q, aggiornati solo con il momentum
        for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        # coda: chiavi sar (già spostate rispetto al centro) di altre serie
        self.register_buffer("queue", nn.functional.normalize(torch.randn(dim, K), dim=0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

        # NUOVO: centri delle feature normali, uno per modalità (calcolati prima del training, poi fissi)
        self.register_buffer("center_q", torch.zeros(dim))
        self.register_buffer("center_k", torch.zeros(dim))

    # NUOVO: vettori globali normalizzati, senza spostamento (servono per calcolare i centri)
    def features_q(self, im_q):
        z = self.conv_q(self.encoder_q(im_q))
        return nn.functional.normalize(self.proj_q(self.pool_q(z).flatten(1)), dim=1)

    def features_k(self, im_k):
        z = self.conv_k(self.encoder_k(im_k))
        return nn.functional.normalize(self.proj_k(self.pool_k(z).flatten(1)), dim=1)

    # NUOVO: spostamento rispetto al centro, poi di nuovo sulla sfera
    @staticmethod
    def mean_shift(v, center):
        return nn.functional.normalize(v - center, dim=1)

    # NUOVO: imposta i centri, calcolati dall'handler sulle serie normali di train
    @torch.no_grad()
    def set_centers(self, center_q, center_k) -> None:
        self.center_q.copy_(center_q)
        self.center_k.copy_(center_k)

    # NUOVO: svuota la coda (le chiavi vecchie non erano spostate rispetto al centro)
    @torch.no_grad()
    def reset_queue(self) -> None:
        self.queue.copy_(nn.functional.normalize(torch.randn_like(self.queue), dim=0))
        self.queue_ptr.zero_()

    # peso(k) = peso(k) * m + peso(q) * (1 - m)
    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)

        for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)

    # coda circolare: sovrascrive i vettori più vecchi
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys) -> None:
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0
        self.queue[:, ptr:ptr + batch_size] = keys.T
        self.queue_ptr[0] = (ptr + batch_size) % self.K

    # mescola il batch delle chiavi (per la batchnorm) e restituisce l'indice per riordinarlo
    @torch.no_grad()
    def _batch_shuffle(self, x):
        idx_shuffle = torch.randperm(x.shape[0], device=x.device)
        idx_unshuffle = torch.argsort(idx_shuffle)
        return x[idx_shuffle], idx_unshuffle

    def contrastive_loss(self, im_q, im_k):

        # ramo ottico (query): gradiente solo sulla testa
        with torch.no_grad():
            z_q = self.encoder_q(im_q)
        q = self.pool_q(self.conv_q(z_q)).flatten(1)
        q = nn.functional.normalize(self.proj_q(q), dim=1)
        q = self.mean_shift(q, self.center_q)                               # NUOVO: direzione rispetto al centro

        # ramo sar (chiave): nessun gradiente
        with torch.no_grad():
            im_k_, idx_unshuffle = self._batch_shuffle(im_k)
            k = self.pool_k(self.conv_k(self.encoder_k(im_k_))).flatten(1)
            k = nn.functional.normalize(self.proj_k(k), dim=1)
            k = self.mean_shift(k, self.center_k)                           # NUOVO: direzione rispetto al centro
            k = k[idx_unshuffle]

        # infonce: positivo = stessa serie, negativi = coda
        l_pos = (q * k).sum(dim=1, keepdim=True)                            # (B, 1)
        l_neg = q @ self.queue.clone().detach()                             # (B, K)
        logits = torch.cat([l_pos, l_neg], dim=1) / self.T
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        loss = nn.functional.cross_entropy(logits, labels)

        return loss, q, k

    def forward(self, im_q, im_k):
        # 1. aggiornamento dei rami k
        with torch.no_grad():
            self._momentum_update_key_encoder()

        # 2. loss
        loss, q, k = self.contrastive_loss(im_q, im_k)

        # 3. nuove chiavi (spostate) nella coda
        self._dequeue_and_enqueue(k)

        return loss    




class MoCo2encoders_ms_pre(nn.Module):                                                 
    """
    MoCo della v5 (testa a due conv) con Mean-Shifted Contrastive loss applicata a pre_proj
    (uscita di conv + pooling), senza proiettore.
    """

    def __init__(
        self,
        base_encoder_q,
        base_encoder_k,
        dim: int = 128,                 
        m: float = 0.999,
        T: float = 0.07,
        K: int = 4096,
        hidden_channels_dim: int = 128,
        pool_grid: int = 4,
        center_m: float = 0.99,
    ) -> None:

        super().__init__()

        self.K = K
        self.m = m
        self.T = T
        self.pool_grid = pool_grid
        self.simple_proj = False
        self.center_m = center_m

        self.encoder_q = base_encoder_q
        self.encoder_k = base_encoder_k
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_q.requires_grad = False
            param_k.requires_grad = False

        encoder_q_dim = self.encoder_q.output_dim
        encoder_k_dim = self.encoder_k.output_dim

        self.pool_q = nn.AdaptiveAvgPool2d(pool_grid)
        self.pool_k = nn.AdaptiveAvgPool2d(pool_grid)

        self.conv_q = nn.Sequential(
            nn.Conv2d(encoder_q_dim, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_channels_dim//2),
            nn.ReLU(),
            nn.Conv2d(hidden_channels_dim//2, hidden_channels_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_channels_dim),
            nn.ReLU(),
        )
        self.conv_k = nn.Sequential(
            nn.Conv2d(encoder_k_dim, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_channels_dim//2),
            nn.ReLU(),
            nn.Conv2d(hidden_channels_dim//2, hidden_channels_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_channels_dim),
            nn.ReLU(),
        )

        # proiettori: non usati nella loss, tenuti solo per poter caricare i pesi della v5   
        proj_in = hidden_channels_dim * pool_grid * pool_grid
        self.proj_q = nn.Sequential(nn.Linear(proj_in, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.proj_k = nn.Sequential(nn.Linear(proj_in, dim), nn.ReLU(), nn.Linear(dim, dim))
        for p in list(self.proj_q.parameters()) + list(self.proj_k.parameters()):         
            p.requires_grad = False

        for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        self.feat_dim = proj_in                                                          

        # coda e centri nello spazio di pre_proj                                        
        self.register_buffer("queue2", nn.functional.normalize(torch.randn(self.feat_dim, K), dim=0))
        self.register_buffer("queue2_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("center_q", torch.zeros(self.feat_dim))
        self.register_buffer("center_k", torch.zeros(self.feat_dim))

    # pre_proj normalizzato, senza spostamento (serve per calcolare i centri)            
    def features_q(self, im_q):
        return nn.functional.normalize(self.pool_q(self.conv_q(self.encoder_q(im_q))).flatten(1), dim=1)

    def features_k(self, im_k):
        return nn.functional.normalize(self.pool_k(self.conv_k(self.encoder_k(im_k))).flatten(1), dim=1)

    @staticmethod
    def mean_shift(v, center):
        return nn.functional.normalize(v - center, dim=1)

    @torch.no_grad()
    def set_centers(self, center_q, center_k) -> None:
        self.center_q.copy_(center_q)
        self.center_k.copy_(center_k)

    @torch.no_grad()
    def reset_queue(self) -> None:
        self.queue2.copy_(nn.functional.normalize(torch.randn_like(self.queue2), dim=0))
        self.queue2_ptr.zero_()

    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:                                       
        for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys) -> None:
        batch_size = keys.shape[0]
        ptr = int(self.queue2_ptr)
        assert self.K % batch_size == 0
        self.queue2[:, ptr:ptr + batch_size] = keys.T
        self.queue2_ptr[0] = (ptr + batch_size) % self.K

    @torch.no_grad()
    def _batch_shuffle(self, x):
        idx_shuffle = torch.randperm(x.shape[0], device=x.device)
        return x[idx_shuffle], torch.argsort(idx_shuffle)

    def contrastive_loss(self, im_q, im_k):

        # ottico: pre_proj normalizzato e spostato rispetto al centro                      
        with torch.no_grad():
            z_q = self.encoder_q(im_q)
        q = nn.functional.normalize(self.pool_q(self.conv_q(z_q)).flatten(1), dim=1)
        with torch.no_grad():                                                   
            if self.training and self.center_m < 1.0:
                self.center_q.mul_(self.center_m).add_(q.detach().mean(0), alpha=1 - self.center_m)

        q = self.mean_shift(q, self.center_q)

        # sar: idem, senza gradiente                                                        
        with torch.no_grad():
            im_k_, idx_unshuffle = self._batch_shuffle(im_k)
            k = nn.functional.normalize(self.pool_k(self.conv_k(self.encoder_k(im_k_))).flatten(1), dim=1)
            if self.training and self.center_m < 1.0:                           
                self.center_k.mul_(self.center_m).add_(k.mean(0), alpha=1 - self.center_m)
            k = self.mean_shift(k, self.center_k)
            k = k[idx_unshuffle]

        l_pos = (q * k).sum(dim=1, keepdim=True)
        l_neg = q @ self.queue2.clone().detach()
        logits = torch.cat([l_pos, l_neg], dim=1) / self.T
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        return nn.functional.cross_entropy(logits, labels), q, k

    def forward(self, im_q, im_k):
        with torch.no_grad():
            self._momentum_update_key_encoder()
        loss, q, k = self.contrastive_loss(im_q, im_k)
        self._dequeue_and_enqueue(k)
        return loss


    
class MoCo2encoders_2d_ev_ms(nn.Module):
    """
    Build a MoCo model with: a query encoder, a key encoder, and a queue
    https://arxiv.org/abs/1911.05722
    """
 
    def __init__(
        self,
        base_encoder_q,
        base_encoder_k,
        dim: int = 128,             # dim vettore output
        K: int = 4096,             # queue size, k negativi
        m: float = 0.999,           # momentum
        T: float = 0.07,            # softmax temperature
        symmetric: bool = False,
        hidden_channels_dim: int = 64,
        simple_proj: bool = True,
        pool_grid: int = 1,         
        device='cuda',

        peso_stesso_evento: float = 1.0,
        n_eventi: int = 0,              # CODA EV: numero di eventi (indici 0..n_eventi-1)
        coda_evento: int = 0,           # CODA EV: key tenute per ogni evento (M), 0 = disattivata

        unfreeze: bool = False,
        mean_shift: bool = False,       # MS: loss sugli angoli attorno al centro, su pre_proj mediato a 1x1
    ) -> None:
        
        super(MoCo2encoders_2d_ev_ms, self).__init__()
 
        self.K = K
        self.m = m
        self.T = T
 
        # due encoder diversi, non più uguali
        self.encoder_q = base_encoder_q             # self.encoder_q = base_encoder(output_dim=dim, device=device)
        self.encoder_k = base_encoder_k             # self.encoder_k = base_encoder(output_dim=dim, device=device)
        self.symmetric = symmetric
 
        self.simple_proj = simple_proj
        self.pool_grid = pool_grid  
        self.peso_stesso_evento = peso_stesso_evento 

        self.coda_evento = coda_evento
        if coda_evento < 0:
            raise Exception(f"coda_evento deve essere >= 0, non {coda_evento}")
        if coda_evento > 0 and not n_eventi > 0:
            raise Exception("coda_evento > 0: serve n_eventi")
        if coda_evento > 0 and peso_stesso_evento == 0:
            raise Exception("coda_evento > 0 con peso_stesso_evento = 0: la coda dell'evento sarebbe tutta esclusa")

        self.unfreeze = unfreeze

        self.mean_shift = mean_shift
        if mean_shift and simple_proj:
            raise Exception("mean_shift: serve la testa con le conv (simple_proj = False)")
        if mean_shift and not dim == hidden_channels_dim:
            raise Exception(f"mean_shift: la coda ha {dim} dimensioni, pre_proj ne ha {hidden_channels_dim}: devono coincidere")
 
        # pesi encoder congelati, entrambi false, alleno solo MLP
        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_q.requires_grad = False
            param_k.requires_grad = False  
 
        # dimensione spazio latente 2D
        encoder_q_dim = self.encoder_q.output_dim
        encoder_k_dim = self.encoder_k.output_dim
 
        # pooling (batch, channels, 64, 64) -> (batch, channels, pool_grid, pool_grid), poi flatten in contrastive_loss
        # pool_grid=1 e'GAP, con pool_grid>1 patch divisa in pool_grid quadrati, poi flatten -> vettore = 64(canali)*pool_grid
        self.pool_q = nn.AdaptiveAvgPool2d(pool_grid)
        self.pool_k = nn.AdaptiveAvgPool2d(pool_grid)
 
        if simple_proj:
 
            proj_in_q = encoder_q_dim * pool_grid * pool_grid   
            proj_in_k = encoder_k_dim * pool_grid * pool_grid   
 
            self.proj_q = nn.Sequential(
                nn.Linear(proj_in_q, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()   # prova tanh
            )
            
            self.proj_k = nn.Sequential(
                nn.Linear(proj_in_k, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh(),  # prova tanh
            )
 
            # inizializzazione MLP q (predefinita pytorch), e copia pesi per k
            for param_proj_q, param_proj_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_proj_k.data.copy_(param_proj_q.data)  
                param_proj_k.requires_grad = False 
 
        else:
            # hidden_channels_dim //2
            self.conv_q = nn.Sequential(
                nn.Conv2d(encoder_q_dim, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),                  # dim 64->32, c 16->128 
                nn.BatchNorm2d(hidden_channels_dim//2),
                nn.ReLU(),
                
                #nn.Conv2d(hidden_channels_dim//4, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),            # dim 32->16, c 128->128
                #nn.BatchNorm2d(hidden_channels_dim//2),
                #nn.ReLU(),

                nn.Conv2d(hidden_channels_dim//2, hidden_channels_dim, kernel_size=3, stride=1, padding=1),            # dim 32->16, c 128->128
                nn.BatchNorm2d(hidden_channels_dim),
                nn.ReLU(),

                #MocoBottleneck(hidden_channels_dim),

                #nn.Conv2d(hidden_channels_dim, 64, kernel_size=1),                                   
                #nn.BatchNorm2d(64),
                #nn.ReLU(),
    
            )
            self.conv_k = nn.Sequential(
                nn.Conv2d(encoder_k_dim, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(hidden_channels_dim//2),
                nn.ReLU(),
                
                #nn.Conv2d(hidden_channels_dim//4, hidden_channels_dim//2, kernel_size=3, stride=1, padding=1),
                #nn.BatchNorm2d(hidden_channels_dim//2),
                #nn.ReLU(),

                nn.Conv2d(hidden_channels_dim//2, hidden_channels_dim, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(hidden_channels_dim),
                nn.ReLU(),

                #MocoBottleneck(hidden_channels_dim),

                #nn.Conv2d(hidden_channels_dim, 64, kernel_size=1),                                   
                #nn.BatchNorm2d(64),
                #nn.ReLU(),
                
            )
 
            proj_in = hidden_channels_dim * pool_grid * pool_grid   
            #proj_in = 64 * pool_grid * pool_grid   

            self.proj_q = nn.Sequential(
                nn.Linear(proj_in, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()
            )
            self.proj_k = nn.Sequential(
                nn.Linear(proj_in, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()
            )
 
            for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
                param_k.data.copy_(param_q.data)
                param_k.requires_grad = False
 
            for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_k.data.copy_(param_q.data)
                param_k.requires_grad = False
 
        
        # MS: un centro per modalità, calcolato da prepara_mean_shift e poi fisso.
        # persistent=False: non entra nello state_dict, quindi i pesi salvati hanno le stesse chiavi di un MoCo normale
        if mean_shift:
            self.register_buffer("center_q", torch.zeros(dim), persistent=False)
            self.register_buffer("center_k", torch.zeros(dim), persistent=False)
            self.centri_pronti = False
            for p in self.proj_q.parameters():                      # il proiettore non entra nella loss
                p.requires_grad = False

        # coda e indice
        # coda inizializzata con valore randomici distribuzione normale
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)                     # normalizzazione, ogni vettore = norma unitaria
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

        # NEG: evento di ogni key nella coda; -1 = sconosciuto mai escluso
        self.register_buffer("queue_evento", torch.full((K,), -1, dtype=torch.long))

        if coda_evento > 0:
            self.register_buffer("queue_ev", torch.zeros(n_eventi, dim, coda_evento))
            self.register_buffer("queue_ev_ptr", torch.zeros(n_eventi, dtype=torch.long))
            self.register_buffer("queue_ev_serie", torch.full((n_eventi, coda_evento), -1, dtype=torch.long))
 
    # @no_grad: blocco che non calcola i gradienti, risparmio memoria
    # peso(k) = peso(k)*m + peso(q)*(1-m)
    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        """
        Momentum update of the key encoder
        """
        if self.simple_proj:
            for param_q, param_k in zip(
                self.proj_q.parameters(), self.proj_k.parameters()
            ):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
        else:
            for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
            for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
    # aggiornamento coda con nuovi valori calcolati da momentum_encoder
    # la matrice dim*K non viene mai cancellata ma sovrascritta
    # se batch = 32 sovrascrivo i 32 vettori più vecchi della matrice
    # si sovrascrive da dove dice ptr
    # ptr = (ptr + batch_size) % self.K se la matrice finisce ptr torna a 0 -> coda circolare
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys, ev=None, idx=None) -> None:
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)

        if not self.K % batch_size == 0:
            raise Exception(f"coda ({self.K}) no multiplo del batch ({batch_size})")

        self.queue[:, ptr : ptr + batch_size] = keys.T

        if ev is not None:
            self.queue_evento[ptr : ptr + batch_size] = ev
        ptr = (ptr + batch_size) % self.K
        self.queue_ptr[0] = ptr

        # CODA EV: ogni key va anche nella coda del suo evento, sovrascrivendo la più vecchia
        if self.coda_evento > 0:
            if ev is None or idx is None:
                raise Exception("coda per evento: servono evento e indice di ogni serie")
            for j in range(batch_size):
                e = int(ev[j])
                p = int(self.queue_ev_ptr[e])
                self.queue_ev[e, :, p] = keys[j]
                self.queue_ev_serie[e, p] = idx[j]
                self.queue_ev_ptr[e] = (p + 1) % self.coda_evento
 
    # disordino ordine chiavi k per non far barare batch_normalization
    # l'estrazione del dizionario viene gestito in loader.py in get_item
    # su una sola gpu non serve, di solito distribuisco il batch k su gpu diverse rispetto alla distribuzione del batch q
    @torch.no_grad()
    def _batch_shuffle_single_gpu(self, x):
    
        # idx_shuffle = torch.randperm(x.shape[0]).cuda()
        # idx_shuffle = torch.randperm(x['im1'].shape[0]).to(device=device)
        idx_shuffle = torch.randperm(x.shape[0]).to(device=device)
 
        # index for restoring
        idx_unshuffle = torch.argsort(idx_shuffle)
 
        x = x[idx_shuffle]
        # x['im2'] = x['im2'][idx_shuffle]
 
        return x, idx_unshuffle
 
    # riordine vettori, altrimenti non so confrontare coppie positive
    @torch.no_grad()
    def _batch_unshuffle_single_gpu(self, x, idx_unshuffle):
        
        return x[idx_unshuffle]
 
    # MS: BatchNorm sempre con le statistiche salvate. Così le feature in training sono le stesse con cui
    # si calcolano i centri e si estraggono i vettori (con batch piccoli quelle del batch sono diverse)
    def train(self, mode: bool = True):
        super().train(mode)
        if self.mean_shift:
            for modulo in self.modules():
                if isinstance(modulo, nn.modules.batchnorm._BatchNorm):
                    modulo.eval()
        return self

    # MS: uscita delle conv (N, C, H, W) -> vettore (N, C) di lunghezza 1, prima di togliere il centro
    @staticmethod
    def _pre_proj_1x1(z):
        return nn.functional.normalize(z.mean(dim=(2, 3)), dim=1)

    @torch.no_grad()
    def prepara_mean_shift(self, batches) -> None:
        """da chiamare una volta, DOPO aver caricato i pesi di partenza e prima della prima epoca.
        batches: iterabile su tutto il train che dà (im_q, im_k, ev, idx) già sul device (ev e idx anche None).
        Calcola i due centri e riempie la coda con key vere, al posto dei vettori casuali"""
        if not self.mean_shift:
            raise Exception("prepara_mean_shift: il modello non è stato creato con mean_shift = True")
        era_training = self.training
        self.eval()
        Q, Kk, EV, IDX = [], [], [], []
        for im_q, im_k, ev, idx in batches:
            Q.append(self._pre_proj_1x1(self.conv_q(self.encoder_q(im_q))).float())
            Kk.append(self._pre_proj_1x1(self.conv_k(self.encoder_k(im_k))).float())
            EV.append(ev); IDX.append(idx)
        Q, Kk = torch.cat(Q), torch.cat(Kk)
        if not len(Kk) >= self.K:
            raise Exception(f"mean_shift: {len(Kk)} serie di train, meno della coda ({self.K})")
        self.center_q.copy_(Q.mean(0))
        self.center_k.copy_(Kk.mean(0))

        keys = nn.functional.normalize(Kk - self.center_k, dim=1)
        ev = torch.cat(EV) if EV[0] is not None else None
        idx = torch.cat(IDX) if IDX[0] is not None else None
        self.queue_ptr.zero_()
        if self.coda_evento > 0:                                    # via le key vecchie, sono di un altro spazio
            self.queue_ev_serie.fill_(-1)
            self.queue_ev_ptr.zero_()
        for s in torch.randperm(len(keys), device=keys.device)[:self.K].split(16 if self.K % 16 == 0 else 1):
            self._dequeue_and_enqueue(keys[s], ev[s] if ev is not None else None, idx[s] if idx is not None else None)
        self.centri_pronti = True
        self.train(era_training)
        print(f"mean_shift: centri su {len(Q)} serie | norma centro OPT {self.center_q.norm():.3f}, "
              f"SAR {self.center_k.norm():.3f} | coda riempita con {self.K} key vere", flush=True)

    # apprendimento
    # im_q, im_k = tensori 5D
    # q = matrice [dim_batch x dim (128)] di vettori del batch im_q processati da q_encoder
    def contrastive_loss(self, im_q, im_k, ev=None, idx=None):
        
        #print("im_q.type: ", type(im_q))
        # blocco no.grad non salvo valori per backpropagation
        if self.unfreeze:
            q = self.encoder_q(im_q)
        else:    
            with torch.no_grad():
                q = self.encoder_q(im_q)  
 
        if self.mean_shift:
            q = nn.functional.normalize(self._pre_proj_1x1(self.conv_q(q)) - self.center_q, dim=1)
        else:
            if self.simple_proj:
                q = self.pool_q(q).flatten(1)
            else:
                q = self.conv_q(q) 
                q = self.pool_q(q).flatten(1)
            q = nn.functional.normalize(self.proj_q(q), dim=1)  
        #print("contrastive_loss: q.shape:", q.shape)    
 
        # encoder_k mescola chiavi, processa batch, riordina chiavi 
        # no gradient
        with torch.no_grad():  
            
            im_k_, idx_unshuffle = self._batch_shuffle_single_gpu(im_k)
            k = self.encoder_k(im_k_) 
 
            if self.mean_shift:
                k = nn.functional.normalize(self._pre_proj_1x1(self.conv_k(k)) - self.center_k, dim=1)
            else:
                if self.simple_proj:
                    k = self.pool_k(k).flatten(1) 
                else:   
                    k = self.conv_k(k)   
                    k = self.pool_k(k).flatten(1)
                k = nn.functional.normalize(self.proj_k(k), dim=1) 
 
            # riordina
            k = self._batch_unshuffle_single_gpu(k, idx_unshuffle)
 
        #print("contrastive_loss: k.shape:", k.shape)  
 
        # CALCOLO COSINE SIMILARITY
        # similarità positiva: moltiplica matrice q per colonna corretta k
        # vettori normalizzati quindi prodotto [-1,1]
        # output colonna dim_batch*1, ogni riga è il singolo punteggio della serie
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
        l_ev = None

        if self.coda_evento > 0:
            if ev is None or idx is None:
                raise Exception("coda per evento: servono evento e indice di ogni serie")

            # coda globale: tolte le key dello stesso evento (arrivano già dalla coda dell'evento)
            stesso = ev[:, None] == self.queue_evento[None, :]
            l_neg = l_neg.masked_fill(stesso, float("-inf"))

            # coda dell'evento: fino a M negativi dello stesso evento per ogni query
            Q_ev = self.queue_ev[ev].clone().detach()                          # (N, dim, M)
            l_ev = torch.einsum('nc,ncm->nm', [q, Q_ev])                        # (N, M)
            serie_ev = self.queue_ev_serie[ev]                                  # (N, M)
            non_valide = (serie_ev == -1) | (serie_ev == idx[:, None])          # vuote o della serie stessa
            if self.peso_stesso_evento != 1.0:
                l_ev = l_ev + self.T * math.log(self.peso_stesso_evento)        # T*log: dopo /T resta log(peso)
            l_ev = l_ev.masked_fill(non_valide, float("-inf"))

        elif self.peso_stesso_evento != 1.0:
            # NEG: peso dei negativi dello stesso evento nella coda globale (0 = esclusi)
            if ev is None:
                raise Exception("peso_stesso_evento: serve l'indice dell'evento di ogni serie")
            stesso = ev[:, None] == self.queue_evento[None, :]
            if self.peso_stesso_evento == 0:
                l_neg = l_neg.masked_fill(stesso, float("-inf"))
            else:
                l_neg = l_neg + stesso.to(l_neg.dtype) * (self.T * math.log(self.peso_stesso_evento))   # CORRETTO

        # DEBUG: similarità del positivo, dei negativi globali e di quelli dello stesso evento
        self._n_debug = getattr(self, "_n_debug", 0) + 1
        if self._n_debug % 100 == 0:
            with torch.no_grad():
                s_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()]).float()
                msg = f"DEBUG pos {l_pos.float().mean().item():.3f} | neg {s_neg.mean().item():.3f}"
                if self.coda_evento > 0:
                    valide = ~non_valide
                    s_ev = torch.einsum('nc,ncm->nm', [q, Q_ev]).float()
                    msg += (f" | coda evento: {valide.sum(1).float().mean().item():.1f} valide per query, "
                            f"similarità {s_ev[valide].mean().item() if valide.any() else float('nan'):.3f}")
                elif ev is not None:
                    st = ev[:, None] == self.queue_evento[None, :]
                    msg += (f" | stesso evento: {st.sum(1).float().mean().item():.1f} per query, "
                            f"similarità {s_neg[st].mean().item() if st.any() else float('nan'):.3f}")
                print(msg, flush=True)

        # INFONCE: positivo in colonna 0, poi coda globale, poi (se c'è) coda dell'evento
        logits = torch.cat([l_pos, l_neg] if l_ev is None else [l_pos, l_neg, l_ev], dim=1)
        logits /= self.T
        del l_pos, l_neg, l_ev

        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device=device)
        loss = nn.CrossEntropyLoss().to(device=device)(logits, labels)
        del logits, labels

        return loss, q, k
 
    def forward(self, im1, im2, ev=None, idx=None):
        if self.mean_shift and not self.centri_pronti:
            raise Exception("mean_shift: chiama prepara_mean_shift prima del training")
        with torch.no_grad():
            self._momentum_update_key_encoder()

        if self.symmetric:
            loss_12, q1, k2 = self.contrastive_loss(im1, im2, ev, idx)
            loss_21, q2, k1 = self.contrastive_loss(im2, im1, ev, idx)
            loss = loss_12 + loss_21
            k = torch.cat([k1, k2], dim=0)
            ev_coda = torch.cat([ev, ev], dim=0) if ev is not None else None
            idx_coda = torch.cat([idx, idx], dim=0) if idx is not None else None
        else:
            loss, q, k = self.contrastive_loss(im1, im2, ev, idx)
            ev_coda, idx_coda = ev, idx

        self._dequeue_and_enqueue(k, ev_coda, idx_coda)
        return loss    


class spatialCBAM2d(nn.Module):
    """
    spatialCBAM per tensori 2D (batch, C, H, W):
    aggiunge T=1 -> (batch, C, 1, H, W), applica spatialCBAM, toglie T
    """
    def __init__(self, in_channel, reduction_ratio=16, dilation=1):
        super(spatialCBAM2d, self).__init__()
        self.cbam = spatialCBAM(in_channel, reduction_ratio=reduction_ratio, dilation=dilation)

    def forward(self, x):
        return self.cbam(x.unsqueeze(2)).squeeze(2)    


class MoCo2encoders_attn(nn.Module):
    """
    Build a MoCo model with: a query encoder, a key encoder, and a queue
    https://arxiv.org/abs/1911.05722
    """
 
    def __init__(
        self,
        base_encoder_q,
        base_encoder_k,
        dim: int = 128,             # dim vettore output
        K: int = 65536,             # queue size, k negativi
        m: float = 0.999,           # momentum
        T: float = 0.07,            # softmax temperature
        symmetric: bool = False,
        hidden_channels_dim: int = 64,
        simple_proj: bool = True,
        pool_grid: int = 1,         
    ) -> None:
        
        super(MoCo2encoders_attn, self).__init__()
 
        self.K = K
        self.m = m
        self.T = T
 
        # due encoder diversi, non più uguali
        self.encoder_q = base_encoder_q             # self.encoder_q = base_encoder(output_dim=dim, device=device)
        self.encoder_k = base_encoder_k             # self.encoder_k = base_encoder(output_dim=dim, device=device)
        self.symmetric = symmetric
 
        self.simple_proj = simple_proj
        self.pool_grid = pool_grid   
 
        # pesi encoder congelati, entrambi false, alleno solo MLP
        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_q.requires_grad = False
            param_k.requires_grad = False  
 
        # dimensione spazio latente 2D
        encoder_q_dim = self.encoder_q.output_dim
        encoder_k_dim = self.encoder_k.output_dim
 
        # pooling (batch, channels, 64, 64) -> (batch, channels, pool_grid, pool_grid), poi flatten in contrastive_loss
        # pool_grid=1 e'GAP, con pool_grid>1 patch divisa in pool_grid quadrati, poi flatten -> vettore = 64(canali)*pool_grid
        self.pool_q = nn.AdaptiveAvgPool2d(pool_grid)
        self.pool_k = nn.AdaptiveAvgPool2d(pool_grid)
 
        if simple_proj:
 
            proj_in_q = encoder_q_dim * pool_grid * pool_grid   
            proj_in_k = encoder_k_dim * pool_grid * pool_grid   
 
            self.proj_q = nn.Sequential(
                nn.Linear(proj_in_q, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()   # prova tanh
            )
            
            self.proj_k = nn.Sequential(
                nn.Linear(proj_in_k, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh(),  # prova tanh
            )
 
            # inizializzazione MLP q (predefinita pytorch), e copia pesi per k
            for param_proj_q, param_proj_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_proj_k.data.copy_(param_proj_q.data)  
                param_proj_k.requires_grad = False 
 
        else:
            # hidden_channels_dim // 2
            self.conv_q = nn.Sequential(
                spatialCBAM2d(encoder_q_dim, reduction_ratio=4),                                                    # gate a 64x64, prima dello stride
                nn.Conv2d(encoder_q_dim, hidden_channels_dim//2, kernel_size=3, stride=2, padding=1),                  # dim 64->32
                nn.BatchNorm2d(hidden_channels_dim//2),
                nn.ReLU(),

                spatialCBAM2d(hidden_channels_dim//2),                                                                 # gate a 32x32, prima dello stride
                nn.Conv2d(hidden_channels_dim//2, hidden_channels_dim, kernel_size=3, stride=2, padding=1),            # dim 32->16
                nn.BatchNorm2d(hidden_channels_dim),
                nn.ReLU(),
            )
            self.conv_k = nn.Sequential(
                spatialCBAM2d(encoder_k_dim, reduction_ratio=4),
                nn.Conv2d(encoder_k_dim, hidden_channels_dim//2, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(hidden_channels_dim//2),
                nn.ReLU(),

                spatialCBAM2d(hidden_channels_dim//2),
                nn.Conv2d(hidden_channels_dim//2, hidden_channels_dim, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(hidden_channels_dim),
                nn.ReLU(),
            )
 
            proj_in = hidden_channels_dim * pool_grid * pool_grid   
 
            self.proj_q = nn.Sequential(
                nn.Linear(proj_in, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()
            )
            self.proj_k = nn.Sequential(
                nn.Linear(proj_in, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                # nn.Tanh()
            )
 
            for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
                param_k.data.copy_(param_q.data)
                param_k.requires_grad = False
 
            for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_k.data.copy_(param_q.data)
                param_k.requires_grad = False
 
        
        # coda e indice
        # coda inizializzata con valore randomici distribuzione normale
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)                     # normalizzazione, ogni vettore = norma unitaria
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
 
    # @no_grad: blocco che non calcola i gradienti, risparmio memoria
    # peso(k) = peso(k)*m + peso(q)*(1-m)
    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        """
        Momentum update of the key encoder
        """
        if self.simple_proj:
            for param_q, param_k in zip(
                self.proj_q.parameters(), self.proj_k.parameters()
            ):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
        else:
            for param_q, param_k in zip(self.conv_q.parameters(), self.conv_k.parameters()):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
            for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
                param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
 
    # aggiornamento coda con nuovi valori calcolati da momentum_encoder
    # la matrice dim*K non viene mai cancellata ma sovrascritta
    # se batch = 32 sovrascrivo i 32 vettori più vecchi della matrice
    # si sovrascrive da dove dice ptr
    # ptr = (ptr + batch_size) % self.K se la matrice finisce ptr torna a 0 -> coda circolare
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys) -> None:
        
        batch_size = keys.shape[0]
 
        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0 
 
        self.queue[:, ptr : ptr + batch_size] = keys.T
        # move pointer
        ptr = (ptr + batch_size) % self.K  
 
        self.queue_ptr[0] = ptr
 
    # disordino ordine chiavi k per non far barare batch_normalization
    # l'estrazione del dizionario viene gestito in loader.py in get_item
    # su una sola gpu non serve, di solito distribuisco il batch k su gpu diverse rispetto alla distribuzione del batch q
    @torch.no_grad()
    def _batch_shuffle_single_gpu(self, x):
    
        # idx_shuffle = torch.randperm(x.shape[0]).cuda()
        # idx_shuffle = torch.randperm(x['im1'].shape[0]).to(device=device)
        idx_shuffle = torch.randperm(x.shape[0]).to(device=device)
 
        # index for restoring
        idx_unshuffle = torch.argsort(idx_shuffle)
 
        x = x[idx_shuffle]
        # x['im2'] = x['im2'][idx_shuffle]
 
        return x, idx_unshuffle
 
    # riordine vettori, altrimenti non so confrontare coppie positive
    @torch.no_grad()
    def _batch_unshuffle_single_gpu(self, x, idx_unshuffle):
        
        return x[idx_unshuffle]
 
    # apprendimento
    # im_q, im_k = tensori 5D
    # q = matrice [dim_batch x dim (128)] di vettori del batch im_q processati da q_encoder
    def contrastive_loss(self, im_q, im_k):
        
        #print("im_q.type: ", type(im_q))
        # blocco no.grad non salvo valori per backpropagation
        with torch.no_grad():
            q = self.encoder_q(im_q)  
 
        if self.simple_proj:
            q = self.pool_q(q).flatten(1)
        else:
            q = self.conv_q(q) 
            q = self.pool_q(q).flatten(1)
 
        q = nn.functional.normalize(self.proj_q(q), dim=1)  
        #print("contrastive_loss: q.shape:", q.shape)    
 
        # encoder_k mescola chiavi, processa batch, riordina chiavi 
        # no gradient
        with torch.no_grad():  
            
            im_k_, idx_unshuffle = self._batch_shuffle_single_gpu(im_k)
            k = self.encoder_k(im_k_) 
 
            if self.simple_proj:
                k = self.pool_k(k).flatten(1) 
            else:   
                k = self.conv_k(k)   
                k = self.pool_k(k).flatten(1)
 
            k = nn.functional.normalize(self.proj_k(k), dim=1) 
 
            # riordina
            k = self._batch_unshuffle_single_gpu(k, idx_unshuffle)
 
        #print("contrastive_loss: k.shape:", k.shape)  
 
        # CALCOLO COSINE SIMILARITY
        # similarità positiva: moltiplica matrice q per colonna corretta k
        # vettori normalizzati quindi prodotto [-1,1]
        # output colonna dim_batch*1, ogni riga è il singolo punteggio della serie
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        
        # similarità negativa: moltiplica la matrice q per la coda
        # output matrice dim_batch*dim_coda
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
 
        # CALCOLO INFONCE
        # aggiunge colonna positiva all'inizio della matrice negativa
        # output matrice dim_batch*(dim_coda+1)
        # divide per temperatura softmax, differenze minime esplodono
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T
        del l_pos, l_neg
 
        # labels = lista di 0 di dim_batch, indica che per ogni serie nel batch la coppia positiva è la prima colonna
        # si calcola loss tra matrice e vettore labels
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device=device)
        loss = nn.CrossEntropyLoss().to(device=device)(logits, labels)
        del logits, labels
 
        """
        fromn moco-paper: 
            'we encode the queries and their corresponding keys, which form the positive sample pairs. 
            The negative samples are from the queue'
        """
        #print("contrastive_loss()", "minibatch loss value", loss)
 
        return loss, q, k
 
    def forward(self, im1, im2):
        # forward -> scorrono i dati in avanti, no backpropagation qui
        """
        Input:
            im_q: a batch of query images
            im_k: a batch of key images
        Output:
            loss
        """
        # print("ModelMoCoDeeplab forward:", type(im1))
        # print("ModelMoCoDeeplab forward:", im1.shape)
 
        # 1. aggiornamento pesi encoder_k
        with torch.no_grad():  # no gradient to keys
            self._momentum_update_key_encoder()
 
        # 2. contrastive loss: im_q e im_k passati agli encoder    
        # caso simmetrico: somma loss sar->ottico e ottico->sar
        if self.symmetric:  
            loss_12, q1, k2 = self.contrastive_loss(im1, im2)
            loss_21, q2, k1 = self.contrastive_loss(im2, im1)
            loss = loss_12 + loss_21
            k = torch.cat([k1, k2], dim=0)
 
        # caso standard loss sar->ottico
        else:  
            loss, q, k = self.contrastive_loss(im1, im2)
 
        # 3. inserimento nuovi vettori in coda
        self._dequeue_and_enqueue(k)
 
        # print("ModelMoCoUnet(nn.Module)", "minibatch loss value", loss)
 
        return loss 




    

   



# ALTRE CLASSI E FUNZIONI MAI USATE

"""
# serve per addestrare la rete da 0, io invece uso già gli encoder pre-allenati. Vedi MoCo2Encoders
class MoCo(nn.Module):

    def __init__(
        self,
        base_encoder,
        dim: int = 128,             # dim vettore output
        K: int = 65536,             # queue size, k negativi
        m: float = 0.999,           # momentum
        T: float = 0.07,            # softmax temperature
        mlp: bool = False,
        symmetric: bool = False,
        device='cuda',
    ) -> None:
        
        super(MoCo, self).__init__()

        self.K = K
        self.m = m
        self.T = T

        # crea encoder q (queue_encoder) e k (key_encoder)
        self.encoder_q = base_encoder(output_dim=dim, device=device)
        self.encoder_k = base_encoder(output_dim=dim, device=device)
        self.symmetric = symmetric

        # entra nel singleEncoder e sostituisce il layer finale fully connected con piccola rete mlp
        # sia per econder q che k
        if mlp:  
            dim_mlp = self.encoder_q.fc.weight.shape[1]
            self.encoder_q.fc = nn.Sequential(
                nn.Linear(dim_mlp, dim_mlp), nn.ReLU(), self.encoder_q.fc
            )
            self.encoder_k.fc = nn.Sequential(
                nn.Linear(dim_mlp, dim_mlp), nn.ReLU(), self.encoder_k.fc
            )

        # k copia i parametri di q, e upgrade k congelati
        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_k.data.copy_(param_q.data)  
            param_k.requires_grad = False  

        # crea coda
        # register_buffer non è un parametro da allenare, matrice random 128*K
        # normalizzazione vettori matrice a lunghezza 1
        # queue_ptr = indice coda (init 0)
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    # @no_grad: blocco che non calcola i gradienti, risparmio memoria
    # peso(k) = peso(k)*m + peso(q)*(1-m)
    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)

    # aggiornamento coda con nuovi valori calcolati da momentum_encoder
    # la matrice dim*K non viene mai cancellata ma sovrascritta
    # se batch = 32 sovrascrivo i 32 vettori più vecchi della matrice
    # si sovrascrive da dove dice ptr
    # ptr = (ptr + batch_size) % self.K se la matrice finisce ptr torna a 0 -> coda circolare
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys) -> None:
        
        batch_size = keys.shape[0]

        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0  
    
        self.queue[:, ptr : ptr + batch_size] = keys.T
        ptr = (ptr + batch_size) % self.K  

        self.queue_ptr[0] = ptr

    # disordino ordine chiavi k per non far barare batch_normalization
    # su una sola gpu non serve, di solito distribuisco il batch k su gpu diverse rispetto alla distribuzione del batch q
    @torch.no_grad()
    def _batch_shuffle_single_gpu(self, x):
        
        # idx_shuffle = torch.randperm(x.shape[0]).cuda()
        idx_shuffle = torch.randperm(x['im1'].shape[0]).to(device=device)

        # index for restoring
        idx_unshuffle = torch.argsort(idx_shuffle)

        x['im1'] = x['im1'][idx_shuffle]
        x['im2'] = x['im2'][idx_shuffle]

        return x, idx_unshuffle

    # riordine vettori, altrimenti non so confrontare coppie positive
    @torch.no_grad()
    def _batch_unshuffle_single_gpu(self, x, idx_unshuffle):
        
        return x[idx_unshuffle]

    # apprendimento
    # im_q, im_k = tensori 5D
    # q = matrice [dim_batch x dim (128)] di vettori del batch im_q processati da q_encoder
    def contrastive_loss(self, im_q, im_k):
        
        # print("im_q.shape: ", im_q.shape)  # im_q.shape: torch.Size([batch-size, 1, 1280, 128])
        print("im_q.type: ", type(im_q))
        q = self.encoder_q(im_q)  
        q = nn.functional.normalize(q, dim=1)  
        print("contrastive_loss: q.shape:", q.shape)   

        # encoder_k mescola chiavi, processa batch, riordina chiavi 
        # no gradient
        with torch.no_grad():  
        
            im_k_, idx_unshuffle = self._batch_shuffle_single_gpu(im_k)
            k = self.encoder_k(im_k_)  
            k = nn.functional.normalize(k, dim=1)  

            # riordina
            k = self._batch_unshuffle_single_gpu(k, idx_unshuffle)

        print("contrastive_loss: k.shape:", k.shape)  

        # similarità positiva: moltiplica matrice q per colonna corretta k
        # vettori normalizzati quindi prodotto [-1,1]
        # output colonna dim_batch*1, ogni riga è il singolo punteggio della serie
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)

        # similarità negativa: moltiplica la matrice q per la coda
        # output matrice dim_batch*dim_coda
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])

        # aggiunge colonna positiva all'inizio della matrice negativa
        # output matrice dim_batch*(dim_coda+1)
        # divide per temperatura softmax, differenze minime esplodono
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T
        del l_pos, l_neg

        # labels = lista di 0 di dim_batch, indica che per ogni serie nel batch la coppia positiva è la prima colonna
        # si calcola loss tra matrice e vettore labels
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device=device)
        loss = nn.CrossEntropyLoss().to(device=device)(logits, labels)
        del logits, labels

        
        print("contrastive_loss()", "minibatch loss value", loss)

        return loss, q, k

    def forward(self, im1, im2):
        # forward -> scorrono i dati in avanti, no backpropagation qui
        
        # 1. aggiornamento pesi encoder_k
        with torch.no_grad():  
            self._momentum_update_key_encoder()

        # 2. contrastive loss: im_q e im_k passati agli encoder    
        # caso simmetrico: somma loss sar->ottico e ottico->sar
        if self.symmetric:  
            loss_12, q1, k2 = self.contrastive_loss(im1, im2)
            loss_21, q2, k1 = self.contrastive_loss(im2, im1)
            loss = loss_12 + loss_21
            k = torch.cat([k1, k2], dim=0)

        # caso standard loss sar->ottico
        else:  
            loss, q, k = self.contrastive_loss(im1, im2)

        # 3. inserimento nuovi vettori in coda
        self._dequeue_and_enqueue(k)

        print("ModelMoCoUnet(nn.Module)", "minibatch loss value", loss)

        return loss

# utils, probabilemente estratta da paper
# utils
@torch.no_grad()
def concat_all_gather(tensor):
    tensors_gather = [
        torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())
    ]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output        

"""
