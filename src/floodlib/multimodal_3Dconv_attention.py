import torch
import torch.nn as nn
import torch.nn.functional as F

from .convlstm import ConvLSTM

from .ltae import PositionalEncoder
from .ltae import LTAE2d
from .ltae import SpatialAttn2d


class ConvBlock(nn.Module):
    
    def __init__(self, channel_num, kernel_size, filters,strides=(1, 2, 2)):
        super(ConvBlock, self).__init__()

        self.channel_num = channel_num
        self.kernel_size = kernel_size
        self.filters = filters                              # numeri canali in uscita per ogni blocchetto
        self.strides = strides
        self.padding = tuple(k//2 for k in kernel_size)     # gestione padding dinamico per gestire diverse dimensioni kernel

        # 1. riduzione dimensionale
        # convoluzione 1x1 + batchNorm + ReLu
        # output channel dim = filters[0]
        # stride (1, 2, 2) = dimezza W e H
        self.conv_block1 = nn.Sequential(
            nn.Conv3d(in_channels=self.channel_num, out_channels=self.filters[0], kernel_size=1, stride=self.strides, padding=0),
            nn.BatchNorm3d(self.filters[0]),
            nn.ReLU()
        )
        
        # 2. estrazione feature
        # convoluzione 3x3 + batchNorm + ReLu
        # output channel dim = filters[1]
        # stride default (1, 1, 1), dimesioni H e W non cambiano
        self.conv_block2 = nn.Sequential(
            nn.Conv3d(in_channels=self.filters[0], out_channels=self.filters[1], kernel_size=self.kernel_size, padding=self.padding),
            nn.BatchNorm3d(self.filters[1]),
            nn.ReLU()
        )

        # 3. espanzione canali
        # convoluzione 1x1 + batchNorm 
        # output channel dim = filters[2]
        # no relu perche output viene sommato a shortcut, toglierei i valori negativi prima della somma
        self.conv_block3 = nn.Sequential(
            nn.Conv3d(in_channels=self.filters[1], out_channels=self.filters[2], kernel_size=1, padding=0),
            nn.BatchNorm3d(self.filters[2])
        )

        # shortcut da input originale (vedi forward)
        # per sommare output blocco 3 e x iniziale serve che abbiano la stessa dimensione, stride su x per dimezzare W e H
        self.shortcut = nn.Sequential(
            nn.Conv3d(in_channels=self.channel_num, out_channels=self.filters[2], kernel_size=1, stride=self.strides, padding=0),
            nn.BatchNorm3d(self.filters[2])
        )

        self.relu = nn.ReLU()
	
    # comportamento del blocco con input tensore x
    # residual = tensore x 5D (batch, canali, tempo, H, W)
    # esegue blocco 1, 2 e 3
    # somma skipconnection
    # relu finale
    # output = tensore 5D (batch, filters[2], tempo, H/2, W/2)
    def forward(self, x):
        residual = self.shortcut(x)
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = x + residual
        out = self.relu(x)
        return out

class DeconvBlock(nn.Module):
    def __init__(self, channel_num, kernel_size, filters,strides=(1, 2, 2)):
        super(DeconvBlock, self).__init__()

        self.channel_num = channel_num
        self.kernel_size = kernel_size
        self.filters = filters
        self.strides = strides
        self.padding = tuple(k//2 for k in kernel_size)
        self.output_padding = tuple(s-1 for s in self.strides)  # per avere padding perfetto per tornare a dimensioni originali corrette

        # convTranspose3d = convoluzione trasposta, stride per aumentare dimensioni invece che diminuire
        self.conv_block1 = nn.Sequential(
            nn.ConvTranspose3d(in_channels=self.channel_num, out_channels=self.filters[0], kernel_size=1, stride=self.strides, padding=0,output_padding=self.output_padding),
            nn.BatchNorm3d(self.filters[0]),
            nn.ReLU()
        )

        self.conv_block2 = nn.Sequential(
            nn.ConvTranspose3d(in_channels=self.filters[0], out_channels=self.filters[1], kernel_size=self.kernel_size, padding=self.padding),
            nn.BatchNorm3d(self.filters[1]),
            nn.ReLU()
        )
        self.conv_block3 = nn.Sequential(
            nn.ConvTranspose3d(in_channels=self.filters[1], out_channels=self.filters[2], kernel_size=1, padding=0),
            nn.BatchNorm3d(self.filters[2])
        )
        self.shortcut = nn.Sequential(
            nn.ConvTranspose3d(in_channels=self.channel_num, out_channels=self.filters[2], kernel_size=1, stride=self.strides, padding=0,output_padding=self.output_padding),
            nn.BatchNorm3d(self.filters[2])
        )
        self.relu = nn.ReLU()
	
    def forward(self, x):
        residual = self.shortcut(x)
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = x + residual
        out = self.relu(x)
        return out

class NewDeconvBlock(nn.Module):
    def __init__(self, channel_num, kernel_size, filters, strides=(1, 2, 2)):
        super(NewDeconvBlock, self).__init__()

        self.channel_num = channel_num
        self.kernel_size = kernel_size
        self.filters = filters
        self.strides = strides
        self.padding = tuple(k // 2 for k in kernel_size)

        # upsampling spaziale pulito: nearest + conv, al posto di
        # ConvTranspose3d(kernel_size=1, stride=strides) che lascia
        # le posizioni intermedie a zero (origine del checkerboard)
        self.up1 = nn.Upsample(scale_factor=self.strides, mode='nearest')
        self.conv_block1 = nn.Sequential(
            nn.Conv3d(self.channel_num, self.filters[0], kernel_size=1),
            nn.BatchNorm3d(self.filters[0]),
            nn.ReLU()
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv3d(self.filters[0], self.filters[1], kernel_size=self.kernel_size, padding=self.padding),
            nn.BatchNorm3d(self.filters[1]),
            nn.ReLU()
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv3d(self.filters[1], self.filters[2], kernel_size=1),
            nn.BatchNorm3d(self.filters[2])
        )

        self.up_shortcut = nn.Upsample(scale_factor=self.strides, mode='nearest')
        self.shortcut = nn.Sequential(
            nn.Conv3d(self.channel_num, self.filters[2], kernel_size=1),
            nn.BatchNorm3d(self.filters[2])
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = self.shortcut(self.up_shortcut(x))
        x = self.conv_block1(self.up1(x))
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = x + residual
        return self.relu(x)    

class CBAM(nn.Module):
    def __init__(self, in_channel, reduction_ratio, dilation=1):
        super(CBAM, self).__init__()
        self.hid_channel = in_channel // reduction_ratio    # [in realtà gli istanti temporali] non analizza i canali contemporaneamente ma li divide per un fattore reduction_ratio
        self.dilation = dilation

        # blocco 3D (H, W, t) in un singolo numero per canale
        self.globalAvgPool = nn.AdaptiveAvgPool3d(1)    # media attivazione
        self.globalMaxPool = nn.AdaptiveMaxPool3d(1)    # massimo

        # MLP capisce quali canali sono importanti e quali rumore
        self.mlp = nn.Sequential(
            nn.Linear(in_features=in_channel, out_features=self.hid_channel),   # riduce i canali in hid_channel
            nn.ReLU(),
            nn.Linear(in_features=self.hid_channel, out_features=in_channel)    # riaumenta a canali originali (se no Mc*x non si può fare)
        )

        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        # convoluzione 7x7, usata dopo per trovare pixel importanti
        self.conv1 = nn.Conv2d(2, 1, kernel_size=(7, 7), stride=1, padding=3, dilation=self.dilation, bias=False)

    def forward(self, x):
        # cosa guardare: importanza ciascun istante temporale
        # passa valore medio a MLP
        # traspose inverte i canali e tempo, avg e max prendono gli ultimi tre valori e calcolano media e max
        # senza inversione prende t, H, W e gli schiaccia creando un numero per ogni canale
        
        avgOut = self.globalAvgPool(torch.transpose(x, 1, 2))       
        avgOut = avgOut.view(avgOut.size(0), -1)
        avgOut = self.mlp(avgOut)

        # passa valore massimo a MLP
        maxOut = self.globalMaxPool(torch.transpose(x, 1, 2))
        maxOut = maxOut.view(maxOut.size(0), -1)
        maxOut = self.mlp(maxOut)

        # somma valori e applica sigmoid (percentuali da 0 a 1)
        # moltiplica Mc (vettore percentuale per istante) con x: identifica canali utili
        # Mc: (Batch, 1, Tempo, 1, 1) * x: (Batch, Canali, Tempo, Altezza, Larghezza)
        Mc = self.sigmoid(avgOut + maxOut)
        Mc = Mc.view(Mc.size(0), 1, Mc.size(1), 1, 1)
        Mf1 = Mc * x

        # dove guardare: mappa di calore
        # schiaccia tutti i canali e tempo di Mf1 in una immagine 2D Ms

        # GIA COMMENTATO: sigmoid(conv7x7( [AvgPool(F); MaxPool(F)]))
        # unsqeeze schiaccia 1=canali e 2=tempo -> diventa (batch, 1, H, W)
        # cat = concatenazione canali -> Ms = (batch, 2, H, W)
        maxOut = torch.amax(Mf1, (1, 2)).unsqueeze(1)   
        avgOut = torch.mean(Mf1, (1, 2)).unsqueeze(1)
        Ms = torch.cat((maxOut, avgOut), dim=1)

        # mappa attraverso conv2D(7x7): prende mappa max e mappa avg e fa concoluzione per generare mappa unica
        # sigmoid = Ms mappa di attenzione (pixel importanti 1, statici 0)
        # moltiplica Ms e Mf1 (istanti temporali utili)
        # ritorna Mf2: tensore pulito da rumore con focus su istanti temporali importanti
        Ms = self.conv1(Ms)
        Ms = self.sigmoid(Ms)
        Ms = Ms.view(Ms.size(0), 1, 1, Ms.size(2), Ms.size(3))
        Mf2 = Ms * Mf1
        return Mf2


class ltaeCBAM(nn.Module):
    def __init__(self, in_channel, reduction_ratio, dilation=1):
        super(ltaeCBAM, self).__init__()
        self.in_channel = in_channel                        # numero di istanti della serie completa (n_images)
        self.hid_channel = in_channel // reduction_ratio
        self.dilation = dilation

        self.globalAvgPool = nn.AdaptiveAvgPool3d(1)
        self.globalMaxPool = nn.AdaptiveMaxPool3d(1)

        self.mlp = nn.Sequential(
            nn.Linear(in_features=in_channel, out_features=self.hid_channel),
            nn.ReLU(),
            nn.Linear(in_features=self.hid_channel, out_features=in_channel)
        )

        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.conv1 = nn.Conv2d(2, 1, kernel_size=(7, 7), stride=1, padding=3, dilation=self.dilation, bias=False)

    # MAE: descrittore (B, T presenti) -> (B, n_images), ogni istante alla sua posizione reale;
    # posizioni mancanti = media degli istanti presenti (valore neutro, entra solo nel piccolo MLP)
    def _a_posizioni_reali(self, d, t_idx):
        if t_idx is None:
            return d
        pieno = d.mean(dim=1, keepdim=True).expand(d.size(0), self.in_channel).clone()
        pieno.scatter_(1, t_idx, d)
        return pieno

    def forward(self, x, t_idx=None):
        # t_idx: (B, T presenti) posizioni reali degli istanti; None = serie completa, comportamento di prima

        # cosa guardare: un peso per istante
        avgOut = self.globalAvgPool(torch.transpose(x, 1, 2)).view(x.size(0), -1)      # (B, T presenti)
        maxOut = self.globalMaxPool(torch.transpose(x, 1, 2)).view(x.size(0), -1)
        avgOut = self.mlp(self._a_posizioni_reali(avgOut, t_idx))                       # (B, n_images)
        maxOut = self.mlp(self._a_posizioni_reali(maxOut, t_idx))
        Mc = self.sigmoid(avgOut + maxOut)
        if t_idx is not None:
            Mc = Mc.gather(1, t_idx)                        # solo i pesi degli istanti presenti
        Mc = Mc.view(Mc.size(0), 1, Mc.size(1), 1, 1)
        Mf1 = Mc * x

        # dove guardare: invariato, funziona con qualsiasi numero di istanti
        maxOut = torch.amax(Mf1, (1, 2)).unsqueeze(1)
        avgOut = torch.mean(Mf1, (1, 2)).unsqueeze(1)
        Ms = torch.cat((maxOut, avgOut), dim=1)
        Ms = self.sigmoid(self.conv1(Ms))
        Ms = Ms.view(Ms.size(0), 1, 1, Ms.size(2), Ms.size(3))
        return Ms * Mf1    


class spatialCBAM(nn.Module):
    def __init__(self, in_channel, reduction_ratio=16, dilation=1):
        super(spatialCBAM, self).__init__()
        self.hid_channel = max(in_channel // reduction_ratio, 1)   # riduzione canali feature, in temporal cbam era 1 perche solo 4 istanti
        self.dilation = dilation

        # blocco (t, H, W) compresso in un numero per canale
        self.globalAvgPool = nn.AdaptiveAvgPool3d(1)    
        self.globalMaxPool = nn.AdaptiveMaxPool3d(1)    

        # come temporal ma su canali no tempo
        self.mlp = nn.Sequential(
            nn.Linear(in_features=in_channel, out_features=self.hid_channel),   
            nn.ReLU(),
            nn.Linear(in_features=self.hid_channel, out_features=in_channel)    
        )

        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        # convoluzione (1x7x7), usata dopo per trovare pixel importanti
        # kernel temporale 1 -> stessa conv 7x7 applicata a ogni istante separatamente
        # out = (in + 2·padding − dilation·(kernel − 1) − 1) / stride + 1 da documentazione nn.conv2d
        # per avere out = in da formula pad deve essere 3
        self.conv1 = nn.Conv3d(2, 1, kernel_size=(1, 7, 7), stride=1,
                               padding=(0, 3 * self.dilation, 3 * self.dilation),
                               dilation=(1, self.dilation, self.dilation), bias=False)

    def forward(self, x):

        # cosa guardare: importanza ciascun canale
        avgOut = self.globalAvgPool(x)
        avgOut = avgOut.view(avgOut.size(0), -1)
        avgOut = self.mlp(avgOut)

        # max a mlp
        maxOut = self.globalMaxPool(x)
        maxOut = maxOut.view(maxOut.size(0), -1)
        maxOut = self.mlp(maxOut)

        # somma valori e applica sigmoid (percentuali da 0 a 1)
        # moltiplica Mc (vettore percentuale per canale) con x: identifica canali utili
        # Mc: (Batch, Canali, 1, 1, 1) * x: (Batch, Canali, Tempo, H, W)
        Mc = self.sigmoid(avgOut + maxOut)
        Mc = Mc.view(Mc.size(0), Mc.size(1), 1, 1, 1)
        Mf1 = Mc * x
        #Mf1 = (1 + Mc) * x

        # dove guardare: mappa di calore per ogni istante
        # schiaccia solo i canali di Mf1, il tempo resta separato

        # sigmoid(conv1x7x7( [MaxPool(F); AvgPool(F)]))
        # amax e mean su dim 1 = canali, keepdim lascia la dimensione a 1 -> (batch, 1, t, H, W)
        # cat = concatenazione canali -> Ms = (batch, 2, t, H, W)
        maxOut = torch.amax(Mf1, dim=1, keepdim=True)
        avgOut = torch.mean(Mf1, dim=1, keepdim=True)
        Ms = torch.cat((maxOut, avgOut), dim=1)

        # prende mappa max e mappa avg di ogni istante e genera una mappa unica per istante
        # sigmoid = Ms mappa di attenzione (pixel importanti 1, poco importanti 0) -> (batch, 1, t, H, W)
        # già a 5 dimensioni
        # moltiplica (1 + Ms) e Mf1: pixel importanti valori da 1 a 2, gli altri restano invariati
        Ms = self.conv1(Ms)
        Ms = self.sigmoid(Ms)
        Mf2 = (1 + Ms) * Mf1
        return Mf2    


class Singlemodal_Encoder(nn.Module):
    def __init__(self, input_dim=2, output_dim=256, n_images=10, mamba=False):
        super(Singlemodal_Encoder, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_images = n_images
        self.mamba = mamba

        # 6+1 layers: si usa ConvBlock e CBAM definiti prima

        # stage 0. prima scansione (1x7x7), tempo congelato = considera un t alla volta
        # input dim = canali satellite
        # output channel = 16
        # dimensioni H e W invariate
        self.conv1 = nn.Sequential(nn.Conv3d(input_dim, 16, kernel_size=(1,7,7), padding='same', stride=(1, 1, 1)),
								  nn.BatchNorm3d(16),
								  nn.ReLU()
		)

        # stage 1 - 2 - 3 - 4 - 5 - 6. ConvBlock + CBAM
        # CBAM n_images = istanti temporali serie
        # output channel = 256
        # dimensioni H = 4, W = 4
        self.stage1 = nn.Sequential(ConvBlock(16, kernel_size=(1,3,3), filters=[16, 16, 64], strides=(1, 2, 2)),
								  CBAM(n_images, reduction_ratio=1)
		)
        self.stage2 = nn.Sequential(ConvBlock(64, kernel_size=(1,3,3), filters=[16, 16, 64], strides=(1, 2, 2)),
								  CBAM(n_images, reduction_ratio=1)
		)
        self.stage3 = nn.Sequential(ConvBlock(64, kernel_size=(1,3,3), filters=[32, 32, 128], strides=(1, 2, 2)),
								  CBAM(n_images, reduction_ratio=1)
		)
        self.stage4 = nn.Sequential(ConvBlock(128, kernel_size=(1,3,3), filters=[32, 32, 128], strides=(1, 2, 2)),
								  CBAM(n_images, reduction_ratio=1)
		)
        self.stage5 = nn.Sequential(ConvBlock(128, kernel_size=(1,3,3), filters=[64, 64, 256], strides=(1, 2, 2)),
								  CBAM(n_images, reduction_ratio=1)
		)
        self.stage6 = nn.Sequential(ConvBlock(256, kernel_size=(1,3,3), filters=[64, 64, 256], strides=(1, 2, 2)),
                                  CBAM(n_images, reduction_ratio=1)
        )

        # Mamba per analisi temporale
        if self.mamba:
            self.ln = nn.LayerNorm([256*4*4])
            self.mamba_proj_in = nn.Linear(256*4*4, 256)
            self.mamba_config = MambaConfig(d_model=256,n_layers=1)
            self.mamba = Mamba(self.mamba_config)
            self.fc = nn.Linear(256*n_images, output_dim)

        # ConvLSTM per analisi temporale
        # layer lineare finale fully connected, trasforma vettore in output_dim
        else:
            self.conv_lstm = ConvLSTM(input_dim=256, hidden_dim=64, kernel_size=(3, 3), num_layers=1, batch_first=True, bias=True, return_all_layers=False)
            self.fc = nn.Linear(1024*n_images, output_dim)

    def forward(self, x):
        x = self.conv1(x.float())
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = x.permute(0, 2, 1, 3, 4)  # cambio tensore 5D, da (batch, channels, time, height, width) passo a (batch, time, channels, height, width) necessario per passare x a LSTM o Mamba

        if self.mamba:
            x = x.reshape(x.size(0), x.size(1), -1)  
            x = self.ln(x)
            x = self.mamba_proj_in(x)  # Project to mamba input dimension
            x = self.mamba(x)  # Apply Mamba
            x = torch.flatten(x, start_dim=1)  # Flatten the output

        else:
            x, _ = self.conv_lstm(x)        # lstm genera due output tensore e hidden state delle celle lstm. ritorna solo in tensore x,_  x[0]
            x = x[0]                        # il tensore è 5D (batch, time=4, channels=64, H=4, W=4)
            x = x.permute(0, 2, 1, 3, 4)    # inverte canali - tempo
            x = x.reshape(x.size(0), -1)    # flattening layer (dim 4096)
        x = self.fc(x)                      # layer fully connected (dim = output_dim)
        return x

    

class Multimodal_Encoder(nn.Module):
    def __init__(self, input_dim1=2, input_dim2=1, output_dim=256, n_images1=10, n_images2=20, device='cuda'):
        super(Multimodal_Encoder, self).__init__()
        self.device = device

        # stessa struttura di SingleModal Encoder
        # _1 = sar, _2 = ottico
        self.conv1_1 = nn.Sequential(nn.Conv3d(input_dim1, 16, kernel_size=(1,7,7), padding='same', stride=(1, 1, 1)),
								  nn.BatchNorm3d(16),
								  nn.ReLU()
		)
        self.conv1_2 = nn.Sequential(nn.Conv3d(input_dim2, 16, kernel_size=(1,7,7), padding='same', stride=(1, 1, 1)),
								  nn.BatchNorm3d(16),
								  nn.ReLU()
		)
        self.stage1_1 = nn.Sequential(ConvBlock(16, kernel_size=(1,3,3), filters=[16, 16, 64], strides=(1, 2, 2)),
								  CBAM(n_images1, reduction_ratio=1)
		)
        self.stage1_2 = nn.Sequential(ConvBlock(16, kernel_size=(1,3,3), filters=[16, 16, 64], strides=(1, 2, 2)),
								  CBAM(n_images2, reduction_ratio=1)
		)
        self.stage2_1 = nn.Sequential(ConvBlock(64, kernel_size=(1,3,3), filters=[32, 32, 128], strides=(1, 2, 2)),
								  CBAM(n_images1, reduction_ratio=1)
		)
        self.stage2_2 = nn.Sequential(ConvBlock(64, kernel_size=(1,3,3), filters=[32, 32, 128], strides=(1, 2, 2)),
								  CBAM(n_images2, reduction_ratio=1)
		)
        self.stage3_1 = nn.Sequential(ConvBlock(128, kernel_size=(1,3,3), filters=[32, 32, 128], strides=(1, 2, 2)),
								  CBAM(n_images1, reduction_ratio=1)
		)
        self.stage3_2 = nn.Sequential(ConvBlock(128, kernel_size=(1,3,3), filters=[32, 32, 128], strides=(1, 2, 2)),
                                  CBAM(n_images2, reduction_ratio=1)
        )
        self.stage4_1 = nn.Sequential(ConvBlock(128, kernel_size=(1,3,3), filters=[64, 64, 256], strides=(1, 2, 2)),
								  CBAM(n_images1, reduction_ratio=1)
		)
        self.stage4_2 = nn.Sequential(ConvBlock(128, kernel_size=(1,3,3), filters=[64, 64, 256], strides=(1, 2, 2)),
                                  CBAM(n_images2, reduction_ratio=1)
        )
        self.stage5_1 = nn.Sequential(ConvBlock(256, kernel_size=(1,3,3), filters=[64, 64, 256], strides=(1, 2, 2)),
								  CBAM(n_images1, reduction_ratio=1)
		)
        self.stage5_2 = nn.Sequential(ConvBlock(256, kernel_size=(1,3,3), filters=[64, 64, 256], strides=(1, 2, 2)),
                                  CBAM(n_images2//2, reduction_ratio=1)
        )

        self.conv_lstm = ConvLSTM(input_dim=512, hidden_dim=64, kernel_size=(3, 3), num_layers=1, batch_first=True, bias=True, return_all_layers=False)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(640, output_dim)

    # x in questo caso non è un tensore è un dizionario
    # contiene sia il tensore sar che ottico
    # .float() perchè dati tiff sono interi
    def forward(self, x):
        x1 = x['im1'].float()
        x1 = self.conv1_1(x1)
        x1 = self.stage1_1(x1)
        x1 = self.stage2_1(x1)
        x1 = self.stage3_1(x1)
        x1 = self.stage4_1(x1)
        x1 = self.stage5_1(x1)
        x1 = x1.permute(0, 2, 1, 3, 4)  # (batch, time, channels, height, width)

        x2 = x['im2'].float()#.to(non_blocking=True, device=self.device)
        x2 = self.conv1_2(x2)
        x2 = self.stage1_2(x2)
        x2 = self.stage2_2(x2)
        x2 = self.stage3_2(x2)
        x2 = self.stage4_2(x2)
        x2 = self.stage5_2(x2)
        x2 = x2.permute(0, 2, 1, 3, 4)  # (batch, time, channels, height, width)

        # x diventa tensore e concatenazione canali x1 e x2 (256 + 256 = 512)
        # si passa x a conv_lstm
        x = torch.cat((x1, x2), dim=2)   
        x, _ = self.conv_lstm(x)
        x = x[0] 

        # fonde tempo e canali insieme (4*64)
        # avg spreme immagine  4x4 in 1x1 (batch, 4*64, 1, 1), non lo faceva in singleEcoder, qui ho il doppio dei dati, vettore troppo lungo
        # si usa view invece di permute perche ho fatto avg, che in singleEncoder non c'era
        # layer flatten = vettore dim 4*64
        # fully connecteg layer = output_dim
        x = x.view(x.size(0), x.size(1) * x.size(2), x.size(3), x.size(4))  
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)  # Flatten the output
        x = self.fc(x)  # Fully connected layer for output
        return x


class Singlemodal_CAE(nn.Module):
    def __init__(self, input_dim=2, output_dim=256, n_images=10, mamba=False):
        super(Singlemodal_CAE, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_images = n_images
        self.mamba = mamba
        self.encoder = Singlemodal_Encoder(input_dim=input_dim, output_dim=output_dim, n_images=n_images, mamba=mamba)
        if self.mamba:
            self.fc = nn.Linear(output_dim,256*n_images)
            self.mamba_config = MambaConfig(d_model=256,n_layers=1)
            self.mamba = Mamba(self.mamba_config)
            self.mamba_proj_out = nn.Linear(256, 256*4*4)
        else:
            self.fc = nn.Linear(output_dim,1024*n_images)
            self.conv_lstm = ConvLSTM(input_dim=64, hidden_dim=256, kernel_size=(3, 3), num_layers=1, batch_first=True, bias=True, return_all_layers=False)

        self.stage1 = nn.Sequential(NewDeconvBlock(256, kernel_size=(1,3,3), filters=[64, 64, 256], strides=(1, 2, 2)),
								  CBAM(n_images, reduction_ratio=1)
		)
        self.stage2 = nn.Sequential(NewDeconvBlock(256, kernel_size=(1,3,3), filters=[64, 64, 256], strides=(1, 2, 2)),
								  CBAM(n_images, reduction_ratio=1)
		)
        self.stage3 = nn.Sequential(NewDeconvBlock(256, kernel_size=(1,3,3), filters=[32, 32, 128], strides=(1, 2, 2)),
								  CBAM(n_images, reduction_ratio=1)
		)
        self.stage4 = nn.Sequential(NewDeconvBlock(128, kernel_size=(1,3,3), filters=[32, 32, 128], strides=(1, 2, 2)),
								  CBAM(n_images, reduction_ratio=1)
		)
        self.stage5 = nn.Sequential(NewDeconvBlock(128, kernel_size=(1,3,3), filters=[16, 16, 64], strides=(1, 2, 2)),
								  CBAM(n_images, reduction_ratio=1)
		)    
        self.stage6 = nn.Sequential(NewDeconvBlock(64, kernel_size=(1,3,3), filters=[16, 16, 64], strides=(1, 2, 2)),
								  CBAM(n_images, reduction_ratio=1)
		)                         
        self.conv1 = nn.Conv3d(64, input_dim, kernel_size=(1,7,7), padding='same', stride=(1, 1, 1))
          
                
    # x passa dal singleEncoder
    # si rifà fc per ripristinare le dimensioni di prima (pre fc singleEncoder)
    # è il primo passaggio di ricorstruzione
    def forward(self, x):
        x = x.float()
        x = self.encoder(x)
        x = self.fc(x)

        if self.mamba:
            x = x.reshape(x.size(0), self.n_images, 256)        # Reshape to (batch, time, features)
            x = self.mamba(x)                                   # Apply Mamba
            x = self.mamba_proj_out(x)                          # Project back to spatial dimensions
            x = x.reshape(x.size(0), self.n_images, 256, 4, 4)  # Reshape to (batch, channels, time, height, width)

        else:
            x = x.reshape(x.size(0), self.n_images, 64, 4, 4)   # (batch, time, channels, height, width)
            x, _ = self.conv_lstm(x)
            x = x[0]  

        x = x.permute(0, 2, 1, 3, 4)                            # (batch, channels, time, height, width)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.conv1(x)
        return x


# ----- NUOVE FUNZIONI -----    

# masked autoencoder 
# funzione Singlemodal_Encoder modificata:
#   - aggiunta parametro output_channels 
#   - 
class MaskedAutoEncoder(nn.Module):
    def __init__(self, input_dim=2, output_channels=None, output_dim=256, n_images=10, mamba=False):
        super(MaskedAutoEncoder, self).__init__()
        self.input_dim = input_dim
        self.output_channels = output_channels if output_channels is not None else input_dim    
        self.output_dim = output_dim
        self.n_images = n_images
        self.mamba = mamba
        self.encoder = Singlemodal_Encoder(input_dim=input_dim, output_dim=output_dim, n_images=n_images, mamba=mamba)
        if self.mamba:
            self.fc = nn.Linear(output_dim,256*n_images)
            self.mamba_config = MambaConfig(d_model=256,n_layers=1)
            self.mamba = Mamba(self.mamba_config)
            self.mamba_proj_out = nn.Linear(256, 256*4*4)
        else:
            self.fc = nn.Linear(output_dim,1024*n_images)
            self.conv_lstm = ConvLSTM(input_dim=64, hidden_dim=256, kernel_size=(3, 3), num_layers=1, batch_first=True, bias=True, return_all_layers=False)

        self.stage1 = nn.Sequential(DeconvBlock(256, kernel_size=(1,3,3), filters=[64, 64, 256], strides=(1, 2, 2)),
                                CBAM(n_images, reduction_ratio=1)
        )
        self.stage2 = nn.Sequential(DeconvBlock(256, kernel_size=(1,3,3), filters=[64, 64, 256], strides=(1, 2, 2)),
                                CBAM(n_images, reduction_ratio=1)
        )
        self.stage3 = nn.Sequential(DeconvBlock(256, kernel_size=(1,3,3), filters=[32, 32, 128], strides=(1, 2, 2)),
                                CBAM(n_images, reduction_ratio=1)
        )
        self.stage4 = nn.Sequential(DeconvBlock(128, kernel_size=(1,3,3), filters=[32, 32, 128], strides=(1, 2, 2)),
                                CBAM(n_images, reduction_ratio=1)
        )
        self.stage5 = nn.Sequential(DeconvBlock(128, kernel_size=(1,3,3), filters=[16, 16, 64], strides=(1, 2, 2)),
                                CBAM(n_images, reduction_ratio=1)
        )    
        self.stage6 = nn.Sequential(DeconvBlock(64, kernel_size=(1,3,3), filters=[16, 16, 64], strides=(1, 2, 2)),
                                CBAM(n_images, reduction_ratio=1)
        )                         
        self.conv1 = nn.Conv3d(64, self.output_channels, kernel_size=(1,7,7), padding='same', stride=(1, 1, 1))
        
                
    # x passa dal singleEncoder
    # si rifà fc per ripristinare le dimensioni di prima (pre fc singleEncoder)
    # è il primo passaggio di ricorstruzione
    def forward(self, x):
        x = x.float()
        x = self.encoder(x)
        x = self.fc(x)

        if self.mamba:
            x = x.reshape(x.size(0), self.n_images, 256)        # Reshape to (batch, time, features)
            x = self.mamba(x)                                   # Apply Mamba
            x = self.mamba_proj_out(x)                          # Project back to spatial dimensions
            x = x.reshape(x.size(0), self.n_images, 256, 4, 4)  # Reshape to (batch, channels, time, height, width)

        else:
            x = x.reshape(x.size(0), self.n_images, 64, 4, 4)   # (batch, time, channels, height, width)
            x, _ = self.conv_lstm(x)
            x = x[0]  

        x = x.permute(0, 2, 1, 3, 4)                            # (batch, channels, time, height, width)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.conv1(x)
        return x  




# no lstm o mamba
# output non piu vettore 1d ma mappa feature 8 o 16 canali

class Singlemodal_Encoder_2d(nn.Module):
    def __init__(self, input_dim=2, output_dim=16, n_images=4, n_head=8, d_k=8, ltae=False):
        super(Singlemodal_Encoder_2d, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_images = n_images
        self.ltae = ltae

        # Uguale a Singlemodal_Encoder
        # stage 0: scansione (1x7x7) considera un t alla volta
        self.conv1 = nn.Sequential(
            nn.Conv3d(input_dim, 16, kernel_size=(1, 7, 7), padding='same', stride=(1, 1, 1)),
            nn.BatchNorm3d(16),
            nn.ReLU()
        )

        # stage 1-2: ridimensione spaziale H e W (256 -> 128 -> 64)
        self.stage1 = nn.Sequential(ConvBlock(16, kernel_size=(1, 3, 3), filters=[16, 16, 64], strides=(1, 2, 2)),
                                     CBAM(n_images, reduction_ratio=1))
        self.stage2 = nn.Sequential(ConvBlock(64, kernel_size=(1, 3, 3), filters=[16, 16, 64], strides=(1, 2, 2)),
                                     CBAM(n_images, reduction_ratio=1))

        # stage 3-6: dim spaziale rimane 64x64, i canali aumentano a 256
        self.stage3 = nn.Sequential(ConvBlock(64, kernel_size=(1, 3, 3), filters=[32, 32, 128], strides=(1, 1, 1)),
                                     CBAM(n_images, reduction_ratio=1))
        self.stage4 = nn.Sequential(ConvBlock(128, kernel_size=(1, 3, 3), filters=[32, 32, 128], strides=(1, 1, 1)),
                                     CBAM(n_images, reduction_ratio=1))
        self.stage5 = nn.Sequential(ConvBlock(128, kernel_size=(1, 3, 3), filters=[64, 64, 256], strides=(1, 1, 1)),
                                     CBAM(n_images, reduction_ratio=1))
        self.stage6 = nn.Sequential(ConvBlock(256, kernel_size=(1, 3, 3), filters=[64, 64, 256], strides=(1, 1, 1)),
                                     CBAM(n_images, reduction_ratio=1))

        # Ltae : attention e fusione 4 istanti, output canali = output_dim
        if self.ltae:
            self.temporal_attn = LTAE2d(
                in_channels=256,
                n_head=n_head,
                d_k=d_k,
                mlp=[256, output_dim],
                d_model=256,
                T=1000,
                return_att=False,
                positional_encoding=True,
            )
        else:
            self.conv_lstm = ConvLSTM(input_dim=256, hidden_dim=output_dim, kernel_size=(3, 3),
                                       num_layers=1, batch_first=True, bias=True, return_all_layers=False)

    def forward(self, x):
        x = self.conv1(x.float())
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = x.permute(0, 2, 1, 3, 4)  # (batch, channels, time, H, W) -> (batch, time, channels, H, W)

        if self.ltae:   
            batch_positions = torch.arange(self.n_images, device=x.device).float().unsqueeze(0).expand(x.size(0), -1)   # necessario per passare gli istanti corretti di ogni serie nello stesso batch
            x = self.temporal_attn(x, batch_positions=batch_positions)  # (batch, output_dim, 64, 64)
        else:
            _, last_states = self.conv_lstm(x)
            x = last_states[0][0]  # stato nascosto finale del layer 0 -> (batch, output_dim, 64, 64)

        return x


class Singlemodal_Encoder_2d_ltae(nn.Module):
    def __init__(self, input_dim=2, output_dim=16, n_images=4, n_head=8, d_k=8, ltae=False, canale_tempo=False):
        super(Singlemodal_Encoder_2d_ltae, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_images = n_images
        self.ltae = ltae
        self.canale_tempo = canale_tempo                    # MAE: canale con la posizione temporale (serve alla ConvLSTM)

        in_conv1 = input_dim + 1 if canale_tempo else input_dim
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_conv1, 16, kernel_size=(1, 7, 7), padding='same', stride=(1, 1, 1)),
            nn.BatchNorm3d(16),
            nn.ReLU()
        )

        # stage 1-2: ridimensione spaziale H e W (256 -> 128 -> 64)
        self.stage1 = nn.Sequential(ConvBlock(16, kernel_size=(1, 3, 3), filters=[16, 16, 64], strides=(1, 2, 2)),
                                     ltaeCBAM(n_images, reduction_ratio=1))
        self.stage2 = nn.Sequential(ConvBlock(64, kernel_size=(1, 3, 3), filters=[16, 16, 64], strides=(1, 2, 2)),
                                     ltaeCBAM(n_images, reduction_ratio=1))

        # stage 3-6: dim spaziale rimane 64x64, i canali aumentano a 256
        self.stage3 = nn.Sequential(ConvBlock(64, kernel_size=(1, 3, 3), filters=[32, 32, 128], strides=(1, 1, 1)),
                                     ltaeCBAM(n_images, reduction_ratio=1))
        self.stage4 = nn.Sequential(ConvBlock(128, kernel_size=(1, 3, 3), filters=[32, 32, 128], strides=(1, 1, 1)),
                                     ltaeCBAM(n_images, reduction_ratio=1))
        self.stage5 = nn.Sequential(ConvBlock(128, kernel_size=(1, 3, 3), filters=[64, 64, 256], strides=(1, 1, 1)),
                                     ltaeCBAM(n_images, reduction_ratio=1))
        self.stage6 = nn.Sequential(ConvBlock(256, kernel_size=(1, 3, 3), filters=[64, 64, 256], strides=(1, 1, 1)),
                                     ltaeCBAM(n_images, reduction_ratio=1))

        # Ltae : attention e fusione 4 istanti, output canali = output_dim
        if self.ltae:
            self.temporal_attn = LTAE2d(
                in_channels=256,
                n_head=n_head,
                d_k=d_k,
                mlp=[256, output_dim],
                d_model=256,
                T=1000,
                return_att=False,
                positional_encoding=True,
            )
        else:
            self.conv_lstm = ConvLSTM(input_dim=256, hidden_dim=output_dim, kernel_size=(3, 3),
                                       num_layers=1, batch_first=True, bias=True, return_all_layers=False)

    def forward(self, x, t_idx=None):
        # t_idx: (B, T) posizioni reali degli istanti presenti; None = serie completa 0..T-1
        B, C, T, H, W = x.shape
        if t_idx is None:
            t_idx = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        x = x.float()

        if self.canale_tempo:                               # posizione come canale in ingresso (0, 1/3, 2/3, 1)
            tempo = (t_idx.float() / (self.n_images - 1)).view(B, 1, T, 1, 1).expand(B, 1, T, H, W)
            x = torch.cat([x, tempo], dim=1)

        x = self.conv1(x)
        for stage in (self.stage1, self.stage2, self.stage3, self.stage4, self.stage5, self.stage6):
            x = stage[0](x)                                 # ConvBlock: un istante alla volta
            x = stage[1](x, t_idx)                          # CBAM: pesi alle posizioni reali
        x = x.permute(0, 2, 1, 3, 4)                        # (B, T, C, H, W)

        if self.ltae:
            x = self.temporal_attn(x, batch_positions=t_idx.float())
        else:
            if not self.canale_tempo and T < self.n_images:
                raise Exception("ConvLSTM con istanti tolti: serve canale_tempo=True per sapere quale manca")
            _, last_states = self.conv_lstm(x)
            x = last_states[0][0]                           # (B, output_dim, 64, 64)

        return x



class Singlemodal_CAE_2d(nn.Module):
    def __init__(self, input_dim=2, output_dim=16, n_images=4, n_head=8, d_k=8, ltae=False):
        super(Singlemodal_CAE_2d, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_images = n_images
        self.ltae = ltae
        self.encoder = Singlemodal_Encoder_2d(input_dim=input_dim, output_dim=output_dim,
                                            n_images=n_images, n_head=n_head, d_k=d_k, ltae=ltae)

        
        if self.ltae:  
            self.decoder_pos_encoder = PositionalEncoder(d=self.output_dim, T=1000, repeat=None)
        else:
            None

        # ConvLSTM per ricreare dimensione temporale iniziale:
        # stesso input ripetuto 4 volte (output encoder), hidden state prende genera istante 1, poi aggiorna il suo stato -> istante 2 è diverso anche se input è lo stesso
        # lstm dovrebbe imparare evoluzione temporale e stagionale
        self.conv_lstm = ConvLSTM(input_dim=output_dim, hidden_dim=256, kernel_size=(3, 3),
                                   num_layers=1, batch_first=True, bias=True, return_all_layers=False)

        # stage 1-4: solo canali, dim spaziale (64x64) 
        self.stage1 = nn.Sequential(NewDeconvBlock(256, kernel_size=(1, 3, 3), filters=[64, 64, 256], strides=(1, 1, 1)),
                                     CBAM(n_images, reduction_ratio=1))
        
        self.stage2 = nn.Sequential(NewDeconvBlock(256, kernel_size=(1, 3, 3), filters=[64, 64, 256], strides=(1, 1, 1)),
                                     CBAM(n_images, reduction_ratio=1))
        
        self.stage3 = nn.Sequential(NewDeconvBlock(256, kernel_size=(1, 3, 3), filters=[32, 32, 128], strides=(1, 1, 1)),
                                     CBAM(n_images, reduction_ratio=1))
        
        self.stage4 = nn.Sequential(NewDeconvBlock(128, kernel_size=(1, 3, 3), filters=[32, 32, 128], strides=(1, 1, 1)),
                                     CBAM(n_images, reduction_ratio=1))
        
        # stage 5-6: dim spaziale 64 -> 128 -> 256 
        self.stage5 = nn.Sequential(NewDeconvBlock(128, kernel_size=(1, 3, 3), filters=[16, 16, 64], strides=(1, 2, 2)),
                                     CBAM(n_images, reduction_ratio=1))
        self.stage6 = nn.Sequential(NewDeconvBlock(64, kernel_size=(1, 3, 3), filters=[16, 16, 64], strides=(1, 2, 2)),
                                     CBAM(n_images, reduction_ratio=1))
        self.conv1 = nn.Conv3d(64, input_dim, kernel_size=(1, 7, 7), padding='same', stride=(1, 1, 1))

    def forward(self, x):
        x = x.float()
        x = self.encoder(x)                                         # (batch, output_dim, 64, 64) 

        x = x.unsqueeze(1).expand(-1, self.n_images, -1, -1, -1)    # stesso input 4 volte -> (batch, 4, output_dim, 64, 64)

        if self.ltae:
            batch_positions = torch.arange(self.n_images, device=x.device).float().unsqueeze(0)   # (1, 4)
            pos = self.decoder_pos_encoder(batch_positions)           # (1, 4, output_dim)
            pos = pos.unsqueeze(-1).unsqueeze(-1)                      # (1, 4, output_dim, 1, 1)
            x = x + pos                                                # broadcasting su batch, H, W

        x, _ = self.conv_lstm(x)
        x = x[0]                                                    # (batch, 4, 256, 64, 64)

        x = x.permute(0, 2, 1, 3, 4)                                # (batch, 256, 4, 64, 64)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)                                          # (batch, 64, 4, 256, 256)
        x = self.conv1(x)       
        return x                              


class Singlemodal_CAE_2d_ltae(nn.Module):
    def __init__(self, input_dim=2, output_dim=16, n_images=4, n_head=8, d_k=8, ltae=False, canale_tempo=False):
        super(Singlemodal_CAE_2d_ltae, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_images = n_images
        self.ltae = ltae
        self.encoder = Singlemodal_Encoder_2d_ltae(input_dim=input_dim, output_dim=output_dim, n_images=n_images,
                                              n_head=n_head, d_k=d_k, ltae=ltae, canale_tempo=canale_tempo)

        
        if self.ltae:  
            self.decoder_pos_encoder = PositionalEncoder(d=self.output_dim, T=1000, repeat=None)
        else:
            None

        # ConvLSTM per ricreare dimensione temporale iniziale:
        # stesso input ripetuto 4 volte (output encoder), hidden state prende genera istante 1, poi aggiorna il suo stato -> istante 2 è diverso anche se input è lo stesso
        # lstm dovrebbe imparare evoluzione temporale e stagionale
        self.conv_lstm = ConvLSTM(input_dim=output_dim, hidden_dim=256, kernel_size=(3, 3),
                                   num_layers=1, batch_first=True, bias=True, return_all_layers=False)

        # stage 1-4: solo canali, dim spaziale (64x64) 
        self.stage1 = nn.Sequential(NewDeconvBlock(256, kernel_size=(1, 3, 3), filters=[64, 64, 256], strides=(1, 1, 1)),
                                     ltaeCBAM(n_images, reduction_ratio=1))
        
        self.stage2 = nn.Sequential(NewDeconvBlock(256, kernel_size=(1, 3, 3), filters=[64, 64, 256], strides=(1, 1, 1)),
                                     ltaeCBAM(n_images, reduction_ratio=1))
        
        self.stage3 = nn.Sequential(NewDeconvBlock(256, kernel_size=(1, 3, 3), filters=[32, 32, 128], strides=(1, 1, 1)),
                                     ltaeCBAM(n_images, reduction_ratio=1))
        
        self.stage4 = nn.Sequential(NewDeconvBlock(128, kernel_size=(1, 3, 3), filters=[32, 32, 128], strides=(1, 1, 1)),
                                     ltaeCBAM(n_images, reduction_ratio=1))
        
        # stage 5-6: dim spaziale 64 -> 128 -> 256 
        self.stage5 = nn.Sequential(NewDeconvBlock(128, kernel_size=(1, 3, 3), filters=[16, 16, 64], strides=(1, 2, 2)),
                                     ltaeCBAM(n_images, reduction_ratio=1))
        self.stage6 = nn.Sequential(NewDeconvBlock(64, kernel_size=(1, 3, 3), filters=[16, 16, 64], strides=(1, 2, 2)),
                                     ltaeCBAM(n_images, reduction_ratio=1))
        self.conv1 = nn.Conv3d(64, input_dim, kernel_size=(1, 7, 7), padding='same', stride=(1, 1, 1))

    def forward(self, x, t_idx=None):
        x = x.float()
        x = self.encoder(x, t_idx)                          # MAE: posizioni reali degli istanti presenti

        x = x.unsqueeze(1).expand(-1, self.n_images, -1, -1, -1)    # stesso input 4 volte -> (batch, 4, output_dim, 64, 64)

        if self.ltae:
            batch_positions = torch.arange(self.n_images, device=x.device).float().unsqueeze(0)   # (1, 4)
            pos = self.decoder_pos_encoder(batch_positions)           # (1, 4, output_dim)
            pos = pos.unsqueeze(-1).unsqueeze(-1)                      # (1, 4, output_dim, 1, 1)
            x = x + pos                                                # broadcasting su batch, H, W

        x, _ = self.conv_lstm(x)
        x = x[0]                                                    # (batch, 4, 256, 64, 64)

        x = x.permute(0, 2, 1, 3, 4)                                # (batch, 256, 4, 64, 64)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)                                          # (batch, 64, 4, 256, 256)
        x = self.conv1(x)       
        return x                                                                        



# con attention

class Singlemodal_Encoder_attn(nn.Module):
    def __init__(self, input_dim=2, output_dim=16, n_images=4, n_head=8, d_k=8, ltae=False, spac_net=False):
        super(Singlemodal_Encoder_attn, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_images = n_images
        self.ltae = ltae
        self.spac_net = spac_net

        # stage 0: scansione (1x7x7) considera un t alla volta
        self.conv1 = nn.Sequential(
            nn.Conv3d(input_dim, 16, kernel_size=(1, 7, 7), padding='same', stride=(1, 1, 1)),
            nn.BatchNorm3d(16),
            nn.ReLU()
        )

        # gate spaziale a 256x256, prima del primo stride
        # reduction_ratio=4 
        self.gate0 = spatialCBAM(16, reduction_ratio=4)

        # stage 1-2: ridimensione spaziale H e W (256 -> 128 -> 64)
        # CBAM(canali in uscita dal ConvBlock) = ultimo valore di filters
        self.stage1 = nn.Sequential(ConvBlock(16, kernel_size=(1, 3, 3), filters=[16, 16, 64], strides=(1, 2, 2)), spatialCBAM(64))
        self.stage2 = nn.Sequential(ConvBlock(64, kernel_size=(1, 3, 3), filters=[16, 16, 64], strides=(1, 2, 2)), spatialCBAM(64))

        # stage 3-6: dim spaziale rimane 64x64, i canali aumentano a 256
        self.stage3 = nn.Sequential(ConvBlock(64, kernel_size=(1, 3, 3), filters=[32, 32, 128], strides=(1, 1, 1)), spatialCBAM(128))
        self.stage4 = nn.Sequential(ConvBlock(128, kernel_size=(1, 3, 3), filters=[32, 32, 128], strides=(1, 1, 1)), spatialCBAM(128))
        self.stage5 = nn.Sequential(ConvBlock(128, kernel_size=(1, 3, 3), filters=[64, 64, 256], strides=(1, 1, 1)), spatialCBAM(256))
        self.stage6 = nn.Sequential(ConvBlock(256, kernel_size=(1, 3, 3), filters=[64, 64, 256], strides=(1, 1, 1)), spatialCBAM(256))

        # attn spaziale a 64x64: ogni pixel si confronta con tutta la mappa
        # sr_ratio=4 -> key/value su mappa 16x16
        if spac_net:
            self.self_attn = SpatialAttn2d(256, n_head=8, sr_ratio=4)

        # Ltae : attention e fusione 4 istanti, output canali = output_dim
        if self.ltae:
            self.temporal_attn = LTAE2d(
                in_channels=256,
                n_head=n_head,
                d_k=d_k,
                mlp=[256, output_dim],
                d_model=256,
                T=1000,
                return_att=False,
                positional_encoding=True,
            )
        else:
            self.conv_lstm = ConvLSTM(input_dim=256, hidden_dim=output_dim, kernel_size=(3, 3),
                                       num_layers=1, batch_first=True, bias=True, return_all_layers=False)

    def forward(self, x):
        x = self.conv1(x.float())               # (batch, 16, 4, 256, 256)

        x = self.gate0(x)                   # stessa shape
        x = self.stage1(x)                      # (batch, 64, 4, 128, 128)
        x = self.stage2(x)                      # (batch, 64, 4, 64, 64)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)                      # (batch, 256, 4, 64, 64)

        if self.spac_net:
            x = self.self_attn(x)               # stessa shape

        x = x.permute(0, 2, 1, 3, 4)            # (batch, channels, time, H, W) -> (batch, time, channels, H, W)

        if self.ltae:
            batch_positions = torch.arange(self.n_images, device=x.device).float().unsqueeze(0).expand(x.size(0), -1)
            x = self.temporal_attn(x, batch_positions=batch_positions)  # (batch, output_dim, 64, 64)
        else:
            _, last_states = self.conv_lstm(x)
            x = last_states[0][0]               # (batch, output_dim, 64, 64)

        return x


class Singlemodal_CAE_attn(nn.Module):
    def __init__(self, input_dim=2, output_dim=16, n_images=4, n_head=8, d_k=8, ltae=False, spac_net=False):
        super(Singlemodal_CAE_attn, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_images = n_images
        self.ltae = ltae
        self.spac_net = spac_net

        # i flag passano all'encoder: gate e self-attention stanno solo lì
        self.encoder = Singlemodal_Encoder_attn(input_dim=input_dim, output_dim=output_dim, n_images=n_images, n_head=n_head, d_k=d_k, ltae=ltae, spac_net=spac_net)

        if self.ltae:
            self.decoder_pos_encoder = PositionalEncoder(d=self.output_dim, T=1000, repeat=None)

        # ConvLSTM per ricreare dimensione temporale iniziale:
        # stesso input ripetuto 4 volte (output encoder), hidden state genera istante 1, poi aggiorna il suo stato -> istante 2 è diverso anche se input è lo stesso
        # lstm dovrebbe imparare evoluzione temporale e stagionale
        self.conv_lstm = ConvLSTM(input_dim=output_dim, hidden_dim=256, kernel_size=(3, 3),
                                  num_layers=1, batch_first=True, bias=True, return_all_layers=False)

        # stage 1-4: solo canali, dim spaziale (64x64)
        # CBAM(canali in uscita dal NewDeconvBlock) = ultimo valore di filters
        self.stage1 = nn.Sequential(NewDeconvBlock(256, kernel_size=(1, 3, 3), filters=[64, 64, 256], strides=(1, 1, 1)), spatialCBAM(256))
        self.stage2 = nn.Sequential(NewDeconvBlock(256, kernel_size=(1, 3, 3), filters=[64, 64, 256], strides=(1, 1, 1)), spatialCBAM(256))
        self.stage3 = nn.Sequential(NewDeconvBlock(256, kernel_size=(1, 3, 3), filters=[32, 32, 128], strides=(1, 1, 1)), spatialCBAM(128))
        self.stage4 = nn.Sequential(NewDeconvBlock(128, kernel_size=(1, 3, 3), filters=[32, 32, 128], strides=(1, 1, 1)), spatialCBAM(128))

        # stage 5-6: dim spaziale 64 -> 128 -> 256
        self.stage5 = nn.Sequential(NewDeconvBlock(128, kernel_size=(1, 3, 3), filters=[16, 16, 64], strides=(1, 2, 2)), spatialCBAM(64))
        self.stage6 = nn.Sequential(NewDeconvBlock(64, kernel_size=(1, 3, 3), filters=[16, 16, 64], strides=(1, 2, 2)), spatialCBAM(64))
        self.conv1 = nn.Conv3d(64, input_dim, kernel_size=(1, 7, 7), padding='same', stride=(1, 1, 1))

    def forward(self, x):
        x = x.float()
        x = self.encoder(x)                                         # (batch, output_dim, 64, 64)

        x = x.unsqueeze(1).expand(-1, self.n_images, -1, -1, -1)    # stesso input 4 volte -> (batch, 4, output_dim, 64, 64)

        if self.ltae:
            batch_positions = torch.arange(self.n_images, device=x.device).float().unsqueeze(0)   # (1, 4)
            pos = self.decoder_pos_encoder(batch_positions)          # (1, 4, output_dim)
            pos = pos.unsqueeze(-1).unsqueeze(-1)                     # (1, 4, output_dim, 1, 1)
            x = x + pos                                               # broadcasting su batch, H, W

        x, _ = self.conv_lstm(x)
        x = x[0]                                                    # (batch, 4, 256, 64, 64)

        x = x.permute(0, 2, 1, 3, 4)                                # (batch, 256, 4, 64, 64)
        x = self.stage1(x)                                          # (batch, 256, 4, 64, 64)
        x = self.stage2(x)
        x = self.stage3(x)                                          # (batch, 128, 4, 64, 64)
        x = self.stage4(x)
        x = self.stage5(x)                                          # (batch, 64, 4, 128, 128)
        x = self.stage6(x)                                          # (batch, 64, 4, 256, 256)
        x = self.conv1(x)                                           # (batch, input_dim, 4, 256, 256)
        return x













# DOMANDE
#
# 1. CBAM channel_in -> canali o tempo?
# 2. CBAM reduction_ratio -> solo 4 istanti temporali, serve?
# 3. Multimodal_Encoder mai usato
#
