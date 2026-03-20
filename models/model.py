"""
Hierarchical 4-Modality Multi-Step Quantile Regression Model.

Architecture:
  - Modality 1 (air quality):   Linear projection -> LSTM -> FC (128-d)
  - Modality 2 (meteorological): Linear projection -> LSTM -> FC (128-d)
  - Modality 3 (land/environment): Linear projection -> Transformer Encoder -> FC (256-d)
  - Modality 4 (socioeconomic):  FC network (128-d)
  - Local fusion:  concat(mod1, mod2, mod3) -> FC (256-d)
  - Gated fusion:  gate * local + (1-gate) * global -> FC (256-d)
  - Decoder:       Transformer Decoder with learnable queries -> quantile output
"""

import torch
import torch.nn as nn


class Hierarchical4ModalMultiStepModelQuantile(nn.Module):
    """4-modality hierarchical model with quantile regression output.

    Supports configurable prediction length and number of quantiles,
    enabling both 3-day (4h resolution, 19 steps) and 14-day (daily
    resolution, 15 steps) prediction, and arbitrary quantile sets.

    Args:
        mod1_raw_dim: Feature dimension of modality 1 (default 7, air quality).
        mod2_raw_dim: Feature dimension of modality 2 (default 8, meteorological).
        mod3_raw_dim: Feature dimension of modality 3 (default 18, land/environment).
        mod4_raw_dim: Feature dimension of modality 4 (default 8, socioeconomic).
        prediction_length: Number of prediction steps (e.g. 19 for 3-day, 15 for 14-day).
        target_dim: Output dimension per quantile (default 1).
        n_quantiles: Number of quantiles to predict (e.g. 3 for [0.1, 0.5, 0.9]).
        lstm1_hidden: Hidden size of LSTM for modality 1.
        lstm2_hidden: Hidden size of LSTM for modality 2.
        transformer_dim: Dimension of transformer encoder/decoder.
        num_heads: Number of attention heads.
        num_layers: Number of transformer decoder layers.
        dropout: Dropout rate.
    """

    def __init__(self,
                 mod1_raw_dim=7,
                 mod2_raw_dim=8,
                 mod3_raw_dim=18,
                 mod4_raw_dim=8,
                 prediction_length=19,
                 target_dim=1,
                 n_quantiles=3,
                 lstm1_hidden=256,
                 lstm2_hidden=256,
                 transformer_dim=256,
                 num_heads=16,
                 num_layers=4,
                 dropout=0.1):
        super().__init__()
        self.n_quantiles = n_quantiles
        self.prediction_length = prediction_length

        # --- Modality 1: Air quality (sliding window -> LSTM) ---
        self.mod1_proj = nn.Linear(mod1_raw_dim, 256)
        self.lstm1 = nn.LSTM(input_size=256, hidden_size=lstm1_hidden,
                             num_layers=3, batch_first=True)
        self.mod1_fc = nn.Linear(lstm1_hidden, 128)

        # --- Modality 2: Meteorological (sliding window -> LSTM) ---
        self.mod2_proj = nn.Linear(mod2_raw_dim, 256)
        self.lstm2 = nn.LSTM(input_size=256, hidden_size=lstm2_hidden,
                             num_layers=3, batch_first=True)
        self.mod2_fc = nn.Linear(lstm2_hidden, 128)

        # --- Modality 3: Land/environment (current timestep -> Transformer Encoder) ---
        self.mod3_proj = nn.Linear(mod3_raw_dim, 256)
        self.mod3_projection = nn.Linear(256, transformer_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim, nhead=num_heads, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.mod3_fc = nn.Linear(transformer_dim, 256)

        # --- Modality 4: Socioeconomic (current timestep -> FC) ---
        self.mod4_fc = nn.Sequential(
            nn.Linear(mod4_raw_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128)
        )

        # --- Local feature fusion (mod1 + mod2 + mod3) ---
        # 128 + 128 + 256 = 512 -> 256
        self.local_fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 256)
        )

        # --- Gated fusion (local + global) ---
        self.fusion_gate = nn.Sequential(
            nn.Linear(256 + 128, 1),
            nn.Sigmoid()
        )
        self.fusion_fc = nn.Linear(256 + 128, 256)

        # --- Multi-step prediction: Transformer Decoder ---
        self.fc_proj = nn.Linear(256, transformer_dim)
        self.query_embedding = nn.Parameter(
            torch.randn(prediction_length, transformer_dim))
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=transformer_dim, nhead=num_heads, dropout=dropout)
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers)
        self.final_fc_quantile = nn.Linear(
            transformer_dim, target_dim * n_quantiles)

    def forward(self, x_mod1, x_mod2, x_mod3, x_mod4):
        """Forward pass.

        Args:
            x_mod1: (B, seq_len, mod1_raw_dim) air quality time series.
            x_mod2: (B, seq_len, mod2_raw_dim) meteorological time series.
            x_mod3: (B, mod3_raw_dim) land/environment features.
            x_mod4: (B, mod4_raw_dim) socioeconomic features.

        Returns:
            (B, prediction_length, n_quantiles) quantile predictions.
        """
        # Modality 1: LSTM encoder
        proj1 = self.mod1_proj(x_mod1)               # (B, seq_len, 256)
        _, (h_n1, _) = self.lstm1(proj1)              # h_n1: (3, B, lstm1_hidden)
        feat1 = self.mod1_fc(h_n1[-1])                # (B, 128)

        # Modality 2: LSTM encoder
        proj2 = self.mod2_proj(x_mod2)               # (B, seq_len, 256)
        _, (h_n2, _) = self.lstm2(proj2)              # h_n2: (3, B, lstm2_hidden)
        feat2 = self.mod2_fc(h_n2[-1])                # (B, 128)

        # Modality 3: Transformer encoder
        proj3 = self.mod3_proj(x_mod3)               # (B, 256)
        proj3 = proj3.unsqueeze(1)                    # (B, 1, 256)
        proj3 = self.mod3_projection(proj3).permute(1, 0, 2)  # (1, B, d)
        trans_out = self.transformer(proj3)           # (1, B, d)
        trans_out = trans_out.permute(1, 0, 2)        # (B, 1, d)
        pooled3 = trans_out.mean(dim=1)               # (B, d)
        feat3 = self.mod3_fc(pooled3)                 # (B, 256)

        # Local fusion
        local_concat = torch.cat([feat1, feat2, feat3], dim=1)  # (B, 512)
        local_feature = self.local_fc(local_concat)              # (B, 256)

        # Global branch (modality 4)
        global_feature = self.mod4_fc(x_mod4)         # (B, 128)

        # Gated fusion
        lg_concat = torch.cat([local_feature, global_feature], dim=1)  # (B, 384)
        gate = self.fusion_gate(lg_concat)            # (B, 1)
        fusion_vec = torch.cat(
            [gate * local_feature, (1 - gate) * global_feature], dim=1)  # (B, 384)
        fusion_feat = self.fusion_fc(fusion_vec)      # (B, 256)

        # Transformer decoder for multi-step prediction
        x = self.fc_proj(fusion_feat)                 # (B, d)
        memory = x.unsqueeze(0)                       # (1, B, d)
        queries = self.query_embedding.unsqueeze(1).repeat(1, x.size(0), 1)
        decoder_output = self.transformer_decoder(queries, memory)
        decoder_output = decoder_output.permute(1, 0, 2)  # (B, T, d)

        # Quantile output
        quantile_output = self.final_fc_quantile(decoder_output)
        B, T, _ = quantile_output.size()
        quantile_output = quantile_output.view(B, T, self.n_quantiles)
        return quantile_output
