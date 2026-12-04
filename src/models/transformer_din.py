import torch
from torch import nn
from .DIN import DIN


class TransformerDIN(DIN):

    def __init__(
        self,
        feature_map,
        transformer_heads=4,
        transformer_layers=2,
        transformer_ffn_dim=256,
        transformer_dropout=0.1,
        max_len=50,
        **kwargs
    ):

        super().__init__(feature_map, **kwargs)

        dim = self.item_info_dim

        assert dim % transformer_heads == 0

        self.position_embedding = nn.Embedding(
            max_len,
            dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=transformer_heads,
            dim_feedforward=transformer_ffn_dim,
            dropout=transformer_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_layers,
            enable_nested_tensor=False
        )

        self.sequence_norm = nn.LayerNorm(dim)

        nn.init.normal_(
            self.position_embedding.weight,
            std=0.02
        )

        # Recompile after adding Transformer parameters
        self.model_to_device()

        self.compile(
            kwargs["optimizer"],
            kwargs["loss"],
            kwargs.get("learning_rate", 1e-3)
        )

    def forward(self, inputs):

        batch_dict, item_dict, mask = (
            self.get_inputs(inputs)
        )

        emb_list = []

        if batch_dict:

            context_emb = self.embedding_layer(
                batch_dict,
                flatten_emb=True
            )

            emb_list.append(context_emb)

        item_emb = self.embedding_layer(
            item_dict,
            flatten_emb=True
        )

        batch_size = mask.shape[0]

        item_emb = item_emb.reshape(
            batch_size,
            -1,
            self.item_info_dim
        )

        # Candidate item
        target_emb = item_emb[:, -1, :]

        # User history
        sequence_emb = item_emb[:, :-1, :]

        seq_len = sequence_emb.shape[1]

        positions = torch.arange(
            seq_len,
            device=sequence_emb.device
        )

        position_emb = self.position_embedding(
            positions
        ).unsqueeze(0)

        sequence_emb = sequence_emb + position_emb

        # True means padding for PyTorch Transformer
        padding_mask = ~mask.bool()

        sequence_emb = sequence_emb.masked_fill(
            padding_mask.unsqueeze(-1),
            0.0
        )

        # Protect against fully masked histories
        safe_mask = padding_mask.clone()

        empty_history = safe_mask.all(dim=1)

        safe_mask[empty_history, -1] = False

        # Sequential modeling
        sequence_emb = self.transformer(
            sequence_emb,
            src_key_padding_mask=safe_mask
        )

        sequence_emb = self.sequence_norm(
            sequence_emb
        )

        sequence_emb = sequence_emb.masked_fill(
            padding_mask.unsqueeze(-1),
            0.0
        )

        # Target-aware attention from DIN
        pooling_emb = self.attention_layers(
            target_emb,
            sequence_emb,
            (~safe_mask).float()
        )

        pooling_emb = pooling_emb.masked_fill(
            empty_history.unsqueeze(-1),
            0.0
        )

        emb_list += [
            target_emb,
            pooling_emb
        ]

        feature_emb = torch.cat(
            emb_list,
            dim=-1
        )

        y_pred = self.dnn(feature_emb)

        return {"y_pred": y_pred}
