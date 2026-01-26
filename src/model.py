#!/usr/bin/env python3
"""Transformer model architecture for sequence-to-sequence translation."""
import math
import torch
from torch import nn


# ─────────────────────────────────────────────────────────────────────────────
# Model Hyperparameters
# ─────────────────────────────────────────────────────────────────────────────
EMB_SIZE = 256
NHEAD = 8
NUM_ENCODER_LAYERS = 3
NUM_DECODER_LAYERS = 3
FFN_DIM = 512
DROPOUT = 0.1


# ─────────────────────────────────────────────────────────────────────────────
# Device Selection
# ─────────────────────────────────────────────────────────────────────────────
DEVICE = None
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


# ─────────────────────────────────────────────────────────────────────────────
# Vocabulary Classes
# ─────────────────────────────────────────────────────────────────────────────
class EncVocab:
    """Encoder vocabulary for source sequences."""
    pad_token = "<pad>"
    bos_token = "<bos>"
    eos_token = "<eos>"
    vocab = ['GComm', 'Choice', 'Rec', 'continue', 'GEnd', '[', ']', '(', ')', ',',
             'A', 'B', 'C', 'D', 'E', 'F', 'G',
             'm1', 'm2', 'm3', 'm4', 'm5', 'm6', 'm7', 'm8', 'm9', 'm10',
             'm11', 'm12', 'm13', 'm14', 'm15', 'm16', 'm17', 'm18', 'm19', 'm20',
             'm21', 'm22', 'm23', 'm24', 'm25',
             't1', 't2', 't3', 't4', 't5', 't6', 't7', 't8', 't9', 't10',
             't11', 't12', 't13', 't14', 't15', 't16', 't17', 't18', 't19', 't20',
             pad_token, bos_token, eos_token]
    itos = list(dict.fromkeys(vocab))
    stoi = {token: idx for idx, token in enumerate(itos)}
    
    @classmethod
    def size(cls): 
        return len(cls.itos)

    @classmethod
    def pad_index(cls):
        return cls.stoi[cls.pad_token]

    @classmethod
    def bos_index(cls):
        return cls.stoi[cls.bos_token]

    @classmethod
    def eos_index(cls):
        return cls.stoi[cls.eos_token]

    @classmethod
    def encode(cls, tokens, add_bos_eos=True):
        if add_bos_eos:
            return [cls.bos_index(), *[cls.stoi[token] for token in tokens], cls.eos_index()]
        else:
            return [cls.stoi[token] for token in tokens]

    @classmethod
    def decode(cls, indices):
        return [cls.itos[index] for index in indices]


class DecVocab:
    """Decoder vocabulary for target sequences."""
    pad_token = "<pad>"
    bos_token = "<bos>"
    eos_token = "<eos>"
    vocab = ['GComm', 'Choice', 'Rec', 'continue', 'GEnd', '[', ']', '(', ')', ',',
             'A', 'B', 'C', 'D', 'E', 'F', 'G',
             'm1', 'm2', 'm3', 'm4', 'm5', 'm6', 'm7', 'm8', 'm9', 'm10',
             'm11', 'm12', 'm13', 'm14', 'm15', 'm16', 'm17', 'm18', 'm19', 'm20',
             'm21', 'm22', 'm23', 'm24', 'm25',
             't1', 't2', 't3', 't4', 't5', 't6', 't7', 't8', 't9', 't10',
             't11', 't12', 't13', 't14', 't15', 't16', 't17', 't18', 't19', 't20',
             pad_token, bos_token, eos_token]
    itos = list(dict.fromkeys(vocab))
    stoi = {token: idx for idx, token in enumerate(itos)}
    
    @classmethod
    def size(cls): 
        return len(cls.itos)

    @classmethod
    def pad_index(cls):
        return cls.stoi[cls.pad_token]

    @classmethod
    def bos_index(cls):
        return cls.stoi[cls.bos_token]

    @classmethod
    def eos_index(cls):
        return cls.stoi[cls.eos_token]

    @classmethod
    def encode(cls, tokens, add_bos_eos=True):
        if add_bos_eos:
            return [cls.bos_index(), *[cls.stoi.get(token) for token in tokens], cls.eos_index()]
        else:
            return [cls.stoi.get(token) for token in tokens]

    @classmethod
    def decode(cls, indices):
        return [cls.itos[index] for index in indices]


# ─────────────────────────────────────────────────────────────────────────────
# Model Components
# ─────────────────────────────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer."""
    def __init__(self, emb_size, dropout=0.1, max_len=5000):
        super().__init__()
        den = torch.exp(
            torch.arange(0, emb_size, 2, dtype=torch.float32) * (-math.log(10000.0) / emb_size)
        )
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        pe = torch.zeros(max_len, emb_size, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * den)
        pe[:, 1::2] = torch.cos(pos * den)
        pe = pe.unsqueeze(1)
        self.register_buffer("pe", pe)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # x: [seq_len, batch_size, emb_size]
        x = x + self.pe[: x.size(0)]
        return self.dropout(x)


class Seq2SeqTransformer(nn.Module):
    """Sequence-to-sequence Transformer model."""
    def __init__(self, num_encoder_layers, num_decoder_layers, emb_size, nhead, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.emb_size = emb_size
        self.src_tok_emb = nn.Embedding(EncVocab.size(), emb_size)
        self.tgt_tok_emb = nn.Embedding(DecVocab.size(), emb_size)
        self.positional_encoding = PositionalEncoding(emb_size, dropout=dropout)
        self.transformer = nn.Transformer(
            d_model=emb_size,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.generator = nn.Linear(emb_size, DecVocab.size())

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, tgt, src_mask, tgt_mask, src_padding_mask, tgt_padding_mask, memory_key_padding_mask):
        memory = self.encode(src, src_mask, src_padding_mask)
        outs = self.decode(tgt, memory, tgt_mask, tgt_padding_mask, memory_key_padding_mask)
        return self.generator(outs)

    def encode(self, src, src_mask, src_padding_mask):
        src_emb = self.positional_encoding(self.src_tok_emb(src) * math.sqrt(self.emb_size))
        return self.transformer.encoder(src_emb, mask=src_mask, src_key_padding_mask=src_padding_mask)

    def decode(self, tgt, memory, tgt_mask, tgt_padding_mask, memory_key_padding_mask):
        tgt_emb = self.positional_encoding(self.tgt_tok_emb(tgt) * math.sqrt(self.emb_size))
        return self.transformer.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Mask Generation
# ─────────────────────────────────────────────────────────────────────────────
def generate_square_subsequent_mask(size):
    """Generate a causal mask for the decoder."""
    mask = torch.triu(torch.ones(size, size, device=DEVICE) == 1, diagonal=1)
    mask = mask.float().masked_fill(mask, float("-inf"))
    return mask


# ─────────────────────────────────────────────────────────────────────────────
# Tokenization
# ─────────────────────────────────────────────────────────────────────────────
def tokenize(text):
    """Tokenize text - m1-m25 and t1-t20 are kept as single tokens."""
    return text.strip().split()


# ─────────────────────────────────────────────────────────────────────────────
# Model Loading and Inference
# ─────────────────────────────────────────────────────────────────────────────
def load_model(model_path):
    """Load a trained model from a checkpoint file."""
    model = Seq2SeqTransformer(
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        emb_size=EMB_SIZE,
        nhead=NHEAD,
        dim_feedforward=FFN_DIM,
        dropout=DROPOUT,
    ).to(DEVICE)

    checkpoint = torch.load(model_path, map_location=DEVICE)
    state_dict = checkpoint["model"]

    new_state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict, strict=False)
    return model


@torch.no_grad()
def generate(model, input_text, max_len=160):
    """Generate output using greedy decoding."""
    model.eval()

    src_tokens = tokenize(input_text)
    src_ids = torch.tensor(EncVocab.encode(src_tokens), dtype=torch.long).unsqueeze(1).to(DEVICE)

    src_mask = torch.zeros((src_ids.size(0), src_ids.size(0)), device=DEVICE).type(torch.float32)
    src_padding_mask = (src_ids.transpose(0, 1) == EncVocab.pad_index())
    memory = model.encode(src_ids, src_mask, src_padding_mask)

    ys = torch.tensor([[DecVocab.bos_index()]], device=DEVICE)

    for _ in range(max_len):
        tgt_mask = generate_square_subsequent_mask(ys.size(0))
        tgt_padding_mask = (ys.transpose(0, 1) == DecVocab.pad_index())

        out = model.decode(ys, memory, tgt_mask, tgt_padding_mask, src_padding_mask)
        logits = model.generator(out[-1, 0])
        next_token = logits.argmax().unsqueeze(0).unsqueeze(1)
        ys = torch.cat([ys, next_token], dim=0)

        if next_token.item() == DecVocab.eos_index():
            break

    output_indices = ys.squeeze(1).tolist()
    output_tokens = DecVocab.decode(output_indices)

    clean_output = " ".join(
        token for token in output_tokens
        if token not in {DecVocab.bos_token, DecVocab.eos_token, DecVocab.pad_token})

    return clean_output
