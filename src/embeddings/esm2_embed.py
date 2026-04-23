from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, BatchEncoding, PreTrainedModel

from src.embeddings.pooling import mean_pool_sequence

LOGGER = logging.getLogger(__name__)


@dataclass
class ESM2EmbeddingConfig:
    model_name: str = "facebook/esm2_t33_650M_UR50D"
    batch_size: int = 4
    max_length: int = 1022
    device: str | None = None
    half_precision: bool = False
    show_progress: bool = True


@dataclass
class ESM2EmbeddingResult:
    """Aligned success rows; failures listed separately."""

    accessions: list[str]
    sequences: list[str]
    embeddings: np.ndarray
    failed: list[dict[str, Any]] = field(default_factory=list)


def _select_device(preference: str | None) -> torch.device:
    if preference and preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_esm2_model_and_tokenizer(
    model_name: str,
    device: torch.device,
    half_precision: bool,
) -> tuple[PreTrainedModel, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model = model.to(device)
    if half_precision and device.type == "cuda":
        model = model.half()
    model.eval()
    return model, tokenizer


def _embed_batch(
    model: PreTrainedModel,
    batch: BatchEncoding,
    device: torch.device,
    use_half: bool,
) -> torch.Tensor:
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    with torch.no_grad():
        if use_half and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        else:
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    hidden = outputs.last_hidden_state
    if hidden.dtype != torch.float32:
        hidden = hidden.float()
    pooled = mean_pool_sequence(hidden, attention_mask)
    return pooled


def extract_esm2_mean_embeddings(
    sequences: list[str],
    accessions: list[str],
    config: ESM2EmbeddingConfig,
) -> ESM2EmbeddingResult:
    if len(sequences) != len(accessions):
        raise ValueError("sequences and accessions must have the same length")

    device = _select_device(config.device)
    use_half = config.half_precision and device.type == "cuda"
    model, tokenizer = load_esm2_model_and_tokenizer(
        config.model_name,
        device,
        config.half_precision,
    )

    out_vecs: list[np.ndarray] = []
    out_acc: list[str] = []
    out_seq: list[str] = []
    failed: list[dict[str, Any]] = []

    indices = list(range(len(sequences)))
    batch_size = max(1, config.batch_size)
    it = range(0, len(indices), batch_size)
    if config.show_progress:
        it = tqdm(it, desc="ESM-2", unit="batch")

    for start in it:
        batch_idx = indices[start : start + batch_size]
        batch_seqs: list[str] = []
        batch_acc: list[str] = []
        for i in batch_idx:
            acc = accessions[i]
            seq = sequences[i]
            if not isinstance(seq, str) or len(seq) == 0:
                failed.append(
                    {
                        "uniprot_accession": acc,
                        "reason": "empty_sequence",
                    }
                )
                continue
            if len(seq) > config.max_length - 2:
                LOGGER.debug(
                    "Truncating %s from length %s to %s",
                    acc,
                    len(seq),
                    config.max_length - 2,
                )
            batch_seqs.append(seq)
            batch_acc.append(acc)

        if not batch_seqs:
            continue

        try:
            enc = tokenizer(
                batch_seqs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=config.max_length,
            )
            pooled = _embed_batch(model, enc, device, use_half)
            pooled_cpu = pooled.detach().float().cpu().numpy()
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Batch encode failed, falling back to per-sequence: %s", exc)
            for one_seq, one_acc in zip(batch_seqs, batch_acc, strict=True):
                try:
                    enc = tokenizer(
                        [one_seq],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=config.max_length,
                    )
                    pooled = _embed_batch(model, enc, device, use_half)
                    vec = pooled.detach().float().cpu().numpy()[0]
                    out_vecs.append(vec)
                    out_acc.append(one_acc)
                    out_seq.append(one_seq)
                except Exception as one_exc:  # noqa: BLE001
                    LOGGER.warning("Failed sequence %s: %s", one_acc, one_exc)
                    failed.append(
                        {
                            "uniprot_accession": one_acc,
                            "reason": f"encode_error: {one_exc!s}",
                        }
                    )
            continue

        for row, one_acc, one_seq in zip(pooled_cpu, batch_acc, batch_seqs, strict=True):
            out_vecs.append(row.astype(np.float32))
            out_acc.append(one_acc)
            out_seq.append(one_seq)

    if not out_vecs:
        empty = np.zeros((0, 0), dtype=np.float32)
        return ESM2EmbeddingResult(accessions=[], sequences=[], embeddings=empty, failed=failed)

    emb = np.stack(out_vecs, axis=0)
    return ESM2EmbeddingResult(
        accessions=out_acc,
        sequences=out_seq,
        embeddings=emb,
        failed=failed,
    )
