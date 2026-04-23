# Cross-Species Functional Homology Retrieval

This repository is being built as a reproducible benchmark for cross-species protein retrieval using UniProt-centric identifiers throughout the pipeline.

## Current Status

Implemented in this iteration:

- project scaffold for data, configs, source code, notebooks, and scripts
- UniProt FASTA parsing into protein tables keyed by `uniprot_accession`
- GOA GAF parsing and per-protein GO term summaries
- OMA ortholog ingestion with explicit OMA-to-UniProt mapping through the OMA API
- cached mapping outputs so long API runs can resume safely
- processed benchmark tables for proteins, annotations, ortholog pairs, and eval queries
- initial retrieval utilities for cosine ranking, reciprocal filtering, and ranking metrics

## Install

```bash
python3 -m pip install -r requirements.txt
```

## Run The Data Pipeline

```bash
python3 scripts/run_data_pipeline.py --pair-name human_yeast
```

Outputs are written to `data/processed/human_yeast/` and the OMA mapping cache is written to `data/interim/human_yeast/`.

## Processed Tables

- `proteins.parquet`: parsed UniProt proteome entries with sequence metadata
- `go_annotations.parquet`: filtered GO annotations keyed by UniProt accession
- `go_summary.parquet`: GO term counts per protein
- `oma_id_mapping.parquet`: cached OMA ID to UniProt accession mapping results
- `oma_pairs_mapped.parquet`: original OMA pairs plus mapped UniProt accessions
- `ortholog_pairs.parquet`: filtered source-target ortholog pairs present in both proteomes
- `eval_queries.parquet`: query proteins and number of relevant targets

## Next Implementation Steps

- add embedding extraction for ESM-2 and ProtT5
- add sequence baseline parsing and retrieval scripts
- add GO similarity metrics and stratified analysis modules
- add reranker feature generation and training
