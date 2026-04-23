from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path

import pandas as pd


NAMESPACE_ORDER = ("molecular_function", "biological_process", "cellular_component")


class GoSemanticModel:
    def __init__(
        self,
        parents_by_term: dict[str, frozenset[str]],
        namespace_by_term: dict[str, str],
        ic_by_term: dict[str, float],
        metric: str = "resnik",
    ) -> None:
        self.parents_by_term = parents_by_term
        self.namespace_by_term = namespace_by_term
        self.ic_by_term = ic_by_term
        self.metric = metric
        self._ancestor_cache: dict[str, frozenset[str]] = {}
        self._term_similarity_cache: dict[tuple[str, str], float] = {}

    def ancestors(self, go_id: str) -> frozenset[str]:
        if go_id in self._ancestor_cache:
            return self._ancestor_cache[go_id]
        if go_id not in self.namespace_by_term:
            return frozenset()
        ancestors: set[str] = {go_id}
        for parent_id in self.parents_by_term.get(go_id, frozenset()):
            ancestors.update(self.ancestors(parent_id))
        ancestor_set = frozenset(ancestors)
        self._ancestor_cache[go_id] = ancestor_set
        return ancestor_set

    def term_similarity(self, go_id_a: str, go_id_b: str) -> float:
        key = tuple(sorted((go_id_a, go_id_b)))
        if key in self._term_similarity_cache:
            return self._term_similarity_cache[key]
        if go_id_a not in self.namespace_by_term or go_id_b not in self.namespace_by_term:
            return 0.0
        if self.namespace_by_term[go_id_a] != self.namespace_by_term[go_id_b]:
            return 0.0

        common_ancestors = self.ancestors(go_id_a) & self.ancestors(go_id_b)
        if not common_ancestors:
            return 0.0

        resnik = max(self.ic_by_term.get(term_id, 0.0) for term_id in common_ancestors)
        if self.metric == "resnik":
            score = float(resnik)
            self._term_similarity_cache[key] = score
            return score

        if self.metric == "lin":
            denom = self.ic_by_term.get(go_id_a, 0.0) + self.ic_by_term.get(go_id_b, 0.0)
            if denom <= 0.0:
                return 0.0
            score = float((2.0 * resnik) / denom)
            self._term_similarity_cache[key] = score
            return score

        raise ValueError(f"Unsupported semantic similarity metric: {self.metric}")


def parse_go_obo(obo_path: str | Path) -> tuple[dict[str, frozenset[str]], dict[str, str]]:
    parents_by_term: dict[str, set[str]] = {}
    namespace_by_term: dict[str, str] = {}

    current_id: str | None = None
    current_namespace: str | None = None
    current_parents: set[str] = set()
    current_obsolete = False

    def flush_term() -> None:
        nonlocal current_id, current_namespace, current_parents, current_obsolete
        if current_id and not current_obsolete and current_namespace:
            parents_by_term[current_id] = set(current_parents)
            namespace_by_term[current_id] = current_namespace
        current_id = None
        current_namespace = None
        current_parents = set()
        current_obsolete = False

    with Path(obo_path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line == "[Term]":
                flush_term()
                continue
            if not line:
                continue
            if line.startswith("id: "):
                current_id = line.split("id: ", 1)[1].strip()
            elif line.startswith("namespace: "):
                current_namespace = line.split("namespace: ", 1)[1].strip()
            elif line.startswith("is_a: "):
                current_parents.add(line.split("is_a: ", 1)[1].split(" ! ", 1)[0].strip())
            elif line.startswith("is_obsolete: true"):
                current_obsolete = True

    flush_term()
    return (
        {term_id: frozenset(parent_ids) for term_id, parent_ids in parents_by_term.items()},
        namespace_by_term,
    )


def build_go_semantic_model(
    go_annotations_df: pd.DataFrame,
    obo_path: str | Path,
    metric: str = "resnik",
) -> GoSemanticModel:
    parents_by_term, namespace_by_term = parse_go_obo(obo_path)

    proteins_by_term: dict[str, set[tuple[str, str]]] = defaultdict(set)
    proteins_by_namespace: dict[str, set[tuple[str, str]]] = defaultdict(set)

    tmp = go_annotations_df[["species_key", "uniprot_accession", "go_id"]].drop_duplicates().copy()
    for row in tmp.itertuples(index=False):
        go_id = str(row.go_id)
        namespace = namespace_by_term.get(go_id)
        if namespace is None:
            continue
        protein_key = (str(row.species_key), str(row.uniprot_accession))
        proteins_by_namespace[namespace].add(protein_key)
        ancestors = {go_id}
        stack = list(parents_by_term.get(go_id, frozenset()))
        while stack:
            current = stack.pop()
            if current in ancestors:
                continue
            ancestors.add(current)
            stack.extend(parents_by_term.get(current, frozenset()))
        for ancestor_id in ancestors:
            proteins_by_term[ancestor_id].add(protein_key)

    ic_by_term: dict[str, float] = {}
    for term_id, proteins in proteins_by_term.items():
        namespace = namespace_by_term.get(term_id)
        if namespace is None:
            continue
        total_proteins = len(proteins_by_namespace.get(namespace, set()))
        if total_proteins == 0 or len(proteins) == 0:
            continue
        ic_by_term[term_id] = float(-math.log(len(proteins) / total_proteins))

    return GoSemanticModel(
        parents_by_term=parents_by_term,
        namespace_by_term=namespace_by_term,
        ic_by_term=ic_by_term,
        metric=metric,
    )


def _bma_similarity(term_ids_a: set[str], term_ids_b: set[str], model: GoSemanticModel) -> float:
    if not term_ids_a and not term_ids_b:
        return 0.0
    if not term_ids_a or not term_ids_b:
        return 0.0

    def best_scores(source_terms: set[str], target_terms: set[str]) -> list[float]:
        scores: list[float] = []
        for source_term in source_terms:
            best = max(model.term_similarity(source_term, target_term) for target_term in target_terms)
            scores.append(float(best))
        return scores

    forward_scores = best_scores(term_ids_a, term_ids_b)
    reverse_scores = best_scores(term_ids_b, term_ids_a)
    return float((sum(forward_scores) + sum(reverse_scores)) / (len(forward_scores) + len(reverse_scores)))


def gene_go_semantic_similarity(
    query_terms: set[str],
    target_terms: set[str],
    model: GoSemanticModel,
) -> float:
    namespace_scores: list[float] = []
    for namespace in NAMESPACE_ORDER:
        query_subset = {term_id for term_id in query_terms if model.namespace_by_term.get(term_id) == namespace}
        target_subset = {term_id for term_id in target_terms if model.namespace_by_term.get(term_id) == namespace}
        if not query_subset and not target_subset:
            continue
        namespace_scores.append(_bma_similarity(query_subset, target_subset, model))
    if not namespace_scores:
        return 0.0
    return float(sum(namespace_scores) / len(namespace_scores))


def build_go_term_sets(go_annotations_df: pd.DataFrame) -> dict[tuple[str, str], frozenset[str]]:
    grouped: dict[tuple[str, str], set[str]] = {}
    for row in go_annotations_df.itertuples(index=False):
        key = (str(row.species_key), str(row.uniprot_accession))
        grouped.setdefault(key, set()).add(str(row.go_id))
    return {key: frozenset(values) for key, values in grouped.items()}


def mean_go_semantic_at_k(
    predictions_df: pd.DataFrame,
    query_species_key: str,
    target_species_key: str,
    term_sets: dict[tuple[str, str], frozenset[str]],
    model: GoSemanticModel,
    k: int,
    query_col: str = "query_id",
    target_col: str = "target_id",
    rank_col: str = "rank",
    query_universe: list[str] | None = None,
) -> float:
    preds = predictions_df.loc[predictions_df[rank_col] <= k].copy()
    grouped = {
        str(query_id): frame.sort_values(rank_col)
        for query_id, frame in preds.groupby(query_col, sort=False)
    }
    queries = [str(query_id) for query_id in query_universe] if query_universe is not None else sorted(grouped.keys(), key=str)
    if not queries:
        return 0.0

    scores: list[float] = []
    for query_id in queries:
        query_terms = set(term_sets.get((query_species_key, query_id), frozenset()))
        query_hits = grouped.get(query_id)
        if query_hits is None or query_hits.empty:
            scores.append(0.0)
            continue

        hit_scores: list[float] = []
        for _, row in query_hits.iterrows():
            target_terms = set(term_sets.get((target_species_key, str(row[target_col])), frozenset()))
            hit_scores.append(gene_go_semantic_similarity(query_terms, target_terms, model))
        scores.append(float(sum(hit_scores) / len(hit_scores)) if hit_scores else 0.0)

    return float(sum(scores) / len(scores))
