"""
.. include:: ../posts/sql_diff.md

----
"""

from __future__ import annotations

import typing as t
from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import chain

from sqlglot import Dialect, expressions as exp
from sqlglot.helper import seq_get

if t.TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from sqlglot.dialects.dialect import DialectType


@dataclass(frozen=True)
class Insert:
    """Indicates that a new node has been inserted"""

    expression: exp.Expr


@dataclass(frozen=True)
class Remove:
    """Indicates that an existing node has been removed"""

    expression: exp.Expr


@dataclass(frozen=True)
class Move:
    """Indicates that an existing node's position within the tree has changed"""

    source: exp.Expr
    target: exp.Expr


@dataclass(frozen=True)
class Update:
    """Indicates that an existing node has been updated"""

    source: exp.Expr
    target: exp.Expr


@dataclass(frozen=True)
class Keep:
    """Indicates that an existing node hasn't been changed"""

    source: exp.Expr
    target: exp.Expr


if t.TYPE_CHECKING:
    from sqlglot._typing import T

    Edit = t.Union[Insert, Remove, Move, Update, Keep]


def diff(
    source: exp.Expr,
    target: exp.Expr,
    matchings: list[tuple[exp.Expr, exp.Expr]] | None = None,
    delta_only: bool = False,
    **kwargs: t.Any,
) -> list[Edit]:
    """
    Returns the list of changes between the source and the target expressions.

    Examples:
        >>> from sqlglot import parse_one
        >>> diff(parse_one("a + b"), parse_one("a + c"))  # doctest: +SKIP
        [...]

    Args:
        source: the source expression.
        target: the target expression against which the diff should be calculated.
        matchings: the list of pre-matched node pairs which is used to help the algorithm's
            heuristics produce better results for subtrees that are known by a caller to be matching.
            Note: expression references in this list must refer to the same node objects that are
            referenced in the source / target trees.
        delta_only: excludes all `Keep` nodes from the diff.
        kwargs: additional arguments to pass to the ChangeDistiller instance.

    Returns:
        the list of Insert, Remove, Move, Update and Keep objects for each node in the source and the
        target expression trees. This list represents a sequence of steps needed to transform the source
        expression tree into the target one.
    """
    matchings = matchings or []

    def compute_node_mappings(
        old_nodes: tuple[exp.Expr, ...], new_nodes: tuple[exp.Expr, ...]
    ) -> dict[int, exp.Expr]:
        node_mapping = {}
        for old_node, new_node in zip(reversed(old_nodes), reversed(new_nodes)):
            new_node._hash = hash(new_node)
            node_mapping[id(old_node)] = new_node

        return node_mapping

    # if the source and target have any shared objects, that means there's an issue with the ast
    # the algorithm won't work because the parent / hierarchies will be inaccurate
    source_nodes = tuple(source.walk())
    target_nodes = tuple(target.walk())
    source_ids = {id(n) for n in source_nodes}
    target_ids = {id(n) for n in target_nodes}

    copy = (
        len(source_nodes) != len(source_ids)
        or len(target_nodes) != len(target_ids)
        or source_ids & target_ids
    )

    source_copy = source.copy() if copy else source
    target_copy = target.copy() if copy else target

    try:
        # We cache the hash of each new node here to speed up equality comparisons. If the input
        # trees aren't copied, these hashes will be evicted before returning the edit script.
        if copy and matchings:
            source_mapping = compute_node_mappings(source_nodes, tuple(source_copy.walk()))
            target_mapping = compute_node_mappings(target_nodes, tuple(target_copy.walk()))
            matchings = [(source_mapping[id(s)], target_mapping[id(t)]) for s, t in matchings]
        else:
            for node in chain(reversed(source_nodes), reversed(target_nodes)):
                node._hash = hash(node)

        edit_script = ChangeDistiller(**kwargs).diff(
            source_copy,
            target_copy,
            matchings=matchings,
            delta_only=delta_only,
        )
    finally:
        if not copy:
            for node in chain(source_nodes, target_nodes):
                node._hash = None

    return edit_script


# The expression types for which Update edits are allowed.
UPDATABLE_EXPRESSION_TYPES = (
    exp.Alias,
    exp.Boolean,
    exp.Column,
    exp.DataType,
    exp.Lambda,
    exp.Literal,
    exp.Table,
    exp.Window,
)

IGNORED_LEAF_EXPRESSION_TYPES = (exp.Identifier,)


class ChangeDistiller:
    """
    The implementation of the Change Distiller algorithm described by Beat Fluri and Martin Pinzger in
    their paper https://ieeexplore.ieee.org/document/4339230, which in turn is based on the algorithm by
    Chawathe et al. described in http://ilpubs.stanford.edu:8090/115/1/1995-46.pdf.
    """

    def __init__(self, f: float = 0.6, t: float = 0.6, dialect: DialectType = None) -> None:
        self.f = f
        self.t = t
        self._sql_generator = Dialect.get_or_raise(dialect).generator(comments=False)

    def diff(
        self,
        source: exp.Expr,
        target: exp.Expr,
        matchings: list[tuple[exp.Expr, exp.Expr]] | None = None,
        delta_only: bool = False,
    ) -> list[Edit]:
        matchings = matchings or []
        pre_matched_nodes = {id(s): id(t) for s, t in matchings}

        self._source = source
        self._target = target
        self._source_index = {
            id(n): n for n in self._source.bfs() if not isinstance(n, IGNORED_LEAF_EXPRESSION_TYPES)
        }
        self._target_index = {
            id(n): n for n in self._target.bfs() if not isinstance(n, IGNORED_LEAF_EXPRESSION_TYPES)
        }
        self._unmatched_source_nodes = set(self._source_index) - set(pre_matched_nodes)
        self._unmatched_target_nodes = set(self._target_index) - set(pre_matched_nodes.values())
        self._bigram_histo_cache: dict[int, tuple[dict[str, int], int, frozenset[tuple[str, int]]]] = {}
        self._expr_histo_cache: dict[exp.Expr, tuple[dict[str, int], int, frozenset[tuple[str, int]]]] = {}
        self._str_histo_cache: dict[str, tuple[dict[str, int], int, frozenset[tuple[str, int]]]] = {}

        matching_set = self._compute_matching_set() | set(pre_matched_nodes.items())
        return self._generate_edit_script(dict(matching_set), delta_only)

    def _generate_edit_script(self, matchings: dict[int, int], delta_only: bool) -> list[Edit]:
        edit_script: list[Edit] = []

        # The unmatched node sets and the matching set are keyed by id(), so iterating them
        # directly orders the edits by object address, which varies between processes. The
        # node indexes are built from bfs(), so iterating those instead keeps the edit script
        # in a stable, tree-order sequence.
        for removed_node_id in self._source_index:
            if removed_node_id in self._unmatched_source_nodes:
                edit_script.append(Remove(self._source_index[removed_node_id]))
        for inserted_node_id in self._target_index:
            if inserted_node_id in self._unmatched_target_nodes:
                edit_script.append(Insert(self._target_index[inserted_node_id]))
        for kept_source_node_id in self._source_index:
            kept_target_node_id = matchings.get(kept_source_node_id)
            if kept_target_node_id is None:
                continue

            source_node = self._source_index[kept_source_node_id]
            target_node = self._target_index[kept_target_node_id]

            identical_nodes = source_node == target_node

            if not isinstance(source_node, UPDATABLE_EXPRESSION_TYPES) or identical_nodes:
                if identical_nodes:
                    source_parent = source_node.parent
                    target_parent = target_node.parent

                    if (
                        (source_parent and not target_parent)
                        or (not source_parent and target_parent)
                        or (
                            source_parent
                            and target_parent
                            and matchings.get(id(source_parent)) != id(target_parent)
                        )
                    ):
                        edit_script.append(Move(source=source_node, target=target_node))
                else:
                    edit_script.extend(
                        self._generate_move_edits(source_node, target_node, matchings)
                    )

                source_non_expression_leaves = dict(_get_non_expression_leaves(source_node))
                target_non_expression_leaves = dict(_get_non_expression_leaves(target_node))

                if source_non_expression_leaves != target_non_expression_leaves:
                    edit_script.append(Update(source_node, target_node))
                elif not delta_only:
                    edit_script.append(Keep(source_node, target_node))
            else:
                edit_script.append(Update(source_node, target_node))

        return edit_script

    def _generate_move_edits(
        self, source: exp.Expr, target: exp.Expr, matchings: dict[int, int]
    ) -> list[Move]:
        source_args = [id(e) for e in _expression_only_args(source)]
        target_args = [id(e) for e in _expression_only_args(target)]

        args_lcs = set(
            _lcs(source_args, target_args, lambda l, r: matchings.get(t.cast(int, l)) == r)
        )

        move_edits = []
        for a in source_args:
            if a not in args_lcs and a not in self._unmatched_source_nodes:
                move_edits.append(
                    Move(source=self._source_index[a], target=self._target_index[matchings[a]])
                )

        return move_edits

    def _compute_matching_set(self) -> set[tuple[int, int]]:
        source_leaves, source_leaves_by_node = _compute_subtree_leaves(self._source)
        target_leaves, target_leaves_by_node = _compute_subtree_leaves(self._target)

        leaves_matching_set = self._compute_leaf_matching_set(source_leaves, target_leaves)
        matching_set = leaves_matching_set.copy()

        matched_target_leaves: dict[int, list[int]] = defaultdict(list)
        for source_leaf_id, target_leaf_id in leaves_matching_set:
            matched_target_leaves[source_leaf_id].append(target_leaf_id)

        unmatched_src = self._unmatched_source_nodes
        unmatched_tgt = self._unmatched_target_nodes

        ordered_unmatched_source_nodes = [
            id(n) for n in self._source.bfs() if id(n) in unmatched_src
        ]

        if self.t <= 0.0:
            # Rare path when t <= 0 permits zero-leaf-overlap interior matches
            ordered_unmatched_target_nodes = {
                id(n): None for n in self._target.bfs() if id(n) in unmatched_tgt
            }
            target_leaf_sets: dict[int, set[int]] = {}
            for source_node_id in ordered_unmatched_source_nodes:
                source_node = self._source_index[source_node_id]
                source_leaf_ids = source_leaves_by_node[source_node_id]
                source_leaves_num = len(source_leaf_ids)
                candidate_target_leaf_ids = [
                    tlid
                    for slid in source_leaf_ids
                    for tlid in matched_target_leaves.get(slid, ())
                ]
                for target_node_id in ordered_unmatched_target_nodes:
                    target_node = self._target_index[target_node_id]
                    if _is_same_type(source_node, target_node):
                        target_leaf_ids = target_leaf_sets.get(target_node_id)
                        if target_leaf_ids is None:
                            target_leaf_ids = set(target_leaves_by_node[target_node_id])
                            target_leaf_sets[target_node_id] = target_leaf_ids
                        target_leaves_num = len(target_leaf_ids)
                        max_leaves_num = max(source_leaves_num, target_leaves_num)
                        common_leaves_num = (
                            sum(1 for tid in candidate_target_leaf_ids if tid in target_leaf_ids)
                            if max_leaves_num
                            else 0
                        )
                        leaf_similarity_score = (
                            common_leaves_num / max_leaves_num if max_leaves_num else 0.0
                        )
                        adjusted_t = self.t if min(source_leaves_num, target_leaves_num) > 4 else 0.4
                        if leaf_similarity_score >= 0.8 or (
                            leaf_similarity_score >= adjusted_t
                            and self._dice_coefficient(source_node, target_node) >= self.f
                        ):
                            matching_set.add((source_node_id, target_node_id))
                            unmatched_src.remove(source_node_id)
                            unmatched_tgt.remove(target_node_id)
                            ordered_unmatched_target_nodes.pop(target_node_id, None)
                            target_leaf_sets.pop(target_node_id, None)
                            break
            return matching_set

        tgt_bfs_rank: dict[int, int] = {}
        tgt_type_key: dict[int, t.Any] = {}
        tgt_type_counts: dict[t.Any, int] = defaultdict(int)
        for rank, n in enumerate(self._target.bfs()):
            nid = id(n)
            if nid in unmatched_tgt:
                tgt_bfs_rank[nid] = rank
                tk = _node_type_key(n)
                tgt_type_key[nid] = tk
                tgt_type_counts[tk] += 1

        target_index = self._target_index
        source_index = self._source_index
        self_t = self.t
        self_f = self.f

        for source_node_id in ordered_unmatched_source_nodes:
            source_node = source_index[source_node_id]
            s_tk = _node_type_key(source_node)
            if not tgt_type_counts.get(s_tk):
                continue

            s_leaf_ids = source_leaves_by_node[source_node_id]
            source_leaves_num = len(s_leaf_ids)

            overlap_counts: dict[int, int] = {}
            for s_lid in s_leaf_ids:
                t_lids = matched_target_leaves.get(s_lid)
                if not t_lids:
                    continue
                for t_lid in t_lids:
                    curr: exp.Expr | None = target_index[t_lid]
                    while curr is not None:
                        cid = id(curr)
                        if cid in unmatched_tgt and tgt_type_key.get(cid) == s_tk:
                            overlap_counts[cid] = overlap_counts.get(cid, 0) + 1
                        curr = curr.parent

            if not overlap_counts:
                continue

            candidates = (
                sorted(overlap_counts.items(), key=lambda kv: tgt_bfs_rank[kv[0]])
                if len(overlap_counts) > 1
                else list(overlap_counts.items())
            )

            for target_node_id, common_leaves_num in candidates:
                target_leaves_num = len(target_leaves_by_node[target_node_id])
                max_leaves_num = (
                    source_leaves_num if source_leaves_num >= target_leaves_num else target_leaves_num
                )
                leaf_similarity_score = common_leaves_num / max_leaves_num
                min_leaves_num = (
                    source_leaves_num if source_leaves_num <= target_leaves_num else target_leaves_num
                )
                adjusted_t = self_t if min_leaves_num > 4 else 0.4

                if leaf_similarity_score >= 0.8 or (
                    leaf_similarity_score >= adjusted_t
                    and self._dice_coefficient(source_node, target_index[target_node_id]) >= self_f
                ):
                    matching_set.add((source_node_id, target_node_id))
                    unmatched_src.remove(source_node_id)
                    unmatched_tgt.remove(target_node_id)
                    tgt_type_counts[s_tk] -= 1
                    break

        return matching_set

    def _compute_leaf_matching_set(
        self,
        source_expression_leaves: list[exp.Expr] | None = None,
        target_expression_leaves: list[exp.Expr] | None = None,
    ) -> set[tuple[int, int]]:
        if self.f > 1.0:
            return set()

        if source_expression_leaves is None:
            source_expression_leaves = list(_get_expression_leaves(self._source))
        if target_expression_leaves is None:
            target_expression_leaves = list(_get_expression_leaves(self._target))
        if not source_expression_leaves or not target_expression_leaves:
            return set()

        unmatched_src = self._unmatched_source_nodes
        unmatched_tgt = self._unmatched_target_nodes

        src_by_type: dict[t.Any, list[tuple[int, exp.Expr]]] = defaultdict(list)
        tgt_by_type: dict[t.Any, list[tuple[int, exp.Expr]]] = defaultdict(list)
        for s_idx, leaf in enumerate(source_expression_leaves):
            if id(leaf) in unmatched_src:
                src_by_type[_node_type_key(leaf)].append((s_idx, leaf))
        for t_idx, leaf in enumerate(target_expression_leaves):
            if id(leaf) in unmatched_tgt:
                tgt_by_type[_node_type_key(leaf)].append((t_idx, leaf))

        matching_set: set[tuple[int, int]] = set()
        f = self.f
        parent_chains: dict[int, tuple[type, ...]] = {}

        def get_chain(node: exp.Expr) -> tuple[type, ...]:
            nid = id(node)
            ch = parent_chains.get(nid)
            if ch is None:
                ch = _parent_type_chain(node)
                parent_chains[nid] = ch
            return ch

        for type_key, s_list in src_by_type.items():
            t_list = tgt_by_type.get(type_key)
            if not t_list:
                continue

            # Phase 1: Exact Dice == 1.0 buckets (disjoint equivalence classes, strictly before score < 1.0)
            s_exact: dict[t.Any, list[tuple[int, exp.Expr]]] = defaultdict(list)
            t_exact: dict[t.Any, list[tuple[int, exp.Expr]]] = defaultdict(list)
            s_info: dict[int, tuple[dict[str, int], int, frozenset[tuple[str, int]]]] = {}
            t_info: dict[int, tuple[dict[str, int], int, frozenset[tuple[str, int]]]] = {}

            for s_idx, leaf in s_list:
                histo, glen, fkey = self._bigram_histo_info(leaf)
                s_info[s_idx] = (histo, glen, fkey)
                s_exact[(1, fkey) if glen > 0 else (0, leaf)].append((s_idx, leaf))

            for t_idx, leaf in t_list:
                histo, glen, fkey = self._bigram_histo_info(leaf)
                t_info[t_idx] = (histo, glen, fkey)
                t_exact[(1, fkey) if glen > 0 else (0, leaf)].append((t_idx, leaf))

            for ekey, s_group in s_exact.items():
                t_group = t_exact.get(ekey)
                if not t_group:
                    continue
                if len(s_group) == 1 and len(t_group) == 1:
                    s_leaf, t_leaf = s_group[0][1], t_group[0][1]
                    sid, tid = id(s_leaf), id(t_leaf)
                    matching_set.add((sid, tid))
                    unmatched_src.remove(sid)
                    unmatched_tgt.remove(tid)
                else:
                    s_chains = [(s_idx, s_leaf, get_chain(s_leaf)) for s_idx, s_leaf in s_group]
                    t_chains = [(t_idx, t_leaf, get_chain(t_leaf)) for t_idx, t_leaf in t_group]
                    bucket_heap: list[tuple[int, int, int, exp.Expr, exp.Expr]] = []
                    for s_idx, s_leaf, sc in s_chains:
                        for t_idx, t_leaf, tc in t_chains:
                            heappush(
                                bucket_heap,
                                (-_chain_similarity(sc, tc), s_idx, t_idx, s_leaf, t_leaf),
                            )
                    while bucket_heap:
                        _, _, _, s_leaf, t_leaf = heappop(bucket_heap)
                        sid, tid = id(s_leaf), id(t_leaf)
                        if sid in unmatched_src and tid in unmatched_tgt:
                            matching_set.add((sid, tid))
                            unmatched_src.remove(sid)
                            unmatched_tgt.remove(tid)

            # Phase 2: Fuzzy matching (score < 1.0 and >= f) on remaining unmatched leaves via bigram index
            rem_s = [(s_idx, leaf) for s_idx, leaf in s_list if id(leaf) in unmatched_src]
            rem_t = [(t_idx, leaf) for t_idx, leaf in t_list if id(leaf) in unmatched_tgt]
            if not rem_s or not rem_t:
                continue

            t_groups: list[tuple[dict[str, int], int, list[tuple[int, exp.Expr]]]] = []
            t_key_to_gid: dict[frozenset[tuple[str, int]] | None, int] = {}
            bigram_index: dict[str, list[int]] = defaultdict(list)
            for t_idx, t_leaf in rem_t:
                histo, glen, fkey = t_info[t_idx]
                if glen == 0 and f > 0.0:
                    continue
                gkey = fkey if glen > 0 else None
                gid = t_key_to_gid.get(gkey)
                if gid is None:
                    gid = len(t_groups)
                    t_key_to_gid[gkey] = gid
                    t_groups.append((histo, glen, [(t_idx, t_leaf)]))
                    if f > 0.0:
                        for bg in histo:
                            bigram_index[bg].append(gid)
                else:
                    t_groups[gid][2].append((t_idx, t_leaf))

            if not t_groups:
                continue

            s_groups: dict[frozenset[tuple[str, int]] | None, list[tuple[int, exp.Expr]]] = defaultdict(list)
            for s_idx, s_leaf in rem_s:
                histo, glen, fkey = s_info[s_idx]
                if glen == 0 and f > 0.0:
                    continue
                s_groups[fkey if glen > 0 else None].append((s_idx, s_leaf))

            candidate_matchings: list[tuple[float, int, int, int, exp.Expr, exp.Expr]] = []
            for s_items in s_groups.values():
                s_histo, s_len, _ = s_info[s_items[0][0]]
                if f > 0.0:
                    cand_gids: t.Iterable[int] = set().union(
                        *(bigram_index[bg] for bg in s_histo if bg in bigram_index)
                    ) if s_histo else ()
                    min_t_len = (f * s_len) / (2.0 - f)
                    max_t_len = ((2.0 - f) * s_len) / f
                else:
                    cand_gids = range(len(t_groups))
                    min_t_len = 0.0
                    max_t_len = float("inf")

                for gid in cand_gids:
                    t_histo, t_len, t_items = t_groups[gid]
                    if t_len < min_t_len or t_len > max_t_len:
                        continue
                    total_grams = s_len + t_len
                    if not total_grams:
                        score = 0.0
                    else:
                        sh, th = (s_histo, t_histo) if len(s_histo) <= len(t_histo) else (t_histo, s_histo)
                        overlap = 0
                        for bg, sc in sh.items():
                            tc = th.get(bg)
                            if tc is not None:
                                overlap += sc if sc < tc else tc
                        score = 2 * overlap / total_grams
                    if score >= f:
                        for s_idx, s_leaf in s_items:
                            sc = get_chain(s_leaf)
                            for t_idx, t_leaf in t_items:
                                heappush(
                                    candidate_matchings,
                                    (
                                        -score,
                                        -_chain_similarity(sc, get_chain(t_leaf)),
                                        s_idx,
                                        t_idx,
                                        s_leaf,
                                        t_leaf,
                                    ),
                                )

            while candidate_matchings:
                _, _, _, _, s_leaf, t_leaf = heappop(candidate_matchings)
                sid, tid = id(s_leaf), id(t_leaf)
                if sid in unmatched_src and tid in unmatched_tgt:
                    matching_set.add((sid, tid))
                    unmatched_src.remove(sid)
                    unmatched_tgt.remove(tid)

        return matching_set

    def _dice_coefficient(self, source: exp.Expr, target: exp.Expr) -> float:
        if source == target:
            return 1.0
        source_histo, s_len, _ = self._bigram_histo_info(source)
        target_histo, t_len, _ = self._bigram_histo_info(target)

        total_grams = s_len + t_len
        if not total_grams:
            return 0.0

        if len(source_histo) > len(target_histo):
            source_histo, target_histo = target_histo, source_histo
        overlap_len = 0
        for g, sc in source_histo.items():
            tc = target_histo.get(g)
            if tc is not None:
                overlap_len += sc if sc < tc else tc

        return 2 * overlap_len / total_grams

    def _bigram_histo_info(
        self, expression: exp.Expr
    ) -> tuple[dict[str, int], int, frozenset[tuple[str, int]]]:
        eid = id(expression)
        cached = self._bigram_histo_cache.get(eid)
        if cached is not None:
            return cached

        expr_cached = self._expr_histo_cache.get(expression)
        if expr_cached is not None:
            self._bigram_histo_cache[eid] = expr_cached
            return expr_cached

        expression_str = self._sql_generator.generate(expression)
        str_cached = self._str_histo_cache.get(expression_str)
        if str_cached is None:
            count = max(0, len(expression_str) - 1)
            bigram_histo: dict[str, int] = {}
            for i in range(count):
                bg = expression_str[i : i + 2]
                bigram_histo[bg] = bigram_histo.get(bg, 0) + 1
            str_cached = (bigram_histo, count, frozenset(bigram_histo.items()))
            self._str_histo_cache[expression_str] = str_cached

        self._expr_histo_cache[expression] = str_cached
        self._bigram_histo_cache[eid] = str_cached
        return str_cached


def _node_type_key(node: exp.Expr) -> t.Any:
    node_type = type(node)
    if node_type is exp.Join or isinstance(node, exp.Join):
        return (node_type, node.args.get("side"))
    if node_type is exp.Anonymous or isinstance(node, exp.Anonymous):
        return (node_type, node.this)
    return node_type


def _parent_type_chain(node: exp.Expr) -> tuple[type, ...]:
    chain_types: list[type] = []
    curr: exp.Expr | None = node
    while curr is not None:
        chain_types.append(type(curr))
        curr = curr.parent
    return tuple(chain_types)


def _chain_similarity(a: tuple[type, ...], b: tuple[type, ...]) -> int:
    score = 0
    for ta, tb in zip(a, b):
        if ta is not tb:
            break
        score += 1
    return score


def _compute_subtree_leaves(root: exp.Expr) -> tuple[list[exp.Expr], dict[int, list[int]]]:
    stack: list[tuple[exp.Expr, bool]] = [(root, False)]
    leaves_by_node: dict[int, list[int]] = {}
    all_leaves: list[exp.Expr] = []
    while stack:
        node, visited = stack.pop()
        if visited:
            node_leaves: list[int] = []
            for child in node.iter_expressions():
                if not isinstance(child, IGNORED_LEAF_EXPRESSION_TYPES):
                    node_leaves.extend(leaves_by_node[id(child)])
            if not node_leaves:
                node_leaves = [id(node)]
                all_leaves.append(node)
            leaves_by_node[id(node)] = node_leaves
        else:
            stack.append((node, True))
            children = [
                c
                for c in node.iter_expressions()
                if not isinstance(c, IGNORED_LEAF_EXPRESSION_TYPES)
            ]
            for c in reversed(children):
                stack.append((c, False))
    return all_leaves, leaves_by_node


def _get_expression_leaves(expression: exp.Expr) -> Iterator[exp.Expr]:
    has_child_exprs = False

    for node in expression.iter_expressions():
        if not isinstance(node, IGNORED_LEAF_EXPRESSION_TYPES):
            has_child_exprs = True
            yield from _get_expression_leaves(node)

    if not has_child_exprs:
        yield expression


def _get_non_expression_leaves(expression: exp.Expr) -> Iterator[tuple[str, t.Any]]:
    for arg, value in expression.args.items():
        if (
            value is None
            or isinstance(value, exp.Expr)
            or (isinstance(value, list) and isinstance(seq_get(value, 0), exp.Expr))
        ):
            continue

        yield (arg, value)


def _is_same_type(source: exp.Expr, target: exp.Expr) -> bool:
    if type(source) is type(target):
        if isinstance(source, exp.Join):
            return source.args.get("side") == target.args.get("side")

        if isinstance(source, exp.Anonymous):
            return source.this == target.this

        return True

    return False


def _parent_similarity_score(source: exp.Expr | None, target: exp.Expr | None) -> int:
    if source is None or target is None or type(source) is not type(target):
        return 0

    return 1 + _parent_similarity_score(source.parent, target.parent)


def _expression_only_args(expression: exp.Expr) -> Iterator[exp.Expr]:
    yield from (
        arg
        for arg in expression.iter_expressions()
        if not isinstance(arg, IGNORED_LEAF_EXPRESSION_TYPES)
    )


def _lcs(
    seq_a: Sequence[T], seq_b: Sequence[T], equal: t.Callable[[T, T], bool]
) -> Sequence[T | None]:
    """Calculates the longest common subsequence"""

    len_a = len(seq_a)
    len_b = len(seq_b)
    lcs_result = [[None] * (len_b + 1) for i in range(len_a + 1)]

    for i in range(len_a + 1):
        for j in range(len_b + 1):
            if i == 0 or j == 0:
                lcs_result[i][j] = []  # type: ignore
            elif equal(seq_a[i - 1], seq_b[j - 1]):
                lcs_result[i][j] = lcs_result[i - 1][j - 1] + [seq_a[i - 1]]  # type: ignore
            else:
                lcs_result[i][j] = (
                    lcs_result[i - 1][j]
                    if len(lcs_result[i - 1][j]) > len(lcs_result[i][j - 1])  # type: ignore
                    else lcs_result[i][j - 1]
                )

    return lcs_result[len_a][len_b]  # type: ignore
