from bisect import bisect

import numpy as np
import torch
import torch.nn.functional as F

from encoding_tree import PartitionTree


def nearest_neighbors(embeddings, count, sign):
    num_nodes = embeddings.size(0)
    batch_size = min(512, max(1, 2_000_000 // num_nodes))
    neighbors = np.empty((num_nodes, count), dtype=np.int32)
    for start in range(0, num_nodes, batch_size):
        batch = embeddings[start:start + batch_size]
        scores = batch @ embeddings.T
        scores.mul_(sign)
        row = torch.arange(len(batch), device=scores.device)
        scores[row, row + start] = -torch.inf
        neighbors[start:start + len(batch)] = scores.topk(count, dim=1).indices.cpu().numpy()
    return neighbors


def flat_entropy(degrees):
    positive = degrees[degrees > 0]
    if not len(positive):
        return 0.0
    probabilities = positive / positive.sum()
    return -np.dot(probabilities, np.log2(probabilities))


def mine_connections(embeddings, observed_pairs, sign):
    node_count = embeddings.size(0)
    sources = np.arange(node_count, dtype=np.int64)
    first, second = np.sort(observed_pairs, axis=1).T
    observed_keys = np.unique(first * node_count + second)
    upper_bound = np.log2(node_count)
    capacity = min(32, node_count - 1)

    while True:
        neighbors = nearest_neighbors(embeddings, capacity, sign)
        seen = set(observed_keys.tolist())
        degrees = np.bincount(
            np.concatenate(divmod(observed_keys, node_count)), minlength=node_count
        )
        previous_entropy = flat_entropy(degrees)
        for rank, targets in enumerate(neighbors.T, start=1):
            first = np.minimum(sources, targets)
            second = np.maximum(sources, targets)
            keys = np.unique(first * node_count + second)
            added = np.fromiter((key for key in keys.tolist() if key not in seen), dtype=np.int64)
            if added.size:
                seen.update(added.tolist())
                degrees += np.bincount(
                    np.concatenate(divmod(added, node_count)), minlength=node_count
                )
            entropy = flat_entropy(degrees)
            if rank >= 2 and (entropy - previous_entropy) / upper_bound < 1e-3:
                return neighbors[:, :rank]
            previous_entropy = entropy

        if capacity == node_count - 1:
            return neighbors
        capacity = min(2 * capacity, node_count - 1)


def cosine_weights(embeddings, pairs):
    values = np.empty(len(pairs), dtype=np.float64)
    for start in range(0, len(pairs), 32768):
        batch = torch.from_numpy(pairs[start:start + 32768]).to(embeddings.device)
        values[start:start + len(batch)] = (
            embeddings[batch[:, 0]] * embeddings[batch[:, 1]]
        ).sum(dim=1).cpu().numpy()
    return values


def hybrid_graph(embeddings, edges, neighborhoods):
    num_nodes = embeddings.size(0)
    observed = edges[:, 0] * num_nodes + edges[:, 1]
    latent = [
        (np.arange(num_nodes, dtype=np.int64)[:, None] * num_nodes + neighbors).ravel()
        for neighbors in neighborhoods
    ]
    keys = np.unique(np.concatenate([observed, *latent]))
    pairs = np.column_stack(divmod(keys, num_nodes))
    weights = cosine_weights(embeddings, pairs)
    weights += weights.mean() / (2 * num_nodes)
    weights[np.searchsorted(keys, observed)] += edges[:, 2]

    first, second = np.sort(pairs, axis=1).T
    undirected, inverse = np.unique(first * num_nodes + second, return_inverse=True)
    weights = np.bincount(inverse, weights=weights) / 2
    return np.column_stack(divmod(undirected, num_nodes)), weights


def build_tree(pairs, weights, node_count, max_height):
    row, col = pairs.T
    adjacency = np.zeros((node_count, node_count))

    def decode(values):
        adjacency[row, col] = values
        adjacency[col, row] = values
        tree = PartitionTree(adjacency)
        tree.build_coding_tree(max_height)
        return tree

    volumes = np.bincount(pairs.ravel(), weights=np.repeat(weights, 2), minlength=node_count)
    if np.all(volumes > 0):
        try:
            tree = decode(weights)
        except ValueError as error:
            if str(error) != "math domain error":
                raise
        else:
            if all(node.g >= -1e-10 for node in tree.tree_node.values()):
                return tree
            del tree

    return decode(np.exp(weights))


def sample_edges(tree, ratio, rng):
    nodes = tree.tree_node
    paths = {tree.root_id: 0.0}
    transitions = {}
    pending = [tree.root_id]
    while pending:
        parent_id = pending.pop()
        parent = nodes[parent_id]
        if not parent.children:
            continue
        children = sorted(parent.children)
        child_paths = np.array([
            paths[parent_id] + max(0.0, nodes[child].g) / tree.VOL
            * np.log2(parent.vol / nodes[child].vol)
            for child in children
        ])
        cumulative = [1.0]
        if len(children) > 1:
            softmax = np.exp(child_paths - child_paths.max())
            probabilities = (1 - softmax / softmax.sum()) / (len(children) - 1)
            cumulative = np.cumsum(probabilities).tolist()
            cumulative[-1] = 1.0
        transitions[parent_id] = children, cumulative
        paths.update(zip(children, child_paths.tolist()))
        pending.extend(reversed(children))

    def leaf(node_id):
        while node_id in transitions:
            children, cumulative = transitions[node_id]
            node_id = children[bisect(cumulative, rng.random())]
        return nodes[node_id].partition[0]

    edges = {}
    for children, cumulative in transitions.values():
        if len(children) == 1:
            continue
        draw_count = int(ratio * len(children))
        pairs = np.searchsorted(cumulative, rng.random((draw_count, 2)), side="right")
        for first, second in pairs:
            source = leaf(children[first])
            target = leaf(children[second])
            if source != target:
                edges[source, target] = 1 if nodes[source].parent == nodes[target].parent else -1
    return edges


def retain_edges(edges, sampled, embeddings):
    if not sampled:
        return edges
    candidates = {(source, target): sign for source, target, sign in edges.tolist()}
    candidates.update(sampled)
    pairs = np.asarray(list(candidates), dtype=np.int64)
    signs = np.fromiter(candidates.values(), dtype=np.int64)
    affinity = signs * cosine_weights(embeddings, pairs)
    priority = np.argsort(-affinity, kind="stable")

    if len(np.unique(signs)) == 1:
        missing = -signs[0]
        observed = edges[edges[:, 2] == missing]
        strongest = np.argmax(missing * cosine_weights(embeddings, observed[:, :2]))
        source, target, _ = observed[strongest]
        restore = np.flatnonzero((pairs[:, 0] == source) & (pairs[:, 1] == target))[0]
        signs[restore] = missing
        affinity[restore] *= -1
        priority = np.argsort(-affinity, kind="stable")

    chosen = []
    for sign in (1, -1):
        budget = np.count_nonzero(edges[:, 2] == sign)
        chosen.extend(priority[signs[priority] == sign][:budget])
    if len(chosen) < len(edges):
        remaining = np.ones(len(pairs), dtype=bool)
        remaining[chosen] = False
        chosen.extend(priority[remaining[priority]][:len(edges) - len(chosen)])

    return np.column_stack((pairs[chosen], signs[chosen]))


@torch.no_grad()
def refine(edges, embeddings, max_height, ratio, rng):
    embeddings = F.normalize(embeddings, p=2, dim=1)
    positive = mine_connections(embeddings, edges[edges[:, 2] == 1, :2], 1)
    negative = mine_connections(embeddings, edges[edges[:, 2] == -1, :2], -1)
    pairs, weights = hybrid_graph(embeddings, edges, (positive, negative))
    tree = build_tree(pairs, weights, embeddings.size(0), max_height)
    return retain_edges(edges, sample_edges(tree, ratio, rng), embeddings)
