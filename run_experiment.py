import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch_geometric import seed_everything
from torch_geometric.nn import SignedGCN

from refinement import refine


HIDDEN_DIM = 64
EDGE_BATCH_SIZE = 32768


class Encoder(SignedGCN):
    def layer_embeddings(self, x, positive, negative):
        layers = [self.conv1(x, positive, negative).relu()]
        for layer in self.convs:
            layers.append(layer(layers[-1], positive, negative).relu())
        return layers


def load_edges(path):
    edges = np.loadtxt(path, dtype=np.int64, ndmin=2)
    if edges.shape[1] != 3 or not np.isin(edges[:, 2], [-1, 1]).all():
        raise ValueError(f"{path.name} must contain source target sign rows with signs ±1.")
    if np.any(edges[:, 0] == edges[:, 1]):
        raise ValueError(f"{path.name} contains self-loops.")
    _, ids = np.unique(edges[:, :2], return_inverse=True)
    edges[:, :2] = ids.reshape(-1, 2)
    if len(np.unique(edges[:, :2], axis=0)) != len(edges):
        raise ValueError(f"{path.name} contains duplicate directed edges.")
    return edges, int(ids.max()) + 1


def split_edge_indices(edges, device):
    return tuple(
        torch.as_tensor(np.ascontiguousarray(edges[edges[:, 2] == sign, :2].T), device=device)
        for sign in (1, -1)
    )


def train_encoder(edges, node_count, epochs, device):
    positive, negative = split_edge_indices(edges, device)
    if not positive.size(1) or not negative.size(1):
        raise ValueError("SGCN training requires both positive and negative edges.")
    model = Encoder(HIDDEN_DIM, HIDDEN_DIM, num_layers=2, lamb=5).to(device)
    features = model.create_spectral_features(positive, negative, num_nodes=node_count)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        embedding = model(features, positive, negative)
        loss = model.loss(embedding, positive, negative)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        layers = model.layer_embeddings(features, positive, negative)
    return model, layers[-1], torch.cat(layers, dim=1)


@torch.no_grad()
def evaluate(model, embedding, test_edges):
    labels = test_edges[:, 2] == 1
    scores = []
    for start in range(0, len(test_edges), EDGE_BATCH_SIZE):
        batch = torch.as_tensor(
            np.ascontiguousarray(test_edges[start:start + EDGE_BATCH_SIZE, :2].T),
            device=embedding.device,
        )
        log_scores = model.discriminate(embedding, batch)[:, :2]
        scores.append(log_scores.softmax(dim=1)[:, 0].cpu().numpy())
    scores = np.concatenate(scores)
    auc = roc_auc_score(labels, scores)
    f1 = f1_score(labels, scores >= 0.5, zero_division=0)
    return 100 * auc, 100 * f1


def run_experiment(edges, node_count, args, device):
    train, test = train_test_split(edges, test_size=0.2, random_state=args.split_seed)
    seed_everything(args.seed)
    noise_seed, refinement_seed = np.random.SeedSequence([args.seed, args.split_seed]).spawn(2)
    flips = np.random.default_rng(noise_seed).random(len(train)) < args.noise
    train[flips, 2] *= -1
    rng = np.random.default_rng(refinement_seed)

    for round_index in range(1, args.rounds + 1):
        print(f"  Round {round_index}/{args.rounds}", flush=True)
        model, embedding, layers = train_encoder(train, node_count, args.epochs, device)
        if round_index < args.rounds:
            train = refine(train, layers, args.tree_height, args.sampling_ratio, rng)

    return evaluate(model, embedding, test)


def parse_args():
    parser = argparse.ArgumentParser(description="RobSign link sign prediction under random sign noise")
    parser.add_argument(
        "edge_list",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "datasets" / "Bitcoin-Alpha.txt",
        help="signed edge list with source, target and sign columns",
    )
    parser.add_argument("--noise", type=float, choices=(0, 0.1, 0.2, 0.25), default=0.1)
    parser.add_argument("--tree-height", type=int, choices=(2, 3, 4, 5), default=2)
    parser.add_argument("--sampling-ratio", type=float, choices=(0.5, 1, 3, 5, 10), default=3)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=92)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    args = parser.parse_args()
    if args.epochs < 1 or args.rounds < 1:
        parser.error("--epochs and --rounds must be positive")
    if any(not 0 <= seed < 2**32 for seed in (args.seed, args.split_seed)):
        parser.error("seeds must be integers between 0 and 2**32 - 1")
    return args


def main():
    args = parse_args()
    requested_device = args.device
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested_device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Choose CPU or CUDA for --device.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu for CPU runs.")
    print(
        f"{args.edge_list.stem} | noise {args.noise:.0%} | split seed {args.split_seed} | "
        f"training seed {args.seed} | device {device}",
        flush=True,
    )

    edges, node_count = load_edges(args.edge_list)
    auc, f1 = run_experiment(edges, node_count, args, device)
    print(f"RobSign  ROC-AUC {auc:.2f}  Binary-F1 {f1:.2f}", flush=True)


if __name__ == "__main__":
    main()
