import os
import numpy as np
import scipy.sparse as sp
import torch
from local_code.base_class.dataset import dataset


class Dataset_Loader_GCN(dataset):
    def __init__(self, data_root_path=None, dataset_name='cora',
                 dName="GCN", dDescription="Graph Dataset", seed=42):

        self.dataset_name = dName
        self.dataset_descrition = dDescription
        self.data = None
        self.data_root_path = data_root_path
        self.name = dataset_name.lower()
        self.seed = seed

        if self.name == 'cora':
            self.num_train, self.num_test, self.num_classes = 140, 1050, 7
        elif self.name == 'citeseer':
            self.num_train, self.num_test, self.num_classes = 120, 1200, 6
        elif self.name == 'pubmed':
            self.num_train, self.num_test, self.num_classes = 60, 600, 3
        else:
            raise ValueError(f"Unknown dataset: {self.name}")

    def _normalize_adj(self, adj):
        rowsum = np.array(adj.sum(1))
        d_inv_sqrt = np.power(rowsum, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
        return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()

    def _normalize_features(self, features):
        rowsum = np.array(features.sum(1)).flatten()
        r_inv = np.power(rowsum, -1)
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = sp.diags(r_inv)
        return r_mat_inv.dot(features)

    def _sparse_adj_to_tensor(self, adj):
        adj = adj.tocoo()
        indices = torch.LongTensor(np.vstack((adj.row, adj.col)))
        values = torch.FloatTensor(adj.data)
        return torch.sparse_coo_tensor(
            indices, values, torch.Size(adj.shape), dtype=torch.float32
        )

    def load(self):
        node_file = os.path.join(self.data_root_path, self.name, 'node')
        link_file = os.path.join(self.data_root_path, self.name, 'link')

        print(f"Loading {node_file} and {link_file}...")

        data = np.genfromtxt(node_file, dtype=np.dtype(str))

        features = sp.csr_matrix(data[:, 1:-1], dtype=np.float32)
        features = self._normalize_features(features)

        classes = sorted(set(data[:, -1]))
        class_map = {c: i for i, c in enumerate(classes)}
        labels = np.array([class_map[l] for l in data[:, -1]], dtype=np.int64)

        if len(classes) != self.num_classes:
            raise ValueError(
                f"Expected {self.num_classes} classes, "
                f"but found {len(classes)}"
            )

        idx_map = {j: i for i, j in enumerate(data[:, 0].astype(np.int32))}

        edges = np.genfromtxt(link_file, dtype=np.int32)
        edges = np.atleast_2d(edges)

        missing = set(edges.flatten().tolist()) - set(idx_map.keys())
        if missing:
            print(f"Warning: {len(missing)} link node IDs not in node file")

        row = np.array([idx_map[e[0]] for e in edges])
        col = np.array([idx_map[e[1]] for e in edges])

        adj = sp.coo_matrix(
            (np.ones(len(row)), (row, col)),
            shape=(features.shape[0], features.shape[0]),
            dtype=np.float32
        )

        adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
        adj = self._normalize_adj(adj + sp.eye(adj.shape[0], dtype=np.float32))

        features = torch.FloatTensor(features.toarray())
        adj = self._sparse_adj_to_tensor(adj)
        labels = torch.LongTensor(labels)

        rng = np.random.RandomState(self.seed)

        train_idx, test_idx, val_idx = [], [], []
        per_c_train = self.num_train // self.num_classes
        per_c_test = self.num_test // self.num_classes
        per_c_val = 10

        for c in range(self.num_classes):
            idx = np.where(labels.numpy() == c)[0]
            rng.shuffle(idx)

            required = per_c_train + per_c_test + per_c_val
            if len(idx) < required:
                raise ValueError(
                    f"Class {c} has only {len(idx)} nodes, "
                    f"but {required} are required."
                )

            train_idx.extend(idx[:per_c_train])
            test_idx.extend(idx[per_c_train:per_c_train + per_c_test])
            val_idx.extend(
                idx[per_c_train + per_c_test:
                    per_c_train + per_c_test + per_c_val]
            )

        train_mask = torch.zeros(labels.shape[0], dtype=torch.bool)
        val_mask = torch.zeros(labels.shape[0], dtype=torch.bool)
        test_mask = torch.zeros(labels.shape[0], dtype=torch.bool)

        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

        self.data = {
            'adj': adj,
            'features': features,
            'labels': labels,
            'train_mask': train_mask,
            'val_mask': val_mask,
            'test_mask': test_mask
        }

        print(
            f"Data loaded. Nodes: {features.shape[0]}, "
            f"Features: {features.shape[1]}, "
            f"Classes: {self.num_classes}"
        )
        print(
            f"Split -> Train: {train_mask.sum().item()}, "
            f"Val: {val_mask.sum().item()}, "
            f"Test: {test_mask.sum().item()}"
        )

        return self.data