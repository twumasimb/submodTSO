import torch
import numpy as np
from tqdm.auto import tqdm
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances


class FacilityLocation:
    def __init__(self,
                 source_embeddings=None,
                 target_embeddings=None,
                 metric='cosine',
                 device='cuda' if torch.cuda.is_available() else 'cpu',
                 similarity_matrix=None):
        self.device = device
        self.metric = metric

        # Option 1: Use pre-computed similarity matrix
        if similarity_matrix is not None:
            self.similarity_matrix = torch.tensor(similarity_matrix, device=self.device, dtype=torch.float32)
            self.n = similarity_matrix.shape[0]
            self.source_embeddings = None
        # Option 2: Compute from embeddings
        elif source_embeddings is not None:
            self.source_embeddings = source_embeddings
            self.n = source_embeddings.shape[0]

            if target_embeddings is None:
                target_embeddings = source_embeddings

            # Compute similarity matrix based on metric
            if metric == 'cosine':
                similarity = cosine_similarity(target_embeddings, source_embeddings)
            elif metric == 'euclidean':
                # Convert Euclidean distance to similarity: smaller distance = higher similarity
                distances = euclidean_distances(target_embeddings, source_embeddings)
                # Use 1/(1+distance) to convert to similarity in [0, 1] range
                similarity = 1.0 / (1.0 + distances)
            else:
                raise ValueError(f"Unknown metric: {metric}. Use 'cosine' or 'euclidean'")

            self.similarity_matrix = torch.tensor(similarity, device=self.device, dtype=torch.float32)
        else:
            raise ValueError("Must provide either source_embeddings or similarity_matrix")

    def evaluate(self, subset):
        if not subset:
            return 0.0
        subset_tensor = torch.tensor(subset, device=self.device)
        return torch.max(self.similarity_matrix[:, subset_tensor], dim=1)[0].sum().cpu().numpy()

    def marginal_gain(self, subset, candidate):
        if not subset:
            return self.similarity_matrix[:, candidate].sum()

        subset_tensor = torch.tensor(subset, device=self.device)
        current_max = torch.max(self.similarity_matrix[:, subset_tensor], dim=1)[0]
        new_max = torch.max(current_max, self.similarity_matrix[:, candidate])
        return (new_max - current_max).sum()

    def lazy_greedy(self, budget):
        subset = []
        gains = torch.zeros(self.n, device=self.device)
        gain_values = []

        for i in range(self.n):
            gains[i] = self.marginal_gain(subset, i)

        for _ in tqdm(range(budget), desc="FL Selection"):
            while True:
                candidate = int(torch.argmax(gains).cpu().numpy())
                exact_gain = self.marginal_gain(subset, candidate)

                if exact_gain >= torch.max(gains) - 1e-6:
                    subset.append(candidate)
                    gain_values.append((candidate, float(exact_gain.cpu().numpy())))
                    gains[candidate] = float('-inf')
                    break
                else:
                    gains[candidate] = exact_gain

        return subset, gain_values
    

class LogDeterminant:
    def __init__(
        self,
        source_embeddings=None,
        target_embeddings=None,
        lambda_param=1,
        metric="cosine",
        device="cuda" if torch.cuda.is_available() else "cpu",
        similarity_matrix=None,
    ):
        self.device = device
        self.lambda_param = lambda_param
        self.metric = metric

        if similarity_matrix is not None:
            self.similarity_matrix = torch.tensor(
                similarity_matrix, device=self.device, dtype=torch.float64
            )
            self.n = similarity_matrix.shape[0]
            self.source_embeddings = None

        elif source_embeddings is not None:
            self.source_embeddings = source_embeddings
            self.n = source_embeddings.shape[0]

            if target_embeddings is None:
                target_embeddings = source_embeddings

            if metric == "cosine":
                similarity = cosine_similarity(target_embeddings, source_embeddings)
            elif metric == "euclidean":
                distances = euclidean_distances(target_embeddings, source_embeddings)
                similarity = 1.0 / (1.0 + distances)
            else:
                raise ValueError(f"Unknown metric: {metric}. Use 'cosine' or 'euclidean'")

            self.similarity_matrix = torch.tensor(
                similarity, device=self.device, dtype=torch.float64
            )
        else:
            raise ValueError("Must provide either source_embeddings or similarity_matrix")

        # Incremental Cholesky state
        self._L = None
        self._subset_indices = []

    # ------------------------------------------------------------------ #
    #  Public API                                                         #
    # ------------------------------------------------------------------ #

    def evaluate(self, subset):
        """Compute log det(K_S + lambda*I) from scratch via Cholesky."""
        if not subset:
            return 0.0

        idx = torch.tensor(subset, device=self.device)
        K = self.similarity_matrix[idx][:, idx]
        K_reg = K + self.lambda_param * torch.eye(
            len(subset), device=self.device, dtype=torch.float64
        )

        try:
            L = torch.linalg.cholesky(K_reg)
            return 2.0 * torch.sum(torch.log(torch.diag(L))).item()
        except torch.linalg.LinAlgError:
            return torch.logdet(K_reg).item()

    def marginal_gain(self, subset, candidate):
        """
        Compute log(Schur complement) using the cached Cholesky factor.

        delta(i|S) = log(k_ii + lambda - k_i^T (K_S + lambda*I)^-1 k_i)
                   = log(k_ii + lambda - v^T v)   where Lv = k_i
        """
        k_ii = self.similarity_matrix[candidate, candidate] + self.lambda_param

        if not subset:
            return torch.log(k_ii)

        idx = torch.tensor(subset, device=self.device)
        k_i = self.similarity_matrix[candidate, idx]

        L = self._get_cholesky(subset)

        # Forward-substitute: solve Lv = k_i
        v = torch.linalg.solve_triangular(L, k_i.unsqueeze(1), upper=False).squeeze(1)
        schur = k_ii - v.dot(v)

        return torch.log(torch.clamp(schur, min=1e-30))

    def lazy_greedy(self, budget):
        """Standard lazy greedy with incremental Cholesky updates."""
        self._reset_cholesky()

        subset = []
        gain_values = []

        # Initial gains with empty subset: log(k_ii + lambda)
        diag = torch.diag(self.similarity_matrix) + self.lambda_param
        gains = torch.log(diag)

        for _ in tqdm(range(budget), desc="LogDet Selection"):
            while True:
                candidate = int(torch.argmax(gains).item())
                exact_gain = self.marginal_gain(subset, candidate)

                if exact_gain >= gains[candidate] - 1e-6:
                    subset.append(candidate)
                    gain_values.append((candidate, float(exact_gain.item())))
                    gains[candidate] = float("-inf")

                    self._extend_cholesky(subset, candidate)
                    break
                else:
                    gains[candidate] = exact_gain

        return subset, gain_values

    # ------------------------------------------------------------------ #
    #  Incremental Cholesky helpers                                       #
    # ------------------------------------------------------------------ #

    def _reset_cholesky(self):
        self._L = None
        self._subset_indices = []

    def _get_cholesky(self, subset):
        """Return cached L if it matches subset, otherwise recompute."""
        if self._L is not None and self._subset_indices == subset:
            return self._L

        idx = torch.tensor(subset, device=self.device)
        K = self.similarity_matrix[idx][:, idx]
        K_reg = K + self.lambda_param * torch.eye(
            len(subset), device=self.device, dtype=torch.float64
        )
        self._L = torch.linalg.cholesky(K_reg)
        self._subset_indices = list(subset)
        return self._L

    def _extend_cholesky(self, subset, new_item):
        """
        Rank-1 Cholesky update: append one row/column in O(|S|^2).

        L' = | L   0 |    where Lv = k_i
             | v^T c |    and   c  = sqrt(k_ii + lambda - v^T v)
        """
        if self._L is None:
            k_ii = self.similarity_matrix[new_item, new_item] + self.lambda_param
            self._L = torch.sqrt(k_ii).reshape(1, 1)
            self._subset_indices = list(subset)
            return

        old_idx = torch.tensor(self._subset_indices, device=self.device)
        k_i = self.similarity_matrix[new_item, old_idx]
        k_ii = self.similarity_matrix[new_item, new_item] + self.lambda_param

        v = torch.linalg.solve_triangular(
            self._L, k_i.unsqueeze(1), upper=False
        ).squeeze(1)

        c = torch.sqrt(torch.clamp(k_ii - v.dot(v), min=1e-30))

        m = self._L.shape[0]
        new_L = torch.zeros(m + 1, m + 1, device=self.device, dtype=torch.float64)
        new_L[:m, :m] = self._L
        new_L[m, :m] = v
        new_L[m, m] = c

        self._L = new_L
        self._subset_indices = list(subset)

# class LogDeterminant:
#     def __init__(self,
#                  source_embeddings=None,
#                  target_embeddings=None,
#                  lambda_param=1e-6,
#                  metric='cosine',
#                  device='cuda' if torch.cuda.is_available() else 'cpu',
#                  similarity_matrix=None):
#         self.device = device
#         self.lambda_param = lambda_param
#         self.metric = metric

#         # Option 1: Use pre-computed similarity matrix
#         if similarity_matrix is not None:
#             self.similarity_matrix = torch.tensor(similarity_matrix, device=self.device, dtype=torch.float32)
#             self.n = similarity_matrix.shape[0]
#             self.source_embeddings = None
#         # Option 2: Compute from embeddings
#         elif source_embeddings is not None:
#             self.source_embeddings = source_embeddings
#             self.n = source_embeddings.shape[0]

#             if target_embeddings is None:
#                 target_embeddings = source_embeddings

#             # Compute similarity matrix based on metric
#             if metric == 'cosine':
#                 similarity = cosine_similarity(target_embeddings, source_embeddings)
#             elif metric == 'euclidean':
#                 # Convert Euclidean distance to similarity: smaller distance = higher similarity
#                 distances = euclidean_distances(target_embeddings, source_embeddings)
#                 # Use 1/(1+distance) to convert to similarity in [0, 1] range
#                 similarity = 1.0 / (1.0 + distances)
#             else:
#                 raise ValueError(f"Unknown metric: {metric}. Use 'cosine' or 'euclidean'")

#             self.similarity_matrix = torch.tensor(similarity, device=self.device, dtype=torch.float32)
#         else:
#             raise ValueError("Must provide either source_embeddings or similarity_matrix")

#     def evaluate(self, subset):
#         if not subset:
#             return 0.0

#         subset_tensor = torch.tensor(subset, device=self.device)
#         K = self.similarity_matrix[subset_tensor][:, subset_tensor]
#         K_reg = K + self.lambda_param * torch.eye(len(subset), device=self.device)
#         log_det = torch.logdet(K_reg)

#         return log_det.cpu().numpy()

#     def marginal_gain(self, subset, candidate):
#         if not subset:
#             k_ii = self.similarity_matrix[candidate, candidate]
#             return torch.log(k_ii + self.lambda_param)

#         subset_tensor = torch.tensor(subset, device=self.device)
#         K_S = self.similarity_matrix[subset_tensor][:, subset_tensor]
#         K_S_reg = K_S + self.lambda_param * torch.eye(len(subset), device=self.device)
#         k_i = self.similarity_matrix[candidate, subset_tensor].unsqueeze(1)
#         k_ii = self.similarity_matrix[candidate, candidate]

#         try:
#             K_S_inv_k_i = torch.linalg.solve(K_S_reg, k_i)
#             schur_complement = k_ii + self.lambda_param - torch.dot(k_i.squeeze(), K_S_inv_k_i.squeeze())
#             marginal_gain = torch.log(torch.clamp(schur_complement, min=1e-10))
#         except:
#             marginal_gain = torch.tensor(1e-10, device=self.device)

#         return marginal_gain

#     def lazy_greedy(self, budget):
#         subset = []
#         gains = torch.zeros(self.n, device=self.device)
#         gain_values = []

#         for i in range(self.n):
#             gains[i] = self.marginal_gain(subset, i)

#         for _ in tqdm(range(budget), desc="LogDet Selection"):
#             while True:
#                 candidate = int(torch.argmax(gains).cpu().numpy())
#                 exact_gain = self.marginal_gain(subset, candidate)

#                 if exact_gain >= torch.max(gains) - 1e-6:
#                     subset.append(candidate)
#                     gain_values.append((candidate, float(exact_gain.cpu().numpy())))
#                     gains[candidate] = float('-inf')
#                     break
#                 else:
#                     gains[candidate] = exact_gain

#         return subset, gain_values
    

# class GraphCut:
#     def __init__(self,
#                  source_embeddings=None,
#                  target_embeddings=None,
#                  metric='cosine',
#                  device='cuda' if torch.cuda.is_available() else 'cpu',
#                  similarity_matrix=None):
#         self.device = device
#         self.metric = metric

#         # Option 1: Use pre-computed similarity matrix (e.g., from MinHash)
#         if similarity_matrix is not None:
#             self.similarity_matrix = torch.tensor(similarity_matrix, device=self.device, dtype=torch.float32)
#             self.n = similarity_matrix.shape[0]
#             self.source_embeddings = None
#         # Option 2: Compute from embeddings
#         elif source_embeddings is not None:
#             self.source_embeddings = source_embeddings
#             self.n = source_embeddings.shape[0]

#             if target_embeddings is None:
#                 target_embeddings = source_embeddings

#             # Compute similarity matrix based on metric
#             if metric == 'cosine':
#                 similarity = cosine_similarity(target_embeddings, source_embeddings)
#             elif metric == 'euclidean':
#                 # Convert Euclidean distance to similarity: smaller distance = higher similarity
#                 distances = euclidean_distances(target_embeddings, source_embeddings)
#                 # Use 1/(1+distance) to convert to similarity in [0, 1] range
#                 similarity = 1.0 / (1.0 + distances)
#             else:
#                 raise ValueError(f"Unknown metric: {metric}. Use 'cosine' or 'euclidean'")

#             self.similarity_matrix = torch.tensor(similarity, device=self.device, dtype=torch.float32)
#         else:
#             raise ValueError("Must provide either source_embeddings or similarity_matrix")

#         # Normalize to [0, 1] if any negative values
#         min_sim = self.similarity_matrix.min()
#         if min_sim < 0:
#             self.similarity_matrix = (self.similarity_matrix - min_sim) / (self.similarity_matrix.max() - min_sim)

#     def evaluate(self, subset):
#         if not subset:
#             return 0.0

#         subset_tensor = torch.tensor(subset, device=self.device)
#         all_indices = torch.arange(self.n, device=self.device)
#         unselected_mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
#         unselected_mask[subset_tensor] = False
#         unselected = all_indices[unselected_mask]

#         if len(unselected) == 0:
#             return 0.0

#         cut_value = self.similarity_matrix[subset_tensor][:, unselected].sum()
#         return cut_value.cpu().numpy()

#     def marginal_gain(self, subset, candidate):
#         if not subset:
#             all_indices = torch.arange(self.n, device=self.device)
#             others = all_indices[all_indices != candidate]
#             return self.similarity_matrix[candidate, others].sum()

#         subset_tensor = torch.tensor(subset, device=self.device)
#         all_indices = torch.arange(self.n, device=self.device)
#         unselected_mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
#         unselected_mask[subset_tensor] = False
#         unselected_mask[candidate] = False
#         unselected = all_indices[unselected_mask]

#         gain = self.similarity_matrix[candidate, unselected].sum()
#         loss = self.similarity_matrix[candidate, subset_tensor].sum()
#         marginal_gain = gain - loss

#         return marginal_gain

#     def lazy_greedy(self, budget):
#         subset = []
#         gains = torch.zeros(self.n, device=self.device)
#         gain_values = []

#         for i in range(self.n):
#             gains[i] = self.marginal_gain(subset, i)

#         for _ in tqdm(range(budget), desc="GraphCut Selection"):
#             while True:
#                 candidate = int(torch.argmax(gains).cpu().numpy())
#                 exact_gain = self.marginal_gain(subset, candidate)

#                 if exact_gain >= torch.max(gains) - 1e-6:
#                     subset.append(candidate)
#                     gain_values.append((candidate, float(exact_gain.cpu().numpy())))
#                     gains[candidate] = float('-inf')
#                     break
#                 else:
#                     gains[candidate] = exact_gain

#         return subset, gain_values

class GraphCut:
    def __init__(self,
                 source_embeddings=None,
                 target_embeddings=None,
                 metric='cosine',
                 lam=0.3,
                 device='cuda' if torch.cuda.is_available() else 'cpu',
                 similarity_matrix=None):
        self.device = device
        self.metric = metric
        self.lam = lam

        # Option 1: Use pre-computed similarity matrix (e.g., from MinHash)
        if similarity_matrix is not None:
            self.similarity_matrix = torch.tensor(similarity_matrix, device=self.device, dtype=torch.float32)
            self.n = similarity_matrix.shape[0]
        # Option 2: Compute from embeddings
        elif source_embeddings is not None:
            self.n = source_embeddings.shape[0]

            if target_embeddings is None:
                target_embeddings = source_embeddings

            if metric == 'cosine':
                similarity = cosine_similarity(target_embeddings, source_embeddings)
            elif metric == 'euclidean':
                distances = euclidean_distances(target_embeddings, source_embeddings)
                similarity = 1.0 / (1.0 + distances)
            else:
                raise ValueError(f"Unknown metric: {metric}. Use 'cosine' or 'euclidean'")

            self.similarity_matrix = torch.tensor(similarity, device=self.device, dtype=torch.float32)
        else:
            raise ValueError("Must provide either source_embeddings or similarity_matrix")

        # Normalize to [0, 1] if any negative values
        min_sim = self.similarity_matrix.min()
        if min_sim < 0:
            self.similarity_matrix = (self.similarity_matrix - min_sim) / (self.similarity_matrix.max() - min_sim)

        # Precompute row sums: for each i, Σ_{j∈T} w_{i,j}
        self.row_sums = self.similarity_matrix.sum(dim=1)

    def evaluate(self, subset):
        if not subset:
            return 0.0

        subset_tensor = torch.tensor(subset, device=self.device)

        # Σ_{i∈S} Σ_{j∈T} w_{i,j}
        first_term = self.row_sums[subset_tensor].sum()

        # λ Σ_{i∈S} Σ_{j∈S} w_{i,j}
        second_term = self.lam * self.similarity_matrix[subset_tensor][:, subset_tensor].sum()

        return (first_term - second_term).cpu().numpy()

    def marginal_gain(self, subset, candidate):
        # Δ(e|S) = Σ_{j∈T} w_{e,j} - λ (w_{e,e} + Σ_{j∈S} w_{e,j} + Σ_{i∈S} w_{i,e})
        total_sim = self.row_sums[candidate]

        if not subset:
            return total_sim - self.lam * self.similarity_matrix[candidate, candidate]

        subset_tensor = torch.tensor(subset, device=self.device)

        inner_cost = (self.similarity_matrix[candidate, candidate]
                      + self.similarity_matrix[candidate, subset_tensor].sum()
                      + self.similarity_matrix[subset_tensor, candidate].sum())

        return total_sim - self.lam * inner_cost

    def lazy_greedy(self, budget):
        subset = []
        gains = torch.zeros(self.n, device=self.device)
        gain_values = []

        for i in range(self.n):
            gains[i] = self.marginal_gain(subset, i)

        for _ in tqdm(range(budget), desc="GraphCut Selection"):
            while True:
                candidate = int(torch.argmax(gains).cpu().numpy())
                exact_gain = self.marginal_gain(subset, candidate)

                if exact_gain >= torch.max(gains) - 1e-6:
                    subset.append(candidate)
                    gain_values.append((candidate, float(exact_gain.cpu().numpy())))
                    gains[candidate] = float('-inf')
                    break
                else:
                    gains[candidate] = exact_gain

        return subset, gain_values