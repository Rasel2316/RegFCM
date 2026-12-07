"""
RegFCM: Regularized Fuzzy C-Means for Brain MRI Segmentation
=============================================================
Core algorithm class shared by both BrainWeb and BraTS2021 experiments.

Reference:
  Mondal et al., "A Regularized Fuzzy C-Means Clustering Technique for
  Brain MRI Segmentation", Frontiers in Radiology, 2024.

Regularized membership:
  u_ij = 1 / sum_k [ (d_ij + beta/(1+alpha*d_ij)) /
                      (d_ik + beta/(1+alpha*d_ik)) ]^(1/(m-1))
  where d_ij = ||x_i - mu_j||^2

Centroid update: Adam-based gradient descent on the RegFCM objective.
Spatial smoothing: Gaussian filtering of membership maps (lambda_s weight).
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans
from numba import jit, prange


class RegFCM:
    """
    Regularized Fuzzy C-Means (RegFCM).

    Parameters
    ----------
    n_clusters : int
        Number of clusters K.
    m : float
        Fuzziness exponent (m > 1). Default 2.0.
    alpha : float
        Distance-adaptive penalty scale. Default 1.0.
    beta : float
        Distance-adaptive penalty strength. Default 0.1.
    lambda_s : float
        Weight of Gaussian spatial smoothing (0 = disabled). Default 0.05.
    max_iter : int
        Maximum number of iterations. Default 30.
    tol : float
        Convergence threshold on sum of squared centroid shifts.
        Set to None to disable early stopping (use max_iter only).
    lr : float
        Adam learning rate. Default 0.01.
    sigma : float
        Gaussian sigma for spatial smoothing (voxels). Default 1.0.
    random_state : int
        Seed for KMeans initialisation. Default 42.
    """

    def __init__(self, n_clusters=5, m=2.0, alpha=1.0, beta=0.1,
                 lambda_s=0.05, max_iter=30, tol=1e-3,
                 lr=0.01, sigma=1.0, random_state=42):
        self.n_clusters   = n_clusters
        self.m            = m
        self.alpha        = alpha
        self.beta         = beta
        self.lambda_s     = lambda_s
        self.max_iter     = max_iter
        self.tol          = tol
        self.lr           = lr
        self.sigma        = sigma
        self.random_state = random_state
        # Adam hyper-parameters (fixed, not exposed)
        self._b1  = 0.9
        self._b2  = 0.99
        self._eps = 1e-4

    # ------------------------------------------------------------------
    # Static Numba kernel — compiled once, reused for every subject
    # ------------------------------------------------------------------
    @staticmethod
    @jit(nopython=True, parallel=True)
    def _membership(X, C, m, alpha, beta):
        """Compute RegFCM membership matrix U  (n_samples x n_clusters)."""
        n, f = X.shape
        K    = C.shape[0]
        U    = np.zeros((n, K))
        p    = 1.0 / (m - 1.0)
        for i in prange(n):
            denom = np.zeros(K)
            for j in range(K):
                d = 0.0
                for fi in range(f):
                    d += (X[i, fi] - C[j, fi]) ** 2
                d          = max(d, 1e-10)
                denom[j]   = d + beta / (1.0 + alpha * d)
            for j in range(K):
                if denom[j] <= 1e-10:
                    U[i, j] = 1.0
                    continue
                s = 0.0
                for k in range(K):
                    if denom[k] > 1e-10:
                        s += (denom[j] / denom[k]) ** p
                U[i, j] = 1.0 / s if s > 1e-10 else 1.0 / K
        return U

    # ------------------------------------------------------------------
    # Gradient of RegFCM objective w.r.t. centroids
    # ------------------------------------------------------------------
    def _gradient(self, X, U, C):
        G = np.zeros_like(C)
        for j in range(self.n_clusters):
            D  = X - C[j]
            d  = np.maximum((D ** 2).sum(axis=1), 1e-10)
            at = 1.0 + self.alpha * d
            c  = -2.0 + (2.0 * self.alpha * self.beta) / (at ** 2)
            w  = (U[:, j] ** self.m) * c
            G[j] = (w[:, None] * D).sum(axis=0)
        return G

    # ------------------------------------------------------------------
    # Adam centroid update
    # ------------------------------------------------------------------
    def _adam(self, X, U, C, mc, vc, t):
        G  = self._gradient(X, U, C)
        mc = self._b1 * mc + (1 - self._b1) * G
        vc = self._b2 * vc + (1 - self._b2) * G ** 2
        mh = mc / (1 - self._b1 ** (t + 1))
        vh = vc / (1 - self._b2 ** (t + 1))
        return C - self.lr * mh / (np.sqrt(vh) + self._eps), mc, vc

    # ------------------------------------------------------------------
    # Gaussian spatial smoothing of membership maps
    # ------------------------------------------------------------------
    def _spatial(self, U, volume_shape, mask_idx):
        if self.lambda_s == 0:
            return U
        Us = np.zeros_like(U)
        for j in range(self.n_clusters):
            vol         = np.zeros(volume_shape)
            vol[mask_idx] = U[:, j]
            Us[:, j]    = gaussian_filter(vol, sigma=self.sigma)[mask_idx]
        Uc  = (1 - self.lambda_s) * U + self.lambda_s * Us
        Uc /= np.maximum(Uc.sum(axis=1, keepdims=True), 1e-10)
        return Uc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit_predict(self, X, volume_shape=None, mask_idx=None):
        """
        Cluster voxels in X and return hard labels.

        Parameters
        ----------
        X : ndarray, shape (n_voxels, n_features)
            Feature matrix (z-score normalised intensities).
        volume_shape : tuple, optional
            Full 3-D (or 2-D) volume shape; required when lambda_s > 0.
        mask_idx : tuple of arrays, optional
            Output of np.where(brain_mask); required when lambda_s > 0.

        Returns
        -------
        labels : ndarray, shape (n_voxels,)
            Hard cluster index per voxel.
        centroids : ndarray, shape (n_clusters, n_features)
            Final cluster centroids.
        U : ndarray, shape (n_voxels, n_clusters)
            Final fuzzy membership matrix.
        """
        X = X.astype(np.float64)
        km = KMeans(n_clusters=self.n_clusters, n_init=10,
                    random_state=self.random_state, algorithm='lloyd')
        km.fit(X)
        C    = km.cluster_centers_.astype(np.float64)
        mc   = np.zeros_like(C)
        vc   = np.zeros_like(C)
        prev = C.copy()

        for t in range(self.max_iter):
            U = self._membership(X, C, self.m, self.alpha, self.beta)
            if self.lambda_s > 0 and volume_shape is not None:
                U = self._spatial(U, volume_shape, mask_idx)
            C, mc, vc = self._adam(X, U, C, mc, vc, t)
            diff = float(np.sum((C - prev) ** 2))
            if self.tol is not None and diff < self.tol:
                break
            prev = C.copy()

        U      = self._membership(X, C, self.m, self.alpha, self.beta)
        if self.lambda_s > 0 and volume_shape is not None:
            U  = self._spatial(U, volume_shape, mask_idx)
        labels = np.argmax(U, axis=1)
        return labels, C, U
