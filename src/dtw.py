import numpy as np
from numba import njit, prange




def dtw(x: np.ndarray, y: np.ndarray) -> float:
    #Dynamic Time Warping
    """Distance DTW entre deux signaux 1D x (longueur n) et y (longueur m)."""
    n = len(x)
    m = len(y)
    D = np.full((n+1,m+1),np.inf)
    D[0,0] = 0
    for i in range (1,n+1):
        for j in range (1,m+1):
            D[i,j] = np.abs(x[i-1] - y[j-1]) + min(D[i-1,j], D[i,j-1], D[i-1,j-1])

    return D[n,m]

@njit(cache=True)
def _dtw_band_numba(x: np.ndarray, y: np.ndarray, r: int) -> float:
    """Cœur du DTW avec bande, compilé par numba. Ne garde que deux lignes de D en mémoire."""
    n = len(x)
    m = len(y)
    prev = np.full(m + 1, np.inf)   # ligne i-1 de D
    curr = np.full(m + 1, np.inf)   # ligne i de D
    prev[0] = 0.0                   # D[0, 0] = 0
    for i in range(1, n + 1):
        lo = max(1, i - r)
        hi = min(m, i + r)
        curr[lo - 1] = np.inf       # bord gauche de la bande
        for j in range(lo, hi + 1):
            curr[j] = abs(x[i - 1] - y[j - 1]) + min(prev[j], curr[j - 1], prev[j - 1])
        if hi + 1 <= m:
            curr[hi + 1] = np.inf   # bord droit : la ligne suivante pourra le lire
        prev, curr = curr, prev     # la ligne i devient la « ligne précédente »
    return prev[m]


def dtw_fast(x: np.ndarray, y: np.ndarray, r: int | None = None) -> float:
    """DTW rapide (numba), avec bande de Sakoe-Chiba optionnelle (None = pas de bande)."""
    if r is None:
        r = max(len(x), len(y))
    return _dtw_band_numba(x, y, r)

@njit(parallel=True, cache=True)
def dtw_matrix(A: np.ndarray, B: np.ndarray, r: int) -> np.ndarray:
    """Matrice des distances DTW entre chaque signal de A (na, n) et chaque signal de B (nb, m)."""
    na, nb = A.shape[0], B.shape[0]
    distances = np.empty((na, nb))
    for a in prange(na):          # prange : les lignes sont réparties sur tous les cœurs
        for b in range(nb):
            distances[a, b] = _dtw_band_numba(A[a], B[b], r)
    return distances




@njit(cache=True)
def _dtw_band_numba_multi(x, y, r):
    #cette fois ci x et y sont des vecteurs avec 12 (nb de dérivations) coordonnées
    n = len(x)
    m = len(y)
    prev = np.full(m + 1, np.inf)   # ligne i-1 de D
    curr = np.full(m + 1, np.inf)   # ligne i de D
    prev[0] = 0.0                   # D[0, 0] = 0
    d = x.shape[1]
    for i in range(1, n + 1):
        lo = max(1, i - r)
        hi = min(m, i + r)
        curr[lo - 1] = np.inf       # bord gauche de la bande
        for j in range(lo, hi + 1):
            somme = 0.0
            for l in range(d):
                somme += abs(x[i - 1,l] - y[j - 1,l])
            curr[j] = somme + min(prev[j], curr[j - 1], prev[j - 1])
        if hi + 1 <= m:
            curr[hi + 1] = np.inf   # bord droit : la ligne suivante pourra le lire
        prev, curr = curr, prev     # la ligne i devient la « ligne précédente »
    return prev[m]


@njit(parallel=True, cache=True)
def dtw_matrix_multi(A: np.ndarray, B: np.ndarray, r: int) -> np.ndarray:
    """Matrice des distances DTW entre chaque signal de A (na, n) et chaque signal de B (nb, m)."""
    na, nb = A.shape[0], B.shape[0]
    distances = np.empty((na, nb))
    for a in prange(na):          # prange : les lignes sont réparties sur tous les cœurs
        for b in range(nb):
            distances[a, b] = _dtw_band_numba_multi(A[a], B[b], r)
    return distances