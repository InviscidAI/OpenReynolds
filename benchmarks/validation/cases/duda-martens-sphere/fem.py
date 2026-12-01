"""Helmholtz equation, div(grad p) + k^2 p = 0, on a gmsh mesh: Galerkin FEM with
quadratic (6-node, curved) triangles, sparse direct solve. Plane or axisymmetric
(second coordinate is the radius). A perfectly matched layer is a complex stretch of
the node coordinates, so the same element code assembles it."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla

# 6-point, degree-4 triangle rule
_a, _b, _wa, _wb = 0.445948490915965, 0.091576213509771, 0.111690794839005, 0.054975871827661
QP = np.array([(_a, _a), (1 - 2 * _a, _a), (_a, 1 - 2 * _a), (_b, _b), (1 - 2 * _b, _b), (_b, 1 - 2 * _b)])
QW = np.array([_wa] * 3 + [_wb] * 3)

def shape(xi, et):
    l = 1 - xi - et
    N = np.array([l * (2 * l - 1), xi * (2 * xi - 1), et * (2 * et - 1), 4 * l * xi, 4 * xi * et, 4 * et * l])
    dx = np.array([1 - 4 * l, 4 * xi - 1, 0 * xi, 4 * (l - xi), 4 * et, -4 * et])
    de = np.array([1 - 4 * l, 0 * xi, 4 * et - 1, -4 * xi, 4 * xi, 4 * (l - et)])
    return N, dx, de

GX, GW = np.polynomial.legendre.leggauss(3)

class Mesh:
    """Read the 6-node triangles and 3-node boundary lines of the current gmsh model."""
    def __init__(self, gmsh, groups):
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        idx = np.zeros(int(tags.max()) + 1, int); idx[tags.astype(int)] = np.arange(len(tags))
        self.x = xyz.reshape(-1, 3)[:, :2].copy()
        _, en = gmsh.model.mesh.getElementsByType(9)
        self.tri = idx[en.astype(int)].reshape(-1, 6)
        # positive orientation
        a, b, c = (self.x[self.tri[:, i]] for i in range(3))
        neg = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) < 0
        self.tri[neg] = self.tri[neg][:, [0, 2, 1, 5, 4, 3]]
        used = np.unique(self.tri); new = -np.ones(len(self.x), int); new[used] = np.arange(len(used))
        self.x, self.tri = self.x[used], new[self.tri]
        self.lines = {}
        for name, ents in groups.items():
            L = [gmsh.model.mesh.getElementsByType(8, e)[1] for e in ents]
            self.lines[name] = new[idx[np.concatenate(L).astype(int)]].reshape(-1, 3)

def assemble(m, x=None, axi=False):
    """Stiffness K and mass M over complex (or real) node coordinates x."""
    x = m.x if x is None else x
    X = x[m.tri]                                   # (ne, 6, 2)
    ne = len(X)
    Ke = np.zeros((ne, 6, 6), X.dtype); Me = np.zeros_like(Ke)
    for (xi, et), w in zip(QP, QW):
        N, dx, de = shape(xi, et)
        J11, J12 = X[:, :, 0] @ dx, X[:, :, 1] @ dx
        J21, J22 = X[:, :, 0] @ de, X[:, :, 1] @ de
        D = J11 * J22 - J12 * J21
        gx = (np.outer(J22, dx) - np.outer(J12, de)) / D[:, None]
        gy = (np.outer(J11, de) - np.outer(J21, dx)) / D[:, None]
        W = w * D * (X[:, :, 1] @ N if axi else 1.0)
        Ke += W[:, None, None] * (gx[:, :, None] * gx[:, None, :] + gy[:, :, None] * gy[:, None, :])
        Me += W[:, None, None] * np.outer(N, N)[None]
    I = np.repeat(m.tri, 6, axis=1).ravel(); J = np.tile(m.tri, (1, 6)).ravel(); n = len(x)
    return (sp.csc_matrix((Ke.ravel(), (I, J)), (n, n)), sp.csc_matrix((Me.ravel(), (I, J)), (n, n)))

def edge_quad(m, name, axi=False):
    """For each boundary line and Gauss point: shape values, position, outward-agnostic ds weight, tangent."""
    X = m.x[m.lines[name]]
    for t, w in zip(GX, GW):
        N = np.array([t * (t - 1) / 2, t * (t + 1) / 2, 1 - t * t]); d = np.array([t - .5, t + .5, -2 * t])
        P = np.einsum("i,eij->ej", N, X); T = np.einsum("i,eij->ej", d, X)
        ds = np.hypot(T[:, 0], T[:, 1]) * w * (P[:, 1] if axi else 1.0)
        yield N, P, ds, T

def edge_mass(m, name, axi=False):
    L = m.lines[name]; B = np.zeros((len(L), 3, 3))
    for N, P, ds, T in edge_quad(m, name, axi):
        B += ds[:, None, None] * np.outer(N, N)[None]
    I = np.repeat(L, 3, axis=1).ravel(); J = np.tile(L, (1, 3)).ravel(); n = len(m.x)
    return sp.csc_matrix((B.ravel(), (I, J)), (n, n))

def edge_load(m, name, fun, axi=False):
    """Integral of fun(P, tangent) * N over a boundary."""
    f = np.zeros(len(m.x), complex); L = m.lines[name]
    for N, P, ds, T in edge_quad(m, name, axi):
        v = fun(P, T) * ds
        for i in range(3):
            np.add.at(f, L[:, i], v * N[i])
    return f

def solve(A, f):
    return sla.spsolve(A.tocsc(), f, permc_spec="COLAMD")
