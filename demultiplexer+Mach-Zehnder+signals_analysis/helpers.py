"""Abifunktsioonid: 2D lainevõrrand ajas (FDTD) ja sageduses (FDFD) ning pöörddisain Ceviche abil.
 
Ühikud: c = 1, pikkus µm, aeg µm/c. Lainejuhi n = 2, ümbritseb õhk (n = 1).
"""
import autograd.numpy as npa
import ceviche
import numpy as np
import scipy.sparse as sp
from ceviche import fdfd_ez, jacobian
from numba import njit
from scipy.optimize import brentq
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
 
N_TUUM = 2.0
 
 
def lahenda(A, b, **_):
    """Hõreda lineaarvõrrandi Ax = b lahendamine LU-lahutusega."""
    return splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.01,
                options=dict(SymmetricMode=True)).solve(b)
 
 
ceviche.solvers.spl.spsolve = lahenda       # Ceviche vaike lahendaja on palju aeglasem
 
 
#---rõngas ja interferomeeter---
H = 0.04                                    # võresamm (µm)
DT = 0.9 * H / np.sqrt(2)                   # ajasamm (CFL-i tingimus, n_min = 1)
LAIUS = 0.4                                 # lainejuhi laius (µm)
SERV = 2.5                                  # neelava serva paksus (µm)
 
 
@njit(fastmath=True)
def _fdtd(eps, sigma, kuju, s, dt, h, mx, my):
    """Lainevõrrand (1). Tagastab E_z(t) mõõtepunktides."""
    Nx, Ny = eps.shape
    E, E_vana = np.zeros((Nx, Ny)), np.zeros((Nx, Ny))
    a = sigma * dt / (2 * eps)
    U = np.zeros((len(mx), len(s)))
    for n in range(len(s)):
        for i in range(1, Nx - 1):
            for j in range(1, Ny - 1):
                lap = (E[i+1, j] + E[i-1, j] + E[i, j+1] + E[i, j-1] - 4 * E[i, j]) / h**2
                E_vana[i, j] = (2 * E[i, j] - (1 - a[i, j]) * E_vana[i, j]
                                + dt**2 / eps[i, j] * (lap - kuju[i, j] * s[n])) / (1 + a[i, j])
        E, E_vana = E_vana, E
        for m in range(len(mx)):
            U[m, n] = E[mx[m], my[m]]
    return U
 
 
def rada(x, y, *loigud):
    """Lainejuhi keskjoon: alguspunkt ja lõigud (pikkus, pööre kraadides). Algsuund on +x."""
    punktid, nurk = [np.array([[x, y]])], 0.0
    for pikkus, poore in loigud:
        N = int(round(pikkus / 0.005))
        th = nurk + np.radians(poore) * (np.arange(N) + 0.5) / N
        punktid.append(punktid[-1][-1] + pikkus / N * np.cumsum(np.column_stack([np.cos(th), np.sin(th)]), axis=0))
        nurk += np.radians(poore)
    return np.vstack(punktid)
 
 
class Seade:
    """Lainejuhtidest seade. piirid = (x0, x1, y0, y1), allikas = (x, y)."""
 
    def __init__(self, piirid, rajad, allikas):
        x0, x1, y0, y1 = self.piirid = piirid
        self.x, self.y = np.arange(x0 - SERV, x1 + SERV, H), np.arange(y0 - SERV, y1 + SERV, H)
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        kaugus = cKDTree(np.vstack(rajad)).query(np.column_stack([X.ravel(), Y.ravel()]))[0].reshape(X.shape)
        self.eps = 1 + (N_TUUM**2 - 1) * np.clip(0.5 + (LAIUS / 2 - kaugus) / H, 0, 1)
        s = lambda u: np.clip(1 - np.minimum(u - u[0], u[-1] - u) / SERV, 0, 1)**3
        self.sigma = 16 * np.maximum(s(self.x)[:, None], s(self.y)[None, :])
        self.kuju = np.zeros_like(X)
        self.kuju[self.solm(*allikas)[0]] = np.exp(-((self.y - allikas[1]) / 0.25)**2)
 
    def solm(self, x, y):
        return np.argmin(np.abs(self.x - x)), np.argmin(np.abs(self.y - y))
 
    def fdtd(self, s, *valjundid):
        mx, my = np.array([self.solm(*p) for p in valjundid]).T
        return _fdtd(self.eps, self.sigma, self.kuju, s, DT, H, mx, my)
 
    def fdfd(self, lam):
        """Helmholtzi võrrand (2) lainepikkusel lam, FDTD ajasammule vastava sagedusega."""
        Nx, Ny = self.eps.shape
        w = 2 * np.pi / lam
        D2 = lambda N: sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(N, N)) / H**2
        A = (sp.kron(D2(Nx), sp.eye(Ny)) + sp.kron(sp.eye(Nx), D2(Ny))
             + sp.diags(((2 / DT * np.sin(w * DT / 2))**2 * self.eps - 1j * np.sin(w * DT) / DT * self.sigma).ravel()))
        return lahenda(A, self.kuju.ravel().astype(complex)).reshape(Nx, Ny)
 
    def joonista(self, ax, lam):
        """Väli Re E_z ühel lainepikkusel."""
        joonista_vali(ax, self.x, self.y, self.fdfd(lam).real, self.eps)
        ax.set(xlim=self.piirid[:2], ylim=self.piirid[2:], title=f"λ = {lam:.3f} µm")
 

def joonista_pordid(ax, sisend, v1, v2):
    for (x, y), nimi, varv in ((sisend, "sisend", "green"), (v1, "väljund 1", "C0"), (v2, "väljund 2", "C1")):
        ax.plot([x, x], [y - 0.35, y + 0.35], color=varv, lw=3)
        ax.text(x, y + (0.65 if y > 0 else -0.65), nimi, color=varv, ha="center", va="center", weight="bold")
    ax.set(xlim=(-5, 5), ylim=(-4.3, 4.3), aspect="equal", xlabel="x (µm)", ylabel="y (µm)")
def joonista_pordid_MZI(ax, sisend):
    for (x0, y0), nimi, varv in ((sisend, "sisend", "green"), (valjund, "väljund", "C0")):
        ax.plot([x0, x0], [y0 - 0.5, y0 + 0.5], color=varv, lw=3)
        ax.text(x0, y0 - 0.9, nimi, color=varv, ha="center", va="center", weight="bold")
    ax.set(xlim=(-9.5, 9.5), ylim=(-2, 6), aspect="equal", xlabel="x (µm)", ylabel="y (µm)")
def ronga_seade(R=2.5, pilu=0.2):
    """Rõngas kahe sirge lainejuhi vahel. Tagastab seadme, sirge võrdlusjuhi ja väljundid (läbiv, eraldatud)."""
    yb = R + pilu + LAIUS
    piirid, sisse = (-4.5, 4.5, -yb - 1, yb + 1), (-4, -yb)
    all_, ules = rada(-9, -yb, (18, 0)), rada(-9, yb, (18, 0))
    ring = rada(0, -R, (2 * np.pi * R, 360))
    return Seade(piirid, [all_, ules, ring], sisse), Seade(piirid, [all_], sisse), [(4, -yb), (-4, yb)]
 
 
def mzi_seade(R=2.0):
    """Mach-Zehnderi interferomeeter, harude vahe ΔL = (2π - 4)R. Tagastab seadme, võrdlusjuhi, väljundi ja ΔL."""
    nurk, r = 25, 4.0                                   # Y-hargnemise kaared
    k, v = r * np.radians(nurk), R * np.pi / 2
    dx, dy = 2 * r * np.sin(np.radians(nurk)), 2 * r * (1 - np.cos(np.radians(nurk)))
    x0 = -2 * R - dx                                    # hargnemiskoht
    piirid, sisse = (-9, 9, -2, 6), (-8.5, 0)
    rajad = [rada(-13, 0, (13 + x0, 0)), rada(-x0, 0, (13 + x0, 0)),
             rada(x0, 0, (k, nurk), (k, -nurk), (v, 90), (v, -90), (v, -90), (v, 90), (k, -nurk), (k, nurk)),
             rada(x0, 0, (k, -nurk), (k, nurk), (4 * R, 0), (k, nurk), (k, -nurk))]
    return Seade(piirid, rajad, sisse), Seade(piirid, [rada(-13, 0, (26, 0))], sisse), (8.5, 0), (2 * np.pi - 4) * R
 
 
def impulss(T, tau, lam=1.55):
    """Gaussi mähisjoonega impulss kestusega T, kesklainepikkus lam."""
    t = np.arange(int(T / DT)) * DT
    return t, np.exp(-((t - 5 * tau) / tau)**2 / 2) * np.cos(2 * np.pi / lam * (t - 5 * tau))
 
 
def spekter(u, lam, t):
    """Signaali u(t) Fourier' teisendus lainepikkustel lam."""
    return np.array([u @ np.exp(-2j * np.pi / l * t) for l in lam])
 
 
def beta(lam):
    """Sirge lainejuhi põhimoodi lainearv: κ tan(κ·laius/2) = γ."""
    def f(b, w):
        kap, gam = np.sqrt(max((N_TUUM * w)**2 - b**2, 0)), np.sqrt(b**2 - w**2)
        return kap * np.sin(kap * LAIUS / 2) - gam * np.cos(kap * LAIUS / 2)
    return np.array([brentq(f, w * (1 + 1e-12), N_TUUM * w, args=(w,)) for w in 2 * np.pi / np.atleast_1d(lam)])
 
 
def joonista_vali(ax, x, y, E, eps):
    v = 0.8 * np.abs(E).max()
    ax.imshow(E.T, origin="lower", extent=(x[0], x[-1], y[0], y[-1]), cmap="RdBu_r", vmin=-v, vmax=v)
    ax.contour(x, y, eps.T, levels=[2.5], colors="k", linewidths=0.5)
    ax.set(xlabel="x (µm)", ylabel="y (µm)")
 
 
#---demultiplekser (Ceviche)---
class Demultiplekser:
    """1,5 x 1,5 µm disainiala, mis suunab lainepikkuse lam1 ülemisse ja lam2 alumisse väljundisse."""
 
    h, pml, Nx, Ny = 0.01, 30, 270, 250
    laius, y_valja, pool = 0.11, 0.45, 0.75  # lainejuhi laius, väljundite ±y, disainiala poolkülg
 
    def __init__(self, lam1, lam2):
        self.lam1, self.lam2, self._moodid = lam1, lam2, {}
        self.x = (np.arange(self.Nx) - self.Nx // 2) * self.h
        self.y = (np.arange(self.Ny) - self.Ny // 2) * self.h
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        juht = lambda y0: np.abs(Y - y0) < self.laius / 2
        self.ala = (np.abs(X) < self.pool) & (np.abs(Y) < self.pool)
        self.taust = 1.0 + (N_TUUM**2 - 1) * ((X < 0) & juht(0) | (X > 0) & (juht(self.y_valja) | juht(-self.y_valja)))
        self.sirge = 1.0 + (N_TUUM**2 - 1) * juht(0)
        self.i_sisse, self.i_valja = np.argmin(np.abs(self.x + 0.95)), np.argmin(np.abs(self.x - 0.95))
        silu = lambda N: np.exp(-((np.arange(N)[:, None] - np.arange(N)) / 3.0)**2)
        self.Gx, self.Gy = (G / G.sum(1, keepdims=True) for G in (silu(self.Nx), silu(self.Ny)))
 
    def mood(self, lam, y0):
        """Lainejuhi põhimood: operaatori d²/dy² + ω²ε suurima omaväärtusega omavektor."""
        if (lam, y0) not in self._moodid:
            D2 = (np.diag(np.full(self.Ny, -2.0)) + np.diag(np.ones(self.Ny - 1), 1) + np.diag(np.ones(self.Ny - 1), -1)) / self.h**2
            eps = 1 + (N_TUUM**2 - 1) * (np.abs(self.y - y0) < self.laius / 2)
            v = np.linalg.eigh(D2 + np.diag((2 * np.pi / lam)**2 * eps))[1][:, -1]
            self._moodid[lam, y0] = v * np.sign(v.sum())
        return self._moodid[lam, y0]
 
    def vali(self, eps, lam):
        allikas = np.zeros((self.Nx, self.Ny), complex)
        allikas[self.i_sisse] = self.mood(lam, 0)
        w_si = 2 * np.pi * 299792458.0 / (lam * 1e-6)
        return fdfd_ez(w_si, self.h * 1e-6, eps, [self.pml, self.pml]).solve(allikas)[2]
 
    def _moot(self, E, lam, y0):
        return npa.sum(E[self.i_valja] * self.mood(lam, y0))
 
    def labivus(self, eps, lam):
        """|H|² ülemises ja alumises väljundis (sirge lainejuhi suhtes)."""
        if ("viide", lam) not in self._moodid:
            self._moodid["viide", lam] = self._moot(self.vali(self.sirge, lam), lam, 0)
        E = self.vali(eps, lam)
        return [npa.abs(self._moot(E, lam, y0) / self._moodid["viide", lam])**2 for y0 in (self.y_valja, -self.y_valja)]
 
    def struktuur(self, p, teravus):
        """Parameetrid p (0..1) -> silumine -> sujuv lävi -> ε."""
        r = npa.dot(npa.dot(self.Gx, p.reshape(self.Nx, self.Ny) * self.ala), self.Gy.T)
        r = 0.5 + npa.tanh(teravus * (r - 0.5)) / (2 * np.tanh(teravus / 2))
        return self.taust * (1 - self.ala) + self.ala * (1 + (N_TUUM**2 - 1) * r)
 
    def siht(self, p, teravus):
        """Õigete väljundite võimsus miinus valede oma (maksimaalselt 2)."""
        eps = self.struktuur(p, teravus)
        (a, b), (c, d) = self.labivus(eps, self.lam1), self.labivus(eps, self.lam2)
        return a + d - b - c
 
    def optimeeri(self, samme=120):
        """Gradienttõus (Adam), gradient adjungeeritud meetodiga. Tagastab ε (ainult õhk ja tuum)."""
        p = np.clip(0.5 + 0.02 * np.random.default_rng(0).standard_normal(self.Nx * self.Ny), 0, 1)
        gradient, m, v = jacobian(self.siht, mode="reverse"), 0, 0
        for n in range(1, samme + 1):
            teravus = 4.0 * 2**(4 * (n - 1) // samme)
            g = gradient(p, teravus).ravel()
            m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g**2
            p = np.clip(p + 0.03 * (m / (1 - 0.9**n)) / (np.sqrt(v / (1 - 0.999**n)) + 1e-12), 0, 1)
        return np.where(self.struktuur(p, teravus) > (1 + N_TUUM**2) / 2, N_TUUM**2, 1.0)