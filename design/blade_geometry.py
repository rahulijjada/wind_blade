"""
Blade geometry: parameters -> airfoil sections -> 3D surface mesh.

COORDINATES (used everywhere)
  Z : along the blade (radial direction, hub -> tip)
  X : direction the blade moves (rotation direction)
  Y : wind direction (downwind)
Twist is measured from the rotor plane (X-Z plane), as in BEM theory.
The blade is twisted about the 25 % chord point (the "pitch axis").

AIRFOIL: NACA 4-digit family (Abbott & von Doenhoff, 1959), digits MPTT:
  m = max camber (fraction of chord), p = its position, t = max thickness.
"""
from dataclasses import dataclass, asdict, field
import numpy as np

# Order of the numbers in an optimisation "chromosome"
GENE_NAMES = [
    "chord_root", "chord_max", "chord_max_pos", "chord_tip",
    "twist_root", "twist_tip", "twist_exp",
    "camber", "camber_pos", "thick_root", "thick_tip", "pitch",
]


@dataclass
class BladeParams:
    """All numbers that define one blade. Lengths in metres, angles in degrees."""
    name: str = "Baseline"
    rotor_radius: float = 40.0
    hub_radius: float = 2.0
    chord_root: float = 2.4       # chord at the hub
    chord_max: float = 4.0        # widest chord
    chord_max_pos: float = 0.18   # where widest chord is (0 = root, 1 = tip)
    chord_tip: float = 0.8
    twist_root: float = 25.0      # deg at root
    twist_tip: float = 0.0        # deg at tip
    twist_exp: float = 2.8        # how fast twist falls off along the span
    camber: float = 0.02          # NACA "M"  (fraction of chord)
    camber_pos: float = 0.4       # NACA "P"  (fraction of chord)
    thick_root: float = 0.36      # thickness / chord at root
    thick_tip: float = 0.15       # thickness / chord at tip
    pitch: float = 0.0            # extra rotation of whole blade (deg)

    @property
    def blade_length(self):
        return self.rotor_radius - self.hub_radius

    def to_vector(self):
        return np.array([getattr(self, g) for g in GENE_NAMES], dtype=float)

    @classmethod
    def from_vector(cls, vec, rotor_radius, hub_radius, name="Design"):
        kw = {g: float(v) for g, v in zip(GENE_NAMES, vec)}
        return cls(name=name, rotor_radius=rotor_radius, hub_radius=hub_radius, **kw)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- airfoil
def naca4_contour(m, p, t, n=40):
    """
    Closed NACA 4-digit contour, normalised to chord = 1, leading edge at x=0.
    Returns an (M, 2) array ordered: trailing edge -> upper surface -> leading
    edge -> lower surface (the closing point is not repeated).
    """
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))             # cosine spacing: dense at the edges
    # thickness distribution (-0.1036 makes the trailing edge close exactly)
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                    + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    if m > 1e-9 and p > 1e-9:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2),
                      m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
        dyc = np.where(x < p, 2 * m / p ** 2 * (p - x),
                       2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc = np.zeros_like(x)
        dyc = np.zeros_like(x)
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    upper = np.column_stack([xu, yu])[::-1]          # TE -> LE
    lower = np.column_stack([xl, yl])[1:-1]          # LE+1 -> TE-1
    return np.vstack([upper, lower])


# ------------------------------------------------------ span distributions
def chord_distribution(p: BladeParams, x):
    """Chord (m) at span fraction x in [0,1]: root -> max -> tip (piecewise linear)."""
    xm = np.clip(p.chord_max_pos, 0.02, 0.9)
    return np.interp(x, [0.0, xm, 1.0], [p.chord_root, p.chord_max, p.chord_tip])


def twist_distribution(p: BladeParams, x):
    """Twist (deg) at span fraction x: large at root, small at tip."""
    return p.twist_tip + (p.twist_root - p.twist_tip) * (1.0 - np.asarray(x)) ** p.twist_exp


def thickness_distribution(p: BladeParams, x):
    """Thickness/chord at span fraction x: thick root (strength), thin tip (efficiency)."""
    return p.thick_tip + (p.thick_root - p.thick_tip) * (1.0 - np.asarray(x)) ** 2


def distributions(p: BladeParams, n=30):
    """Mid-point stations used by the aerodynamic solver."""
    edges = np.linspace(p.hub_radius, p.rotor_radius, n + 1)
    r = 0.5 * (edges[1:] + edges[:-1])
    dr = np.diff(edges)
    x = (r - p.hub_radius) / p.blade_length
    return dict(r=r, dr=dr, x=x, chord=chord_distribution(p, x),
                twist=twist_distribution(p, x) + p.pitch,
                thickness=thickness_distribution(p, x))


# ----------------------------------------------------------------- 3D mesh
def blade_mesh(p: BladeParams, n_span=40, n_chord=30):
    """
    Build a closed triangle mesh of the blade.
    Returns (vertices[N,3], faces[F,3]).  Faces are oriented outward.
    """
    xs = np.linspace(0.0, 1.0, n_span)
    rs = p.hub_radius + xs * p.blade_length
    chords = chord_distribution(p, xs)
    twists = np.radians(twist_distribution(p, xs) + p.pitch)
    ths = thickness_distribution(p, xs)

    rings = []
    for r, c, tw, t in zip(rs, chords, twists, ths):
        cont = naca4_contour(p.camber, p.camber_pos, t, n_chord)
        u = (cont[:, 0] - 0.25) * c          # along chord, about 25 % chord axis
        v = cont[:, 1] * c                   # across chord
        X = -u * np.cos(tw) + v * np.sin(tw)
        Y = u * np.sin(tw) + v * np.cos(tw)
        rings.append(np.column_stack([X, Y, np.full_like(X, r)]))
    rings = np.array(rings)                  # (n_span, M, 3)
    M = rings.shape[1]
    verts = rings.reshape(-1, 3)

    faces = []
    for i in range(n_span - 1):
        for j in range(M):
            j2 = (j + 1) % M
            a, b = i * M + j, i * M + j2
            c, d = (i + 1) * M + j, (i + 1) * M + j2
            faces += [[a, b, c], [b, d, c]]
    # end caps (fan triangles around the ring centre)
    root_c = len(verts); tip_c = root_c + 1
    verts = np.vstack([verts, rings[0].mean(axis=0), rings[-1].mean(axis=0)])
    for j in range(M):
        j2 = (j + 1) % M
        faces.append([root_c, j2, j])
        k = (n_span - 1) * M
        faces.append([tip_c, k + j, k + j2])
    faces = np.array(faces, dtype=int)

    if mesh_volume(verts, faces) < 0:        # make normals point outward
        faces = faces[:, ::-1]
    return verts, faces


def mesh_volume(verts, faces):
    """Signed volume of a closed mesh (m^3); positive if normals point outward."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)
