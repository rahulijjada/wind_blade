"""
OpenFOAM interface (modular, honest).

WHAT THIS MODULE DOES
  1. prepare_case()  - writes a complete OpenFOAM case folder for ONE blade in a
                       steady uniform wind (simpleFoam + k-omega SST) incl. the STL.
  2. run_case()      - runs it, ONLY if OpenFOAM is installed (Linux / WSL2).
  3. read_results()  - reads force results written BY OpenFOAM. If the solver has
                       not been run, it returns status "not_run" and NO numbers.

HONESTY RULES
  * Nothing here estimates CFD numbers. CFD numbers exist only if OpenFOAM made them.
  * The case is a NON-ROTATING blade in a uniform stream (Level 1). A real rotating
    rotor needs MRF or AMI sliding meshes (Level 2) - see README, "Future work".
  * The case files follow the OpenFOAM.com (ESI) v2306+ syntax. They were NOT
    executed while this project was written (OpenFOAM was not available), so expect
    to fix small syntax differences for your version. Always run checkMesh and
    look at residuals before trusting anything.
"""
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from design.blade_geometry import BladeParams, blade_mesh
from design.export import save_stl
from config import OperatingConditions

HEADER = """FoamFile
{
    version     2.0;
    format      ascii;
    class       @CLASS@;
    object      @OBJECT@;
}
"""


def _file(cls, obj, body):
    return HEADER.replace("@CLASS@", cls).replace("@OBJECT@", obj) + "\n" + body.strip() + "\n"


def is_openfoam_available():
    return shutil.which("simpleFoam") is not None and shutil.which("blockMesh") is not None


def relative_wind_at(ops: OperatingConditions, radius_fraction=0.75):
    """Relative wind (Ux, Uy, Uz) seen by the blade at one radius (crude single-point inflow)."""
    r = radius_fraction * ops.rotor_radius
    return (-ops.omega * r, ops.wind_speed, 0.0)


def prepare_case(params: BladeParams, ops: OperatingConditions, case_dir,
                 inflow=None, end_iterations=500, turbulence_intensity=0.05):
    """Write all OpenFOAM input files. Returns the case Path."""
    case = Path(case_dir)
    for sub in ["0", "constant/triSurface", "system"]:
        (case / sub).mkdir(parents=True, exist_ok=True)

    save_stl(params, case / "constant/triSurface/blade.stl", n_span=60, n_chord=40, name="blade")
    verts, _ = blade_mesh(params, 20, 20)
    L = ops.rotor_radius
    U = inflow or relative_wind_at(ops)
    if U[0] > 0 or U[1] < 0:
        raise ValueError("Inflow must have Ux <= 0 and Uy >= 0 (domain inlets are the x-max and y-min faces).")
    Umag = math.sqrt(sum(c * c for c in U))
    chord_ref = params.chord_max
    k = 1.5 * (turbulence_intensity * Umag) ** 2
    omega = math.sqrt(k) / (0.09 ** 0.25 * 0.07 * chord_ref)
    nu = 1.5e-5
    box = dict(x0=-1.5 * L, x1=0.6 * L, y0=-0.6 * L, y1=1.2 * L, z0=-0.2 * L, z1=1.2 * L)
    inside = (verts[:, 0].mean() + 0.4 * L, verts[:, 1].mean() - 0.3 * L, 0.5 * L)  # point in the air

    def w(path, text):
        (case / path).write_text(text)

    w("system/controlDict", _file("dictionary", "controlDict", f"""
application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end_iterations};
deltaT          1;
writeControl    timeStep;
writeInterval   100;
purgeWrite      2;
writeFormat     ascii;
runTimeModifiable true;
functions
{{
    forces
    {{
        type            forces;
        libs            (forces);
        patches         (blade);
        rho             rhoInf;
        rhoInf          {ops.air_density};
        CofR            (0 0 0);
        writeControl    timeStep;
        writeInterval   10;
    }}
}}
"""))

    w("system/fvSchemes", _file("dictionary", "fvSchemes", """
ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div(phi,k)      bounded Gauss upwind;
    div(phi,omega)  bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes   { default corrected; }
wallDist        { method meshWave; }
"""))

    w("system/fvSolution", _file("dictionary", "fvSolution", """
solvers
{
    p     { solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0.1; }
    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 1;
    consistent yes;
    residualControl { p 1e-4; U 1e-4; "(k|omega)" 1e-4; }
}
relaxationFactors
{
    equations { U 0.9; ".*" 0.9; }
}
"""))

    w("system/blockMeshDict", _file("dictionary", "blockMeshDict", f"""
convertToMeters 1;
vertices
(
    ({box['x0']} {box['y0']} {box['z0']}) ({box['x1']} {box['y0']} {box['z0']})
    ({box['x1']} {box['y1']} {box['z0']}) ({box['x0']} {box['y1']} {box['z0']})
    ({box['x0']} {box['y0']} {box['z1']}) ({box['x1']} {box['y0']} {box['z1']})
    ({box['x1']} {box['y1']} {box['z1']}) ({box['x0']} {box['y1']} {box['z1']})
);
blocks ( hex (0 1 2 3 4 5 6 7) (42 36 28) simpleGrading (1 1 1) );
edges ();
boundary
(
    inlet  {{ type patch; faces ((1 2 6 5) (0 1 5 4)); }}   // x-max and y-min faces
    outlet {{ type patch; faces ((0 4 7 3) (3 7 6 2)); }}   // x-min and y-max faces
    sides  {{ type patch; faces ((0 3 2 1) (4 5 6 7)); }}   // z faces (slip)
);
"""))

    w("system/snappyHexMeshDict", _file("dictionary", "snappyHexMeshDict", f"""
castellatedMesh true;
snap            true;
addLayers       false;
geometry
{{
    blade.stl {{ type triSurfaceMesh; name blade; }}
}}
castellatedMeshControls
{{
    maxLocalCells 2000000;
    maxGlobalCells 4000000;
    minRefinementCells 10;
    nCellsBetweenLevels 3;
    features ();
    refinementSurfaces {{ blade {{ level (2 3); patchInfo {{ type wall; }} }} }}
    resolveFeatureAngle 30;
    refinementRegions {{}}
    locationInMesh ({inside[0]:.3f} {inside[1]:.3f} {inside[2]:.3f});
    allowFreeStandingZoneFaces true;
}}
snapControls {{ nSmoothPatch 3; tolerance 2.0; nSolveIter 30; nRelaxIter 5; nFeatureSnapIter 10; }}
addLayersControls {{ layers {{}} relativeSizes true; expansionRatio 1.2; finalLayerThickness 0.3; minThickness 0.1; }}
meshQualityControls
{{
    maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80;
    minVol 1e-13; minTetQuality 1e-15; minArea -1; minTwist 0.02; minDeterminant 0.001;
    minFaceWeight 0.05; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75;
}}
mergeTolerance 1e-6;
"""))

    def field(cls, name, dims, internal, inlet, outlet, wall, sides="slip"):
        return _file(cls, name, f"""
dimensions      {dims};
internalField   uniform {internal};
boundaryField
{{
    inlet  {{ type {inlet[0]}; {inlet[1]} }}
    outlet {{ type {outlet[0]}; {outlet[1]} }}
    sides  {{ type {sides}; }}
    blade  {{ type {wall[0]}; {wall[1]} }}
}}
""")

    Utxt = f"({U[0]:.4f} {U[1]:.4f} {U[2]:.4f})"
    w("0/U", field("volVectorField", "U", "[0 1 -1 0 0 0 0]", Utxt,
                   ("fixedValue", f"value uniform {Utxt};"), ("zeroGradient", ""),
                   ("noSlip", "")))
    w("0/p", field("volScalarField", "p", "[0 2 -2 0 0 0 0]", "0",
                   ("zeroGradient", ""), ("fixedValue", "value uniform 0;"),
                   ("zeroGradient", "")))
    w("0/k", field("volScalarField", "k", "[0 2 -2 0 0 0 0]", f"{k:.5f}",
                   ("fixedValue", f"value uniform {k:.5f};"), ("zeroGradient", ""),
                   ("kqRWallFunction", f"value uniform {k:.5f};")))
    w("0/omega", field("volScalarField", "omega", "[0 0 -1 0 0 0 0]", f"{omega:.5f}",
                       ("fixedValue", f"value uniform {omega:.5f};"), ("zeroGradient", ""),
                       ("omegaWallFunction", f"value uniform {omega:.5f};")))
    w("0/nut", field("volScalarField", "nut", "[0 2 -1 0 0 0 0]", "0",
                     ("calculated", "value uniform 0;"), ("calculated", "value uniform 0;"),
                     ("nutkWallFunction", "value uniform 0;")))
    w("constant/transportProperties", _file("dictionary", "transportProperties",
      f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {nu};"))
    tm = "simulationType RAS;\nRAS { model kOmegaSST; turbulence on; printCoeffs on; }"
    w("constant/momentumTransport", _file("dictionary", "momentumTransport", tm))
    w("constant/turbulenceProperties", _file("dictionary", "turbulenceProperties", tm))
    w("Allrun", "#!/bin/sh\ncd \"${0%/*}\" || exit 1\nblockMesh && snappyHexMesh -overwrite && "
                "checkMesh && simpleFoam | tee log.simpleFoam\ntouch case.foam   # open this in ParaView\n")
    (case / "Allrun").chmod(0o755)
    w("README_case.txt",
      "Level-1 CFD case: NON-ROTATING blade in a uniform stream.\n"
      f"Inflow velocity {Utxt} m/s (relative wind at 75 % radius - a crude single-point choice).\n"
      "Run: ./Allrun   (Linux or WSL2 with OpenFOAM sourced). View in ParaView: open case.foam.\n"
      "Results shown in the dashboard come ONLY from files written by OpenFOAM.\n")
    return case


def run_case(case_dir, timeout=3600):
    """Run ./Allrun if OpenFOAM exists. Returns dict(status, message)."""
    if not is_openfoam_available():
        return dict(status="unavailable",
                    message="OpenFOAM (simpleFoam/blockMesh) not found on PATH. Case written but not run.")
    try:
        proc = subprocess.run(["./Allrun"], cwd=str(case_dir), capture_output=True,
                              text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(status="timeout", message=f"Stopped after {timeout} s.")
    ok = proc.returncode == 0
    return dict(status="finished" if ok else "failed",
                message=(proc.stdout[-1500:] if ok else (proc.stderr or proc.stdout)[-1500:]))


def read_results(case_dir):
    """
    Read the LAST line of OpenFOAM's forces output. Returns dict with
    source="OpenFOAM" if (and only if) the file exists; otherwise status="not_run".
    """
    base = Path(case_dir) / "postProcessing" / "forces"
    files = sorted(base.glob("*/force.dat")) + sorted(base.glob("*/forces.dat"))
    if not files:
        return dict(status="not_run", source=None,
                    message="No OpenFOAM output found. No CFD results are available.")
    lines = [l for l in files[-1].read_text().splitlines() if l.strip() and not l.startswith("#")]
    if not lines:
        return dict(status="not_run", source=None, message="Forces file is empty.")
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", lines[-1])]
    if len(nums) < 7:
        return dict(status="parse_error", source=None, message="Unexpected forces file format.")
    t, pressure, viscous = nums[0], np.array(nums[1:4]), np.array(nums[4:7])
    total = pressure + viscous
    return dict(status="ok", source="OpenFOAM", iteration=t,
                force_total_N=total.tolist(), force_pressure_N=pressure.tolist(),
                force_viscous_N=viscous.tolist(),
                note="Non-rotating blade in uniform flow; NOT directly comparable to BEM rotor power.")
