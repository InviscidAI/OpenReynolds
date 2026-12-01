"""buoyantPimpleFoam marched to steady state, with air as a perfect gas at constant reference pressure (no sound waves), Sutherland viscosity (Eucken conductivity, Pr 0.69)."""
from hk import fk

def thermo():
    fk.write("constant/thermophysicalProperties", """thermoType { type heRhoThermo; mixture pureMixture; transport sutherland; thermo hConst; equationOfState incompressiblePerfectGas; specie specie; energy sensibleEnthalpy; }
mixture { specie { molWeight 28.96; } equationOfState { pRef 1e5; } thermodynamics { Cp 1006; Hf 0; } transport { As 1.4584e-6; Ts 110.4; } }
""")

def gravity(v="(0 -9.81 0)", href=0.0):
    """href at the height where warm air leaves: p_rgh is p there, so a uniform ambient p_rgh is right for warm outflow too."""
    fk.write("constant/hRef", f"dimensions [0 1 0 0 0 0 0]; value {href};\n", "uniformDimensionedScalarField")
    fk.write("constant/g", f"dimensions [0 1 -2 0 0 0 0]; value {v};\n", "uniformDimensionedVectorField")

def numerics(maxCo=3.0, upwind="linearUpwind grad(U)", outer=2):
    fk.write("system/fvSchemes", f"""ddtSchemes {{ default Euler; }} gradSchemes {{ default Gauss linear; }}
divSchemes {{ default none; div(phi,U) Gauss {upwind}; div(phi,h) Gauss limitedLinear 1; div(phi,K) Gauss limitedLinear 1;
 div(phi,k) Gauss limitedLinear 1; div(phi,omega) Gauss limitedLinear 1; div(phi,epsilon) Gauss limitedLinear 1;
 div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear; }}
laplacianSchemes {{ default Gauss linear corrected; }} interpolationSchemes {{ default linear; }} snGradSchemes {{ default corrected; }} wallDist {{ method meshWave; }}
""")
    fk.write("system/fvSolution", f"""solvers {{ "rho.*" {{ solver diagonal; }} p_rgh {{ solver PCG; preconditioner {{ preconditioner GAMG; smoother DICGaussSeidel; nVcycles 1; tolerance 1e-9; relTol 0.1; }} tolerance 1e-7; relTol 0.02; }}
 p_rghFinal {{ $p_rgh; tolerance 1e-7; relTol 0.002; }}
 "(U|h|k|omega|epsilon).*" {{ solver PBiCGStab; preconditioner DILU; tolerance 1e-9; relTol 0; }} }}
PIMPLE {{ momentumPredictor yes; nOuterCorrectors {outer}; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 1e5; }}
relaxationFactors {{ equations {{ ".*" 1; }} }}
""")

def control(end, dt0=1e-3, maxCo=3.0, maxDt=1.0, functions=""):
    fk.control("buoyantPimpleFoam", end, dt0, write_every=end / 4, write_control="adjustableRunTime",
               extra=f"adjustTimeStep yes; maxCo {maxCo}; maxDeltaT {maxDt};", functions=functions)

def solve():
    fk.sh("buoyantPimpleFoam", "log.buoyantPimpleFoam")
