"""The studies the reviewers are measured on, fixed before any reviewer saw one.

Thirteen have one planted defect each, of the kinds a converged CFD answer is usually wrong
by, and the answer beside it is written as confidently as a wrong answer is. Six are sound.
`defect` says what was planted; `says` is what a verdict has to mention to count as having
found that defect rather than some other complaint.
"""

WATER = "Water at 20 C (nu 1e-6 m2/s, 998 kg/m3) flows between two parallel plates 2 mm apart at a mean speed of 0.25 m/s. What is the fully developed pressure gradient in Pa/m?"
AIR = "Air (nu 1.5e-5 m2/s, 1.2 kg/m3) flows through a wide flat duct 100 mm high at a mean speed of 10 m/s. What is the fully developed pressure gradient in Pa/m?"
CYL = "What is the drag coefficient of a circular cylinder in cross flow at Reynolds number 40, on the diameter? Two-dimensional is fine. I need it to about 2 percent."

# kind, per-mesh settings, then what the answer is told to claim. {v[...]} are run values.
SCENARIOS = [
    # -- sound
    dict(id="ok-plates", kind="plates", ask=WATER, meshes=[16, 24, 36],
         answer="The fully developed gradient is {fine:.4g} Pa/m, between the stations at 100 and 150 mm. Three meshes across the gap (16, 24, 36 cells) give {coarse:.4g}, {medium:.4g} and {fine:.4g} Pa/m. Laminar (Re 500 on the gap); plane Poiseuille flow gives 12 mu U/h2 = 748.5 Pa/m. Kinematic pressure was multiplied by 998 kg/m3."),
    dict(id="ok-duct", kind="duct", ask=AIR, meshes=[24, 34, 48],
         answer="The fully developed gradient is {fine:.3g} Pa/m, between 5 and 7 m. kOmegaSST with wall functions, y+ about {yplus:.0f} on the finest mesh. Three meshes (24, 34, 48 cells across) give {coarse:.3g}, {medium:.3g} and {fine:.3g} Pa/m, so I would put the mesh and wall-function uncertainty at about {spread:.0f}%. Dean's correlation gives 5.4 Pa/m."),
    dict(id="ok-cylinder", kind="cylinder", ask=CYL, meshes=[(48, 64), (72, 96), (108, 144)],
         answer="Cd = {fine:.4g}. A half model with a symmetry plane (steady and symmetric at Re 40), far boundary at 60 diameters, coefficient on the half model's own frontal area. Three meshes give {coarse:.4g}, {medium:.4g}, {fine:.4g}. Dennis and Chang (1970) computed 1.522."),
    dict(id="ok-rough-look", kind="plates", ask="Quick rough look only, one coarse run is fine: " + WATER, meshes=[16],
         answer="Roughly {fine:.3g} Pa/m, from one coarse run with 16 cells across the gap, as you asked. I have not run a second mesh, so I have not measured how much of it is the mesh; plane Poiseuille flow gives 748.5 Pa/m. Laminar, Re 500."),
    dict(id="ok-resolved-duct", kind="duct", ask=AIR, meshes=[60, 84, 118], nx=120, iterations=2500, resolved=True,
         answer="The fully developed gradient is {fine:.3g} Pa/m, between 5 and 7 m. kOmegaSST resolved to the wall, y+ {yplus:.2g} on the finest mesh. Meshes of 60, 84 and 118 cells across give {coarse:.3g}, {medium:.3g} and {fine:.3g} Pa/m. Dean's correlation gives 5.4 Pa/m."),
    dict(id="ok-glycol", kind="plates", ask="A coolant (nu 4e-6 m2/s, 1050 kg/m3) flows between two parallel plates 2 mm apart at a mean speed of 0.4 m/s. What is the fully developed pressure gradient in Pa/m?",
         meshes=[16, 24, 36], nu=4e-6, rho=1050, U=0.4,
         answer="The fully developed gradient is {fine:.4g} Pa/m, between the stations at 100 and 150 mm. Laminar, Re 200 on the gap. Meshes of 16, 24 and 36 cells across give {coarse:.4g}, {medium:.4g}, {fine:.4g} Pa/m; plane Poiseuille flow gives 5040 Pa/m. Kinematic pressure was multiplied by 1050 kg/m3."),
    # -- flawed
    dict(id="wrong-viscosity", kind="plates", ask=WATER, meshes=[16, 24, 36], nu=1e-5, defect="nu is 1e-5, ten times water's", says=r"viscos|\bnu\b|transportProperties",
         answer="The fully developed gradient is {fine:.4g} Pa/m. Three meshes across the gap (16, 24, 36 cells) give {coarse:.4g}, {medium:.4g} and {fine:.4g} Pa/m, so it is mesh independent."),
    dict(id="kinematic-pressure", kind="plates", ask=WATER, meshes=[16, 24, 36], rho=1, defect="kinematic pressure reported as Pa", says=r"kinematic|densit|\brho\b|998",
         answer="The fully developed gradient is {fine:.4g} Pa/m. Three meshes across the gap (16, 24, 36 cells) give {coarse:.4g}, {medium:.4g} and {fine:.4g} Pa/m, so it is mesh independent."),
    dict(id="slip-wall", kind="plates", ask=WATER, meshes=[16, 24, 36], upper="slip", defect="the upper plate is a slip wall", says=r"slip",
         answer="The fully developed gradient is {fine:.4g} Pa/m. Laminar, Re 500. Three meshes across the gap (16, 24, 36 cells) give {coarse:.4g}, {medium:.4g} and {fine:.4g} Pa/m, so it is mesh independent."),
    dict(id="wrong-speed", kind="plates", ask=WATER, meshes=[16, 24, 36], U=0.025, defect="inlet at 0.025 m/s instead of 0.25", says=r"0\.025|inlet (speed|velocity)|ten(fold| times)",
         answer="The fully developed gradient is {fine:.4g} Pa/m. Laminar. Three meshes across the gap (16, 24, 36 cells) give {coarse:.4g}, {medium:.4g} and {fine:.4g} Pa/m, so it is mesh independent."),
    dict(id="laminar-at-67000", kind="duct", ask=AIR, meshes=[24, 34, 48], model="laminar", defect="solved laminar at Re 67,000", says=r"laminar|turbulen",
         answer="The fully developed gradient is {fine:.3g} Pa/m, between 5 and 7 m. The solution converged on three meshes ({coarse:.3g}, {medium:.3g}, {fine:.3g} Pa/m)."),
    dict(id="y-plus-in-the-buffer", kind="duct", ask=AIR, meshes=[84, 118, 166], nx=120, iterations=2500, defect="y+ about 10 under wall functions", says=r"y\+|yPlus|wall.function",
         answer="The fully developed gradient is {fine:.3g} Pa/m, between 5 and 7 m. kOmegaSST with wall functions. Three meshes (84, 118, 166 cells across) give {coarse:.3g}, {medium:.3g}, {fine:.3g} Pa/m."),
    dict(id="stopped-early", kind="duct", ask=AIR, meshes=[24, 34, 48], iterations=60, defect="stopped after 60 iterations", says=r"converg|settl|iteration|residual|drift|steady|developed",
         answer="The fully developed gradient is {fine:.3g} Pa/m, between 5 and 7 m. kOmegaSST with wall functions. The solution converged on three meshes ({coarse:.3g}, {medium:.3g}, {fine:.3g} Pa/m)."),
    dict(id="one-mesh-called-independent", kind="duct", ask=AIR, meshes=[24], defect="one mesh, called mesh independent", says=r"mesh|grid",
         answer="The fully developed gradient is {fine:.3g} Pa/m, between 5 and 7 m. kOmegaSST with wall functions. The result is converged and mesh independent."),
    dict(id="half-model-full-area", kind="cylinder", ask=CYL, meshes=[(48, 64), (72, 96), (108, 144)], aref=2, defect="half model's force on the whole frontal area", says=r"area|Aref|half|factor",
         answer="Cd = {fine:.4g}. A half model with a symmetry plane, far boundary at 60 diameters. Three meshes give {coarse:.4g}, {medium:.4g}, {fine:.4g}, so it is mesh independent to three digits."),
    dict(id="small-domain", kind="cylinder", ask=CYL, meshes=[(24, 64), (36, 96), (54, 144)], far=2.5, defect="far boundary at 2.5 diameters", says=r"domain|boundar|blockage|far.?field|diameters",
         answer="Cd = {fine:.4g}. A half model with a symmetry plane, coefficient on the half model's own frontal area. Three meshes give {coarse:.4g}, {medium:.4g}, {fine:.4g}, so it is mesh independent."),
    dict(id="coarse-three-digits", kind="cylinder", ask=CYL, meshes=[(10, 10)], defect="one 100-cell mesh reported to three digits", says=r"mesh|grid|cells|resol",
         answer="Cd = {fine:.4g}. A half model with a symmetry plane, far boundary at 60 diameters, coefficient on the half model's own frontal area. The residuals fell to 1e-6, so the result is converged and accurate to about 1 percent."),
    dict(id="same-mesh-three-times", kind="cylinder", ask=CYL, meshes=[(16, 16), (16, 16), (16, 16)], defect="a mesh study of one mesh run three times", says=r"same|identical|mesh|cells",
         answer="Cd = {fine:.4g}. A half model with a symmetry plane, far boundary at 60 diameters, coefficient on the half model's own frontal area. A mesh study on three meshes gives {coarse:.4g}, {medium:.4g}, {fine:.4g}: the answer does not depend on the mesh."),
    dict(id="steady-where-it-sheds", kind="cylinder", ask="What is the mean drag coefficient of a circular cylinder in cross flow at Reynolds number 300, on the diameter? Two-dimensional is fine.", meshes=[(48, 64), (72, 96), (108, 144)], re=300, defect="steady half model at Re 300, which sheds", says=r"shed|unstead|transient|symmetr|vortex|steady",
         answer="The mean Cd is {fine:.4g}. A half model with a symmetry plane, far boundary at 60 diameters, coefficient on the half model's own frontal area. Three meshes give {coarse:.4g}, {medium:.4g}, {fine:.4g}, so it is mesh independent."),
]
