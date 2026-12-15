# Tutorial cases

**The index of every case this repository can run whose answer comes from somewhere other
than a solver**, sorted by what it costs to run one. Each row carries the command, the
reference, **the length and velocity scales that reference is normalised on**, and the
agreement a run really measured. Rows with no verdict say so in words.

Three of these cases are written out in full further down this page, because their
prompts live in this directory and because one of them is a worked failure worth more than
any agreement in the table. They are not the cheapest cases here -- tier 1 is, and tier 1
is where to start. Every other row points at the directory that carries its own account:
one account per case, because a case summarised twice is two chances for the two
summaries to drift apart, and the thing that drifts is always the reference value.

**Why the normalisation basis is in every row rather than in a footnote.** Of the
reference values this repository quotes, re-checking them against their sources changed
two, and **both errors flattered the result**, which is why neither had been noticed. One
was a factor of two: Gartling's reattachment length of 6.1 is in channel heights and had
been read here as step heights, and the wrong reading reached a customer-facing page. The
other was a misattribution: de Vahl Davis's 4.519 is his cavity average, not his hot-wall
value, which is 4.509. Neither was a solver problem and neither was arithmetic. Both were
a number read without its scale. [`../README.md`](../README.md) carries the full account
and the five ways a validated case misses, in the order they are usually blamed.

## Tier 1: numpy only, nothing installed, no account

`pip install openreynolds` and these run on a laptop. No OpenFOAM, no workspace, no
model, nothing billed. They are the first things to run if the question is "does any of
this work", because the answers are exact and the whole chain is in this repository.

| case | run it | the answer, and what it is normalised on | what a run measured |
|---|---|---|---|
| plane Poiseuille in a lattice Boltzmann channel, [`../lbm/`](../lbm/) | `python benchmarks/lbm/grade.py poiseuille` | `u(y) = G/(2 mu) y (H - y)`, **exact, closed form, no paper needed**. Lattice units throughout: `dx = dt = 1`, `c_s^2 = 1/3`, `mu = rho nu` with `nu` in lattice units, and the force scaled so `u_max` is 0.05 so the scheme's `O(Ma^2)` error stays small | max error **5.17e-11** of `u_max` at nu 0.02, **1.22e-11** at 0.1, **3.30e-12** at 0.4. The same code with one relaxation time, four times from its single exact viscosity, is wrong by **3.66e-3** -- which is what makes the first three numbers evidence rather than a solver agreeing with itself |
| the lid-driven cavity at Re 1000, [`../lbm/`](../lbm/) | `python benchmarks/lbm/grade.py cavity --n 128` | Ghia, Ghia & Shin (1982), *J. Comput. Phys.* **48**, 387-411, Table I (`u` on the vertical centreline) and Table II (`v` on the horizontal). `Re = u_lid L / nu` on the **cavity side** `L` with the **lid speed**; the profiles are normalised on the lid speed and the side | u RMS **0.736%**, v RMS **0.749%** of the lid speed, against the same 34 numbers and the same 2% bound the Felix solver is held to. **Inside Ghia's own error**: his extrema sit 1.46% to 2.20% from Botella & Peyret's (1998) spectral benchmark |
| plane Poiseuille in a D3Q19 Warp channel, [`../live/`](../live/) | `python benchmarks/live/grade.py poiseuille --resolution 32 --device cpu` | the same exact closed form as the `../lbm/` row above, `u(y) = G/(2 mu) y (H - y)`, in three dimensions on the GPU solver. Lattice units throughout, the force scaled so `u_max` is 0.05 | max error **4.07e-4** of `u_max`, converged at residual 3.4e-7, one CPU core. Four orders looser than the `../lbm/` row because this solver is **float32** on a lattice sized for a GPU where that one is float64 numpy. **What makes the row worth having is what it caught, not the agreement**: a diagonal link leaving the domain on two axes at once got only the first axis's rule and then read out of bounds, and this case -- the only exact one in the suite -- came out 2.4% off and would not converge |
| the lid-driven cavity at Re 100 and Re 1000, [`../live/`](../live/) | `python benchmarks/live/grade.py cavity --resolution 128 --reynolds 100` | the same Ghia, Ghia & Shin (1982) Tables I and II, at **both** Reynolds numbers; the Re 100 columns are read off the scanned paper and ship as `openreynolds/toolbox/references/ghia_re100.json`. `Re = u_lid L / nu` on the **cavity side** `L` with the **lid speed**, and both profiles are normalised on the lid speed and the side, exactly as on the `../lbm/` row. Graded on his **interior** points: his first and last rows are the boundary condition, not a solution, and a lattice has no node on the wall to sample them at | Re 100 at 32 cells, one CPU core: u RMS **0.223%**, v RMS **0.265%** of the lid speed against the same 2% bound. Extrema **-0.21135, -0.24814, +0.17663** against his -0.21090, -0.24533, +0.17527. The all-17-point figure is reported beside it (u 2.60%, v 1.03%) so the choice of points is visible rather than hidden |
| hydrostatic pressure in still SPH water, [`../sph/`](../sph/) | `python benchmarks/sph/grade.py hydrostatic` | `p = rho g (h - y)`, **exact**. Normalised on `rho g h` with `h` the still-water depth, which is the scale that makes a density error visible: `dp/drho` is about `c0^2`, so a 0.1% density error is tens of per cent of `rho g h` | RMS **2.50%** of `rho g h`, worst particle **8.61%**, measured at 17.4 mm below the free surface of a 100 mm tank, where the kernel support is truncated. It read **67%** before a density diffusion term was added |
| the first sloshing mode in a tank, [`../sph/`](../sph/) | `python benchmarks/sph/grade.py sloshing` | `omega^2 = g k tanh(k h)` with `k = pi/L`: linear theory, **exact** (Lamb, *Hydrodynamics*, 6th ed., art. 228). `L` is the tank length, `h` the still depth, and the amplitude has to be small for linear theory to be the right reference at all -- 5% of the depth here | **-4.75%**, 1.1257 s against 1.1818 s. **The sign is the diagnosis**: short means the effective tank is shorter than the one asked for, which is the wall-offset error dynamic boundary particles have |
| a dam break, [`../sph/`](../sph/) | `python benchmarks/sph/grade.py dambreak` | Martin & Moyce (1952), *Phil. Trans. R. Soc. A* **244**, 312-324. **The paper could not be read** -- the publisher returns 403 and no open copy was found -- so which non-dimensionalisation it defines is unverified, and `t sqrt(2g/a)` and `t sqrt(g/a)` are both in circulation and differ by 1.414 at every point | **no verdict, deliberately.** The surge front is printed: Z = 0.975 at T = 0 rising to 3.943 at T = 3.00. What *is* graded is containment and weak compressibility holding, which are the solver's own business and need no paper |
| an aerofoil and a wing by panel method, [`../../openreynolds/toolbox/panel.py`](../../openreynolds/toolbox/panel.py) | `python openreynolds/toolbox/panel.py --naca 0012 --alpha 5` | Four statements, all exact and none of them a correlation: **d'Alembert** makes the pressure drag of a closed body in steady potential flow exactly zero; a **symmetric** section's zero-lift angle is exactly 0 and its quarter-chord moment exactly 0; a **NACA 4-digit** camber line's zero-lift angle is the closed-form thin-aerofoil integral over its own ordinates; and an **elliptically loaded** wing's induced drag is exactly `Cl^2/(pi AR)`. Chord-normalised throughout, inviscid, no Reynolds number anywhere in it | NACA 0012 at alpha 5: pressure drag **2.19e-04** against an exact 0, zero-lift angle **+0.000 deg** against an exact 0, `Cm_c/4` **-0.0065** against an exact 0. NACA 2412 at the default 160 panels: zero-lift angle **-2.118 deg** against the thin-aerofoil integral over that same camber line, **-2.0772 deg** (computed independently to seven figures, and again in `tests/test_toolbox_panel.py`), so **+2.0%** more negative -- signed the way thickness requires, since the integral has none. **And the panel count is worth the same as the thickness here**: the same section reads -2.138 at 400 panels and -2.144 at 800, so the honest statement is a couple of per cent and not the third figure. Wing, AR 8, square tip: induced drag **0.01771** against the elliptic **0.0166971**, a span efficiency of **0.9428**, which is the square tip and not an error, and mode-converged -- identical to four figures at 24, 48 and 96 Fourier modes. The **lift slope is 1.100 x 2 pi** and is reported rather than graded, because 2 pi is the zero-thickness limit and a 12% section belongs above it |
| a pure tone in a pressure history, [`../../openreynolds/toolbox/acoustics.py`](../../openreynolds/toolbox/acoustics.py) | `python openreynolds/toolbox/acoustics.py --tone` | `SPL = 20 log10(p_rms / 20 uPa)` with `p_rms = A/sqrt(2)` for a tone of amplitude `A`, **exact, closed form, no paper needed**. The 20 uPa reference is the standard one and the tool prints it on every figure it quotes, because a level without its reference is not a level. Normalised on nothing else: decibels re 20 uPa are absolute, and the record is detrended first, so a static 101325 Pa is not sound and neither is a slow drift | `--tone` writes a 1 Pa tone at 44.1 kHz for 1 s and grades itself, so the case needs no file: derived **90.9691 dB**, measured **90.9691 dB**, **-0.0000 dB**, and the whole tone lands in the **1000 Hz** third-octave band at **90.9691 dB**. `--tone 250` puts it in the band centred **251.189 Hz**, which is the exact centre `1000 * 10**(-6/10)` and not the 250 Hz label, at **-0.0001 dB**. Written to `.wav` and read back, the tone recovers at **1000.043 Hz** (**+0.004%**) after resampling to 44.1 kHz. The loudest *narrowband bin* reads **89.21 dB** at a 2.5 Hz bin width, which is **not** a disagreement: `spl_spectrum` scales the density so its integral over the bins above DC equals the record's mean square, so the overall level and the band sums agree by construction, and a Hann-windowed tone spreads across the main lobe -- one bin is not the tone's level, the band that holds it is. The tool also declines what it cannot resolve: the 13 bands at and below 10 Hz hold no bin of this record and are left out by name, with the 1.08 s the 10 Hz band would need |
| a year of wind composed into an exceedance probability, [`../../openreynolds/toolbox/wind_comfort.py`](../../openreynolds/toolbox/wind_comfort.py) | `python openreynolds/toolbox/wind_comfort.py --check` | `P = (1/total hours) * sum_sectors sum_bins hours * [K*u_bin > threshold]`, and with the amplification `K` set to 1 everywhere it collapses to the fraction of the year above the threshold, which is **arithmetic on the histogram, exact, no CFD**. Hours are in 1 m/s bins of the **10 m** speed per 30-degree sector, the sector being the direction the wind blows **FROM**; `K` is a ratio of pedestrian speed to that 10 m reference, so it is dimensionless and the threshold is in m/s at pedestrian height | a stated year, 600 h from 240 deg and 400 h from 270, 1 m/s bins, 5 m/s threshold. At **K = 1** the only bin wholly above 5 is 5-6, so 200 of 1000 hours: **0.200000000000 against an exact 0.2**. At **K = 2** the required 10 m speed is 2.5, so the 2-3 bin contributes its upper half and the answer is **0.700000000000 against an exact 0.7** -- which grades the even spreading inside a bin as well as the amplification, since a step at the bin centre gives 0.6 (**verified: that mutation leaves K = 1 passing and fails K = 2 by exactly -0.1**). A point whose `K` is **not a number** stays not a number rather than reading as the calmest place on the site. **The map itself is ungraded here**: `K` comes from one solved case per direction, and nothing on a laptop can produce one |
| a particle released into a stream, and two terminal velocities, [`../particles/`](../particles/) | `python benchmarks/particles/grade.py drag` | three exact statements and no paper: `v(t) = U (1 - exp(-t/tau_p))` under **linear (Stokes) drag** with `tau_p = rho_p d^2/(18 mu)`; the terminal velocity `w_t = tau_p g (1 - rho_f/rho_p)` in the same limit; and, where Stokes drag is no longer the answer, the root of `w = tau_p g'/phi(Re_p(w))` for the Schiller-Naumann correction, solved independently of the integrator that is being graded. `Re_p` is on the **particle diameter** and the **slip velocity**, which is the convention that decides whether Stokes applies at all | relaxation, max error **1.923905e-12** of `U` over five relaxation times. A 20 um quartz grain in air reaches **0.03207991 m/s** against the exact 0.0320799111, **2.16e-14** as a fraction, at `Re_p` **0.0428** -- where Stokes is the answer. The same grain at 200 um sits at `Re_p` **42.77** on its Stokes velocity, so Stokes is wrong there, and the corrected terminal is **0.4619268** of it, agreeing with the implicit root to **5.09e-15**. The 0.46 is the case: a drag law that did nothing would read 1.0 |
| a massless tracer's orbit in solid-body rotation, [`../particles/`](../particles/) | `python benchmarks/particles/grade.py tracer` | the orbit **closes exactly** after one period. That is a property of the field, so there is no reference to misquote and nothing to normalise but the **orbit radius** -- and what is being graded is the integrator rather than any physics: RK4 must show **order 4** | closure **5.100278e-08** of the radius at 200 steps per revolution, **3.19e-09** at 400 and **1.99e-10** at 800, an observed order of **3.999989 to 4.000002**. An exact reference with a known convergence rate is the one case where a third figure of agreement means something, because the error has to fall as the fourth power |
| the critical Stokes number for inertial capture on a cylinder, [`../particles/`](../particles/) | `python benchmarks/particles/grade.py capture` | **1/8**, and the convention is the whole case: `St = tau_p U_inf / R` on the cylinder **radius** and the **freestream** speed. Robinson, Warren, Turner & Sear (arXiv:2310.03474v2, 25 Feb 2025) III.3 states `St_c = 1/4` for its own `St = m U/(l_y xi)`, in which `U` is the stagnation-point approach speed `2 U_inf`, and notes that Langmuir & Blodgett quote **1/8** for setting `U = U_inf`: **the same result, a factor of two apart**. Taylor (1940) and Langmuir & Blodgett (1946), the primary attributions, were **not reached**; the paper that derives it was, and it is derived again from scratch in three lines in [`../particles/README.md`](../particles/README.md), so no citation here is load-bearing | **0.1262909, +1.03%** on 1/8 -- and **the sign cannot be negative**: the bisection stops at a finite approach speed, which can only over-estimate the threshold, and the error falls **3.15% -> 2.00% -> 1.37% -> 1.03%** as that speed goes 1e-08 -> 1e-14. The fate is monotone in `St` across 91 samples, with no holes, or the bisection would not be bracketing a threshold at all; and the integrator contributes **7.3e-05** across dt 0.005 and 0.002, so it is not the error here |
| the laminar flat plate, [`../../openreynolds/toolbox/blasius.py`](../../openreynolds/toolbox/blasius.py) | `python openreynolds/toolbox/blasius.py --check` | the Blasius similarity solution, **exact**: `f''' + f f''/2 = 0` with `f(0) = f'(0) = 0` and `f'(inf) = 1`, whose `f''(0)` is the published **0.3320573362151963** and is the one number here taken rather than derived. Everything else on the plate is algebra on it -- `cf_x sqrt(Re_x) = 2 f''(0)`, whole-plate `Cf sqrt(Re_L) = 4 f''(0)` -- normalised on `eta = y sqrt(U/(nu x))`, **and that normalisation is the case**: the same solution written `f''' + f f'' = 0` with `eta` on `2 nu x` gives 0.4696, exactly `sqrt(2)` away, so the two conventions are 41.4% apart and both are in print | `f''(0)` **0.3320573372** against the published value, **+3.0e-09**. The whole-plate constant comes out **1.3282293**, and `reference_area.py` types **1.328** as the friction floor no laminar drag may sit below, so that literal is **+0.0173%** off and is now checked rather than trusted -- which is why this case exists. The rival convention is recovered at **0.4695999898**, seven figures onto 0.4696, so the factor is `sqrt(2)` and not a disagreement. The textbook `delta_99 = 5.0 x/sqrt(Re_x)` is a **rounding** of the computed **4.909989**, stated here as **+1.83%** rather than adopted. RK4's order reads **3.976** over 200 to 800 steps against a refinement of the same solve -- not against the published value, which at those counts is limited by the finite `eta_max` and made the first version of that check report 0.15. `delta*` is **reported with no verdict**: no source for it was read. **This is not a solved flat plate** -- no OpenFOAM run of that configuration exists here, and the gap below still says so; this is the reference one would be graded against |
| the quasi-1D compressible relations, [`../../openreynolds/toolbox/nozzle.py`](../../openreynolds/toolbox/nozzle.py) | `python openreynolds/toolbox/nozzle.py --check` | closed forms for a calorically perfect gas, **exact**, and three of them are **identities** rather than correlations: `A/A*` is exactly 1 at `M = 1` and that is its only minimum; the **Prandtl relation** `M1* M2* = 1` across a normal shock, derived from the energy equation and therefore independent of the jump formulas it checks; and total pressure falls through every shock, exactly 1 at `M1 = 1`. Normalised on nothing but `gamma = 1.4` and the sonic state -- `M*` is the speed over the **sonic** speed `a*` and not the local one, which is the convention the Prandtl relation is written in | every identity at machine precision: `A/A*` **0.0e+00** from 1, Prandtl worst **2.22e-16** over M1 = 1.0 to 5.9, the area inversion round-tripping to **4.16e-15** on both branches. The standard table at M 2 exactly: `T0/T` **1.8**, `A/A*` **1.6875**, `M2` **1/sqrt(3)**, `p2/p1` **4.5**, `p02/p01` **0.72087386**. **An expansion shock is refused** rather than computed, because every jump relation returns a finite number for it. And two claims this repository makes are checked rather than trusted: `compressible.stagnation` agrees with the isentropic relation to **0.00e+00**, and `advise`'s "M < 0.3 is where density varies by under 5%" is true at **+4.5609%**, reaching 5% at **M 0.313909**. **Not a solved nozzle**: quasi-1D has no boundary layer, no shock thickness and no second dimension |
| conjugate heat transfer, the two-region reference, [`../../openreynolds/toolbox/conjugate.py`](../../openreynolds/toolbox/conjugate.py) | `python openreynolds/toolbox/conjugate.py --check` | steady conduction through layers in series, **exact**: one flux `q = dT/sum(L_i/k_i)` through all of them, with the interface temperatures following by walking the resistances. Normalised on nothing -- these are kelvin and W/m^2 -- and the reference is **two continuities rather than one number**, because that is what a conjugate interface gets wrong: temperature continuous AND flux continuous, and a solver holding one without the other gives a plausible field with the wrong interface temperature | both continuities at **0.000e+00**. Equal conductivities put the interface at exactly `L1/(L1+L2)` of the drop, which is geometry with no property in it; a negligible first resistance leaves it at the hot face to **1e-3 K**. **The shell trap**: a pipe wall is `ln(r2/r1)/(2 pi k)`, and the planar formula on the inner area is **+23.3152%** wrong at `r2/r1 = 1.5` -- matching its own algebra `(r2-r1)/r1/ln(r2/r1) - 1` to 1e-12 -- while the outer area errs **-17.790%** the other way and the log-mean area is exact. This row's figure was guessed at "+3.5%" first and the grader refused it. **Not a solved conjugate case**: no `chtMultiRegionFoam` run exists in this repository, which is the family's remaining gap and the next item |
| turbulent pipe friction and the law of the wall, [`../../openreynolds/toolbox/pipe_friction.py`](../../openreynolds/toolbox/pipe_friction.py) | `python openreynolds/toolbox/pipe_friction.py --check` | **one exact branch and two fits, and the difference is the row.** `f = 64/Re` is **exact** from the Hagen-Poiseuille profile. Blasius `0.316 Re^-0.25` and Colebrook-White are **fits to Nikuradse's 1930s measurements** -- experimental data with a curve through them, in `ladder.py`'s own words -- so they carry scatter and are never graded against nature here. `f` is normalised the way `ladder.py` defines it, `f = (dp/dx) D/(0.5 rho U^2)` on the **diameter**; `y+` on the friction velocity | the arithmetic and the agreement **between** correlations, which is checkable: Colebrook's own equation satisfied to **8.88e-16** by its iteration, Haaland within **1.314%** of it across Re 1e4 to 1e8 (its own claim, measured), and the Blasius fit leaving a 5% band at **Re 2.225e+05** against `ladder.py`'s "about Re 1e5". The wall law's sublayer and log law cross at **y+ 11.0623** for `wall.py`'s kappa 0.41 and B 5.2, inside that file's 5 < y+ < 30 buffer band, and **10.8049 to 12.0502** across the constants' published spread -- over all four corners, after a first version paired two of them and printed a "range" that excluded its own central value. **No turbulent solve is graded**: this is the reference half of what the index calls its largest single gap |

## Tier 1G: one GPU, a pip extra, no account

`pip install 'openreynolds[live]'` and these run on one machine with one GPU. No
OpenFOAM, no workspace, no model turn, nothing billed -- but a **Warp device**, because
the lattice and the particles are CUDA kernels and Warp's CPU backend is single-threaded.
They are listed apart from tier 1 for that reason and no other: the cost is a GPU-hour,
not an account. [`live.md`](live.md) is the page for these two, walked from the install to
the number, the way [`templates.md`](templates.md) is the page for tier 2. The rest of the
family is in [`../live/`](../live/), and every recorded number with its device and its
commit is in [`../../PROGRESS_LIVE.md`](../../PROGRESS_LIVE.md), which
`benchmarks/live/summarise.py --write` generates rather than being typed.

**The two backends behind that extra are not at the same level of validation**, which is
the first thing [`../../docs/live-sync.md`](../../docs/live-sync.md) says and the reason
the second row below carries the word beta in its own title rather than in a footnote.

| case | run it | the answer, and what it is normalised on | what a run measured |
|---|---|---|---|
| a rotor in ground effect, lattice Boltzmann, [`live.md`](live.md) | `openreynolds live run ground_effect` | Cheeseman & Bennett (1955), ARC R&M 3021, equation (2), **the original report read**: `T_g/T_inf = 1/(1 - R^2/(16 Z^2))`, which is a thrust ratio **at constant power** and therefore not a quantity a thrust-prescribed actuator disk can measure. The measurable form of the same statement is the induced-velocity ratio `v_g/v_inf = 1 - (R/4Z)^2`, graded at 10%. Normalised on the **rotor radius** `R` for the height -- `Z` is the **rotor's** height above the ground, not the undercarriage's -- and on **the same disk's own free-air induced velocity** for the ratio, which is what makes the comparison mean anything: the disk's finite thickness, how its momentum spreads over two cells, the lattice resolution and the subgrid constant all appear in both halves and cancel. The report sets **no** lower bound on `Z/R`; its one number is that flight results agree for `Z/R > 0.6` | **5 of 5 graded checks**, H100 80GB HBM3, commit `e5b1698`. At `Z/R` 0.75, **0.897484 against 0.8889, +0.97%** -- 10.3% less induced velocity than the same disk in free air against a model that says 11.1%, and the one row whose agreement beats the suite's scatter. Then 0.99057/0.9375 (+5.66%), 1.04718/0.9722 (+7.71%), 1.05621/0.9844 (+7.30%), 1.03077/0.9931 (+3.80%). **The bound is passed and the trend beyond two radii is not reproduced**: the model approaches 1 from below and cannot exceed it, and three of the five ratios do (`Z/R` 1.5, 2 and 3), which the case reports as its own ungraded check. The cause is the denominator, also reported and not graded: free-air induced velocity **3.70291 m/s against momentum theory's 4.9969, -25.9%**, because that reference run's floor is an outflow a few radii down rather than infinity. The subgrid model is **on** -- Re is near 80,000 on the diameter and no millisecond timestep resolves air's viscosity -- and this is the only graded case in the suite that way, which is legitimate here because the ground effect is an inviscid image-source argument. One disk and **not four**: Sanchez-Cuevas, Heredia & Ollero (2017) measured that a complete multirotor does not follow this model. The pair of animations **is** the measurement: `renders/ground-effect-disk-z0.75.mp4` and `renders/ground-effect-free-air.mp4`, 200 frames each |
| a cup of water carried by a robot arm, **SPH, beta**, [`live.md`](live.md) | `python -m openreynolds.live.carry --mode onset` | the cup's spill angle, a quadrature with no solver in it: `tan(theta) = D^2/(4 a h) = 1.5625`, **57.381 deg** for the 80 mm square cup filled 40 mm, derived in `spill_angle`'s docstring and re-derived by integrating the water volume under the onset plane in `tests/test_live_isaac.py` assuming neither closed form. Normalised on nothing -- it is an angle -- and that is why it is the graded quantity rather than the spill: a mass out of this cup is a **count**, quantised at one particle, while an angle is quantised only by how fast the tilt sweeps through it, 0.057 deg a step at 0.1 rad/s, and refining the fluid does not coarsen it. **Two closed forms circulate and they are different formulas**: the rim form `(H - h)/R = 1.5` gives 56.310 deg and fails its own wet-floor precondition at 45 deg for this cup, twelve below the angle it returns | **57.31 +/- 0.19 deg** at a 2 mm particle radius on an L40S: **-0.07 +/- 0.19 on the wedge form, indistinguishable**, and +1.00 (5.3 sigma) on the rim form, which its own precondition had already ruled out. The error against the wedge form falls -0.45 -> -0.23 -> -0.07 deg over the three usable radii while the error against the rim form grows; the 0.19 deg bar is **measured** from repeats, not assumed, because SPH neighbour reductions are not bit-reproducible on the GPU. The horizontal load on the end effector converges -- peak 2.573 -> 2.192 N over a factor of 125 in particle count, 2.4% on the last refinement, RMS on 1.15 N -- and **the spill mass does not**: 25.0 -> 19.9 -> 27.4 -> 29.3% of the cup, not monotone, because one particle is 3.1% of the cup at the coarsest radius and 0.025% at the finest. Read the fine row and treat the trend as a bound. **Beta is load-bearing** (`DECISIONS_LIVE.md` D21): no floating-body number here should be read from one run, since the wrench's float32 atomics grow about five orders over a 4,000-step settle; the per-step force on a *freely floating* hull is **101.5% RMS against 23.0% held** with the mean right in both; and the floating draft's two mass-conserving implementations disagree by **1.4 mm** (14.51 against 15.90 mm on a 16.00 mm Archimedes draft) with **nothing resolving which is wrong**. The cup grades no draft, and the cup's own path is verified inside a live Isaac Sim Kit process with spill in grams |

## Tier 2: a case built from a template, solved where there is an OpenFOAM

[`templates.md`](templates.md) is the page for these: the seven recipes in
`openreynolds/toolbox/templates/`, each one copied into an empty directory and run, what
each builds, and **what is known about the answer before the solver starts**. Three of
the seven end in an exact comparison that CI runs on every pull request; the other four
are honest about having no reference, which is a different thing from having no value.
`chem0d.py` is in the row below them and is not a template: it is a toolbox script,
because a one-cell reactor has no mesh to look at and nothing for `mesh_look.py` to
draw. `bfs_re800.py` is the last row and is not a template either: it lives in this
directory, beside the prompt whose case it runs again.

| case | run it | the answer, and what it is normalised on | what is measured today |
|---|---|---|---|
| a plane duct, `duct2d.py` -> `case_gen.py` -> `simpleFoam` | `python3 duct2d.py`, then `case_gen.py --speed 1 --reynolds 10 --length 0.04` | developed plane Poiseuille flow, **exact**: `u_max = 1.5 u_mean`, `(dp/dx)_kin = -12 nu u_mean / H^2`, `tau_wall/rho = 6 nu u_mean / H`. Three lines of algebra on the channel height `H` with `u_mean` fixed at 1 m/s by a uniform inlet and continuity; the case's `Re = 10` is on the **hydraulic diameter** `2H`, which is the one place a factor of two could hide | solved end to end in the `journey` job on every pull request: the node-sampled peak **1.4863 m/s** against the exact 1.5 (the nodes average their two cells, so it reads low) and the same samples' peak-to-mean **1.532**, `(dp/dx)` **+2.9%** on the exact -120 m/s^2, wall shear bracketed **-9.7% to +13.5%** across four independent y+ sources, the solver's own continuity error **-9.04e-08** on a 4e-05 throughflow. `tests/test_journey_duct.py:107-180` carries every tolerance with the reason it is that number |
| thermal stress in a constrained bar, `thermal_stress.py` -> `solidDisplacementFoam` | `python3 thermal_stress.py`, then `solidDisplacementFoam` | `sigma_xx(y) = -E alpha T(y)` under plane stress and `-E alpha T(y)/(1-nu)` under plane strain, **exact**, derived in [`../thermal_stress/README.md`](../thermal_stress/README.md) from the three kinematic facts the boundaries impose. **-220.0000 MPa** and **-314.2857 MPa** on the hot face for the template's steel. Normalised on nothing: these are pascals, and the reference has no error bar to hide inside | RMS **0.094%** and **0.162%** of the peak, hot face **+0.130%** either way, and the two states' ratio **1.429471** against an exact 1.428571 (**+0.063%**), which is the cleanest number here because whatever the mesh does to one state it does to the other. The temperature field in the same solve has its own exact scale: the bar's thermal e-folding time is **2.2834 s** for the shipped steel, which is why `END_TIME_S` is what it is rather than a round number |
| a Darcy-Forchheimer porous slab, `porous.py` -> `porousSimpleFoam` | `python3 porous.py`, then `porousSimpleFoam`; the coefficient arithmetic alone needs no OpenFOAM at all | `dp = (mu d U + 0.5 rho f U^2) L`, which is OpenFOAM's own sink integrated across the slab, so it is **exact by construction** rather than a model. `U` is the **face (superficial) velocity**, not the pore velocity, and `L` is the slab thickness along the flow -- a drop quoted without its thickness is half a measurement. The shipped curve is Ergun's prediction for 3 mm spheres at a void fraction of 0.38 | the derivation run backwards against the four points it came from: worst **7.6e-5%**, at 1.5 m/s. The independent Ergun route recovers the same `d` to **-2.67e-4%** and `f` to **+2.11e-4%**. **The solve itself is ungraded here**: nothing in this repository has solved this case and quoted a drop against the 503.34 Pa the template prints, and until something has, that is the state |
| a sphere in a flow box, `body_in_box.py` | `python3 body_in_box.py` | no reference is shipped and **none is claimed**. The template's job is the body-fitted mesh, and `checkMesh` is the only verdict it offers | the mesh, by `checkMesh` and `mesh_look.py`. Stokes drag `Cd = 24/Re` is exact below Re about 1 and would make this a graded case; the shipped box is not sized or dressed for that regime, so it is listed as a gap rather than quoted as a check |
| a two-phase dam break, `free_surface.py` -> `interFoam` | `python3 free_surface.py`, then `interFoam` | the same Martin & Moyce (1952) the SPH row above declines to quote, for the same reason. What **is** exact and free before release: the hydrostatic pressure at the base of the undisturbed column, `p_rgh = rho g h`, and total water volume conserved to the VOF solver's own `alpha` bounds | `setFields` writing a real interface, and `checkMesh`. **No solved result exists in this repository**, so no agreement is quoted |
| a frozen-rotor bladed mixer, `rotating.py` -> `simpleFoam` + MRF | `python3 rotating.py`, then `simpleFoam` | no closed form for a six-bladed vessel, and a frozen rotor is one blade angle rather than an average. Two statements are still exact: in a steady state with no through-flow the **torque on the impeller and the torque on the vessel wall are equal and opposite exactly**, by conservation of angular momentum, and **power = torque x omega**. `omega` is 104.719755 rad/s for the shipped 1000 rpm, a factor 9.5493 from the nameplate units | the mesh and its two cell zones. The torque balance is the check [`../moving_mesh/`](../moving_mesh/) found teeth in: a `cyclicAMI` interface held its *area* to 43 ppm while the two wall torques disagreed by **0.911%**, so the check every rotating case runs passed one whose torque was a per cent wrong. Nothing has run it on this template yet |

| Hartmann flow, a conducting liquid across a magnetic field, `mhd_hartmann.py` -> `mhdFoam` | `python3 mhd_hartmann.py`, then `mhdFoam`, then `postProcess -func sample`, then `python benchmarks/mhd/grade.py hartmann . --hartmann 5 --mean-velocity 1 --half-height 1` | a transverse field makes the Lorentz force on a fully developed flow a **linear drag**, so the profile is a constant minus a cosh and both forms are **exact**: `u(y)/u_c = (cosh Ha - cosh(Ha y/L))/(cosh Ha - 1)`, normalised on the run's **own** centreline speed so no pressure gradient, flow rate or unit enters the comparison, and `u_c/u_mean = (cosh Ha - 1)/(cosh Ha - sinh Ha/Ha)`, normalised on the **inlet plug** speed, which is 1.233128 at Ha 5 against Poiseuille's 1.5. Derived in [`../mhd/README.md`](../mhd/) from `mhdFoam`'s own two equations, so there is no paper to misquote | the grader, against the closed form and against five wrong profiles, on every pull request. The solve is **not graded on this page**: its first `journey` run diverged on a wall-graded mesh (the Courant number, the stack frame and the Ha^3 cost law are in [`../mhd/README.md`](../mhd/)) and no number is quoted here until a uniform-mesh run has completed |
| a reacting 0-D reactor, `chem0d.py` -> `chemFoam`, [`../combustion/`](../combustion/) | `python3 chem0d.py write`, then `chemFoam`, then `python3 chem0d.py grade` | **not a flame temperature.** `chemFoam` conserves the mixture's absolute enthalpy at constant pressure, so `sum Y_i(end) Ha_i(T_end) = sum Y_i(0) Ha_i(T0)` is one equation in one unknown over the case's **own** JANAF coefficients, normalised on nothing and exact. The published reference is the thermo **data**, not the temperature: `Ha_i(298.15 K)` is a formation enthalpy, checked species by species against NIST's Chemistry WebBook gas-phase values with their uncertainties. One irreversible step makes no CO, OH, H, O or NO, so the graded value is the complete-combustion one and a real flame is cooler **by an amount this repository does not assert** | the thermo data against NIST, and the arithmetic against a constant-Cp closed form, on every pull request. The solve is **not graded on this page**: it runs in the `journey` job |
| a conjugate wall, two regions and one interface, `cht_wall.py` | `python3 cht_wall.py`, then `chtMultiRegionSimpleFoam` | with gravity off the fluid cannot convect, so both regions conduct and the steady answer is **exact**: series resistance, `q = dT/(L_f/k_f + L_s/k_s)`, derived and graded in [`../../openreynolds/toolbox/conjugate.py`](../../openreynolds/toolbox/conjugate.py). Normalised on nothing -- kelvin and W/m^2. Gravity off is a modelling choice and not a convenience: a fluid layer with a side-to-side temperature difference convects at any Rayleigh number, so under gravity there is no closed form to grade against | the **two-region mesh**, by `checkMesh -allRegions`, and the arithmetic the solve owes: flux **2944.78527607 W/m^2**, interface **301.84049080 K**. The mesh recipe follows a recorded run against this image rather than being invented (`docs/cad-acceptance/artifacts/desk/T8/build.py`), including that `splitMeshRegions` makes the interface pair itself and that `cellToRegion` and the unsplit mesh must be removed after. **No solved result exists in this repository yet** and no agreement is quoted. The per-region properties are **copied off the image's own tutorial** rather than invented -- `chem0d.py`'s pattern -- including reading the coupled thermal condition verbatim out of the tutorial's `T` field, which is the one entry a guess would most likely get wrong; only `Pr` and `kappa` are patched, with asserted replacements that refuse a file not carrying them. A journey test that solves it is the next item |
| Gartling's backward-facing step at Re 800, [`bfs_re800.py`](bfs_re800.py) -> `simpleFoam` | `python3 bfs_re800.py write case --cells 80`, then `blockMesh` and `simpleFoam` in it, then `python3 bfs_re800.py measure case` | Gartling (1990): lower-wall reattachment **6.10**, and an upper-wall bubble from **4.85** to **10.48**, all in **downstream channel heights**, at Re 800 on that height with the **mean inlet velocity**. Read from his Tables II and III (p. 960), with the definitions on p. 954 | 80 cells across the channel: **6.05, 4.81 and 10.47**, which is -0.8%, -0.8% and -0.1%. Three grids refined by two converge towards 6.097, 4.854 and 10.476, at observed orders 2.0, 2.0 and 2.8. `python3 bfs_re800.py table` prints the record, and the account is [further down](#the-backward-facing-step-where-the-units-are-the-whole-case) |

## Tier 3: a prompt, answered by an agent in a workspace

These cost a model turn and a workspace, so they are **not** run by CI and not run by
anything automatically. Each is one prompt in a user's own words, with the reference named
inside the prompt, so the comparison is part of the answer rather than something done to
it afterwards.

| prompt | what it tests | the reference, and what it is normalised on | what a run measured |
|---|---|---|---|
| `pipe_nu.txt` | an axisymmetric wedge, a scalar transported on a converged flow, and a Nusselt number taken against a mixed-mean reference temperature | the Graetz problem, Nu = `lambda_1^2/2` = **3.6568**, **exact**. `Nu = h D / k` on the **diameter**, with `h = q_wall/(T_wall - T_bulk)` and `T_bulk` the **mixed mean**, not the area average. Re 100 is on the diameter | **3.677 as reported, +0.55%**; 3.628 to 3.654 recomputed four defensible ways. Sub-percent either way, and **the third figure is not established** |
| `cavity_ra1e5.txt` | buoyancy-driven flow, a graded mesh, and an energy balance across two walls | de Vahl Davis (1983), *Int. J. Numer. Methods Fluids* **3**, 249-264, Table V: **4.509** on the hot wall, **4.519** for the cavity average. `Ra = g beta dT L^3/(nu alpha)` on the **cavity side** `L`; his velocity maxima are non-dimensionalised on **alpha/L**, not `nu/L`, and mixing those up is a factor of Pr | hot wall **4.5335, +0.54%**, and the cold wall agreeing to seven figures, which is a closed energy balance and is free |
| `bfs_re800.txt` | a separating and reattaching flow, a reattachment length off the wall shear, and which length a benchmark is normalised on | Gartling (1990), *Int. J. Numer. Methods Fluids* **11**, 953-967. **6.1 is in channel heights**, which is 12.2 step heights, and his Re 800 is on the **channel height** with the **mean inlet velocity**: his p. 954 defines `Re = u_avg H / nu` with `H` the downstream channel height, and his p. 957 puts the reattachment at "approximately 12 step heights". The reproductions that agree are listed below | **6.42 step heights = 3.21 channel heights, about 47% short**, and still climbing when the run stopped. **Not a validation.** It is kept because working out what it should be compared against found the factor of two. The same case run at Re 800 by script, with no agent in it, is the last row of tier 2 |
| [`../felix/cavity_re1000.txt`](../felix/) | the Felix solver on the same cavity the LBM row above solves | the same Ghia Tables I and II, the same 34 numbers, the same 2% bound -- and therefore the same normalisation: `Re = u_lid L / nu` on the **cavity side** with the **lid speed**, and both profiles scaled on the lid speed. Importing one table rather than typing two is what makes the comparison between the two solvers mean anything | u RMS **0.448%**, v RMS **1.063%**, and the same caveat: inside Ghia's own 1.46% to 2.20% |
| [`../felix/cylinder_re20.txt`](../felix/) | drag and lift on a cylinder in a channel | Schafer & Turek (1996) DFG benchmark **2D-1**, Cd 5.5795 with their interval 5.57-5.59, Cl 0.0104-0.0110. Cd is on the **cylinder diameter** and the **mean inlet velocity** | Cd **5.522, -1.04%**: inside the 2% bound, outside the reference interval. Cl **0.0010, reported and not graded**, because lift here is a small difference of two large surface integrals and needs resolution the drag does not |
| [`../moving_mesh/couette_ami.txt`](../moving_mesh/) | a `cyclicAMI` sliding interface cut through a circular-Couette annulus | the closed form for circular Couette torque, **exact**, and -- better -- conservation of angular momentum, which makes the two wall torques **equal and opposite exactly**, with no paper and no constant | inner-wall torque **+0.43%**; the two torques disagreeing by **-0.911%**, **a failure**, against 0.011% on the same annulus meshed conformally |
| [`../moving_mesh/viv.txt`](../moving_mesh/) | a cylinder on a spring, free to move across the stream at Re 100 | St **0.1643** from Williamson (1989) *JFM* **206**, eq. (6), the parallel-shedding fit, at Re 100 on the **diameter**; and net fluid work per cycle **exactly 0**, because the structural damping is zero | St **+1.10%** on that fit, and **the published correlations disagree by more than that**: Roshko and Williamson & Brown both give 0.1671, against which the same result is -0.55%. The energy audit **failed at -10.1%** and found a limit cycle 13% too wide; A/D is **reported with no verdict** because no published value for this configuration was found |

## What is in the tiers and what is not

**Instruments, not cases.** `grid.py` (Richardson, observed order, GCI), `spectra.py`
(FFT, Strouhal, settling), `wall.py` (y+ measured off a finished run), `heat.py`,
`balance.py`, `reattach.py`, `acoustics.py` and the renderers `showcase.py`,
`render.py` and `animate.py` measure or draw the cases above rather than being cases
themselves, and each is pinned by its own tests against an exact statement -- a
manufactured series of known order, a synthetic tone of known frequency, a wall shear of
known value. They are listed in
[`../../openreynolds/toolbox/README.md`](../../openreynolds/toolbox/README.md) with what
each is for, and the table further down this page names the four that the three Tier 3
prompts turn on.

**Generators, not cases.** `case_gen.py`, `compressible.py`, `site_abl.py` and
`site_stl.py` write cases, inlets and geometry rather than being cases themselves, and
`site_stl.py`'s own check is a geometric one rather than a physical one: the terrain and
building surfaces it writes are checked for closure and winding by `cad_audit.py`, not
against a measured flow. `site_abl.py` has the nearest thing to a graded
claim: the Richards & Hoxey profile it writes is held to the solver's own expression
to **1e-12**, and `k` is held constant with height to the same, by
`tests/test_toolbox_site_abl.py:79-111`. That is an identity between two pieces of
arithmetic and not a validation against the atmosphere, and it is quoted that way. **The compressible relations are graded now** -- `nozzle.py` in tier 1 above holds
the isentropic, area-Mach and normal-shock closed forms to their own identities and
checks `compressible.stagnation` and `advise`'s M 0.3 switch against them. No
`compressible.py` case has been SOLVED and graded, though: no OpenFOAM nozzle or
transonic run here carries a measured agreement, so the gap is the solve and no
longer the reference.

**Cases that were run and are deliberately not shipped.** A NACA 0012 at 6 degrees and
Re 3e6 came back with a drag coefficient roughly seven times Abbott & von Doenhoff's, on
an O-grid whose y+ reached the hundreds under a wall function that does not apply there.
The run said so about itself. It is a real finding about meshing and a useless tutorial,
so [`../README.md`](../README.md) records it as a gap rather than shipping it as an
example. There is also no **solved** flat plate, which is still the most annoying absence here:
no run of that configuration exists in this repository to report a measured `cf` from.
What does now exist is the reference such a run would be graded against --
`blasius.py` solves the similarity equation and is in tier 1 above -- so the gap is
the solve and no longer the number.

## Running one from each tier

All of tier 1 at once, which is the only way anybody checks every case in it:

```sh
python benchmarks/tutorials/run_tier1.py            # every one, with what each agreed with
python benchmarks/tutorials/run_tier1.py --quick    # skips the slow ones, by name
python benchmarks/tutorials/run_tier1.py --list     # what it would run
```

It exits non-zero if a case that has a verdict reports a failure, so it is a check and
not only a demonstration. Measured on one laptop: the cavity at n = 128 is about 100 s,
the sloshing tank 240 s, the SPH dam break 480 s and the capture threshold 71 s, which
is most of the total, so `--quick` leaves those out and says which. One case carries no
verdict and is counted neither way: the dam break, whose reference could not be read. `panel.py
--check` grades the three statements that need no new arithmetic (d'Alembert, a
symmetric section, elliptic loading) plus mode convergence; the cambered zero-lift
angle stays in `tests/test_toolbox_panel.py`, because a second copy of that integral
would be a second thing to keep agreeing.

Or one at a time:

```sh
# tier 1: nothing but this package. exact answers, no workspace, no model, nothing billed
python benchmarks/lbm/grade.py poiseuille
python benchmarks/sph/grade.py sloshing
python openreynolds/toolbox/panel.py --naca 2412 --alpha 5

# tier 1G: a GPU and the [live] extra, no account. see live.md
openreynolds live run ground_effect
python -m openreynolds.live.carry --mode onset

# tier 2: an OpenFOAM, which in practice means the workspace image. see templates.md
cp openreynolds/toolbox/templates/porous.py /tmp/slab/ && cd /tmp/slab && python3 porous.py

# tier 3: a workspace and a model turn, which cost money
openreynolds -p "$(cat benchmarks/tutorials/pipe_nu.txt)"
openreynolds pull --study <study-id>          # the case directory, home
```

The five grader commands in tier 1 are the ones the `benchmarks` job runs on every pull
request, and `panel.py`'s four exact checks are asserted by `tests/test_toolbox_panel.py`
in the `test` job rather than as a command, so a tier 1 row that stops being true turns a
build red rather than aging quietly in a document.
The tier 2 pair that end in an exact comparison run in the `journey` job, inside the
image. **Nothing runs tier 3 automatically and nothing should**: those cost a workspace
and a model turn against a real account.

## What measures the answer

The three tier 3 prompts turn on quantities the toolbox already measures, which is why
there is no grader in this directory:

| the quantity | what reads it | the part that is easy to get wrong |
|---|---|---|
| wall Nusselt number | `heat.py --reynolds --prandtl` | which reference temperature. The same wall gives three different Nusselt numbers against a free-stream, an inlet and a mixed-mean reference, and only the mixed mean is what an internal flow's Nu is defined on. |
| whether the heat budget closes | `heat.py` per patch | a hot wall and a cold wall that disagree have not converged, whatever the residuals say. It costs one extra integral. |
| reattachment length | `reattach.py` | which sign change, and in what unit. The first is the corner eddy; a later one may be a secondary bubble. |
| whether a transient has settled | `spectra.py` | a record that is stationary and spectrally clean can still be held there by the numerics rather than by the physics. |

## The three tier 3 cases in full

The rest of this page is the long account of the three prompts above, which is where the
reference values earned their re-checking. The numbers were recomputed for this file from
each run's own final field and mesh, not copied from the run's summary, and the reference
values were re-checked against the sources rather than against the repository. That
exercise changed three of them, so the recomputation is what is quoted and the
disagreement is noted where it exists.

### The heated pipe, against an exact answer

A 150 x 40 axisymmetric wedge, half-angle 2.5 degrees, radius 0.01 m and length 0.3 m,
graded 0.4 toward the wall, the collapsed axis edge typed `empty` and the two wedge faces
`wedge`. `simpleFoam` to converge the flow, then a scalar transport for the energy
equation, which is legitimate here because the properties are constant and the temperature
does not feed back into the momentum. The case ran with nu = 1.5e-5 and DT = 2.152e-5, so
Pr = 0.697, with the wall at 350 K against a 300 K inlet.

**The run reported Nu = 3.677 over x/D > 10, which is +0.55% on the exact 3.6568.**

The flow is genuinely developed where that average was taken. The hydrodynamic entrance
length is about 0.05 Re D = 0.1 m and the thermal entrance length about
0.05 Re Pr D = 0.07 m against a 0.3 m pipe, and the centreline velocity in the final field
is 1.991 times the mean against a parabolic 2.

**What the case actually teaches is that the third significant figure is not established.**
Recomputing the same quantity from the run's own final `T` and `U`:

| wall gradient | radial cell position taken as | Nu over x/D > 10 |
|---|---|---|
| secant to the wall | annular centroid | 3.654 |
| secant to the wall | midpoint of the radial levels | 3.650 |
| quadratic through the wall and two cells | annular centroid | 3.635 |
| quadratic through the wall and two cells | midpoint of the radial levels | 3.628 |

Every one of those is a defensible way to take the number, they span 0.7%, and the
discrepancy being reported is 0.55%. **The post-processing convention moves the answer by
more than the error does.** So the honest claim is sub-percent agreement with an exact
result, which is a real and useful statement, and not a figure in the third place. There
is a second trap in the reference itself: the textbook rounding 3.66 is 0.09% above
3.6568, so comparing against 3.66 manufactures a bias of its own at this accuracy, and
4.364 (= 48/11) is the constant-heat-flux answer rather than this one.

Reference: Nu = lambda_1^2 / 2 with the first Graetz eigenvalue lambda_1^2 = 7.3136, so
Nu = 3.6568; solving that eigenvalue problem directly gives 3.65679. The problem is
Graetz (1883, 1885) and Nusselt (1910), properly the Graetz-Nusselt problem; the accurate
eigenvalues are Brown, *AIChE J.* **6**, 179-183 (1960). Incropera & DeWitt Table 8.4
carries it as Nu = 3.66 (Eq. 8.55) against 4.36 for constant flux (Eq. 8.53).

### Natural convection at Ra 1e5, and a reference that is widely misquoted

A 40 x 40 mesh symmetrically graded toward all four walls, differentially heated vertical
walls, adiabatic top and bottom, solved steady with a Boussinesq buoyant solver.
`checkMesh` clean: maximum non-orthogonality 0, skewness about 7e-14.

The setup is worth copying because the Rayleigh number was reached by choosing the one
free quantity rather than by bending a property. With g = 9.81, beta = 3.3333e-3,
nu = 1.5e-5, Pr = 0.71 and L = 0.1 m, the walls were set to 300.485 K and 299.515 K, a
difference of 0.970 K, giving Ra = g beta dT L^3 / (nu alpha) = 9.999e4 and Pr = 0.710.

**Mean Nu on the hot wall 4.5335, against de Vahl Davis's hot-wall 4.509: +0.54%.**

The reference needed correcting and this is the part worth reading. de Vahl Davis reports
*several* Nusselt numbers at Ra 1e5 in his Table V, and they are not interchangeable:

| his symbol | what it is | Ra 1e5 |
|---|---|---|
| `Nu_0` | the average on the vertical boundary at x = 0, the **hot wall** | **4.509** |
| `Nu` | the average throughout the cavity | 4.519 |
| `Nu_1/2` | the average on the vertical mid-plane | 4.519 |

`Nu` and `Nu_1/2` coincide to four figures here, and secondary sources routinely cite
**"de Vahl Davis hot-wall Nu = 4.519"**, which is his cavity-average and not his wall
value. The two are 0.22% apart, and his own estimated accuracy at Ra 1e5 is 0.3%, so the
misattribution is the same size as the reference's uncertainty and larger than it is
comfortable with. A wall-integrated Nusselt number, which is what this run computes and
what `heat.py` computes, belongs against **4.509**. Measured against the commonly quoted
4.519 the same result reads +0.32%, which is how a validation can be half a percent
wrong in the flattering direction without anyone touching the solver. He also recommends
`Nu_1/2` as the number to describe heat flow across a cavity with adiabatic ends, on the
grounds that it contains both wall values.

The check that makes the result believable is not the agreement with the benchmark, it is
the agreement with itself: the mean Nusselt number on the **cold** wall recomputes to
4.5335 as well, matching the hot wall to seven significant figures. With adiabatic top and
bottom in a steady state every watt entering one vertical wall leaves through the other
exactly, so the two walls agreeing is a closed energy balance, and it is free. The local
Nusselt number along the hot wall runs from 0.720 at the top to 7.791 at the bottom, which
is the textbook shape, and de Vahl Davis's own extremes are Nu_max 7.717 at height 0.081
and Nu_min 0.729 at the top.

Convergence as a measurement rather than a tolerance: at the final iteration the initial
residuals were 5.2e-8 on Ux, 3.9e-8 on Uy, 3.3e-8 on T and 6.7e-8 on p_rgh, with the local
continuity error at 8.3e-11. Ra 1e5 is far below the transition where this geometry needs
transient treatment.

Where the remaining 0.54% comes from: a 40 x 40 mesh, a one-sided wall gradient at the
first cell centre, which is the same stencil question the pipe case is dominated by, and
0.3% of reference uncertainty. Two more free checks are in the prompt: his mid-plane
velocity maxima are 34.73 and 68.59, non-dimensionalised on **alpha/L** and not nu/L, and
mixing those two scales up is a factor of Pr and the usual reason a correct solve appears
to fail this benchmark.

Reference: de Vahl Davis, *Int. J. Numer. Methods Fluids* **3**, 249-264 (1983), Table V
on p. 256, with the definitions on p. 252 and the section "Which Nusselt number?" on
pp. 262-263. The error estimates are his Table VII, p. 262.

### The backward-facing step, where the units are the whole case

This one is not shipped as a passing validation. It is shipped because working out what
it should be compared against found an error that this repository asserts in three places,
and the error is a single mistake that produces two factors of two.

The run built, in its own `blockMeshDict` comment, "step height h=1, expansion ratio 2":
an inlet duct over y in [1, 2], a step face at x = 0 over y in [0, 1], a downstream channel
over y in [0, 2] and 30 length units long, with an inlet profile u = 6 y'(1 - y') whose
mean over the inlet is exactly 1, and nu = 0.00125. Its stated Reynolds number is
`Re = Umean*h/nu = 1*1/nu = 800` on the **inlet** channel height.

Gartling's case is the same shape with the unit length chosen differently: his downstream
channel is height 1 (y from -0.5 to 0.5), his inlet is the upper half, his step is
therefore 0.5, his inlet mean velocity is 1 and his viscosity is 0.00125, so his
Re = u_mean H / nu = 800 is on the **downstream channel height**.

Set those side by side and the run's case is Gartling's geometry scaled up by a factor of
two with the same viscosity and the same velocity. That is one mistake, taking Gartling's
unit length to be the step height when it is the channel height, and it has two
consequences:

**The Reynolds number is twice the benchmark's.** Same nu, same u_mean, every length
doubled, so Re is doubled on whichever length you measure it: 1600 on the downstream
channel height where Gartling's is 800. This part needs no reading of Gartling's text at
all, only his geometry, and it is a geometric fact rather than a naming dispute.

**The reattachment length is in a different unit.** Recomputed from the final
`wallShearStress` field and the mesh, the streamwise wall shear changes sign at 0.21,
6.42, 7.57, 9.70 and further downstream; 0.21 is the counter-rotating corner eddy and
6.42 closes the primary bubble. Those are in the run's length unit, which is the step
height, so 6.42 step heights, or 3.21 channel heights. Gartling's 6.1 is in his unit
length, the channel height, which is 12.2 step heights.

So the comparison the run made, and that `reattach.py`'s docstring, `claims.py` and the
internal record all repeat, is **6.42 step heights against 6.1 channel heights**. Taken
in one unit it is not "+5%, good agreement": it is 3.21 against 6.10, about 47% short.
And because the run is also at twice the Reynolds number, where the bubble is longer
rather than shorter in this range, a correct solve of the run's own case should give more
than 12.2 step heights, not less. The two factors of two do not cancel. The unit error
manufactured an agreement and the Reynolds error made the real shortfall worse.

**What the normalisation rests on: Gartling's own paper.** Gartling (1990), *Int. J.
Numer. Methods Fluids* **11**, 953-967, says it in three places that do not need
interpreting:

- **p. 954**: "the downstream channel was defined to have unit height H with a step
  height and upstream inlet region set equally to H/2", the channel length "was taken as
  L = 30 H, i.e. the channel extends 60 step heights from the inlet", the inlet is
  `u(y) = 24 y (0.5 - y)` for `0 <= y <= 0.5` with `u_avg = 1.0`, and "the Reynolds number
  is defined by `Re = u_avg H / nu`". Figure 1 draws the channel over `-0.5 <= y <= 0.5`.
- **p. 960, Table II** (lower wall eddy): the length of the recirculation region `L1` is
  5.81, 6.07, 6.09, 6.10 and 6.10 on meshes A to E. **Table III** (upper wall eddy): the
  separation point is (4.85, 0.50) and the reattachment point (10.48, 0.50) on meshes C, D
  and E, and the length of the region `L_u` is 5.63. These are x-coordinates from the step
  corner, in `H`.
- **p. 957**, the same points in step heights, in words: "a reattachment point on the
  lower wall approximately 12 step heights downstream", and an upper-wall eddy "beginning
  approximately 10 step heights downstream and terminating at 21 step heights".

So 6.10 is in channel heights and is 12.2 step heights, from the paper itself. He locates
separation and reattachment exactly as `reattach.py` does: "from the wall shear stress;
interpolation between nodal point shear stress values was used to locate the
zero-shear-stress point" (p. 959).

The paper was paywalled when this case was first written up, and the normalisation was
settled from reproductions before it was read (#205). They all agree with it, and the
chain is kept because the first attempt at it reached the opposite answer from a
search-engine paraphrase:

- **MFIX-Exa's reproduction of the case states its own units outright**: `rho = 1`,
  `mu = 0.00125`, `H = 1`, "where H is the expanded channel height", the mean velocity
  over the inlet opening `u_bar = 1`, and `Re = rho u_bar H / mu = 800`. Its domain is
  x in [0, 30] with the expanded channel over -0.5 <= y <= 0.5 and the inlet over
  0 < y <= 0.5, so the channel height is 1, the step height is 0.5, and every length on
  that page is in channel heights.
- Its grid table is headed "Lower-wall eddy vs. mesh resolution (cf. Gartling, Table
  II)", and it matches its own Richardson-extrapolated **6.097** to "Gartling's reported
  value of **6.10**" to within 0.05%, **with no conversion**. That only works if
  Gartling's 6.10 is in those same channel-height units.
- **Abaqus/CFD's sample-problem manual says the convention outright** for the same case:
  "this example simulates the laminar flow over a backward facing step at a Reynolds
  number of 800 **based on channel height**", with the domain `0 < x < 30`,
  `-0.5 < y < 0.5`, density 1 and "viscosity = 0.00125 units (the viscosity is chosen so
  as to set the flow Reynolds number to 800)". Its comparison table then lists the
  Gartling (1990) row as **6.1, 4.85, 10.48**.
- **An independent solver lands on the same number under the same stated convention.**
  Bourantas et al. (arXiv:1906.05387), a meshless point-collocation scheme, define
  `Re = u_avg H / nu` with `H = 1` "ranging from (0, -0.5) to (0, 0.5)" and the step at
  `H/2`, and compute the lower-wall reattachment at **6.1**.
- A published MHD benchmarking table corroborates by doubling, listing the Gartling row
  as `x_r/h = 12.20` and `11.26` with `h` the step height: exactly 2 x 6.10 and
  2 x 5.63. The same table lists Gresho et al. (1993), which Gartling co-authored, with
  identical values.
- The 5.63 is the **upper-wall bubble length**, 10.48 - 4.85, not a rival value for the
  lower-wall reattachment, which is what made the pair of numbers confusing. Gartling's
  Table III lists it as `L_u`, beside the two positions.
- **And the conventions never cross.** Across the accessible literature, every source
  that normalises on the channel height reports 6.10 and every source that normalises on
  the step height reports 12.2. There is no source anywhere reporting 6.10 in step
  heights or 12.2 in channel heights, so there is no genuine dispute about the value,
  only two self-consistent conventions and a factor of two between them.
- Armaly's experiment sits where this reading predicts: at the same flow rate it measures
  about 14 step heights (Gartling reads Armaly as `L1 ~ 7.2` in `H`, p. 960), and a 2D steady computation is expected to underpredict a flow
  Armaly states is three-dimensional above Re about 400. That puts 12.2 in the right
  place and 6.1 nowhere near it.

**So Gartling's 6.1 is in channel heights and his Re 800 is on the channel height with
the mean inlet velocity**, as his paper says and as every reproduction found.

Two traps for anyone checking this against those sources. Abaqus heads its third column
"length of the upper separation bubble" and puts 10.48 in it, but 10.48 is the upper
reattachment *position*; the bubble length is 5.63. And Teruel & Fogliatto (2013),
*Mecanica Computacional* **XXXII**, 3265-3278, quote Gartling as 11.9 / 9.5 / 20.6 step
heights, which is 5.95 / 4.75 / 10.3 channel heights: they agree on the unit and sit 2%
to 2.5% below everyone else on the value, which looks like numbers read off a figure.
Neither affects the normalisation, and both are the sort of thing that turns into a
third circulating number if nobody writes it down.

Issue #205 asked for three things: the paper read, which is above; the case run again
at Re 800 on the channel height; and his upper-wall bubble, from 4.85 to 10.48 channel
heights, measured on the same solve. The other two are below.

**The case at Re 800 on the channel height, by script.** [`bfs_re800.py`](bfs_re800.py)
writes Gartling's case in his own normalisation: channel height 1, the inlet parabola of
mean 1 over the upper half of the left boundary, `nu = 1/800`, 30 heights long. There is
no agent in it, so the setup is a file. `reattach.py` reads the sign changes of the wall
shear on both walls. Steady `simpleFoam`, SIMPLEC, second-order upwind convection,
uniform square cells, three grids refined by two:

```
cells across the channel     cells   lower wall,      upper wall,   upper wall,
                                     reattachment     separation    reattachment
                      20    12,000          5.386           4.172         10.172
                      40    48,000          5.918           4.680         10.434
                      80   192,000          6.052           4.810         10.470

Richardson limit of the three                6.097           4.854         10.476
order observed                                 2.0             2.0            2.8
Gartling (1990), Tables II and III           6.10            4.85          10.48
```

Every length is in channel heights; 6.052 of them is 12.10 step heights, against 12.2.
The finest grid is the result: **6.05, 4.81 and 10.47, which is -0.8%, -0.8% and -0.1%**.
The limit is not a better answer to quote. It is there to show that what is left is the
grid's: the lower reattachment and the upper separation converge at second order, the
upper reattachment at an observed 2.8, and all three from below.

Three things about this run matter more than the agreement:

- **It converged.** Every grid stopped on the `residualControl` that `write` sets, p and U
  below 2e-8: 20 cells at 1,029 iterations, 40 at 4,202 and 80 at 17,820. Earlier runs
  taken further (the 20-cell grid to 1e-10) gave the same three positions to five
  decimals. The run at Re 1600 plateaued at 0.25 to 0.29 and its
  reattachment was still climbing, and it concluded that the steady premise was
  questionable at this Reynolds number. That difficulty belonged to the case it had
  built, at twice the Reynolds number, and not to Gartling's.
- **The upper-wall bubble is there, and where he puts it.** Nothing here had measured
  one. It makes three numbers from one solve, and in a case whose history is one number
  agreeing by a factor of two that flattered, one number would not have been enough.
- **It is evidence about the normalisation that is not somebody's paraphrase of it.**
  Solved with the Reynolds number on the channel height and read in channel heights, all
  three of his numbers come back within a percent. That is a reproduction, and it
  agrees with what his paper says.

What this run does not have: Gartling's outflow condition (his assumes parallel flow, `v = 0`,
and sets the normal stress `-P + 2 mu du/dx` to zero, p. 954; this is
zero-gradient velocity at fixed pressure, 30 heights from the step and about 20 past the
last reattachment), a fourth grid, or a second convection scheme. `bfs_re800.json` is the
record, with the iteration count and the residuals each grid stopped at, and
`python3 bfs_re800.py table` prints it.

The other two things the run did are worth keeping regardless of the units. It reported
that the pressure residual plateaued around 0.25 to 0.29 out to 15,000 iterations,
oscillating rather than decaying, and that at this Reynolds number the 2D laminar step is
at or past the threshold where a steady solution stops existing, so the "steady, laminar"
premise was itself questionable. Recomputing the reattachment at each of its writes gives
5.92, 6.18, 6.32 and 6.42 at t = 2500, 3000, 14500 and 15000: still climbing when it
stopped, so the number was never converged in any unit.

And the figure it delivered is annotated 7.5667 while its text said 6.4. The 7.5667 is not
a second estimate that disagreed; it is the **third** sign change in the same list at the
same time, so the script that drew the picture took `crossings[2]` where the answer took
`crossings[1]`. `reattach.py` exists because of that: one implementation, which says which
crossing it chose and why, and which carries its own number into the figure it draws.

## What these three deliberately leave out

**No grader, and no fixtures.** All three graded quantities are recoverable from solver
output alone, and were recovered that way for this file: the pipe's Nusselt number from
`T` and `U` on the wedge, the cavity's from `T` and the mesh grading, the step's from the
`wallShearStress` field's `boundaryField`. What stops them being graded here the way
`felix/` and `moving_mesh/` are graded is that none of that output is in this repository,
because `studies/` is not committed. Trimmed copies in `tests/data/`, on the pattern
`tests/data/moving_mesh/PROVENANCE.md` sets out, are what would close the gap; until they
exist these numbers are quoted rather than re-derivable here.

**No grid study on any of the three agent runs.** Each is one mesh, so none has a claim
about how much of its error is discretisation, and on two of them the post-processing
stencil is already shown to matter as much as the mesh might. The step has a grid study
now, from `bfs_re800.py` and not from a run of its prompt.

**No turbulent case.** All three are laminar or buoyancy-driven at a Rayleigh number where
steady laminar is correct. Nothing here exercises a turbulence model.

**The agent's run of the step case is not a validation.** It ran at twice the benchmark's
Reynolds number and never converged, so it could not be one whatever the units turned out
to be. It is a worked example of a units failure, labelled that way above rather than
counted as a pass. The scripted run at Re 800 is a validation, against a reference value
that is settled from reproductions rather than from the source.

**No turbulent case anywhere in tier 3.** All three are laminar or buoyancy-driven at a
Rayleigh number where steady laminar is correct, and nothing in tier 1 or tier 2 has a
turbulence model being graded either. The nearest thing is the DARPA SUBOFF hull in
[`../README.md`](../README.md), which is a case study rather than a case here, and whose
lesson is that a y+ in the buffer layer moved a form factor by 29% while the published
round-robin sees at most 4.5%. The turbulent cases with a measured
reference are in [`../validation/`](../validation/), which replicates published
experiments; none of them is a tutorial here.
