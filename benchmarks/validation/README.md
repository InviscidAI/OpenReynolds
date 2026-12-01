# Validation against published experiments

Each directory under `cases/` replicates one published experiment: the geometry and
conditions it describes, meshed and solved in the workspace image (OpenFOAM v2512), and
compared with the numbers that were measured. The charts are at
[tryreynolds.com/validation](https://tryreynolds.com/validation).

![A sample of the comparisons: measured points and our curves.](overview.png)

```bash
python benchmarks/validation/run.py driver-seegmiller-step --local        # solve in Docker, then grade
python benchmarks/validation/run.py driver-seegmiller-step --grade-only   # regrade the committed data
python -m pytest tests/test_validation_suite.py                           # regrade all of them
```

[BRIEF.md](BRIEF.md) is the rule a case is held to: the reference comes from a source that
was opened, the setup is fixed before the comparison is seen, the finest grid is what is
graded, and the difference is reported as it came out. **Every case that compares is listed
below, whatever its error.** The site shows the ones whose headline is within 15%; this list
is the whole set.

A profile's difference is the root-mean-square gap between our curve and the measured
points, as a percentage of the scale its `result.json` names.

The measured data in each `reference/` is its authors', not ours, and is not covered by this
repository's licence: `case.json` names the paper and the collection it was read from, and
that collection's terms apply (the ERCOFTAC Classic Collection, for one, is CC BY-NC-SA 4.0).

88 experiments from 86 publications.

| Physics | Experiments | Median difference | Within 10% | Within 15% |
|---|---|---|---|---|
| Acoustics | 7 | 7.7% | 5 | 5 |
| Aerodynamics, wind and porous media | 10 | 4.9% | 8 | 9 |
| Combustion and fire | 4 | 34.5% | 0 | 1 |
| Compressible flow | 9 | 8.4% | 7 | 7 |
| Free surface and multiphase | 10 | 9.9% | 5 | 7 |
| Heat transfer and buoyancy | 9 | 6.1% | 5 | 7 |
| Internal, transitional and free-shear flow | 10 | 14.5% | 2 | 6 |
| Laminar flow, wakes and pipes | 13 | 5.3% | 10 | 13 |
| Moving bodies and vibration | 2 | 14.7% | 1 | 1 |
| Particles, porous media and complex fluids | 2 | 0.8% | 2 | 2 |
| Rotating machinery | 1 | 2.4% | 1 | 1 |
| Turbulent boundary layers and separation | 11 | 3.8% | 10 | 11 |
| **All** | 88 | 7.5% | 56 | 70 |

## Acoustics

| Case | Paper | Quantity | Difference | Solved with |
|---|---|---|---|---|
| [Water hammer](cases/bergant-water-hammer/) ([charts](https://tryreynolds.com/validation/bergant-water-hammer)) | Bergant (2001) | Head at the middle of 17 half waves | 1.9% rms | sonicLiquidFoam, Laminar, axisymmetric, barotropic liquid |
| [Expansion-chamber mufflers](cases/davis-expansion-chamber/) ([charts](https://tryreynolds.com/validation/davis-expansion-chamber)) | Davis (1954) | Attenuation, all seven mufflers | 7.7% rms | Axisymmetric Helmholtz finite elements (P2, scipy sparse direct), Linear, lossless |
| [Sound on a rigid sphere](cases/duda-martens-sphere/) ([charts](https://tryreynolds.com/validation/duda-martens-sphere)) | Duda (1997) | Response at four angles | 4.9% rms | Axisymmetric Helmholtz finite elements (P2, PML, scipy sparse direct), Linear, lossless, rigid sphere |
| [Open end of an organ pipe](cases/hruska-open-pipe/) | Hruska (2021) | Reflection coefficient, twelve harmonics | 6.3% rms | Axisymmetric Helmholtz finite elements (P2, PML, scipy sparse direct), Linear, lossless, no mean flow |
| [Tandem cylinder tone](cases/hutcheson-tandem-cylinders/) | Hutcheson (2014) | Strouhal number at six spacings | 38.9% rms | pimpleFoam, k-omega SST (2D URANS) |
| [Cavity tones, length to depth 2](cases/rossiter-cavity/) | Rossiter (1964) | Dominant frequency, seven Mach numbers, relative difference | 8.2% rms | rhoPimpleFoam, k-omega SST (2D URANS, wall functions) |
| [Sonic-crystal noise barrier](cases/sanchez-dehesa-sonic-crystal/) | Sanchez-Dehesa (2011) | Power transmittance, 4 cm cylinders | 17.2% rms | 2D Helmholtz finite elements (P2, PML, scipy sparse direct), Linear, lossless, plane incident wave, infinitely long cylinders |

## Aerodynamics, wind and porous media

| Case | Paper | Quantity | Difference | Solved with |
|---|---|---|---|---|
| [Ahmed body, 35 degree slant](cases/ahmed-35/) ([charts](https://tryreynolds.com/validation/ahmed-35)) | Lienhart (2002) | Streamwise velocity, symmetry plane, slant and wake | 9.2% rms | simpleFoam, k-omega SST, steady, wall functions, half model; mean of the last 30 percent of the iterations |
| [Bare hull of the airship Akron](cases/akron-hull/) | Freeman (1932) | Drag coefficient on volume to the two-thirds, Re 17.7 million | +3.4% | simpleFoam, k-omega SST, axisymmetric |
| [Eppler 387 airfoil, Re 300,000, Langley LTPT](cases/e387-langley/) ([charts](https://tryreynolds.com/validation/e387-langley)) | McGhee (1988) | Drag coefficient, 4 degrees | +4.6% | simpleFoam, k-omega SST with the gamma-Re-theta transition equations (kOmegaSSTLM) |
| [FX 63-137 airfoil, Re 500,000, UIUC tunnel](cases/fx63137-uiuc/) | Selig (2004) | Drag coefficient, 4 degrees | +24.3% | simpleFoam, k-omega SST with the gamma-Re-theta transition equations (kOmegaSSTLM) |
| [Supercritical airfoil at 4 degrees, low speed](cases/nakayama-supercritical/) ([charts](https://tryreynolds.com/validation/nakayama-supercritical)) | Nakayama (1985) | Surface pressure coefficient, both surfaces | 1.4% rms | simpleFoam, k-omega SST |
| [6:1 prolate spheroid at 10 degrees](cases/prolate-spheroid-kreplin/) ([charts](https://tryreynolds.com/validation/prolate-spheroid-kreplin)) | Kreplin (1995) | Surface pressure coefficient, whole body | 2.8% rms | simpleFoam, k-omega SST, steady, half model |
| [Wind over isolated two-dimensional hills](cases/rushil-hill/) ([charts](https://tryreynolds.com/validation/rushil-hill)) | Khurshudyan (1981) | Mean velocity, all stations of the three hills | 5.2% rms | simpleFoam, k-omega SST with rough-wall functions for the stated roughness length |
| [Wind over isolated two-dimensional valleys](cases/rusval-valley/) ([charts](https://tryreynolds.com/validation/rusval-valley)) | Khurshudyan (1990) | Mean speed, all stations of the three valleys | 3.6% rms | simpleFoam, k-omega SST with rough-wall functions for the fitted roughness length |
| [S809 wind-turbine airfoil, Re 1 million, Ohio State tunnel](cases/s809-osu/) ([charts](https://tryreynolds.com/validation/s809-osu)) | Reuss Ramsay (1995) | Drag coefficient, 4.1 degrees | -12.9% | simpleFoam, k-omega SST with the gamma-Re-theta transition equations (kOmegaSSTLM) |
| [SD7037 airfoil, Re 300,000, UIUC tunnel](cases/sd7037-uiuc/) ([charts](https://tryreynolds.com/validation/sd7037-uiuc)) | Selig (1995) | Drag coefficient, 4 degrees | +7.4% | simpleFoam, k-omega SST with the gamma-Re-theta transition equations (kOmegaSSTLM) |

## Combustion and fire

| Case | Paper | Quantity | Difference | Solved with |
|---|---|---|---|---|
| [Methane ignition behind reflected shocks](cases/levy-methane-ignition/) | Levy (2006) | Ignition delay, all 94 shocks | 39.5% rms | chemFoam, GRI-Mech 3.0 (53 species, 325 reactions), as shipped with OpenFOAM |
| [Hydrogen jet flame in air](cases/sandia-h2-jet-flame/) | Barlow (1994) | Centreline temperature | 32.5% rms | reactingFoam, local time stepping, k-epsilon (C1 = 1.6), eddy dissipation concept, Marinov 1995 hydrogen mechanism (27 reactions) as shipped with OpenFOAM |
| [Hydrogen ignition in air at 2 atm](cases/slack-hydrogen-ignition/) | Slack (1977) | Ignition delay, 16 shocks | 36.6% rms | chemFoam, Marinov 1995 hydrogen mechanism (10 species, 27 reactions), as shipped with OpenFOAM |
| [Fire in a room with an open door](cases/steckler-compartment-fire/) ([charts](https://tryreynolds.com/validation/steckler-compartment-fire)) | Steckler (1982) | Doorway velocity on the centreline | 10.4% rms | buoyantPimpleFoam, Buoyancy-extended k-epsilon, volumetric heat source, no radiation transport, averaged over the last 40 of 120 s |

## Compressible flow

| Case | Paper | Quantity | Difference | Solved with |
|---|---|---|---|---|
| [Transonic axisymmetric bump](cases/bachalo-johnson-bump/) ([charts](https://tryreynolds.com/validation/bachalo-johnson-bump)) | Bachalo (1986) | Wall pressure coefficient, x/c = 0.5 to 1.62 | 3.3% rms | HiSA (implicit density-based, AUSM+up), k-omega SST |
| [Near-sonic round jet](cases/bridges-wernet-near-sonic-jet/) ([charts](https://tryreynolds.com/validation/bridges-wernet-near-sonic-jet)) | Bridges (2011) | Centreline velocity, x/D = 1 to 22 | 8.6% rms | HiSA (implicit density-based, AUSM+up), k-omega SST |
| [Flat plate at Mach 4.5](cases/coles-mach-4-5-plate/) | Coles (1953) | Local skin friction, all trips, Re_x above 4 million | 8.9% rms | HiSA (implicit density-based, AUSM+up), k-omega SST |
| [Mach 2.22 round jet](cases/eggers-mach-2-22-jet/) | Eggers (1966) | Centreline velocity, x/re = 0 to 150 | 15.9% rms | HiSA (implicit density-based, AUSM+up), k-omega SST |
| [Mach 7 cylinder and flare, 20 degrees](cases/kussoy-horstman-flare/) ([charts](https://tryreynolds.com/validation/kussoy-horstman-flare)) | Kussoy (1989) | Wall pressure over its upstream level | 8.4% rms | HiSA (implicit density-based, AUSM+up), k-omega SST |
| [Mach 2.5 axisymmetric impinging shock](cases/nasa-mach-2-5-impinging/) ([charts](https://tryreynolds.com/validation/nasa-mach-2-5-impinging)) | Sasson (2023) | Peak wall pressure over reference | -3.0% | HiSA (implicit density-based, AUSM+up), k-omega SST |
| [Transonic aerofoil RAE 2822, case 6](cases/rae2822-case-6/) ([charts](https://tryreynolds.com/validation/rae2822-case-6)) | Cook (1979) | Normal force coefficient from the pressure taps | -5.0% | HiSA (implicit density-based, AUSM+up), k-omega SST |
| [Transonic diffuser, strong shock](cases/sajben-diffuser-strong/) ([charts](https://tryreynolds.com/validation/sajben-diffuser-strong)) | Bogar (1983) | Shock position on the upper wall | -0.8% | HiSA (implicit density-based, AUSM+up), k-omega SST |
| [Mach 5 impinging shock on a plate](cases/schulein-mach-5-impinging/) | Schulein (1996) | Length of the separation | +26.6% | HiSA (implicit density-based, AUSM+up), k-omega SST |

## Free surface and multiphase

| Case | Paper | Quantity | Difference | Solved with |
|---|---|---|---|---|
| [Dam break on a dry bed, with wall impact](cases/dam-break-lobovsky/) ([charts](https://tryreynolds.com/validation/dam-break-lobovsky)) | Lobovsky (2014) | Surge-front speed over sqrt(gH), t* > 1 | +11.3% | interIsoFoam, laminar, two-dimensional, geometric VOF |
| [Three-dimensional dam break on a box (MARIN)](cases/dam-break-marin/) ([charts](https://tryreynolds.com/validation/dam-break-marin)) | Kleefsman (2005) | Water level H4 (x = 2.638 m), 0 to 6 s | 3.2% rms | interIsoFoam, laminar, half tank with a symmetry plane, geometric VOF |
| [Free heave decay of a floating sphere](cases/heave-decay-sphere/) ([charts](https://tryreynolds.com/validation/heave-decay-sphere)) | Kramer (2021) | First trough, drop height 150 mm | +0.8% | interIsoFoam with sixDoFRigidBodyMotion (heave only), laminar, axisymmetric, geometric VOF |
| [Solitary wave runup on a conical island](cases/runup-conical-island/) ([charts](https://tryreynolds.com/validation/runup-conical-island)) | Briggs (1995) | Case C: runup around the island, 24 stations | 10.8% rms | interIsoFoam, laminar, three-dimensional half model, geometric VOF |
| [Tsunami runup in the Monai valley (1:400 model)](cases/runup-monai-valley/) | Matsuyama (2001) | Maximum runup, valley, y = 1.880 m | -17.2% | interIsoFoam, laminar, three-dimensional, geometric VOF, terrain-following columns |
| [Sloshing impact on the side wall of a rolling tank](cases/sloshing-souto-iglesias/) | Souto-Iglesias (2011) | Oil, 3D: first impact peak | +53.2% | interIsoFoam in the tank frame (rotating gravity, Euler, centrifugal and Coriolis sources), laminar, geometric VOF; oil in 3D (half width) and 2D, water in 2D |
| [Solitary waves on a composite beach and wall](cases/solitary-composite-beach/) | Yeh (1996) | Case A: maximum runup on the wall | -20.1% | interIsoFoam, laminar, two-dimensional, geometric VOF |
| [Solitary wave runup on a plane beach](cases/solitary-runup-synolakis/) ([charts](https://tryreynolds.com/validation/solitary-runup-synolakis)) | Synolakis (1987) | Maximum runup R/d, H/d = 0.0185 (non-breaking) | -1.1% | interIsoFoam, laminar, two-dimensional, geometric VOF |
| [Regular waves over a submerged bar](cases/submerged-bar-beji/) ([charts](https://tryreynolds.com/validation/submerged-bar-beji)) | Beji (1993) | First four harmonic amplitudes at gauges 2 to 8 | 7.7% rms | interIsoFoam with waveModels generation and absorption, laminar, two-dimensional, geometric VOF |
| [Flow over a weir with a downstream ramp, free and submerged](cases/weir-vamonos-ramp/) ([charts](https://tryreynolds.com/validation/weir-vamonos-ramp)) | VAMONOS project (2021) | Head over the crest, free tailwater | +9.1% | interIsoFoam, k-omega SST, two-dimensional, geometric VOF, time-averaged over 8 s |

## Heat transfer and buoyancy

| Case | Paper | Quantity | Difference | Solved with |
|---|---|---|---|---|
| [Round jet impinging on a heated plate](cases/baughn-impinging-jet/) ([charts](https://tryreynolds.com/validation/baughn-impinging-jet)) | Baughn (1989) | Stagnation Nu, H/D 2, Re 23,000 | +11.7% | simpleFoam, axisymmetric, with the temperature as a passive scalar, k-omega SST, turbulent Prandtl number 0.85 |
| [Turbulent natural convection in a tall cavity](cases/betts-bokhari-cavity/) | Betts (2000) | Peak vertical velocity at mid-height, Ra 0.86e6 | +16.2% | buoyantBoussinesqPimpleFoam marched to steady state, properties at the mean plate temperature, k-omega SST, turbulent Prandtl number 0.85, no buoyancy production term |
| [Thermal entrance of a pipe, turbulent air](cases/boelter-pipe-thermal-entrance/) ([charts](https://tryreynolds.com/validation/boelter-pipe-thermal-entrance)) | Boelter (1948) | Local conductance, Re 48,800, 17 sections | 6.1% rms | rhoSimpleFoam, variable properties (Sutherland), k-omega SST, turbulent Prandtl number 0.85 |
| [Natural convection around a horizontal cylinder](cases/jodlbauer-cylinder/) ([charts](https://tryreynolds.com/validation/jodlbauer-cylinder)) | Jodlbauer (1933) | Temperature, six azimuths | 3.3% rms | buoyantPimpleFoam marched to steady state, variable properties (Sutherland), laminar, two-dimensional, symmetric about the vertical |
| [Flat-plate Stanton number, turbulent, constant wall temperature](cases/reynolds-flat-plate-stanton/) ([charts](https://tryreynolds.com/validation/reynolds-flat-plate-stanton)) | Reynolds (1958) | Stanton number, 127 ft/s, 22 strips | 3.8% rms | simpleFoam with the temperature as a passive scalar, k-omega SST, turbulent Prandtl number 0.85 |
| [Turbulent boundary layer with an unheated starting length](cases/reynolds-step-wall-temperature/) ([charts](https://tryreynolds.com/validation/reynolds-step-wall-temperature)) | Reynolds (1958) | Stanton number, Re_l 0.506e6, 19 strips | 5.8% rms | simpleFoam with the temperature as a passive scalar, k-omega SST, turbulent Prandtl number 0.85 |
| [Laminar natural convection on a vertical plate](cases/schmidt-beckmann-plate/) ([charts](https://tryreynolds.com/validation/schmidt-beckmann-plate)) | Schmidt (1930) | Temperature, four heights | 2.6% rms | buoyantPimpleFoam marched to steady state, variable properties (Sutherland), laminar |
| [Heat transfer around a cylinder in crossflow](cases/schmidt-wenner-cylinder/) ([charts](https://tryreynolds.com/validation/schmidt-wenner-cylinder)) | Schmidt (1941) | Mean Nu, Re 39,800 | +13.9% | pimpleFoam with the temperature as a passive scalar, two-dimensional, k-omega SST (unsteady RANS), turbulent Prandtl number 0.85 |
| [Turbulent natural convection on a vertical plate](cases/tsuji-nagano-plate/) | Tsuji (1988) | Nusselt number, turbulent range, wall 60 C | 21.7% rms | buoyantBoussinesqPimpleFoam averaged over the last 20 of 40 s, film-temperature properties, k-omega SST, turbulent Prandtl number 0.85, no buoyancy production term; ambient k 1e-5 m2/s2 |

## Internal, transitional and free-shear flow

| Case | Paper | Quantity | Difference | Solved with |
|---|---|---|---|---|
| [Turbulent channel flow over a single hill](cases/almeida-model-hill/) | Almeida (1993) | Mean velocity, 14 stations | 19.2% rms | simpleFoam, k-omega SST, resolved to the wall |
| [Round jet impinging on a plate](cases/cooper-impinging-jet/) ([charts](https://tryreynolds.com/validation/cooper-impinging-jet)) | Cooper (1993) | Mean velocity profiles, r/D = 0.5 to 3 | 6.8% rms | simpleFoam, k-omega SST, resolved to the wall |
| [Turbulent flow through a ring in a pipe](cases/durst-wang-pipe-constriction/) | Durst (1989) | Reattachment, ring of one bore diameter | +46.9% | simpleFoam, k-omega SST, resolved to the wall |
| [Plane turbulent wall jet](cases/eriksson-plane-wall-jet/) ([charts](https://tryreynolds.com/validation/eriksson-plane-wall-jet)) | Eriksson (1998) | Growth rate of the half-width, dy_1/2 / dx | -10.7% | simpleFoam, k-omega SST, resolved to the wall |
| [Turbulent channel flow over a wavy wall](cases/hudson-wavy-wall/) | Hudson (1996) | Streamwise velocity, 10 stations over the wave | 15.6% rms | simpleFoam, k-omega SST, resolved to the wall |
| [Bypass transition on a flat plate, T3A](cases/roach-brierley-t3a/) ([charts](https://tryreynolds.com/validation/roach-brierley-t3a)) | Roach (1990) | Transition midpoint, Re_x | -13.6% | simpleFoam, k-omega SST with the Langtry-Menter gamma-Re_theta transition model |
| [Bypass transition on a flat plate, T3B](cases/roach-brierley-t3b/) ([charts](https://tryreynolds.com/validation/roach-brierley-t3b)) | Roach (1990) | Transition midpoint, Re_x | -14.7% | simpleFoam, k-omega SST with the Langtry-Menter gamma-Re_theta transition model |
| [Flow over inclined backward-facing steps](cases/ruck-makiola-inclined-step/) ([charts](https://tryreynolds.com/validation/ruck-makiola-inclined-step)) | Ruck (1993) | Reattachment length, 25 degrees | +14.4% | simpleFoam, k-omega SST, resolved to the wall |
| [Decay of swirl in a pipe](cases/steenbergen-swirling-pipe/) | Steenbergen (1995) | Swirl decay rate, S ~ exp(-beta x/D) | -22.2% | simpleFoam, k-omega SST, resolved to the wall |
| [Turbulent flow through conical pipe expansions](cases/stieglmeier-axisymmetric-expansion/) ([charts](https://tryreynolds.com/validation/stieglmeier-axisymmetric-expansion)) | Stieglmeier (1989) | Mean axial velocity, 14 degree expansion, 9 stations | 8.0% rms | simpleFoam, k-omega SST, resolved to the wall |

## Laminar flow, wakes and pipes

| Case | Paper | Quantity | Difference | Solved with |
|---|---|---|---|---|
| [Laminar flow round a 90 degree pipe bend, Re 1093](cases/enayet-pipe-bend/) ([charts](https://tryreynolds.com/validation/enayet-pipe-bend)) | Enayet (1982) | Streamwise velocity, 60 degrees | 11.9% rms | simpleFoam, laminar, steady |
| [FDA benchmark nozzle, throat Re 500](cases/fda-nozzle-re500/) ([charts](https://tryreynolds.com/validation/fda-nozzle-re500)) | Hariharan (2011) | Axial velocity on the axis, mean of the PIV sets | 4.7% rms | simpleFoam, laminar, axisymmetric, steady |
| [Cavity started from rest by its lid, 1:1:2, Re 1000](cases/guermond-cavity-start/) ([charts](https://tryreynolds.com/validation/guermond-cavity-start)) | Guermond (2002) | Centreline velocities at t = 12 | 3.2% rms | pimpleFoam, laminar, three-dimensional, unsteady |
| [Viscous rise of stagnation pressure, sphere and cylinder](cases/homann-stagnation-pressure/) ([charts](https://tryreynolds.com/validation/homann-stagnation-pressure)) | Homann (1936) | eps = Re (cp0 - 1), sphere | 14.7% rms | simpleFoam, laminar |
| [Friction in curved pipes, laminar, Dean number 18 to 362](cases/keulegan-beij-curved-pipe/) ([charts](https://tryreynolds.com/validation/keulegan-beij-curved-pipe)) | Keulegan (1937) | Friction ratio of curved to straight pipe, Dean 18 to 362 | 1.1% rms | simpleFoam, laminar, fully developed (axisymmetric about the coil axis) |
| [Sand-roughened pipes, r/k from 15 to 507](cases/nikuradse-rough-pipe/) | Nikuradse (1933) | Resistance factor relative to each measured value, all six roughnesses | 12.2% rms | simpleFoam, k-omega SST with rough wall functions, fully developed pipe |
| [Vortex shedding frequency of a circular cylinder, Re 48 to 125](cases/roshko-cylinder-strouhal/) ([charts](https://tryreynolds.com/validation/roshko-cylinder-strouhal)) | Roshko (1954) | Strouhal number, Re 50 to 122 | 2.3% rms | pimpleFoam, laminar, two-dimensional |
| [Smooth pipe, Re 3e4 to 3.5e7 (Princeton Superpipe)](cases/superpipe-smooth-pipe/) ([charts](https://tryreynolds.com/validation/superpipe-smooth-pipe)) | Zagarola (1998) | Friction factor relative to each measured value, Re 3.2e4 to 3.5e7 | 3.6% rms | simpleFoam, k-omega SST to the wall, fully developed pipe |
| [Standing vortices behind a circular cylinder, Re 7 to 41](cases/taneda-cylinder-wake/) ([charts](https://tryreynolds.com/validation/taneda-cylinder-wake)) | Taneda (1955) | Standing vortex length s/d, Re 7 to 41 | 2.4% rms | simpleFoam, laminar, two-dimensional |
| [Vortex ring behind a sphere, Re 26 to 190](cases/taneda-sphere-wake/) ([charts](https://tryreynolds.com/validation/taneda-sphere-wake)) | Taneda (1956) | Vortex ring length s/d, Re 26 to 190 | 5.3% rms | simpleFoam, laminar, axisymmetric |
| [Laminar flow through a square S-duct, Re 790](cases/taylor-s-duct/) ([charts](https://tryreynolds.com/validation/taylor-s-duct)) | Taylor (1982) | Streamwise velocity, station 4 (9 degrees into the second bend) | 9.4% rms | simpleFoam, laminar, steady |
| [Laminar flow round a 90 degree square bend, Re 790](cases/taylor-square-bend/) ([charts](https://tryreynolds.com/validation/taylor-square-bend)) | Taylor (1981) | Streamwise velocity, 60 degrees | 8.5% rms | simpleFoam, laminar, steady |
| [Drag of a circular cylinder, Re 4 to 162](cases/wieselsberger-cylinder-drag/) ([charts](https://tryreynolds.com/validation/wieselsberger-cylinder-drag)) | Wieselsberger (1922) | Drag coefficient relative to each measured point, Re 4.1 to 162 | 7.2% rms | simpleFoam and pimpleFoam, laminar, two-dimensional |

## Moving bodies and vibration

| Case | Paper | Quantity | Difference | Solved with |
|---|---|---|---|---|
| [Plates tumbling and fluttering down through water](cases/andersen-falling-plates/) ([charts](https://tryreynolds.com/validation/andersen-falling-plates)) | Andersen (2005) | Nine mean speeds and rotation rates, three plates | 9.2% rms | pimpleFoam with a coded rigid-body mesh motion, laminar, two-dimensional |
| [Cylinder in an oscillating current](cases/keulegan-carpenter-cylinder/) | Keulegan (1958) | Drag coefficient, 11 runs | 20.2% rms | pimpleFoam with a moving mesh, k-omega SST resolved to the wall, two-dimensional |

## Particles, porous media and complex fluids

| Case | Paper | Quantity | Difference | Solved with |
|---|---|---|---|---|
| [Mercury in a capillary across a magnetic field](cases/hartmann-lazarus-mercury/) ([charts](https://tryreynolds.com/validation/hartmann-lazarus-mercury)) | Hartmann (1937) | Pressure drop, 65 points | 0.5% rms | mhdFoam, Laminar, fully developed, insulating wall |
| [Sphere settling in a box of silicone oil](cases/ten-cate-settling-sphere/) ([charts](https://tryreynolds.com/validation/ten-cate-settling-sphere)) | ten Cate (2002) | Maximum settling speed, four oils | 1.0% rms | simpleFoam, Laminar, steady in the sphere's frame at mid height, drag balanced against the submerged weight |

## Rotating machinery

| Case | Paper | Quantity | Difference | Solved with |
|---|---|---|---|---|
| [Torque of a disk revolving in still air](cases/theodorsen-revolving-disk/) | Theodorsen (1944) | Torque coefficient, turbulent, Re above 700,000 | 2.4% rms | simpleFoam, laminar, and k-omega SST resolved to the wall; axisymmetric wedge with swirl |

## Turbulent boundary layers and separation

| Case | Paper | Quantity | Difference | Solved with |
|---|---|---|---|---|
| [Subsonic round jet at acoustic Mach 0.5](cases/bridges-wernet-jet/) ([charts](https://tryreynolds.com/validation/bridges-wernet-jet)) | Bridges (2011) | Centreline velocity, x/D = 1 to 25 | 5.4% rms | rhoSimpleFoam, k-omega SST |
| [NACA 4412 trailing-edge separation near maximum lift](cases/coles-wadcock-naca4412/) ([charts](https://tryreynolds.com/validation/coles-wadcock-naca4412)) | Coles (1979) | Surface pressure, both surfaces | 2.5% rms | simpleFoam, k-omega SST |
| [Plane turbulent mixing layer behind a splitter plate](cases/delville-mixing-layer/) ([charts](https://tryreynolds.com/validation/delville-mixing-layer)) | Delville (1989) | Vorticity thickness at x = 950 mm | +3.8% | simpleFoam, k-omega SST |
| [Axisymmetric boundary layer separating under an adverse pressure gradient](cases/driver-cs0/) ([charts](https://tryreynolds.com/validation/driver-cs0)) | Driver (1991) | Wall pressure coefficient | 4.1% rms | simpleFoam, k-omega SST |
| [Backward-facing step, turbulent](cases/driver-seegmiller-step/) ([charts](https://tryreynolds.com/validation/driver-seegmiller-step)) | Driver (1985) | Reattachment length | +2.8% | simpleFoam, k-omega SST |
| [NASA wall-mounted hump, no flow control](cases/greenblatt-hump/) ([charts](https://tryreynolds.com/validation/greenblatt-hump)) | Greenblatt (2006) | Reattachment | +14.7% | simpleFoam, k-omega SST |
| [NACA 0012 surface pressure at 0, 10 and 15 degrees](cases/gregory-oreilly-naca0012/) ([charts](https://tryreynolds.com/validation/gregory-oreilly-naca0012)) | Gregory (1970) | Upper-surface pressure, 10 degrees | 2.8% rms | simpleFoam, k-omega SST |
| [NACA 0012 lift and drag, Re 6 million, tripped](cases/ladson-naca0012/) ([charts](https://tryreynolds.com/validation/ladson-naca0012)) | Ladson (1988) | Lift coefficient at 10 degrees | +0.2% | simpleFoam, k-omega SST |
| [Near wake of a 10% thick airfoil](cases/nakayama-wake/) ([charts](https://tryreynolds.com/validation/nakayama-wake)) | Nakayama (1985) | Lowest wake velocity, seven stations | 2.2% rms | simpleFoam, k-omega SST |
| [Boundary layer through a 30 degree convex bend](cases/smits-convex-bend/) ([charts](https://tryreynolds.com/validation/smits-convex-bend)) | Smits (1979) | Friction on the convex wall | 4.2% rms | simpleFoam, k-omega SST |
| [Flat plate turbulent boundary layer at 33 m/s](cases/wieghardt-flat-plate/) ([charts](https://tryreynolds.com/validation/wieghardt-flat-plate)) | Wieghardt (1951) | Friction coefficient, 23 stations | 6.6% rms | simpleFoam, k-omega SST |
