# Changelog

## [0.4.0] - Unreleased

### Changed

- [minor] Workspace providers move to one aequitas 0.11.0 cohort: eunomia
  0.13.6, proteus-mat 0.5.0, leto 0.53.0, leto-ops 0.53.2, athena-core 0.5.0,
  athena-leto 0.6.0, horae-time 0.7.0. `harmonia-coupling` 0.2.0 is the
  matching revision and is not on crates.io yet, so `ares-coupling` takes it
  from git (`a79cf655`) and is not publishable until that release exists.
  Downstream crates that depend on `ares-solid` or `ares-operator` 0.3.x need
  this 0.4.0; nothing else in the Atlas graph depends on Ares today.

- [minor] Stress-valued results use aequitas `Stress`, tension-positive.
  `CauchyStress::mean_stress` and `von_mises` return `Stress` instead of
  `Pressure`. `second_deviatoric_invariant` is `Stress × Stress` (the same
  dimension type as the old `PressureSquared` alias). Components of
  `CauchyStress` are `Stress`; components of `SmallStrain` are
  `Dimensionless`. Isotropic Hooke keeps Lamé parameters as `ElasticModulus`
  through the product and retags the pressure-dimensioned result as `Stress`.
  Base-unit values are unchanged.

- [minor] Mesh, element, assembly, and boundary values are aequitas
  quantities. Node coordinates are `Length` (affine position is still
  aequitas#212). Displacements are `Length`, nodal forces are `Force`,
  tractions are `Stress`, and body-force density is force per cell content
  (`ForcePerLength`, `ForcePerArea`, or `ForcePerVolume`). `signed_measure`
  and `facet_measure` return the measure for `D`. `PrescribedDisplacement::new`
  takes `NodeIndex` and `Component`. `DirichletConditions::impose` writes a
  displacement field; identity rows of a force buffer use `impose_identity`
  and `carry_identity`.

- [minor] Coupling exchange methods take `Stress` traction and `Length`
  displacement and return `Energy` for interface work and strain energy.
  Harmonia's `Partition::advance` and `export` stay raw host slices, because
  that trait is still `&[T]`. `FieldEnvelope` is a Cartesian grid with an
  `Instant` and does not describe this unstructured facet interface.

## [0.3.1] - Unreleased

### Fixed

- [patch] `stiffness_action` uses the absolute simplex measure so reversing
  node order preserves the force at each physical node. `SimplexMesh` still
  rejects inverted cells.
- [patch] Symmetric projection preserves the diagonal and computes each
  off-diagonal midpoint once. Finite inputs retain finite means even
  when their sum overflows in the selected precision.

## [0.3.0] - Unreleased

### Changed

- [major] `TractionBoundary` keeps the nodes `try_new` validated
  ([ADR 0002](docs/adr/0002-traction-coordinate-domain.md)). Migrate
  `boundary.add_consistent_loads(&nodes, &mut loads)` to
  `boundary.add_consistent_loads(&mut loads)`; keep the nodes alive and
  unmodified while the boundary is in use, and validate a new boundary after
  moving them.
- [major] `facet_measure` rejects `D = 0` at compile time
  ([ADR 0004](docs/adr/0004-facet-dimension-at-least-one.md)); so do
  `TractionBoundary::try_new` and `add_consistent_loads`, which instantiate it.
  `D >= 1` is the documented contract of `facet_measure`, `TractionFacet` and
  `TractionBoundary`, but `TractionFacet::<_, 0>::new` still compiles and runs.
  Migrate to `D >= 1`. Before, `facet_measure::<_, 0>` and `try_new` with a
  facet panicked at run time, and `TractionBoundary::<f64, 0>::try_new(&[],
  &[[]])` returned `Ok`; that call now fails to compile.

- [major] `SimplexMesh::try_new` and `StructuralInterface::try_new` reject
  `D = 0` at compile time ([ADR 0004](docs/adr/0004-facet-dimension-at-least-one.md)).
  Migrate to `D >= 1`. Before, both returned `Ok` at `D = 0` and `add_body_force`,
  `internal_forces`, `cell_strains`, `read_traction` and `write_displacement`
  panicked at their first zero-width split, while `interface_work` already
  failed to compile through `facet_measure`.

### Fixed

- Assembly can no longer read nodes other than the validated ones. A shorter
  node slice used to panic on an out-of-range index, and coincident nodes used
  to return `Ok` with no load added.

## [0.2.0] - Unreleased

### Changed

- [minor] `CauchyStress::second_deviatoric_invariant` returns the new
  `PressureSquared` quantity instead of a raw scalar: `J2` is `Pressure ×
  Pressure` through the aequitas dimension algebra, and `von_mises` takes
  `sqrt(3 J2)` through the type-level root, so the dimension relation is
  checked at compile time. Closed-form oracles pin `sigma^2/3` (uniaxial
  stress) and `tau^2` (pure shear).

## [Unreleased]

### Added

- Phase 0 of the solid momentum balance (atlas ADR 0057): kinematics, isotropic
  Hooke over a Proteus closure, linear simplex elements, matrix-free global
  assembly, typed Dirichlet and Neumann conditions, and the Athena
  linear-operator seam.

  The patch test — a constant-strain field reproduced on an arbitrary distorted
  patch to machine precision — passes in 2-D and 3-D, under pure shear and pure
  dilation, at `f32` and `f64`. Element stiffness columns additionally agree
  with hand computation through the Voigt route, which shares no code with the
  tensor formulation the implementation uses.

- Consistent nodal loads for a body force, and end-to-end verification against
  analytical oracles: a manufactured solution recovering second-order
  convergence, Lame's thick-walled cylinder, cantilever tip deflection against
  beam theory, and the strain-energy-equals-external-work identity. The
  accuracy and identity oracles run at `f32` as well as `f64`; the
  convergence-rate studies stay at `f64`, because `f32` reaches its precision
  floor before the study leaves the asymptotic regime.

- One-way fluid-to-solid coupling (atlas ADR 0059) in `ares-coupling`: a
  `StructuralInterface` carrying facet-major traction and node-major
  displacement, and a `StructuralPartition` implementing Harmonia's
  `Partition`. Interface work is conserved exactly — the work the fluid does
  equals twice the stored strain energy — which holds because the nodal load is
  the consistent one; a lumped load with the same resultant breaks it, and the
  suite was mutation-checked against exactly that substitution.

  Non-conforming interfaces are rejected with a typed error rather than
  transferred approximately.

### Changed

- The repository is a workspace: `crates/ares` (`ares-solid`) is the `no_std`,
  allocation-free domain core, and `crates/ares-operator` is the Athena operator
  seam, which links `std` through `leto`. See
  [ADR 0001](docs/adr/0001-athena-seam-as-a-separate-crate.md).

- Repository scaffold at the stack lint and gate floor: pinned toolchain,
  committed nextest budgets, `deny.toml` carrying the atlas ADR 0055 substrate
  prohibitions, pedantic clippy with `unwrap_used`, `indexing_slicing`, and
  `arithmetic_side_effects` denied, and `#![forbid(unsafe_code)]` with
  `#![deny(missing_docs)]`.

  No physics yet. The scaffold passes the full gate before any is added, so a
  later failure is attributable to the physics rather than to the floor.
