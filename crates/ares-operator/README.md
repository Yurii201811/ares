# ares-operator

The [Athena](https://github.com/ryancinsight/athena) linear-operator seam for
the [Ares](https://github.com/ryancinsight/ares) solid momentum balance.

Ares assembles `f = K u` matrix-free over a mesh. Athena's Krylov solvers take
a `LinearOperator` that answers exactly that question. This crate is the join —
it owns no physics, no discretisation, and no solver policy.

## Why it is a separate crate

`ares` is `#![no_std]` and depends on nothing but vocabulary crates. Athena's
operator trait fixes the error type to its backend's, so an implementation must
name a concrete backend, and the only host backend links `std` through `leto`.
Implementing the seam inside `ares` would push that dependency into the domain
core; gating it behind a cargo feature would make the shipped configuration the
one CI does not build by default. See
[ADR 0001](https://github.com/ryancinsight/ares/blob/main/docs/adr/0001-athena-seam-as-a-separate-crate.md).

## Usage

```toml
[dependencies]
ares-operator = "0.4.0"
```

The example solves a unit square of two triangles, held along `x = 0` and
pulled along `x = 1`. It also uses `ares` (`ares-solid`), `athena-core`,
`athena-leto`, `leto`, `aequitas` and `proteus-mat`.

```rust
use aequitas::systems::si::quantities::{Dimensionless, Force, Length, Pressure};
use ares::{Component, DirichletConditions, NodeIndex, PrescribedDisplacement, SimplexMesh};
use ares_operator::ConstrainedStiffness;
use athena_core::{Cg, CgWorkspace, ConvergencePolicy, Identity};
use athena_leto::LetoBackend;
use leto::Array1;
use proteus::IsotropicModuli;

let z = Length::from_base(0.0);
let o = Length::from_base(1.0);
let nodes = [[z, z], [o, z], [o, o], [z, o]];
let cells = [[0, 1, 2], [0, 2, 3]];
// Nodes 0 and 3 lie on `x = 0`; both of their components are held.
let prescribed = [
    PrescribedDisplacement::new(NodeIndex::new(0), Component::new(0), z),
    PrescribedDisplacement::new(NodeIndex::new(0), Component::new(1), z),
    PrescribedDisplacement::new(NodeIndex::new(3), Component::new(0), z),
    PrescribedDisplacement::new(NodeIndex::new(3), Component::new(1), z),
];
let mesh = SimplexMesh::try_new(&nodes, &cells).expect("valid mesh");
let conditions = DirichletConditions::try_new(&prescribed, mesh.node_count()).expect("valid");
let moduli = IsotropicModuli::from_young_poisson(
    Pressure::from_base(200e9),
    Dimensionless::from_base(0.3),
)
.expect("inside the positive-definite domain");
let operator = ConstrainedStiffness::new(mesh, moduli, conditions);

// 1 MPa in +x on the unit edge between nodes 1 and 2, split evenly.
let mut external = [Force::from_base(0.0); 8];
external[2] = Force::from_base(0.5e6);
external[4] = Force::from_base(0.5e6);
let mut load = [Force::from_base(0.0); 8];
operator.load(&external, &mut load).expect("one entry per degree of freedom");
let load: Vec<f64> = load.iter().copied().map(Force::into_base).collect();

let backend = LetoBackend::<f64>::default();
let right_hand_side = Array1::from_shape_vec([8], load.to_vec()).expect("valid vector");
let mut solution = Array1::zeros([8]);
let mut workspace = CgWorkspace::new(&backend, 8).expect("workspace");
let policy = ConvergencePolicy::<f64>::new(1e-18, 1e-12, 200).expect("valid policy");
let report = Cg::<LetoBackend<f64>>::solve_into(
    &backend, &operator, &Identity, &right_hand_side,
    &mut solution, &mut workspace, policy,
)
.expect("well-shaped system");
assert!(report.converged());

// The held components stay exactly zero and the pulled edge moves in +x.
let displacement = solution.as_slice().expect("contiguous");
assert_eq!(displacement[..2], [0.0, 0.0]);
assert_eq!(displacement[6..], [0.0, 0.0]);
assert!(displacement[2] > 0.0 && displacement[4] > 0.0);
```

## Failure modes

`LinearOperator::apply` must return the backend's error type. For the host
backend that is `LetoBackendError`, a `#[non_exhaustive]` enum in `athena-leto`
with no variant for a degenerate element. `SimplexMesh::try_new` establishes
that every cell integrates. `DirichletConditions::try_new` checks conditions
against the node count it is given and `ConstrainedStiffness::new` does not
compare that count with the mesh, so pass `mesh.node_count()`. Then the
operator can fail only on the vectors a caller passes:

- `apply` returns `LetoBackendError::NonContiguousVector` for a strided input
  or output view, and `LetoBackendError::LengthMismatch` when a vector does not
  hold one entry per degree of freedom;
- `load` and `residual_floor` return `LetoBackendError::LengthMismatch` for the
  same length error.

`new`, `dimension` and the accessors cannot fail.

## Residual floor

`ConstrainedStiffness::residual_floor` bounds the rounding error of evaluating
`b - A u` at the displacement that solves `A u = b`, for use as an absolute
threshold in Athena's convergence policy. It evaluates the element action's
own chain of operations on absolute values, one pass over the cells, and its
operation count mirrors `ares::stiffness_action`.

## Verification

`tests/operator.rs` checks **relay fidelity** — what Athena receives through
`apply` is bitwise identical to what `SimplexMesh::constrained_action`
produces, so the adapter cannot quietly add or lose anything — and
**solvability**: conjugate gradients converges on the operator and the field it
returns satisfies the system independently of the solver's own residual. It
also checks the prescribed-displacement path and hand-evaluated residual
floors.

`tests/verification` holds the end-to-end oracles of the solid balance, which
need a solve and so live here rather than in `ares`: a manufactured solution
with `O(h^2)` refinement, cantilever tip deflection, strain energy against
external work, and the Lame thick-walled cylinder. The manufactured solution
and the energy identity also run at `f32`; the others run at `f64`.

## Licence

MIT OR Apache-2.0.
