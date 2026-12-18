//! Oracles for the structural coupling partition (atlas ADR 0059, phase A8).
//!
//! # The headline: interface work is conserved
//!
//! The work the fluid does on the interface must equal the strain energy the
//! structure stores. It is a conservation identity, so it holds on any mesh at
//! any resolution — unlike the closed-form comparisons, which hold only in the
//! limit — and it is the one oracle that tests the *coupling* rather than
//! either side of it.
//!
//! The two quantities are computed by routes that share no arithmetic. The
//! work comes from the facet integral `sum_f t_f |A_f| (mean u over f)`,
//! evaluated from the traction exchange and the node coordinates. The strain
//! energy comes from `(1/2) u . K u`, evaluated by assembling the stiffness
//! over every cell in the mesh. Nothing links them but the physics.
//!
//! # Why it is an equality rather than a bound
//!
//! With traction constant per facet and displacement linear over it,
//! `integral(t . u) dS` collapses to `sum_a u_a . f_a` where `f_a` is exactly
//! the consistent nodal load. So the identity is exact. For a constant traction
//! on a simplex facet the consistent load equals an equal split of the
//! resultant, so this oracle does not distinguish the two.

#![expect(
    clippy::cast_precision_loss,
    reason = "grid indices and division counts become the reals of a mesh coordinate, far inside f64's exact-integer range."
)]
#![expect(
    clippy::float_cmp,
    reason = "the exact comparisons are exact by derivation. A zero traction assembles an identically zero load, so every Krylov iterate stays exactly zero and the displacement is bit-zero rather than small. The exported values are copied out of the state rather than computed, so they are bit-identical to it."
)]

use std::{borrow::Cow, convert::Infallible};

use aequitas::systems::si::quantities::{Length, Stress};
use ares::{DirichletConditions, SimplexMesh, TractionFacet};
use ares_coupling::{InvalidInterface, StructuralInterface, StructuralPartition};
use ares_operator::ConstrainedStiffness;
use athena_core::{ConvergencePolicy, NoObserver};
use eunomia::RealField;
use harmonia::{
    CouplingError, FullRelaxation, IdentityTransfer, PairComponents, Partition, PartitionedPair,
    Substep, Transfer, TransferError,
};
use horae::time::{Instant, StepSize};

mod balance;
mod fixture;

use balance::assert_work_equals_twice_energy;
use fixture::{Fixture, moduli};

/// Iteration budget of one coupling solve; the fixtures have at most 90
/// unknowns, so it bounds a stalled solve rather than a converging one.
const SOLVE_BUDGET: usize = 20_000;

/// Tolerance of the estimate solve in [`couple`], relative to the load norm.
///
/// The square root of `f64::EPSILON = 2^-52`, which is exactly `2^-26` and
/// the geometric mean of `1` and the epsilon. The value is a choice, not a
/// derived bound: the estimate only locates `u` for the residual floor, and
/// the tolerance is not derived from any bound on the error of that location.
/// `f64::sqrt` is not a `const fn` on the pinned 1.97.0 toolchain, so the
/// literal is `2^-26` and
/// `the_estimate_tolerance_is_the_square_root_of_the_epsilon` pins it.
const ESTIMATE_TOLERANCE: f64 = 1.490_116_119_384_765_6e-8;

/// Run one coupling step and return `(partition, state, traction, threshold)`.
///
/// Solves twice. The first solve only locates `u` for
/// [`ConstrainedStiffness::residual_floor`], so its [`ESTIMATE_TOLERANCE`]
/// carries no accuracy claim; the second continues from it to that floor.
fn couple(
    fixture: &Fixture,
    traction_per_facet: [f64; 2],
) -> (StructuralPartition<'_, f64, 2, 3>, Vec<f64>, Vec<f64>, f64) {
    let mesh = SimplexMesh::try_new(&fixture.length_nodes, &fixture.cells).expect("valid mesh");
    let conditions =
        DirichletConditions::try_new(&fixture.clamped, mesh.node_count()).expect("valid");
    let operator = || ConstrainedStiffness::new(mesh, moduli(200e9, 0.3), conditions);
    let partition = |policy| {
        let interface = StructuralInterface::try_new(
            &fixture.interface_nodes,
            &fixture.interface_facets,
            &mesh,
        )
        .expect("conforming interface");
        StructuralPartition::try_new(mesh, operator(), interface, policy).expect("workspace")
    };

    let mut estimate = partition(
        ConvergencePolicy::new(0.0, ESTIMATE_TOLERANCE, SOLVE_BUDGET).expect("valid policy"),
    );
    let mut traction = vec![Stress::from_base(0.0); estimate.input_dimension()];
    for slot in traction.as_chunks_mut::<2>().0 {
        *slot = traction_per_facet.map(Stress::from_base);
    }
    let mut state = vec![Length::from_base(0.0); estimate.state_dimension()];
    estimate
        .solve_for_traction(&mut state, &traction)
        .expect("the estimate solves");

    let threshold = operator().residual_floor(&state).expect("well-shaped");
    let mut coupled =
        partition(ConvergencePolicy::new(threshold, 0.0, SOLVE_BUDGET).expect("valid policy"));
    coupled
        .solve_for_traction(&mut state, &traction)
        .expect("the coupling step solves");
    let state: Vec<f64> = state.into_iter().map(Length::into_base).collect();
    let traction: Vec<f64> = traction.into_iter().map(Stress::into_base).collect();
    (coupled, state, traction, threshold)
}

#[test]
fn the_estimate_tolerance_is_the_square_root_of_the_epsilon() {
    // `2^-26` squared is `2^-52` exactly. A neighbouring double squares to a
    // value at least one ulp from the epsilon, so equality holds for `2^-26`
    // alone.
    assert_eq!(ESTIMATE_TOLERANCE * ESTIMATE_TOLERANCE, f64::EPSILON);
}

/// Relative scaling of a converged state in the rejection test below.
///
/// Scaling by `1 + e` scales `W` by `1 + e` and `2 U` by `(1 + e)^2`, so the
/// relative gap is `e`, far above the derived bound (about `7e-12` here) and
/// small enough to keep the state linear in its own scale. It is `2^-20`, exact
/// in binary.
const OFF_SOLUTION_SCALE: f64 = 1.0 / 1_048_576.0;

#[test]
#[should_panic(expected = "violate W = 2U")]
fn a_state_off_the_solution_breaks_the_work_balance() {
    let fixture = Fixture::new(6, 3);
    let (partition, state, traction, threshold) = couple(&fixture, [3.0e6, 1.2e6]);
    let scaled: Vec<f64> = state
        .iter()
        .map(|u| u * (1.0 + OFF_SOLUTION_SCALE))
        .collect();
    assert_work_equals_twice_energy(&fixture, &partition, &scaled, &traction, threshold);
}

#[test]
fn interface_work_equals_the_strain_energy() {
    let fixture = Fixture::new(6, 3);
    let (partition, state, traction, threshold) = couple(&fixture, [3.0e6, 1.2e6]);
    assert_work_equals_twice_energy(&fixture, &partition, &state, &traction, threshold);
}

/// Prescribed traction boundary for the one-way structural window.
struct PrescribedTraction {
    input_dimension: usize,
    traction: [f64; 2],
}

impl Partition<f64> for PrescribedTraction {
    type Error = Infallible;
    type Checkpoint = ();

    fn checkpoint(&self) -> Self::Checkpoint {}

    fn restore(&mut self, (): &Self::Checkpoint) {}

    fn state_dimension(&self) -> usize {
        self.traction.len()
    }

    fn input_dimension(&self) -> usize {
        self.input_dimension
    }

    fn output_dimension(&self) -> usize {
        self.traction.len()
    }

    fn advance(
        &mut self,
        _substep: Substep<f64>,
        state: &mut [f64],
        _input: &[f64],
    ) -> Result<(), Self::Error> {
        state.copy_from_slice(&self.traction);
        Ok(())
    }

    fn export(&self, state: &[f64], output: &mut [f64]) -> Result<(), Self::Error> {
        output.copy_from_slice(state);
        Ok(())
    }
}

struct UniformFacetTransfer(usize);

impl Transfer<f64> for UniformFacetTransfer {
    fn destination_dimension(&self, source_dimension: usize) -> usize {
        source_dimension * self.0
    }

    fn transfer<'a>(
        &self,
        source: &'a [f64],
        scratch: &'a mut [f64],
    ) -> Result<Cow<'a, [f64]>, TransferError> {
        let expected = self.destination_dimension(source.len());
        if scratch.len() != expected {
            return Err(TransferError::Dimension {
                expected,
                actual: scratch.len(),
            });
        }
        for facet in scratch.chunks_exact_mut(source.len()) {
            facet.copy_from_slice(source);
        }
        Ok(Cow::Borrowed(scratch))
    }
}

#[test]
fn structural_window_replays_after_rejection_and_preserves_interface_work() {
    use aequitas::systems::si::quantities::Time;

    let fixture = Fixture::new(6, 3);
    let traction = [3.0e6, 1.2e6];
    let (structure, reference, expected_traction, threshold) = couple(&fixture, traction);
    let boundary = PrescribedTraction {
        input_dimension: structure.output_dimension(),
        traction,
    };
    let mut structural_state = vec![-0.0; structure.state_dimension()];
    let mut boundary_state = [-0.0; 2];
    let mut structural_input = vec![-0.0; structure.input_dimension()];
    let mut boundary_input = vec![-0.0; structure.output_dimension()];
    let model = PairComponents::new(
        structure,
        boundary,
        IdentityTransfer,
        UniformFacetTransfer(fixture.interface_facets.len()),
        FullRelaxation,
    );
    let mut pair =
        PartitionedPair::<_, f64, 1, 1>::for_model(model).expect("compatible interfaces");
    let start = Instant::new(Time::from_base(0.0)).expect("valid start");
    let step = StepSize::new(Time::from_base(0.25)).expect("positive window");
    let mut solve = |pair: &mut PartitionedPair<_, f64, 1, 1>, budget| {
        pair.solve_window(
            start,
            step,
            &mut structural_state,
            &mut boundary_state,
            &mut structural_input,
            &mut boundary_input,
            &ConvergencePolicy::new(1e-12, 0.0, budget).expect("valid policy"),
            &mut NoObserver,
        )
    };
    let failure = solve(&mut pair, 1).expect_err("the starting traction must change");
    assert!(matches!(
        failure,
        CouplingError::NotConverged { iterations: 1, .. }
    ));
    for value in structural_state
        .iter()
        .chain(&boundary_state)
        .chain(&structural_input)
        .chain(&boundary_input)
    {
        assert_eq!(value.to_bits(), (-0.0_f64).to_bits());
    }

    let report = pair
        .solve_window(
            start,
            step,
            &mut structural_state,
            &mut boundary_state,
            &mut structural_input,
            &mut boundary_input,
            &ConvergencePolicy::new(1e-12, 0.0, 8).expect("valid policy"),
            &mut NoObserver,
        )
        .expect("the repeated window converges");
    assert!(report.residual_norm <= report.threshold);
    assert_eq!(structural_input, expected_traction);
    assert_eq!(boundary_state, traction);
    for (actual, expected) in structural_state.iter().zip(&reference) {
        assert!((actual - expected).abs() < 1e-12);
    }
    let (model, _) = pair.into_parts();
    let (structure, ..) = model.into_parts();
    let mut exported = vec![0.0; structure.output_dimension()];
    structure
        .export(&structural_state, &mut exported)
        .expect("valid interface");
    assert_eq!(boundary_input, exported);
    assert_work_equals_twice_energy(
        &fixture,
        &structure,
        &structural_state,
        &structural_input,
        threshold,
    );
}

#[test]
fn a_zero_traction_produces_exactly_zero_displacement() {
    // The coupling must add no loading of its own. A spurious constant would
    // be invisible against a real traction and dominate a small one.
    let fixture = Fixture::new(4, 2);
    let (_, state, _, _) = couple(&fixture, [0.0, 0.0]);
    for (dof, value) in state.iter().enumerate() {
        assert_eq!(*value, 0.0, "dof {dof} moved under zero traction");
    }
}

#[test]
fn the_exported_displacement_matches_the_interface_nodes() {
    let fixture = Fixture::new(4, 2);
    let (partition, state, _, _) = couple(&fixture, [2.0e6, 0.0]);

    let mut exported = vec![0.0_f64; partition.output_dimension()];
    partition
        .export(&state, &mut exported)
        .expect("well-shaped");

    for (position, node) in fixture.interface_nodes.iter().enumerate() {
        for component in 0..2 {
            assert_eq!(
                exported[position * 2 + component],
                state[node * 2 + component],
                "exchange position {position} does not carry node {node}"
            );
        }
    }
    assert!(
        exported.iter().any(|v| v.abs() > 0.0),
        "the interface did not move, so the export check is vacuous"
    );
}

#[test]
fn a_non_conforming_interface_is_rejected() {
    // Phase 0 requires a conforming interface (ADR 0059). A facet naming a
    // node the interface does not carry is the non-conforming case, and it
    // must fail with a typed error rather than transfer silently.
    let fixture = Fixture::new(4, 2);
    let mesh = SimplexMesh::try_new(&fixture.length_nodes, &fixture.cells).expect("valid mesh");

    let stray = vec![[fixture.interface_nodes[0], 0]];
    assert_eq!(
        StructuralInterface::try_new(&fixture.interface_nodes, &stray, &mesh)
            .expect_err("node 0 is not on the interface"),
        InvalidInterface::FacetNodeNotOnInterface {
            facet: 0,
            position: 1,
            node: 0,
        }
    );

    let duplicated = vec![fixture.interface_nodes[0], fixture.interface_nodes[0]];
    assert_eq!(
        StructuralInterface::try_new(&duplicated, &fixture.interface_facets, &mesh)
            .expect_err("the exchange ordering repeats a node"),
        InvalidInterface::DuplicateNode {
            position: 1,
            node: fixture.interface_nodes[0],
        }
    );
}

#[test]
fn a_misshaped_exchange_is_rejected() {
    let fixture = Fixture::new(4, 2);
    let mesh = SimplexMesh::try_new(&fixture.length_nodes, &fixture.cells).expect("valid mesh");
    let interface =
        StructuralInterface::try_new(&fixture.interface_nodes, &fixture.interface_facets, &mesh)
            .expect("conforming");
    let mut facets = vec![TractionFacet::new([0_usize; 2], [Stress::from_base(0.0); 2]); 2];
    assert!(
        interface
            .read_traction(&[Stress::from_base(0.0); 3], &mut facets)
            .is_err()
    );
}

#[test]
fn a_uniform_normal_traction_extends_the_strip() {
    // Direction and magnitude together: pulling the free face outward must
    // move it outward, and the axial extension must match the closed form for
    // a bar in plane strain to within the discretisation.
    let fixture = Fixture::new(8, 4);
    let pressure = 1.0e6_f64;
    let (partition, state, _, _) = couple(&fixture, [pressure, 0.0]);
    let mut exported = vec![0.0_f64; partition.output_dimension()];
    partition
        .export(&state, &mut exported)
        .expect("well-shaped");

    let mean_extension: f64 = exported
        .as_chunks::<2>()
        .0
        .iter()
        .map(|u| u[0])
        .sum::<f64>()
        / (fixture.interface_nodes.len() as f64);
    assert!(
        mean_extension > 0.0,
        "an outward traction pulled the face inward: {mean_extension:.6e}"
    );

    // Uniaxial extension in plane strain: eps_xx = sigma (1 - nu^2) / E for a
    // laterally free bar, so delta = sigma L (1 - nu^2) / E. The strip is
    // laterally constrained only at the clamp, so this is approached rather
    // than matched; the assertion is order of magnitude, with the exact
    // comparison left to the Ares-side oracles that own it.
    let (young, poisson, length) = (200e9_f64, 0.3_f64, 2.0_f64);
    let closed_form = pressure * length * (1.0 - poisson * poisson) / young;
    assert!(
        mean_extension > closed_form * 0.5 && mean_extension < closed_form * 1.5,
        "extension {mean_extension:.6e} is far from the bar closed form {closed_form:.6e}"
    );
}

fn assert_a_point_interface_on_a_bar_exchanges_exactly<T: RealField>() {
    // A unit bar `[0, 1]` whose end node 1 carries the interface. In one
    // dimension a facet is the single node it touches, so the exchange is one
    // traction in and one displacement out.
    let nodes = [
        [Length::from_base(T::from_f64(0.0))],
        [Length::from_base(T::from_f64(1.0))],
    ];
    let mesh = SimplexMesh::try_new(&nodes, &[[0, 1]]).expect("invariant: the bar has length 1");
    let interface = StructuralInterface::try_new(&[1], &[[1]], &mesh)
        .expect("invariant: the facet names the interface node");
    assert_eq!(interface.input_dimension(), 1);
    assert_eq!(interface.output_dimension(), 1);

    let traction = [Stress::from_base(T::from_f64(5.0))];
    let mut facets = [TractionFacet::new(
        [0_usize],
        [Stress::from_base(T::from_f64(0.0))],
    )];
    interface
        .read_traction(&traction, &mut facets)
        .expect("invariant: one facet carries one traction component");
    assert_eq!(facets, [TractionFacet::new([1], traction)]);

    let state = [
        Length::from_base(T::from_f64(0.0)),
        Length::from_base(T::from_f64(3.0)),
    ];
    let mut exported = [Length::from_base(T::from_f64(0.0))];
    interface
        .write_displacement(&state, &mut exported)
        .expect("invariant: the state holds two 1-D nodes");
    assert_eq!(exported.map(Length::<T>::into_base), [T::from_f64(3.0)]);

    // A force of 5 on the end node moves through the displacement 3: the work
    // is 15, with facet measure 1 and the divisor `D = 1`.
    assert_eq!(
        interface
            .interface_work(&mesh, &traction, &state)
            .expect("invariant: the traction has one facet")
            .into_base(),
        T::from_f64(15.0)
    );
}

#[test]
fn a_point_interface_on_a_bar_exchanges_exactly() {
    assert_a_point_interface_on_a_bar_exchanges_exactly::<f32>();
    assert_a_point_interface_on_a_bar_exchanges_exactly::<f64>();
}
