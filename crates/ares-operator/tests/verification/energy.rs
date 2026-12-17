//! Strain energy equals external work.
//!
//! # Why this oracle earns its place beside the others
//!
//! It is a conservation identity, so it holds **exactly** on any mesh at any
//! resolution — unlike every closed-form comparison here, which holds only in
//! the limit. That makes it the one oracle that separates a solve which is
//! merely inaccurate from one which is inconsistent: a coarse mesh gives a
//! poor cantilever deflection while satisfying this identity to rounding, and
//! a defect in assembly or in the constrained operator breaks the identity at
//! any resolution.
//!
//! For a linear elastic static solve, the stored strain energy is
//! `U = (1/2) u . K u` and the work done by the applied load is
//! `W = (1/2) u . f`. Equilibrium is `K u = f`, so `U = W` follows directly —
//! which is exactly why it is a check on the *assembly* rather than on
//! elasticity: it fails when the operator that was solved is not the operator
//! the energy is computed from.

use aequitas::systems::si::quantities::{Force, Length, Stress};
use ares::{
    Component, NodeIndex, PrescribedDisplacement, SimplexMesh, TractionBoundary, TractionFacet,
};
use proteus::IsotropicModuli;

use super::balance::{EnergyImbalance, energy_imbalance_bound};
use super::mesh::{Grid, moduli, solve};

/// The clamped strip pulled at its far edge, solved to the residual floor.
struct Strip {
    grid: Grid,
    material: IsotropicModuli<f64>,
    external: Vec<f64>,
    constrained: Vec<usize>,
    displacement: Vec<f64>,
    threshold: f64,
}

impl Strip {
    fn solved() -> Self {
        let grid = Grid::new(2.0, 1.0, 6, 3);
        let nodes = grid.length_nodes::<f64>();
        let mesh = SimplexMesh::try_new(&nodes, &grid.cells).expect("valid grid");
        let material = moduli(200e9, 0.3);

        // Clamp x = 0, pull the far edge in +x and +y at once so the field is
        // not a pure extension.
        let mut prescribed = Vec::new();
        for row in 0..=grid.rows {
            let node = grid.node_index(0, row);
            prescribed.push(PrescribedDisplacement::new(
                NodeIndex::new(node),
                Component::new(0),
                Length::from_base(0.0),
            ));
            prescribed.push(PrescribedDisplacement::new(
                NodeIndex::new(node),
                Component::new(1),
                Length::from_base(0.0),
            ));
        }

        let mut facets = Vec::new();
        for row in 0..grid.rows {
            facets.push(TractionFacet::new(
                [
                    grid.node_index(grid.columns, row),
                    grid.node_index(grid.columns, row + 1),
                ],
                [Stress::from_base(4.0e6_f64), Stress::from_base(1.5e6)],
            ));
        }
        let boundary = TractionBoundary::try_new(&facets, &nodes).expect("valid facets");
        let mut external = vec![Force::from_base(0.0); grid.degrees_of_freedom()];
        boundary
            .add_consistent_loads(&mut external)
            .expect("well-shaped");
        let external: Vec<f64> = external.into_iter().map(Force::into_base).collect();

        let (displacement, threshold) = solve(&mesh, material, &prescribed, &external);
        let constrained = prescribed
            .iter()
            .map(PrescribedDisplacement::degree_of_freedom::<2>)
            .collect();
        Self {
            grid,
            material,
            external,
            constrained,
            displacement,
            threshold,
        }
    }

    /// `K u` from the unconstrained operator: the stored energy is a property
    /// of the body, not of how it was held.
    fn internal_forces(&self, displacement: &[f64]) -> Vec<f64> {
        let nodes = self.grid.length_nodes::<f64>();
        let mesh = SimplexMesh::try_new(&nodes, &self.grid.cells).expect("valid grid");
        let displacement: Vec<Length<f64>> = displacement
            .iter()
            .copied()
            .map(Length::from_base)
            .collect();
        let mut internal = vec![Force::from_base(0.0); self.grid.degrees_of_freedom()];
        mesh.internal_forces(&self.material, &displacement, &mut internal)
            .expect("well-shaped");
        internal.into_iter().map(Force::into_base).collect()
    }

    /// `U = (1/2) u . K u` and `W = (1/2) u . f_ext` at `displacement`, with
    /// the bound the solve's threshold puts on their gap. Clamped nodes did
    /// not move, so their reactions do no work: a rigid support.
    fn imbalance(&self, displacement: &[f64]) -> EnergyImbalance<f64> {
        energy_imbalance_bound(
            displacement,
            &self.internal_forces(displacement),
            &self.external,
            self.threshold,
            &self.constrained,
        )
    }
}

#[test]
fn strain_energy_equals_external_work() {
    let strip = Strip::solved();
    let imbalance = strip.imbalance(&strip.displacement);

    assert!(
        imbalance.strain_energy > 0.0,
        "the body stored no energy, so this identity is being satisfied trivially"
    );
    // The bound is the solver's, not the discretisation's: the solve's
    // threshold limits the residual that `u . (K u - f)` measures, and
    // `energy_imbalance_bound` derives the gap from it.
    let relative = imbalance.relative();
    assert!(
        relative <= imbalance.bound,
        "strain energy {:.6e} and external work {:.6e} differ by {relative:.3e} relative, above \
         the {:.3e} the solve's threshold allows",
        imbalance.strain_energy,
        imbalance.external_work,
        imbalance.bound
    );
}

#[test]
fn a_displacement_moved_off_the_solution_exceeds_the_bound() {
    // Moving free dof `i` by `delta` changes `u . (K u - f)` to first order by
    // `delta f_i`, so `delta = 4 bound S / f_i` puts the relative gap near four
    // times the bound. The shift scales with the bound, so this shows that the
    // measured gap responds to a state off the solution; it does not show that
    // the bound is tight.
    let strip = Strip::solved();
    let solved = strip.imbalance(&strip.displacement);
    let internal = strip.internal_forces(&strip.displacement);
    let (dof, force) = internal
        .iter()
        .enumerate()
        .filter(|(dof, _)| !strip.constrained.contains(dof))
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .expect("the strip has free degrees of freedom");

    let mut moved = strip.displacement.clone();
    moved[dof] += 4.0 * solved.bound * (2.0 * solved.strain_energy) / force;
    let off = strip.imbalance(&moved);

    assert!(
        off.relative() > off.bound,
        "a displacement moved off the solution still meets the bound: gap {:.3e}, bound {:.3e}",
        off.relative(),
        off.bound
    );
}
