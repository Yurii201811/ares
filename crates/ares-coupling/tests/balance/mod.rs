//! The bound a converged structural solve puts on `W - 2 U`.

use aequitas::systems::si::quantities::{Force, Length, Stress};
use ares::boundary::facet_measure;
use ares_coupling::StructuralPartition;
use eunomia::FloatElement;

use crate::fixture::{Fixture, moduli};

/// Spatial dimension of the strip fixture.
const D: usize = 2;

/// Roundings added to `n + F D` when the bound's own evaluation error is
/// stated.
///
/// Every term of [`work_balance_bound`] is a sum of non-negative products, so
/// its evaluation errs by at most `gamma_k` of the term for `k` the roundings
/// on its longest path: `n + 7` through the solver term (squares and sums,
/// root, product by the threshold, the difference `1 - gamma` and the quotient
/// by it, the two sums and the quotient by the work) and `F D + 8` through the
/// facet terms to the same sums and quotient; the strain term's path is
/// shorter. The measured gap adds a subtraction and a quotient and the
/// margin's own subtraction and quotient two more, so `k + 4` suffices:
/// `n + 11` and `F D + 12`. Counting `n + F D + 16` over-counts both, which is
/// valid because `gamma_k` increases with `k`.
const EVALUATION_ROUNDINGS: usize = 16;

/// What the bound reads from one coupling step.
struct WorkBalance<'a> {
    /// Node coordinates of the mesh.
    pub nodes: &'a [[f64; D]],
    /// The interface facets as node pairs.
    pub facets: &'a [[usize; D]],
    /// One traction per facet, `D` components each.
    pub traction: &'a [f64],
    /// The displacement state `u` the work and energy are read at.
    pub state: &'a [f64],
    /// `fl(K u)` from `internal_forces`.
    pub internal: &'a [f64],
    /// The computed interface work `W`.
    pub work: f64,
    /// The absolute residual threshold the solve met.
    pub threshold: f64,
}

/// `gamma_k = k u / (1 - k u)` for the unit roundoff of `f64`.
fn gamma(terms: usize) -> f64 {
    let terms = <f64 as FloatElement>::from_count(terms);
    let unit_roundoff = f64::EPSILON / 2.0;
    terms * unit_roundoff / (1.0 - terms * unit_roundoff)
}

/// The bound on `|W - 2 U| / |W|` that the solve's stopping rule implies.
///
/// `W` is [`StructuralPartition::interface_work`] and `U` is
/// [`StructuralPartition::strain_energy`]. Take every quantity below as the
/// exact value of the stored floats, `u` zero on the clamped dofs, and `m_f`
/// the facet measures that both routes read through `facet_measure`.
///
/// `W - 2 U` is not `u . (b - K u)` as computed: `W` is the facet integral
/// `sum_f t . (sum of u over f) m_f / D`, while the solve's `b` is the
/// assembled load. Four terms separate them.
///
/// 1. `W` against its exact value `W_ex = sum_f sum_i t_fi m_f / D
///    sum_(a in f) u_ai`: each term takes `D - 1` sums for the facet mean,
///    three roundings for `t m / D` and at most `F D - 1` sums into the
///    total, so `|W - W_ex| <= gamma_(D + 1 + F D) A` with `A = sum_f sum_i
///    |t_fi| m_f / D sum_(a in f) |u_ai|`.
/// 2. The assembled load `b` against `b_ex = sum_f t_fi m_f / D` at a node:
///    two roundings and at most `c - 1` sums for `c` facets at the node, so
///    `|u . b - W_ex| <= gamma_(c + 1) A`, since `u . b_ex = W_ex`.
/// 3. The solve: `u . f - u . b = -u . d` with `d = b - fl(K u)` on the free
///    rows, and `|d|_2 <= tau / (1 - gamma_(n+2))` for the threshold `tau`
///    (derived at the operator oracle's `energy_imbalance_bound`; `load` copies
///    `b` exactly because the prescribed displacements are zero).
/// 4. `2 U = S` against `u . f`: `n` products and sums, so `|S - u . f| <=
///    gamma_n sum |u_i f_i|`.
///
/// Adding them and dividing by `|W|`, then by `1 - gamma_(n + F D +
/// EVALUATION_ROUNDINGS)` for the evaluation:
///
/// ```text
/// ( |u| tau / (1 - gamma_(n+2)) + (gamma_(D+1+FD) + gamma_(c+1)) A
///     + gamma_n S_abs ) / |W|
/// ```
///
/// # Limits
///
/// `n >= 2`; `gamma_k` needs `k u < 1`; the products do not underflow or
/// overflow. The facet measure is the one `facet_measure` returns for the
/// facet's own coordinates, which both routes use, so its error is not part
/// of the bound.
fn work_balance_bound(inputs: &WorkBalance<'_>) -> f64 {
    let WorkBalance {
        nodes,
        facets,
        traction,
        state,
        internal,
        work,
        threshold,
    } = *inputs;
    let n = state.len();
    assert!(n >= 2, "the bound needs a sum and a root, so n >= 2");
    assert_eq!(
        internal.len(),
        n,
        "state and internal forces differ in length"
    );

    let norm = state.iter().map(|u| u * u).sum::<f64>().sqrt();
    let strain_abs: f64 = state.iter().zip(internal).map(|(u, f)| (u * f).abs()).sum();

    let (per_facet, _) = traction.as_chunks::<D>();
    let mut facet_abs = 0.0;
    let mut facets_at_node = vec![0_usize; nodes.len()];
    for (connectivity, value) in facets.iter().zip(per_facet) {
        let coordinates = connectivity.map(|node| nodes[node].map(Length::from_base));
        let share = facet_measure(&coordinates).into_base() / <f64 as FloatElement>::from_count(D);
        for (component, traction_component) in value.iter().enumerate() {
            let motion: f64 = connectivity
                .iter()
                .map(|node| state[node * D + component].abs())
                .sum();
            facet_abs += traction_component.abs() * share * motion;
        }
        for node in connectivity {
            facets_at_node[*node] += 1;
        }
    }
    let busiest = facets_at_node.into_iter().max().unwrap_or(0);
    let facet_count = facets.len();

    let solver = norm * threshold / (1.0 - gamma(n + 2));
    let assembly = (gamma(D + 1 + facet_count * D) + gamma(busiest + 1)) * facet_abs;
    let energy = gamma(n) * strain_abs;
    (solver + assembly + energy)
        / work.abs()
        / (1.0 - gamma(n + facet_count * D + EVALUATION_ROUNDINGS))
}

/// Assert `W = 2 U` within the bound the solve's threshold implies.
///
/// The traction does work `integral(t . u)`; the structure stores half of it
/// as strain energy, the other half being the work of the linear response.
/// `W = 2 U` for a linear elastic static solve, up to the residual the solve
/// stopped at and the rounding of the two routes, which
/// [`work_balance_bound`] derives.
pub fn assert_work_equals_twice_energy(
    fixture: &Fixture,
    partition: &StructuralPartition<'_, f64, 2, 3>,
    state: &[f64],
    traction: &[f64],
    threshold: f64,
) {
    let traction_typed: Vec<Stress<f64>> =
        traction.iter().copied().map(Stress::from_base).collect();
    let state_typed: Vec<Length<f64>> = state.iter().copied().map(Length::from_base).collect();
    let work = partition
        .interface_work(&traction_typed, &state_typed)
        .expect("well-shaped")
        .into_base();
    let energy = partition
        .strain_energy(&state_typed)
        .expect("well-shaped")
        .into_base();
    assert!(
        energy > 0.0,
        "the structure stored no energy, so the identity is satisfied trivially"
    );
    for condition in &fixture.clamped {
        let dof = condition.degree_of_freedom::<2>();
        assert!(
            state[dof].abs() <= 0.0,
            "clamped dof {dof} moved, so u . d has a reaction term"
        );
    }
    let mut internal = vec![Force::from_base(0.0); state.len()];
    partition
        .mesh()
        .internal_forces(&moduli(200e9, 0.3), &state_typed, &mut internal)
        .expect("well-shaped");
    let internal: Vec<f64> = internal.into_iter().map(Force::into_base).collect();
    let bound = work_balance_bound(&WorkBalance {
        nodes: &fixture.nodes,
        facets: &fixture.interface_facets,
        traction,
        state,
        internal: &internal,
        work,
        threshold,
    });

    let relative = (work - 2.0 * energy).abs() / work.abs();
    assert!(
        relative <= bound,
        "interface work {work:.6e} and strain energy {energy:.6e} violate W = 2U by \
         {relative:.3e} relative, above the {bound:.3e} the solve's threshold allows"
    );
}

/// Roundings that separate the bound from the `f64` hand value.
///
/// On the hand inputs below every sum is exact and the gamma products, the
/// two sums, the quotient by the work and the evaluation margin are the only
/// roundings: at most nine on any path. The reference is evaluated in `f64`
/// as well, so the difference is at most twice that.
const HAND_PATH_ROUNDINGS: f64 = 2.0 * 9.0;

/// One unit facet along `x` on a 2048-dof state whose only motion is node 0
/// at `motion`, with `f = (1, 1, 0, ...)` and `n = 2048`, `F D = 2`, `c = 1`.
///
/// At `motion = (3, 4)` and traction `(2, 4)` the quantities are `|u| = 5`,
/// `A = 2 * 0.5 * 3 + 4 * 0.5 * 4 = 11`, `S_abs = 3 + 4 = 7` and `W = 11`.
fn hand_bound(threshold: f64, motion: [f64; 2], traction: [f64; 2], work: f64) -> f64 {
    let mut state = vec![0.0; 2048];
    state[..2].copy_from_slice(&motion);
    let mut internal = vec![0.0; 2048];
    internal[..2].copy_from_slice(&[1.0, 1.0]);
    work_balance_bound(&WorkBalance {
        nodes: &[[0.0, 0.0], [1.0, 0.0]],
        facets: &[[0, 1]],
        traction: &traction,
        state: &state,
        internal: &internal,
        work,
        threshold,
    })
}

fn assert_hand_value(got: f64, expected: f64) {
    let difference = (got - expected).abs() / expected;
    assert!(
        difference <= HAND_PATH_ROUNDINGS * f64::EPSILON / 2.0,
        "the bound {got:e} differs from the hand value {expected:e} by {difference:.3e} relative"
    );
}

#[test]
fn the_solver_term_follows_the_hand_evaluated_expression() {
    // |u| tau = 2.5 over 1 - gamma_2050, plus the facet and strain terms, over
    // W = 11 and the margin 1 - gamma_2066.
    let expected = (2.5 / (1.0 - gamma(2050)) + (gamma(5) + gamma(2)) * 11.0 + gamma(2048) * 7.0)
        / 11.0
        / (1.0 - gamma(2066));
    assert_hand_value(hand_bound(0.5, [3.0, 4.0], [2.0, 4.0], 11.0), expected);
}

#[test]
fn the_rounding_terms_follow_the_hand_evaluated_expression() {
    // A zero threshold leaves the three rounding terms: gamma_5 and gamma_2
    // on A = 11 (facet work and assembled load) and gamma_2048 on S_abs = 7.
    let expected = ((gamma(5) + gamma(2)) * 11.0 + gamma(2048) * 7.0) / 11.0 / (1.0 - gamma(2066));
    assert_hand_value(hand_bound(0.0, [3.0, 4.0], [2.0, 4.0], 11.0), expected);
}

#[test]
fn the_bound_reads_magnitudes_of_mixed_sign_quantities() {
    // Signs change none of |u|, A, S_abs or |W|: u = (3, -4) gives u f = (3,
    // -4), traction (2, -4) gives the facet terms 3 and -8 before the
    // magnitude, and W = -11. The bound equals the all-positive case.
    let expected = ((gamma(5) + gamma(2)) * 11.0 + gamma(2048) * 7.0) / 11.0 / (1.0 - gamma(2066));
    assert_hand_value(hand_bound(0.0, [3.0, -4.0], [2.0, -4.0], -11.0), expected);
}
