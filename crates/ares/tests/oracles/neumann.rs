//! Neumann conditions: consistent nodal loads from a surface traction.
//!
//! A consistent nodal load is not "the traction split between the nodes" -
//! it is `integral(N_a t) dS`, and the two coincide only for linear elements
//! under a uniform traction. Two independent statics identities pin it: the
//! loads must carry the exact resultant **force** `t * A`, and the exact
//! resultant **moment** about any origin. Force alone does not distinguish an
//! equal split from an unequal one with the same total, so the moment is what
//! fixes the distribution.

use aequitas::systems::si::quantities::{Force, Length, Stress};
use ares::{InvalidBoundary, MisshapedLoad, TractionBoundary, TractionFacet};
use eunomia::RealField;

fn metres<const D: usize>(point: [f64; D]) -> [Length<f64>; D] {
    point.map(Length::from_base)
}

fn stress<const D: usize>(row: [f64; D]) -> [Stress<f64>; D] {
    row.map(Stress::from_base)
}

// ---------------------------------------------------------------------------
// Neumann: consistent nodal loads
// ---------------------------------------------------------------------------

#[test]
fn a_facet_measure_is_its_length_in_two_dimensions() {
    // A 3-4-5 edge, so the closed form is an exact integer.
    let nodes = [[1.0_f64, 2.0], [4.0, 6.0]].map(metres);
    assert_eq!(ares::boundary::facet_measure(&nodes).into_base(), 5.0);
}

#[test]
fn a_facet_measure_is_its_area_in_three_dimensions() {
    // A right triangle with legs 3 and 4 in a plane oblique to every axis, so
    // the Gram determinant is doing real work rather than reading off a
    // coordinate difference.
    let nodes = [[0.0_f64, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 4.0]].map(metres);
    assert_eq!(ares::boundary::facet_measure(&nodes).into_base(), 6.0);
}

#[test]
fn a_facet_measure_in_one_dimension_is_that_of_a_point() {
    // `D = 1` is the smallest admitted dimension: a facet is one node and has
    // no edge, so the Gram determinant is the empty determinant, 1, and the
    // empty factorial is 1.
    assert_eq!(
        ares::boundary::facet_measure(&[[Length::from_base(3.0_f64)]]).into_base(),
        1.0
    );
}

#[test]
fn a_traction_carries_its_exact_resultant_force() {
    // The first statics identity: sum of nodal loads == t * A.
    let nodes = [[0.0_f64, 0.0], [2.0, 0.0], [2.0, 3.0], [0.0, 3.0]].map(metres);
    // The right-hand edge, length 3.
    let traction = stress([1.7e6_f64, -0.4e6]);
    let facets = [TractionFacet::new([1, 2], traction)];
    let boundary = TractionBoundary::try_new(&facets, &nodes).expect("valid facet");

    let mut loads = [Force::from_base(0.0); 8];
    boundary
        .add_consistent_loads(&mut loads)
        .expect("well-shaped");

    for component in 0..2 {
        let total: f64 = (0..4)
            .map(|node| loads[node * 2 + component].into_base())
            .sum();
        let expected = traction[component].into_base() * 3.0;
        let tolerance = expected.abs() * f64::EPSILON * 8.0;
        assert!(
            (total - expected).abs() <= tolerance,
            "component {component}: resultant {total} != {expected}"
        );
    }
}

#[test]
fn a_traction_carries_its_exact_resultant_moment() {
    // The second, independent identity. A uniform traction acts through the
    // facet centroid, so `sum_a x_a (x) f_a` must equal `A * x_centroid (x) t`.
    // The force check above passes for any distribution with the right total;
    // this one fixes the distribution.
    let raw = [[0.0_f64, 0.0], [2.0, 0.0], [2.0, 3.0], [0.0, 3.0]];
    let nodes = raw.map(metres);
    let traction = stress([1.7e6_f64, -0.4e6]);
    let facets = [TractionFacet::new([1, 2], traction)];
    let boundary = TractionBoundary::try_new(&facets, &nodes).expect("valid facet");

    let mut loads = [Force::from_base(0.0); 8];
    boundary
        .add_consistent_loads(&mut loads)
        .expect("well-shaped");

    // Scalar moment about the origin: sum of (x f_y - y f_x).
    let moment: f64 = (0..4)
        .map(|node| {
            raw[node][0] * loads[node * 2 + 1].into_base()
                - raw[node][1] * loads[node * 2].into_base()
        })
        .sum();
    let centroid = [
        f64::midpoint(raw[1][0], raw[2][0]),
        f64::midpoint(raw[1][1], raw[2][1]),
    ];
    let expected =
        3.0 * (centroid[0] * traction[1].into_base() - centroid[1] * traction[0].into_base());
    let tolerance = expected.abs() * f64::EPSILON * 16.0;
    assert!(
        (moment - expected).abs() <= tolerance,
        "resultant moment {moment} != {expected}"
    );
}

#[test]
fn a_three_dimensional_traction_carries_its_exact_resultant() {
    let nodes = [
        [0.0_f64, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [0.0, 0.0, 4.0],
        [1.0, 5.0, 1.0],
    ]
    .map(metres);
    let traction = stress([0.0_f64, 2.5e6, 0.0]);
    let facets = [TractionFacet::new([0, 1, 2], traction)];
    let boundary = TractionBoundary::try_new(&facets, &nodes).expect("valid facet");

    let mut loads = [Force::from_base(0.0); 12];
    boundary
        .add_consistent_loads(&mut loads)
        .expect("well-shaped");

    let total: f64 = (0..4).map(|node| loads[node * 3 + 1].into_base()).sum();
    let expected = traction[1].into_base() * 6.0;
    assert!((total - expected).abs() <= expected.abs() * f64::EPSILON * 8.0);
    // Node 3 is not on the facet and must carry nothing.
    for component in 0..3 {
        assert_eq!(loads[3 * 3 + component].into_base(), 0.0);
    }
}

#[test]
fn a_traction_scales_with_the_facet_rather_than_the_node_count() {
    // The distinction between a traction and a force: doubling the facet
    // doubles the load. A load applied per node instead would not move.
    let short = [[0.0_f64, 0.0], [0.0, 1.0]].map(metres);
    let long = [[0.0_f64, 0.0], [0.0, 2.0]].map(metres);
    let traction = stress([3.0e5_f64, 0.0]);
    let facets = [TractionFacet::new([0, 1], traction)];

    let mut short_loads = [Force::from_base(0.0); 4];
    TractionBoundary::try_new(&facets, &short)
        .expect("valid")
        .add_consistent_loads(&mut short_loads)
        .expect("well-shaped");
    let mut long_loads = [Force::from_base(0.0); 4];
    TractionBoundary::try_new(&facets, &long)
        .expect("valid")
        .add_consistent_loads(&mut long_loads)
        .expect("well-shaped");

    let short_total: f64 = (0..2).map(|node| short_loads[node * 2].into_base()).sum();
    let long_total: f64 = (0..2).map(|node| long_loads[node * 2].into_base()).sum();
    assert!((long_total - 2.0 * short_total).abs() <= short_total.abs() * f64::EPSILON * 8.0);
}

#[test]
fn tractions_accumulate_rather_than_overwrite() {
    // Two facets sharing a node, plus a pre-existing body force. Assignment
    // instead of accumulation would drop every load but the last.
    let nodes = [[0.0_f64, 0.0], [1.0, 0.0], [2.0, 0.0]].map(metres);
    let traction = stress([0.0_f64, 1.0e5]);
    let facets = [
        TractionFacet::new([0, 1], traction),
        TractionFacet::new([1, 2], traction),
    ];
    let boundary = TractionBoundary::try_new(&facets, &nodes).expect("valid");

    let mut loads = [0.0_f64, 7.0, 0.0, 0.0, 0.0, 0.0].map(Force::from_base);
    boundary
        .add_consistent_loads(&mut loads)
        .expect("well-shaped");

    // Node 1 is shared, so it takes half of each facet: a full facet's worth.
    let expected_shared = traction[1].into_base() * 1.0;
    assert!((loads[3].into_base() - expected_shared).abs() <= expected_shared * f64::EPSILON * 8.0);
    // The pre-existing entry survived.
    assert!(
        (loads[1].into_base() - (7.0 + traction[1].into_base() / 2.0)).abs()
            <= traction[1].into_base() * f64::EPSILON * 8.0
    );
}

#[test]
fn an_invalid_traction_boundary_is_rejected() {
    let nodes = [[0.0_f64, 0.0], [1.0, 0.0]].map(metres);
    let facets = [TractionFacet::new([0, 5], stress([1.0_f64, 0.0]))];
    assert_eq!(
        TractionBoundary::try_new(&facets, &nodes).expect_err("node 5 is beyond the mesh"),
        InvalidBoundary::NodeOutOfRange {
            facet: 0,
            position: 1,
            node: 5,
            nodes: 2,
        }
    );

    let facets = [TractionFacet::new([0, 0], stress([1.0_f64, 0.0]))];
    assert_eq!(
        TractionBoundary::try_new(&facets, &nodes).expect_err("the facet has no length"),
        InvalidBoundary::DegenerateFacet { facet: 0 }
    );
}

// ---------------------------------------------------------------------------
// Assembly reads the nodes validation accepted (ADR 0002)
// ---------------------------------------------------------------------------

/// A length-2 edge under traction `(3, 1)`. Measure 2 shared by 2 nodes gives
/// each node exactly the traction, so every expected load is a small integer,
/// exact at `f32` and `f64`.
fn validated_edge<T: RealField>() -> ([[Length<T>; 2]; 2], [TractionFacet<T, 2>; 1]) {
    let zero = Length::from_base(T::from_f64(0.0));
    let nodes = [[zero, zero], [Length::from_base(T::from_f64(2.0)), zero]];
    let facets = [TractionFacet::new(
        [0, 1],
        [
            Stress::from_base(T::from_f64(3.0)),
            Stress::from_base(T::from_f64(1.0)),
        ],
    )];
    (nodes, facets)
}

fn assert_a_one_node_slice_cannot_reach_assembly<T: RealField>() {
    let (zero, one, three) = (T::from_f64(0.0), T::from_f64(1.0), T::from_f64(3.0));
    let (nodes, facets) = validated_edge::<T>();

    // A one-node slice can be named only at validation, which rejects it.
    assert_eq!(
        TractionBoundary::try_new(&facets, &nodes[..1])
            .expect_err("invariant: node 1 is beyond a one-node slice"),
        InvalidBoundary::NodeOutOfRange {
            facet: 0,
            position: 1,
            node: 1,
            nodes: 1,
        }
    );

    let boundary =
        TractionBoundary::try_new(&facets, &nodes).expect("invariant: the edge has length 2");
    // A load vector shaped for one node is refused before any write.
    let mut short = [Force::from_base(one); 2];
    assert_eq!(
        boundary.add_consistent_loads(&mut short),
        Err(MisshapedLoad {
            expected: 4,
            found: 2,
        })
    );
    assert_eq!(short.map(Force::<T>::into_base), [one; 2]);

    let mut loads = [Force::from_base(zero); 4];
    boundary
        .add_consistent_loads(&mut loads)
        .expect("invariant: four entries hold two 2-D nodes");
    assert_eq!(loads.map(Force::<T>::into_base), [three, one, three, one]);
}

#[test]
fn a_one_node_slice_cannot_reach_assembly() {
    assert_a_one_node_slice_cannot_reach_assembly::<f32>();
    assert_a_one_node_slice_cannot_reach_assembly::<f64>();
}

fn assert_coincident_nodes_cannot_zero_a_traction<T: RealField>() {
    let (zero, one, three) = (T::from_f64(0.0), T::from_f64(1.0), T::from_f64(3.0));
    let (nodes, facets) = validated_edge::<T>();

    // Coincident nodes span no length, so validation refuses them.
    let coincident = [[Length::from_base(zero), Length::from_base(zero)]; 2];
    assert_eq!(
        TractionBoundary::try_new(&facets, &coincident)
            .expect_err("invariant: coincident nodes span no length"),
        InvalidBoundary::DegenerateFacet { facet: 0 }
    );

    // Assembly measures the validated edge, so the full resultant arrives.
    let boundary =
        TractionBoundary::try_new(&facets, &nodes).expect("invariant: the edge has length 2");
    let mut loads = [Force::from_base(zero); 4];
    boundary
        .add_consistent_loads(&mut loads)
        .expect("invariant: four entries hold two 2-D nodes");
    assert_eq!(loads.map(Force::<T>::into_base), [three, one, three, one]);
}

#[test]
fn coincident_nodes_cannot_zero_a_traction() {
    assert_coincident_nodes_cannot_zero_a_traction::<f32>();
    assert_coincident_nodes_cannot_zero_a_traction::<f64>();
}
