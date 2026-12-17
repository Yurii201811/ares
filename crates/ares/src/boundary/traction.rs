use aequitas::systems::si::quantities::{Force, Length, Stress};
use eunomia::{NumericElement, RealField};

use crate::element::leading_determinant;
use crate::measure::{Dim, FacetContent};

/// A uniform traction applied over one boundary facet.
///
/// A facet of a `D`-simplex is a `(D - 1)`-simplex with exactly `D` nodes — an
/// edge in 2-D, a triangle in 3-D — so both arrays are `D` long and the shape
/// needs no further parameter.
///
/// `D` is at least 1; see [`facet_measure`] for the contract.
///
/// `traction` is force per unit area (per unit length in 2-D): a stress, not a
/// force. The distinction is the one Neumann conditions are usually got wrong
/// on, because the two differ by the facet measure and a small mesh makes the
/// error look like a modelling choice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TractionFacet<T, const D: usize> {
    nodes: [usize; D],
    traction: [Stress<T>; D],
}

impl<T, const D: usize> TractionFacet<T, D> {
    /// Apply `traction` uniformly over the facet spanned by `nodes`.
    ///
    /// Components are [`Stress`]. In 2-D the formulation is per unit thickness,
    /// and the base value is the force-per-length the kernel already used; the
    /// marker is still stress, which is the traction semantic of the balance.
    #[must_use]
    pub const fn new(nodes: [usize; D], traction: [Stress<T>; D]) -> Self {
        Self { nodes, traction }
    }

    /// The facet's nodes.
    #[must_use]
    pub const fn nodes(&self) -> &[usize; D] {
        &self.nodes
    }

    /// The applied traction.
    #[must_use]
    pub const fn traction(&self) -> &[Stress<T>; D] {
        &self.traction
    }
}

/// The `(D - 1)`-measure of a facet: length in 2-D, area in 3-D.
///
/// Computed as `sqrt(det(E^T E)) / (D - 1)!` from the facet's edge matrix `E`,
/// whose `D - 1` columns are `x_i - x_0`. The Gram determinant is the general
/// form of the cross-product magnitude that gives a triangle's area and the
/// edge-length that gives a segment's, so one expression covers both
/// dimensions instead of a match on `D`.
///
/// # Dimension
///
/// `D` is at least 1: the facet of a `D`-simplex has `D - 1` edges, and a
/// space with no coordinate has no simplex to bound. `D = 0` is rejected when
/// the function is instantiated, so it is a compile error and not a run-time
/// panic, and the same holds for every caller that reaches this function with
/// `D = 0`:
///
/// ```compile_fail
/// use aequitas::systems::si::quantities::Length;
/// let nodes: [[Length<f64>; 0]; 0] = [];
/// let _ = ares::boundary::facet_measure(&nodes);
/// ```
#[must_use]
pub fn facet_measure<T: RealField, const D: usize>(
    nodes: &[[Length<T>; D]; D],
) -> <Dim<D> as FacetContent<T>>::Measure
where
    Dim<D>: FacetContent<T>,
{
    <Dim<D> as FacetContent<T>>::from_base(facet_measure_base(nodes))
}

/// Base-unit facet measure. [`facet_measure`] retags this value.
#[must_use]
pub fn facet_measure_base<T: RealField, const D: usize>(nodes: &[[Length<T>; D]; D]) -> T {
    const { assert!(D >= 1, "a facet needs at least one spatial dimension") }
    let nodes = core::array::from_fn::<[T; D], D, _>(|node| {
        core::array::from_fn::<T, D, _>(|axis| *nodes[node][axis].as_base())
    });
    let edges = D - 1;

    // Column `i` is `x_{i+1} - x_0`; only the leading `edges` columns are used.
    let mut edge = [[<T as NumericElement>::ZERO; D]; D];
    for (column, node) in nodes.iter().skip(1).enumerate() {
        for (row, target) in edge.iter_mut().enumerate() {
            target[column] = node[row] - nodes[0][row];
        }
    }

    // Gram matrix G[i][j] = e_i . e_j, again in the leading block.
    let mut gram = [[<T as NumericElement>::ZERO; D]; D];
    for i in 0..edges {
        for j in 0..edges {
            let mut sum = <T as NumericElement>::ZERO;
            for row in &edge {
                sum += row[i] * row[j];
            }
            gram[i][j] = sum;
        }
    }

    let mut factorial = <T as NumericElement>::ONE;
    let mut term = <T as NumericElement>::ONE;
    for _ in 1..=edges {
        factorial *= term;
        term += <T as NumericElement>::ONE;
    }
    let squared = leading_determinant(&gram, edges);
    if squared > <T as NumericElement>::ZERO {
        squared.sqrt() / factorial
    } else {
        // A Gram determinant is non-negative in exact arithmetic, so a
        // non-positive value is a collapsed facet rather than a signed one.
        // Returning zero keeps the caller's rejection test a comparison
        // instead of a `NaN` check.
        <T as NumericElement>::ZERO
    }
}

/// A validated set of traction facets bound to the nodes it was validated on.
///
/// The boundary borrows both the facets and the node coordinates, so assembly
/// reads exactly the geometry that validation accepted (ADR 0002). Assembly
/// cannot be handed a different node slice:
///
/// ```compile_fail
/// use ares::{MisshapedLoad, TractionBoundary, TractionFacet};
/// use aequitas::systems::si::quantities::{Length, Stress};
/// let nodes = [
///     [Length::from_base(0.0_f64), Length::from_base(0.0)],
///     [Length::from_base(1.0), Length::from_base(0.0)],
/// ];
/// let facets = [TractionFacet::new(
///     [0, 1],
///     [Stress::from_base(2.0), Stress::from_base(0.0)],
/// )];
/// let Ok(boundary) = TractionBoundary::try_new(&facets, &nodes) else {
///     return Ok(());
/// };
/// let foreign = [[Length::from_base(0.0_f64), Length::from_base(0.0)]];
/// let mut loads = [0.0; 2];
/// boundary.add_consistent_loads(&foreign, &mut loads)?;
/// Ok::<(), MisshapedLoad>(())
/// ```
///
/// and the validated nodes cannot change while the boundary is in use:
///
/// ```compile_fail
/// use aequitas::systems::si::quantities::{Length, Stress};
/// use ares::{MisshapedLoad, TractionBoundary, TractionFacet};
/// let mut nodes = [
///     [Length::from_base(0.0_f64), Length::from_base(0.0)],
///     [Length::from_base(1.0), Length::from_base(0.0)],
/// ];
/// let facets = [TractionFacet::new(
///     [0, 1],
///     [Stress::from_base(2.0), Stress::from_base(0.0)],
/// )];
/// let Ok(boundary) = TractionBoundary::try_new(&facets, &nodes) else {
///     return Ok(());
/// };
/// nodes[1] = [Length::from_base(0.0), Length::from_base(0.0)];
/// let mut loads = [aequitas::systems::si::quantities::Force::from_base(0.0); 4];
/// boundary.add_consistent_loads(&mut loads)?;
/// Ok::<(), MisshapedLoad>(())
/// ```
///
/// `D` is at least 1 ([`facet_measure`]); a boundary in zero dimensions does
/// not compile, although [`TractionBoundary::try_new`] would otherwise accept
/// it:
///
/// ```compile_fail
/// use ares::TractionBoundary;
/// let nodes: [[aequitas::systems::si::quantities::Length<f64>; 0]; 0] = [];
/// let _ = TractionBoundary::<f64, 0>::try_new(&[], &nodes);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct TractionBoundary<'bc, T, const D: usize> {
    facets: &'bc [TractionFacet<T, D>],
    nodes: &'bc [[Length<T>; D]],
}

impl<'bc, T: RealField, const D: usize> TractionBoundary<'bc, T, D> {
    /// Validate facets against a mesh's nodes and keep both borrowed.
    ///
    /// Changed geometry needs a new boundary: the borrow forbids mutating
    /// `nodes` while this one lives.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidBoundary`] for a node outside the mesh, a repeated
    /// node within one facet, or a facet with no measure — each of which would
    /// otherwise contribute a load that is silently zero or infinite.
    pub fn try_new(
        facets: &'bc [TractionFacet<T, D>],
        nodes: &'bc [[Length<T>; D]],
    ) -> Result<Self, InvalidBoundary> {
        for (facet, description) in facets.iter().enumerate() {
            for (position, node) in description.nodes.iter().enumerate() {
                if *node >= nodes.len() {
                    return Err(InvalidBoundary::NodeOutOfRange {
                        facet,
                        position,
                        node: *node,
                        nodes: nodes.len(),
                    });
                }
            }

            let mut coordinates = [[Length::from_base(<T as NumericElement>::ZERO); D]; D];
            for (slot, node) in coordinates.iter_mut().zip(description.nodes.iter()) {
                *slot = nodes[*node];
            }
            let measure = facet_measure_base(&coordinates);
            if !measure.is_finite() {
                return Err(InvalidBoundary::NonFiniteFacet { facet });
            }
            if measure <= <T as NumericElement>::ZERO {
                return Err(InvalidBoundary::DegenerateFacet { facet });
            }
        }
        Ok(Self { facets, nodes })
    }

    /// The facets, in the order given.
    #[must_use]
    pub const fn facets(&self) -> &'bc [TractionFacet<T, D>] {
        self.facets
    }

    /// Add the consistent nodal loads for every facet into `loads`.
    ///
    /// Adds rather than assigns, so tractions compose with a body force and
    /// with each other.
    ///
    /// # The load a facet contributes
    ///
    /// For linear shape functions on a `(D - 1)`-simplex,
    /// `integral(N_a) dS = measure / D` for each of the `D` facet nodes, so a
    /// uniform traction distributes equally:
    ///
    /// ```text
    /// f_a = t * measure / D
    /// ```
    ///
    /// Equal distribution is a property of *linear* elements and a uniform
    /// traction, not a simplification. A quadratic element's consistent load
    /// is famously unequal — and negative at the corners — which is why this
    /// is derived from the shape-function integral rather than assumed to be
    /// "the traction split between the nodes".
    ///
    /// # Errors
    ///
    /// Returns [`MisshapedLoad`], and writes nothing, when `loads` is not the
    /// validated node count times `D` long.
    ///
    /// # Examples
    ///
    /// ```
    /// use ares::{MisshapedLoad, TractionBoundary, TractionFacet};
    /// // A unit edge splits its traction equally between its two nodes.
    /// use aequitas::systems::si::quantities::{Force, Length, Stress};
    /// let nodes = [
    ///     [Length::from_base(0.0), Length::from_base(0.0)],
    ///     [Length::from_base(1.0), Length::from_base(0.0)],
    /// ];
    /// let facets = [TractionFacet::new(
    ///     [0, 1],
    ///     [Stress::from_base(2.0), Stress::from_base(0.0)],
    /// )];
    /// let Ok(boundary) = TractionBoundary::try_new(&facets, &nodes) else {
    ///     return Ok(());
    /// };
    /// let mut loads = [Force::from_base(0.0); 4];
    /// boundary.add_consistent_loads(&mut loads)?;
    /// assert_eq!(
    ///     loads.map(|load| load.into_base()),
    ///     [1.0, 0.0, 1.0, 0.0]
    /// );
    /// Ok::<(), MisshapedLoad>(())
    /// ```
    pub fn add_consistent_loads(&self, loads: &mut [Force<T>]) -> Result<(), MisshapedLoad> {
        let expected = self.nodes.len() * D;
        if loads.len() != expected {
            return Err(MisshapedLoad {
                expected,
                found: loads.len(),
            });
        }

        let mut divisor = <T as NumericElement>::ZERO;
        for _ in 0..D {
            divisor += <T as NumericElement>::ONE;
        }

        let (nodal, _) = loads.as_chunks_mut::<D>();
        for facet in self.facets {
            let mut coordinates = [[Length::from_base(<T as NumericElement>::ZERO); D]; D];
            for (slot, node) in coordinates.iter_mut().zip(facet.nodes.iter()) {
                *slot = self.nodes[*node];
            }
            let share = facet_measure_base(&coordinates) / divisor;
            for node in &facet.nodes {
                for (slot, component) in nodal[*node].iter_mut().zip(facet.traction.iter()) {
                    *slot = Force::from_base(*slot.as_base() + *component.as_base() * share);
                }
            }
        }
        Ok(())
    }
}

/// A traction boundary that does not describe the mesh it loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InvalidBoundary {
    /// A facet names a node the mesh does not have.
    NodeOutOfRange {
        /// Offending facet.
        facet: usize,
        /// Position within that facet.
        position: usize,
        /// The out-of-range node.
        node: usize,
        /// Nodes the mesh has.
        nodes: usize,
    },
    /// A facet has no measure, so it would carry no load however large its
    /// traction.
    DegenerateFacet {
        /// Offending facet.
        facet: usize,
    },
    /// A facet's coordinates are not finite.
    NonFiniteFacet {
        /// Offending facet.
        facet: usize,
    },
}

impl core::fmt::Display for InvalidBoundary {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NodeOutOfRange {
                facet,
                position,
                node,
                nodes,
            } => write!(
                formatter,
                "facet {facet} position {position} names node {node}, but the mesh has {nodes}"
            ),
            Self::DegenerateFacet { facet } => {
                write!(formatter, "facet {facet} has no measure")
            }
            Self::NonFiniteFacet { facet } => {
                write!(formatter, "facet {facet} has a measure that is not finite")
            }
        }
    }
}

impl core::error::Error for InvalidBoundary {}

/// A load vector whose length does not match the mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MisshapedLoad {
    /// Degrees of freedom the mesh has.
    pub expected: usize,
    /// Length supplied.
    pub found: usize,
}

impl core::fmt::Display for MisshapedLoad {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            formatter,
            "the load vector has {} entries, but the mesh has {} degrees of freedom",
            self.found, self.expected
        )
    }
}

impl core::error::Error for MisshapedLoad {}
