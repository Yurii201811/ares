//! Measures whose dimension is fixed by the spatial dimension `D`.
//!
//! Aequitas names [`Length`](aequitas::systems::si::quantities::Length),
//! [`Area`](aequitas::systems::si::quantities::Area) and
//! [`Volume`](aequitas::systems::si::quantities::Volume), and it raises a
//! quantity to a type-level integer power. It does not index that power by a
//! const `usize`. Each simplex dimension this crate integrates therefore
//! names the quantity `D` selects.
//!
//! Node coordinates use [`aequitas::systems::si::quantities::Length`]. An
//! affine position, distinct from a displacement, is still open.
// TODO(aequitas#212): replace coordinate `Length` with an affine position.

use aequitas::Quantity;
use aequitas::dimension::DivideDimension;
use aequitas::systems::si::dimensions::{self, Area as AreaDimension, Force as ForceDimension};
use aequitas::systems::si::quantities::{Area, Dimensionless, Length, Volume};

/// Base values of one quantity row, in order.
#[must_use]
pub(crate) fn bases<T: Copy, D, const N: usize>(row: &[Quantity<T, D>; N]) -> [T; N] {
    core::array::from_fn(|index| *row[index].as_base())
}

/// Wrap base values as dimensionless components.
#[must_use]
pub(crate) fn dimensionless_row<T: Copy, const N: usize>(row: &[T; N]) -> [Dimensionless<T>; N] {
    core::array::from_fn(|index| Dimensionless::from_base(row[index]))
}

/// Force per unit length, the marker-free quotient `Force / Length`.
///
/// Same exponents as surface tension, and not that quantity: a line traction
/// is not a surface tension.
pub type ForcePerLength<T = f64> =
    Quantity<T, <ForceDimension as DivideDimension<dimensions::Length>>::Output>;

/// Force per unit area. Dimensionally pressure, the quotient `Force / Area`.
pub type ForcePerArea<T = f64> =
    Quantity<T, <ForceDimension as DivideDimension<AreaDimension>>::Output>;

/// Force per unit volume. Dimensionally a pressure gradient, the quotient
/// `Force / Volume`.
pub type ForcePerVolume<T = f64> =
    Quantity<T, <ForceDimension as DivideDimension<dimensions::Volume>>::Output>;

/// Marker for the spatial dimension `D` in measure bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dim<const D: usize>;

/// Cell content: length, area or volume.
pub trait CellContent<T: Copy> {
    /// Measure of a `D`-simplex.
    type Measure;

    /// Wrap a base-unit scalar as this measure.
    fn from_base(value: T) -> Self::Measure;

    /// Borrow the base-unit scalar.
    fn to_base(value: &Self::Measure) -> T;
}

/// Facet content: the `(D - 1)`-measure of a simplex facet.
pub trait FacetContent<T: Copy> {
    /// Measure of a facet of a `D`-simplex.
    type Measure;

    /// Wrap a base-unit scalar as this measure.
    fn from_base(value: T) -> Self::Measure;

    /// Borrow the base-unit scalar.
    fn to_base(value: &Self::Measure) -> T;
}

/// Body-force density: force per unit cell content.
pub trait BodyForce<T: Copy> {
    /// Force divided by the cell measure.
    type Density: Copy;

    /// Wrap a base-unit scalar as this density.
    fn from_base(value: T) -> Self::Density;

    /// Borrow the base-unit scalar.
    fn to_base(value: &Self::Density) -> T;
}

impl<T: Copy> CellContent<T> for Dim<1> {
    type Measure = Length<T>;

    fn from_base(value: T) -> Self::Measure {
        Length::from_base(value)
    }

    fn to_base(value: &Self::Measure) -> T {
        *value.as_base()
    }
}

impl<T: Copy> CellContent<T> for Dim<2> {
    type Measure = Area<T>;

    fn from_base(value: T) -> Self::Measure {
        Area::from_base(value)
    }

    fn to_base(value: &Self::Measure) -> T {
        *value.as_base()
    }
}

impl<T: Copy> CellContent<T> for Dim<3> {
    type Measure = Volume<T>;

    fn from_base(value: T) -> Self::Measure {
        Volume::from_base(value)
    }

    fn to_base(value: &Self::Measure) -> T {
        *value.as_base()
    }
}

impl<T: Copy> FacetContent<T> for Dim<1> {
    type Measure = Dimensionless<T>;

    fn from_base(value: T) -> Self::Measure {
        Dimensionless::from_base(value)
    }

    fn to_base(value: &Self::Measure) -> T {
        *value.as_base()
    }
}

impl<T: Copy> FacetContent<T> for Dim<2> {
    type Measure = Length<T>;

    fn from_base(value: T) -> Self::Measure {
        Length::from_base(value)
    }

    fn to_base(value: &Self::Measure) -> T {
        *value.as_base()
    }
}

impl<T: Copy> FacetContent<T> for Dim<3> {
    type Measure = Area<T>;

    fn from_base(value: T) -> Self::Measure {
        Area::from_base(value)
    }

    fn to_base(value: &Self::Measure) -> T {
        *value.as_base()
    }
}

impl<T: Copy> BodyForce<T> for Dim<1> {
    type Density = ForcePerLength<T>;

    fn from_base(value: T) -> Self::Density {
        Quantity::from_base(value)
    }

    fn to_base(value: &Self::Density) -> T {
        *value.as_base()
    }
}

impl<T: Copy> BodyForce<T> for Dim<2> {
    type Density = ForcePerArea<T>;

    fn from_base(value: T) -> Self::Density {
        Quantity::from_base(value)
    }

    fn to_base(value: &Self::Density) -> T {
        *value.as_base()
    }
}

impl<T: Copy> BodyForce<T> for Dim<3> {
    type Density = ForcePerVolume<T>;

    fn from_base(value: T) -> Self::Density {
        Quantity::from_base(value)
    }

    fn to_base(value: &Self::Density) -> T {
        *value.as_base()
    }
}
