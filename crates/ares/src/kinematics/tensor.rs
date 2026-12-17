use aequitas::Quantity;
use aequitas::dimension::MultiplyDimension;
use eunomia::{NumericElement, RealField};

/// Scalar algebra a symmetric tensor needs, for a raw field or a quantity.
///
/// The operations are the ones [`SymmetricTensor`] already performs on a
/// [`RealField`]. Quantity components use the same formulas on their base
/// values, so a tensor of stresses symmetrises as the raw tensor did.
pub(crate) trait TensorComponent: Copy + PartialEq + core::fmt::Debug {
    /// Scalar the component scales by. A raw field is its own scalar.
    type Scalar: Copy + NumericElement;
    /// Product of two components. A raw field multiplies to itself.
    type Product: Copy;

    /// Additive identity.
    fn component_zero() -> Self;
    /// Add two components.
    fn component_add(self, rhs: Self) -> Self;
    /// Subtract two components.
    fn component_sub(self, rhs: Self) -> Self;
    /// Scale by a dimensionless scalar.
    fn scale(self, factor: Self::Scalar) -> Self;
    /// Product of two components.
    fn component_mul(self, rhs: Self) -> Self::Product;
    /// Divide by a dimensionless scalar.
    fn div_scalar(self, denominator: Self::Scalar) -> Self;
    /// Additive identity of a product accumulator.
    fn product_zero() -> Self::Product;
    /// Whether `self` is an infinite magnitude, the overflow sentinel the
    /// symmetriser splits around.
    fn magnitude_is_infinite(self) -> bool;
    /// Add two products. Quantity addition is bounded on a private trait, so
    /// the tensor owns the accumulator step.
    fn add_product(accumulator: Self::Product, term: Self::Product) -> Self::Product;
}

macro_rules! raw_tensor_component {
    ($($scalar:ty),+ $(,)?) => {$(
        impl TensorComponent for $scalar {
            type Scalar = Self;
            type Product = Self;

            fn component_zero() -> Self {
                <Self as NumericElement>::ZERO
            }

            fn component_add(self, rhs: Self) -> Self {
                self + rhs
            }

            fn component_sub(self, rhs: Self) -> Self {
                self - rhs
            }

            fn scale(self, factor: Self::Scalar) -> Self {
                self * factor
            }

            fn component_mul(self, rhs: Self) -> Self::Product {
                self * rhs
            }

            fn div_scalar(self, denominator: Self::Scalar) -> Self {
                self / denominator
            }

            fn product_zero() -> Self::Product {
                <Self as NumericElement>::ZERO
            }

            fn magnitude_is_infinite(self) -> bool {
                self.abs() == <Self as NumericElement>::INFINITY
            }

            fn add_product(accumulator: Self::Product, term: Self::Product) -> Self::Product {
                accumulator + term
            }
        }
    )+};
}

raw_tensor_component!(f32, f64);

impl<T, D> TensorComponent for Quantity<T, D>
where
    T: RealField,
    D: MultiplyDimension<D>,
{
    type Scalar = T;
    type Product = Quantity<T, <D as MultiplyDimension<D>>::Output>;

    fn component_zero() -> Self {
        Quantity::from_base(<T as NumericElement>::ZERO)
    }

    fn component_add(self, rhs: Self) -> Self {
        // Base-unit addition. Quantity's `Add` is bounded on a private trait,
        // so the tensor spells the same operation on the stored scalars.
        Quantity::from_base(*self.as_base() + *rhs.as_base())
    }

    fn component_sub(self, rhs: Self) -> Self {
        Quantity::from_base(*self.as_base() - *rhs.as_base())
    }

    fn scale(self, factor: Self::Scalar) -> Self {
        Quantity::from_base(*self.as_base() * factor)
    }

    fn component_mul(self, rhs: Self) -> Self::Product {
        Quantity::from_base(*self.as_base() * *rhs.as_base())
    }

    fn div_scalar(self, denominator: Self::Scalar) -> Self {
        Quantity::from_base(*self.as_base() / denominator)
    }

    fn product_zero() -> Self::Product {
        Quantity::from_base(<T as NumericElement>::ZERO)
    }

    fn magnitude_is_infinite(self) -> bool {
        self.as_base().abs() == <T as NumericElement>::INFINITY
    }

    fn add_product(accumulator: Self::Product, term: Self::Product) -> Self::Product {
        Quantity::from_base(*accumulator.as_base() + *term.as_base())
    }
}

/// A symmetric second-order tensor in `D` dimensions.
///
/// # Full storage rather than Voigt
///
/// The `D(D+1)/2` independent components would fit a Voigt vector, and this
/// stores the full `D x D` array instead — nine scalars for a 3-D tensor
/// rather than six.
///
/// The three saved scalars are not worth the bug class they buy. Voigt
/// notation carries a factor of two on its shear entries that differs between
/// strain and stress, and every mixed operation has to remember which
/// convention each operand is in. That factor is the classic silent error in
/// elasticity code: it produces a stiffness that is wrong only in shear, which
/// a uniaxial test never exercises and a converged solve never reveals.
///
/// Full storage makes the tensor algebra literal. `D` is at most three here,
/// so the storage difference is three scalars per tensor.
///
/// # Symmetry
///
/// Symmetry is a construction invariant, not a checked property: the
/// constructors either symmetrise their input or build from components that
/// cannot be asymmetric. There is no way to write an off-diagonal pair
/// independently.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SymmetricTensor<T, const D: usize> {
    components: [[T; D]; D],
}

#[allow(
    private_bounds,
    private_interfaces,
    reason = "TensorComponent is the tensor's scalar algebra, not a caller-facing quantity"
)]
impl<T: TensorComponent, const D: usize> SymmetricTensor<T, D> {
    /// The zero tensor.
    #[must_use]
    pub fn zero() -> Self {
        Self {
            components: [[T::component_zero(); D]; D],
        }
    }

    /// Symmetrise a general second-order tensor: `(A + A^T) / 2`.
    ///
    /// # Theorem
    ///
    /// For antisymmetric `A`, where `A[j][i] == -A[i][j]`, every entry of the
    /// result is `(a + (-a)) / 2`. In IEEE-754 arithmetic `a + (-a)` is
    /// exactly `+0.0` for every finite `a`, so the result is **exactly** zero,
    /// not merely small.
    ///
    /// That exactness is what makes an infinitesimal rigid rotation produce
    /// exactly zero strain, which is asserted rather than approximated in the
    /// rigid-body test.
    #[inline]
    #[must_use]
    pub fn from_symmetrised(general: &[[T; D]; D]) -> Self {
        let one = <T::Scalar as NumericElement>::ONE;
        let half = one / (one + one);
        let mut components = *general;
        for (i, row) in general.iter().enumerate() {
            for (j, &upper) in row.iter().enumerate().skip(i + 1) {
                let lower = general[j][i];
                let sum = upper.component_add(lower);
                // A finite sum preserves subnormal ties. If finite operands
                // overflow their sum, both can be halved exactly.
                let mean = if sum.magnitude_is_infinite() {
                    upper.scale(half).component_add(lower.scale(half))
                } else {
                    sum.scale(half)
                };
                components[i][j] = mean;
                components[j][i] = mean;
            }
        }
        Self { components }
    }

    /// Build directly from an array that is already symmetric.
    ///
    /// # Errors
    ///
    /// Returns [`AsymmetricInput`] naming the first `(i, j)` whose transpose
    /// entry differs. Rejecting rather than silently symmetrising keeps a
    /// caller from believing an asymmetric tensor round-trips.
    pub fn try_from_components(components: [[T; D]; D]) -> Result<Self, AsymmetricInput>
    where
        T: PartialEq,
    {
        for (i, row) in components.iter().enumerate() {
            for (j, entry) in row.iter().enumerate() {
                if *entry != components[j][i] {
                    return Err(AsymmetricInput { row: i, column: j });
                }
            }
        }
        Ok(Self { components })
    }

    /// The spatial dimension as a scalar, built by repeated addition.
    ///
    /// `D as f64` would be a lossy-cast lint and a needless one: summing `ONE`
    /// `D` times is exact for every dimension a tensor is written in, and does
    /// not depend on the target's `usize` width.
    #[must_use]
    fn dimension() -> T::Scalar {
        let mut count = <T::Scalar as NumericElement>::ZERO;
        for _ in 0..D {
            count += <T::Scalar as NumericElement>::ONE;
        }
        count
    }

    /// Trace, the first invariant `tr(A) = sum A[i][i]`.
    #[must_use]
    pub fn trace(&self) -> T {
        let mut sum = T::component_zero();
        for (i, row) in self.components.iter().enumerate() {
            sum = sum.component_add(row[i]);
        }
        sum
    }

    /// Deviatoric part `A - tr(A)/D * I`, which is trace-free.
    #[must_use]
    pub fn deviator(&self) -> Self {
        let mut components = self.components;
        let mean = self.trace().div_scalar(Self::dimension());
        for (i, row) in components.iter_mut().enumerate() {
            row[i] = row[i].component_sub(mean);
        }
        Self { components }
    }

    /// Double contraction `A : B = sum_ij A[i][j] B[i][j]`.
    ///
    /// The energy pairing between a stress and a strain. The product type is
    /// an associated type of a crate-private trait, so this stays `pub(crate)`
    /// and the public methods below name the concrete result.
    #[must_use]
    pub(crate) fn contract(&self, other: &Self) -> T::Product {
        let mut sum = T::product_zero();
        for (row, other_row) in self.components.iter().zip(other.components.iter()) {
            for (entry, other_entry) in row.iter().zip(other_row.iter()) {
                sum = T::add_product(sum, entry.component_mul(*other_entry));
            }
        }
        sum
    }

    /// Borrow the full component array.
    #[must_use]
    pub const fn components(&self) -> &[[T; D]; D] {
        &self.components
    }
}

macro_rules! raw_double_dot {
    ($($scalar:ty),+ $(,)?) => {$(
        impl<const D: usize> SymmetricTensor<$scalar, D> {
            /// Double contraction `A : B = sum_ij A[i][j] B[i][j]`.
            #[must_use]
            pub fn double_dot(&self, other: &Self) -> $scalar {
                self.contract(other)
            }
        }
    )+};
}

raw_double_dot!(f32, f64);

impl<T, D, const N: usize> SymmetricTensor<Quantity<T, D>, N>
where
    T: RealField,
    D: MultiplyDimension<D>,
{
    /// Double contraction `A : B = sum_ij A[i][j] B[i][j]`.
    ///
    /// The product of two components of dimension `D` is `D × D`. A
    /// dimensionless tensor therefore contracts to a dimensionless scalar,
    /// and a stress tensor contracts to a stress squared.
    #[must_use]
    pub fn double_dot(&self, other: &Self) -> Quantity<T, <D as MultiplyDimension<D>>::Output> {
        self.contract(other)
    }
}

impl<T: Copy, const D: usize> SymmetricTensor<T, D> {
    /// One component in the tensor's own unit.
    ///
    /// The tensor is unit-agnostic: callers interpret the value through the
    /// wrapper type (`SmallStrain` is dimensionless, `CauchyStress` is Pa),
    /// so this deliberately returns the raw scalar rather than asserting a
    /// unit the tensor cannot know.
    ///
    /// Returns `None` when either index is outside the tensor.
    #[must_use]
    pub fn component(&self, row: usize, column: usize) -> Option<T> {
        self.components
            .get(row)
            .and_then(|entries| entries.get(column))
            .copied()
    }
}

/// A component array offered to [`SymmetricTensor::try_from_components`] that
/// is not symmetric.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsymmetricInput {
    /// Row of the first entry differing from its transpose.
    pub row: usize,
    /// Column of that entry.
    pub column: usize,
}

impl core::fmt::Display for AsymmetricInput {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            formatter,
            "component ({}, {}) differs from its transpose",
            self.row, self.column
        )
    }
}

impl core::error::Error for AsymmetricInput {}
