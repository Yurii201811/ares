use aequitas::Quantity;
use aequitas::dimension::MultiplyDimension;
use aequitas::systems::si::dimensions::Stress as StressDimension;
use aequitas::systems::si::quantities::Stress;
use eunomia::{NumericElement, RealField};

use crate::kinematics::SymmetricTensor;

/// Second-deviatoric-invariant quantity, in stress squared.
///
/// Composed through [`MultiplyDimension`] rather than declared by hand, so the
/// dimension algebra stays the single source: `StressSquared` is
/// `Stress × Stress`. Multiplication drops the stress marker (aequitas
/// normalises products to the base semantic), and [`StressSquared::sqrt`] is
/// therefore a pressure. [`CauchyStress::von_mises`] puts the stress marker
/// back on that root.
pub type StressSquared<T = f64> =
    Quantity<T, <StressDimension as MultiplyDimension<StressDimension>>::Output>;

/// Historical name of [`StressSquared`].
///
/// `J2` is a square of stress. The product `Stress × Stress` has the same
/// dimension type as `Pressure × Pressure`, because aequitas strips semantic
/// markers when it multiplies. The alias keeps callers that named the square
/// `PressureSquared` compiling; new code should say [`StressSquared`].
pub type PressureSquared<T = f64> = StressSquared<T>;

/// The Cauchy stress tensor.
///
/// Components are [`Stress`] values, tension-positive: a positive normal
/// component pulls. A pressure is the negation of the mean of those
/// components, and it is a different quantity — [`CauchyStress::mean_stress`]
/// returns [`Stress`], not pressure.
///
/// A distinct type from [`SmallStrain`](crate::SmallStrain) even though both
/// wrap a symmetric tensor: they share an algebra and not a meaning, and the
/// constitutive law maps one to the other. Passing a strain where a stress is
/// meant is a type error rather than a silent factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CauchyStress<T, const D: usize> {
    tensor: SymmetricTensor<Stress<T>, D>,
}

impl<T: RealField, const D: usize> CauchyStress<T, D> {
    /// Wrap a symmetric tensor whose components are tension-positive stresses.
    #[must_use]
    pub const fn from_tensor(tensor: SymmetricTensor<Stress<T>, D>) -> Self {
        Self { tensor }
    }

    /// Hydrostatic (mean) stress `tr(sigma) / D`.
    ///
    /// Positive in tension, which is what the [`Stress`] quantity records. A
    /// pressure is the negation of this value and is not this type: assigning
    /// the result to a pressure fails to compile.
    ///
    /// ```compile_fail
    /// use aequitas::systems::si::quantities::{Pressure, Stress};
    /// use ares::{CauchyStress, SymmetricTensor};
    ///
    /// let tensor = SymmetricTensor::<Stress<f64>, 1>::from_symmetrised(&[
    ///     [Stress::from_base(2.0)],
    /// ]);
    /// let stress = CauchyStress::from_tensor(tensor);
    /// let _pressure: Pressure<f64> = stress.mean_stress();
    /// ```
    #[must_use]
    pub fn mean_stress(&self) -> Stress<T> {
        self.tensor.trace() / Self::dimension()
    }

    /// Deviatoric stress `s = sigma - tr(sigma)/D * I`.
    ///
    /// The shape-changing part, which yielding depends on and hydrostatic
    /// loading does not affect. Each component stays a [`Stress`].
    #[must_use]
    pub fn deviatoric(&self) -> SymmetricTensor<Stress<T>, D> {
        self.tensor.deviator()
    }

    /// The second deviatoric invariant `J2 = (s : s) / 2`.
    ///
    /// Closed forms: `sigma^2 / 3` under uniaxial stress `sigma`, and `tau^2`
    /// under pure shear `tau`. Hydrostatic loading contributes nothing, since
    /// the deviator of a spherical tensor vanishes.
    #[must_use]
    pub fn second_deviatoric_invariant(&self) -> StressSquared<T> {
        let two = <T as NumericElement>::ONE + <T as NumericElement>::ONE;
        let deviator = self.deviatoric();
        deviator.contract(&deviator) / two
    }

    /// Von Mises equivalent stress `sqrt(3 J2)`.
    ///
    /// The product `3 * J2` stays a stress-squared quantity and the root
    /// halves the dimension at the type level. The root is a pressure, because
    /// aequitas drops the stress marker on multiplication; the value is
    /// re-tagged [`Stress`] here, with the same base-unit bits.
    ///
    /// # Why via `J2` rather than principal stresses
    ///
    /// The equivalent stress is often written from principal stresses, which
    /// requires an eigenvalue decomposition. `sqrt(3 J2)` is the same quantity
    /// computed from invariants alone: no eigen-solve, no ordering convention,
    /// and no iteration to converge. `J2` is non-negative by construction — it
    /// is half a sum of squares — so the root is always real.
    #[must_use]
    pub fn von_mises(&self) -> Stress<T> {
        let three =
            <T as NumericElement>::ONE + <T as NumericElement>::ONE + <T as NumericElement>::ONE;
        let root = (self.second_deviatoric_invariant() * three).sqrt();
        Stress::from_base(root.into_base())
    }

    #[inline]
    fn dimension() -> T {
        let mut count = <T as NumericElement>::ZERO;
        for _ in 0..D {
            count += <T as NumericElement>::ONE;
        }
        count
    }
}

impl<T, const D: usize> CauchyStress<T, D> {
    /// Borrow the underlying symmetric tensor of stress components.
    #[must_use]
    pub const fn tensor(&self) -> &SymmetricTensor<Stress<T>, D> {
        &self.tensor
    }
}
