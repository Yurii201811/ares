use aequitas::systems::si::quantities::{ElasticModulus, Pressure, Stress};
use eunomia::{NumericElement, RealField};
use proteus::IsotropicModuli;

use super::CauchyStress;
use crate::kinematics::{SmallStrain, SymmetricTensor};

/// Isotropic linear-elastic stress from a small strain.
///
/// ```text
/// sigma = lambda tr(eps) I + 2 mu eps
/// ```
///
/// # Ownership
///
/// The moduli come from [`proteus::IsotropicModuli`], which owns the
/// `(E, nu) <-> (lambda, mu) <-> (c_p, c_s)` conversion contract and the named
/// material catalog. Proteus still quotes Lamé parameters as pressure.
/// [`ElasticModulus::from_pressure`] retags them without changing the base
/// value, and the arithmetic below stays on that modulus. Ares stores no
/// material constant and names no alloy (atlas ADR 0055 R2): it applies a
/// closure it is handed, and a caller that wants steel asks Proteus for steel.
///
/// # Theorem
///
/// The map is linear in strain and preserves symmetry: `tr(eps)` is a scalar
/// so the first term is diagonal, and the second scales a symmetric tensor.
/// It therefore returns a valid Cauchy stress for any valid strain, with no
/// failure mode of its own — the validity that matters was established when
/// the moduli were constructed, inside the positive-definite domain.
///
/// A rigid motion has exactly zero strain
/// ([`SmallStrain::from_displacement_gradient`]), so it produces exactly zero
/// stress here: `lambda * 0 * I + 2 mu * 0`. Rigid-body stress-freedom is
/// therefore a property of the kinematics, carried through unchanged rather
/// than re-established.
///
/// # Typing
///
/// `ElasticModulus × Dimensionless` is a pressure: aequitas drops semantic
/// markers on multiplication. Hooke's law assigns the stress marker to that
/// pressure. The base-unit value is the product the raw formula computed.
#[must_use]
pub fn isotropic_hooke<T: RealField, const D: usize>(
    moduli: &IsotropicModuli<T>,
    strain: &SmallStrain<T, D>,
) -> CauchyStress<T, D> {
    let two = <T as NumericElement>::ONE + <T as NumericElement>::ONE;
    // `ElasticModulus::from_pressure` is this retag. Proteus already stores
    // base pascals, and `from_pressure` additionally requires `UnitScalar`,
    // which `RealField` does not imply.
    let lambda = ElasticModulus::from_base(*moduli.lame_lambda().as_base());
    let mu = ElasticModulus::from_base(*moduli.shear_modulus().as_base());
    let volumetric = strain.volumetric();

    let mut components = [[Stress::from_base(<T as NumericElement>::ZERO); D]; D];
    for (i, row) in strain.tensor().components().iter().enumerate() {
        for (j, entry) in row.iter().enumerate() {
            // `entry * (two * mu)`, with `mu * two` the same product: IEEE-754
            // multiplication of finite values is commutative, and `two` is an
            // exact small integer.
            let shear: Pressure<T> = (*entry) * (mu * two);
            let pressure = if i == j {
                let volumetric_term: Pressure<T> = lambda * volumetric;
                shear + volumetric_term
            } else {
                shear
            };
            components[i][j] = Stress::from_base(pressure.into_base());
        }
    }

    // Scaling a symmetric tensor and adding a diagonal term preserves
    // symmetry, so this cannot fail; `from_symmetrised` is a no-op on an
    // already-symmetric array and states that invariant rather than
    // asserting it.
    CauchyStress::from_tensor(SymmetricTensor::from_symmetrised(&components))
}
