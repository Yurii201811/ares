#![doc = include_str!("../README.md")]
#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Global assembly of the stiffness action over a mesh.
pub mod assembly;
/// Dirichlet and Neumann conditions that close the balance.
pub mod boundary;
/// Constitutive coupling between strain and stress.
pub mod constitutive;
/// Linear simplex elements and their stiffness action.
pub mod element;
/// Deformation measures derived from a displacement field.
pub mod kinematics;
/// Simplex measures indexed by spatial dimension.
pub mod measure;

pub use assembly::{InvalidMesh, MisshapedField, SimplexMesh};
pub use boundary::{
    Component, DirichletConditions, FieldZero, InvalidBoundary, InvalidConditions, MisshapedLoad,
    NodeIndex, PrescribedDisplacement, TractionBoundary, TractionFacet,
};
pub use constitutive::{CauchyStress, PressureSquared, StressSquared, isotropic_hooke};
pub use element::{DegenerateElement, Simplex, stiffness_action};
pub use kinematics::{AsymmetricInput, SmallStrain, SymmetricTensor};
pub use measure::{
    BodyForce, CellContent, Dim, FacetContent, ForcePerArea, ForcePerLength, ForcePerVolume,
};
