//! The strip fixture shared by the coupling oracles.

#![expect(
    clippy::cast_precision_loss,
    reason = "grid indices and division counts become the reals of a mesh coordinate, far inside f64's exact-integer range."
)]

use aequitas::systems::si::quantities::Length;
use ares::{Component, NodeIndex, PrescribedDisplacement};
use proteus::IsotropicModuli;

pub fn moduli(young: f64, poisson: f64) -> IsotropicModuli<f64> {
    use aequitas::systems::si::quantities::{Dimensionless, Pressure};
    IsotropicModuli::from_young_poisson(
        Pressure::from_base(young),
        Dimensionless::from_base(poisson),
    )
    .expect("inside the positive-definite domain")
}

/// A 2-by-1 strip of quads split into triangles, clamped at `x = 0`, with the
/// `x = 2` face as the coupling interface.
pub struct Fixture {
    pub nodes: Vec<[f64; 2]>,
    pub length_nodes: Vec<[Length<f64>; 2]>,
    pub cells: Vec<[usize; 3]>,
    pub interface_nodes: Vec<usize>,
    pub interface_facets: Vec<[usize; 2]>,
    pub clamped: Vec<PrescribedDisplacement<f64>>,
}

impl Fixture {
    pub fn new(columns: usize, rows: usize) -> Self {
        let (width, height) = (2.0_f64, 1.0_f64);
        let index = |c: usize, r: usize| r * (columns + 1) + c;
        let mut nodes = Vec::new();
        for row in 0..=rows {
            for column in 0..=columns {
                nodes.push([
                    width * column as f64 / columns as f64,
                    height * row as f64 / rows as f64,
                ]);
            }
        }
        let mut cells = Vec::new();
        for row in 0..rows {
            for column in 0..columns {
                let (a, b) = (index(column, row), index(column + 1, row));
                let (c, d) = (index(column + 1, row + 1), index(column, row + 1));
                cells.push([a, b, c]);
                cells.push([a, c, d]);
            }
        }
        let interface_nodes: Vec<usize> = (0..=rows).map(|r| index(columns, r)).collect();
        let interface_facets: Vec<[usize; 2]> = (0..rows)
            .map(|r| [index(columns, r), index(columns, r + 1)])
            .collect();
        let mut clamped = Vec::new();
        for row in 0..=rows {
            let node = index(0, row);
            clamped.push(PrescribedDisplacement::new(
                NodeIndex::new(node),
                Component::new(0),
                Length::from_base(0.0),
            ));
            clamped.push(PrescribedDisplacement::new(
                NodeIndex::new(node),
                Component::new(1),
                Length::from_base(0.0),
            ));
        }
        clamped.sort_by_key(ares::PrescribedDisplacement::degree_of_freedom::<2>);
        let length_nodes = nodes
            .iter()
            .map(|point| point.map(Length::from_base))
            .collect();
        Self {
            nodes,
            length_nodes,
            cells,
            interface_nodes,
            interface_facets,
            clamped,
        }
    }
}
