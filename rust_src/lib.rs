use pyo3::prelude::*;

mod types;
mod network;
mod progress;
pub(crate) mod solve;
pub(crate) mod evaluate;
pub(crate) mod ga;
pub(crate) mod nsga2;

use network::{RustNetwork, RustPopulation};

/// fleet_opt_core — Rust core for the vehicle fleet optimizer.
///
/// Exposed to Python via PyO3. RustNetwork owns the immutable problem
/// definition, builds initial populations (cold_start / hot_start, returned
/// as RustPopulation) and runs the NSGA-II loop entirely in Rust using Rayon
/// for parallel population evaluation.
#[pymodule]
fn fleet_opt_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustNetwork>()?;
    m.add_class::<RustPopulation>()?;
    Ok(())
}
