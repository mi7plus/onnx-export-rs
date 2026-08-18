//! Adapters from fitted models in supported training libraries.

#[cfg(feature = "linfa")]
pub mod linfa;
#[cfg(feature = "linfa-compat")]
pub mod linfa_compat;
#[cfg(feature = "smartcore")]
pub mod smartcore;
#[cfg(feature = "smartcore-compat")]
pub mod smartcore_compat;
