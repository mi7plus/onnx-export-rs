//! Adapters from fitted models in supported training libraries.

#[cfg(feature = "linfa")]
pub mod linfa;
#[cfg(feature = "smartcore")]
pub mod smartcore;
#[cfg(feature = "smartcore-compat")]
pub mod smartcore_compat;
