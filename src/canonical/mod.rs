//! Source-library-independent inference representations.

mod linear_model;
mod logistic_model;
mod svm_model;
mod tree_model;

pub use linear_model::LinearModelWeights;
pub use logistic_model::LogisticModelWeights;
pub use svm_model::{SvmClassifier, SvmKernel, SvmRegressor};
pub use tree_model::{
    flatten_tree, AggregationMode, BranchMode, ForestStructure, GradientBoostedEnsemble,
    PostTransform, RecursiveNode, TreeNode, TreeStructure, TreeTask,
};
