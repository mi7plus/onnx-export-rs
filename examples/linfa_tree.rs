//! Fits and exports a Linfa classification tree.

use linfa::traits::Fit;
use ndarray::array;
use onnx_export_rs::{
    adapters::linfa::classification_tree,
    canonical::{AggregationMode, ForestStructure, TreeTask},
    exporters::export_tree_ensemble,
    save_to_file, Result,
};

fn main() -> Result<()> {
    let dataset = linfa::Dataset::new(
        array![[-2.0], [-1.0], [1.0], [2.0]],
        array!["left", "left", "right", "right"],
    );
    let fitted = linfa_trees::DecisionTree::params()
        .fit(&dataset)
        .expect("tree fit");
    let tree = classification_tree(&fitted, &["left", "right"])?;
    let forest = ForestStructure {
        trees: vec![tree],
        aggregation: AggregationMode::Sum,
        n_targets: 2,
    };
    let model = export_tree_ensemble(&forest, TreeTask::Classification)?;
    save_to_file(&model, "linfa-tree.onnx")
}
