//! Writes a small decision-tree model to `tree.onnx`.

use onnx_export_rs::{
    canonical::{flatten_tree, AggregationMode, ForestStructure, RecursiveNode, TreeTask},
    exporters::export_tree_ensemble,
    save_to_file, Result,
};

fn main() -> Result<()> {
    let tree = flatten_tree(&RecursiveNode::Branch {
        feature: 0,
        threshold: 1.5,
        left: Box::new(RecursiveNode::Leaf(vec![10.0])),
        right: Box::new(RecursiveNode::Leaf(vec![-3.0])),
    })?;
    let forest = ForestStructure {
        trees: vec![tree],
        aggregation: AggregationMode::Average,
        n_targets: 1,
    };
    save_to_file(
        &export_tree_ensemble(&forest, TreeTask::Regression)?,
        "tree.onnx",
    )
}
