//! Exports a one-tree gradient-boosting regressor.

use onnx_export_rs::{
    canonical::{flatten_tree, GradientBoostedEnsemble, PostTransform, RecursiveNode, TreeTask},
    exporters::export_gradient_boosting,
    save_to_file,
};

fn main() -> onnx_export_rs::Result<()> {
    let tree = flatten_tree(&RecursiveNode::Branch {
        feature: 0,
        threshold: 1.5,
        left: Box::new(RecursiveNode::Leaf(vec![-0.4])),
        right: Box::new(RecursiveNode::Leaf(vec![0.6])),
    })?;
    let boosted = GradientBoostedEnsemble {
        trees: vec![tree],
        base_values: vec![0.25],
        learning_rate: 0.1,
        n_targets: 1,
        task: TreeTask::Regression,
        post_transform: PostTransform::None,
    };
    save_to_file(
        &export_gradient_boosting(&boosted)?,
        "gradient_boosting.onnx",
    )
}
