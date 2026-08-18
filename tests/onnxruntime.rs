//! End-to-end ONNX-ML execution tests using Microsoft's ONNX Runtime.

#![cfg(feature = "onnxruntime")]

use ndarray::{array, Array2};
use onnx_export_rs::canonical::{
    flatten_tree, AggregationMode, ForestStructure, GradientBoostedEnsemble, PostTransform,
    RecursiveNode, SvmClassifier, SvmKernel, SvmRegressor, TreeTask,
};
use onnx_export_rs::exporters::{
    export_gradient_boosting, export_svm_classifier, export_svm_regressor, export_tree_ensemble,
};
use onnx_export_rs::to_bytes;
use ort::session::Session;
use ort::value::Tensor;

fn run_f32_model(
    bytes: &[u8],
    shape: [usize; 2],
    input: Vec<f32>,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut session = Session::builder()?.commit_from_memory(bytes)?;
    let input = Tensor::<f32>::from_array((shape, input))?;
    let outputs = session.run(ort::inputs![input])?;
    Ok(outputs[0].try_extract_tensor::<f32>()?.1.to_vec())
}

#[test]
fn onnx_runtime_executes_tree_ensemble() -> Result<(), Box<dyn std::error::Error>> {
    let tree = flatten_tree(&RecursiveNode::Branch {
        feature: 0,
        threshold: 0.0,
        left: Box::new(RecursiveNode::Leaf(vec![2.0])),
        right: Box::new(RecursiveNode::Leaf(vec![-3.0])),
    })?;
    let model = export_tree_ensemble(
        &ForestStructure {
            trees: vec![tree],
            aggregation: AggregationMode::Average,
            n_targets: 1,
        },
        TreeTask::Regression,
    )?;

    let output = run_f32_model(&to_bytes(&model)?, [2, 1], vec![-1.0, 1.0])?;
    assert_eq!(output, [2.0, -3.0]);
    Ok(())
}

#[test]
fn onnx_runtime_executes_gradient_boosting() -> Result<(), Box<dyn std::error::Error>> {
    let first = flatten_tree(&RecursiveNode::Branch {
        feature: 0,
        threshold: 0.0,
        left: Box::new(RecursiveNode::Leaf(vec![2.0])),
        right: Box::new(RecursiveNode::Leaf(vec![-1.0])),
    })?;
    let second = flatten_tree(&RecursiveNode::Leaf(vec![4.0]))?;
    let model = export_gradient_boosting(&GradientBoostedEnsemble {
        trees: vec![first, second],
        base_values: vec![0.25],
        learning_rate: 0.1,
        n_targets: 1,
        task: TreeTask::Regression,
        post_transform: PostTransform::None,
    })?;

    let output = run_f32_model(&to_bytes(&model)?, [2, 1], vec![-1.0, 1.0])?;
    assert!((output[0] - 0.85).abs() < 1e-6);
    assert!((output[1] - 0.55).abs() < 1e-6);
    Ok(())
}

#[test]
fn onnx_runtime_executes_svm_regressor() -> Result<(), Box<dyn std::error::Error>> {
    let model = export_svm_regressor(&SvmRegressor::new(
        Array2::zeros((0, 2)),
        array![2.0, -1.0],
        -0.5,
        SvmKernel::Linear,
        false,
    )?);

    let output = run_f32_model(&to_bytes(&model)?, [2, 2], vec![3.0, 1.0, -1.0, 2.0])?;
    assert!((output[0] - 4.5).abs() < 1e-6, "output was {output:?}");
    assert!((output[1] + 4.5).abs() < 1e-6, "output was {output:?}");
    Ok(())
}

#[test]
fn onnx_runtime_executes_svm_classifier() -> Result<(), Box<dyn std::error::Error>> {
    let model = export_svm_classifier(&SvmClassifier {
        support_vectors: array![[-1.0], [1.0]],
        coefficients: array![0.5, -0.5],
        rho: array![0.0],
        vectors_per_class: vec![1, 1],
        class_labels: vec![10, 20],
        prob_a: Vec::new(),
        prob_b: Vec::new(),
        kernel: SvmKernel::Linear,
    })?;
    let bytes = to_bytes(&model)?;
    let mut session = Session::builder()?.commit_from_memory(&bytes)?;
    let input = Tensor::<f32>::from_array(([2, 1], vec![-2.0, 2.0]))?;
    let outputs = session.run(ort::inputs![input])?;
    let labels = outputs[0].try_extract_tensor::<i64>()?.1;
    let scores = outputs[1].try_extract_tensor::<f32>()?.1;

    assert_eq!(labels, [10, 20]);
    assert_eq!(scores.len(), 4);
    Ok(())
}
