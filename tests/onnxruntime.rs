//! End-to-end ONNX-ML execution tests using Microsoft's ONNX Runtime.

#![cfg(feature = "onnxruntime")]

use ndarray::{array, Array2};
use onnx_export_rs::canonical::{
    flatten_tree, AggregationMode, CentroidModel, ForestStructure, GaussianMixture,
    GaussianNaiveBayes, GradientBoostedEnsemble, KnnClassifier, KnnRegressor, KnnWeight,
    PostTransform, RecursiveNode, SvmClassifier, SvmKernel, SvmRegressor, TreeTask,
};
use onnx_export_rs::exporters::{
    export_gaussian_mixture, export_gaussian_naive_bayes, export_gradient_boosting,
    export_knn_classifier, export_knn_regressor, export_nearest_centroid, export_svm_classifier,
    export_svm_regressor, export_tree_ensemble,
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

#[cfg(feature = "linfa-compat")]
#[test]
fn onnx_runtime_matches_linfa_nonlinear_svm_classifier() -> Result<(), Box<dyn std::error::Error>> {
    use linfa::traits::Fit;
    use onnx_export_rs::adapters::linfa_compat;

    // Two Gaussian-ish blobs that a nonlinear SVC separates cleanly.
    let records = array![
        [-2.0, -1.8],
        [-1.6, -2.1],
        [-2.3, -1.4],
        [1.9, 1.7],
        [2.2, 1.5],
        [1.5, 2.3],
    ];
    let targets = array![false, false, false, true, true, true];
    let dataset = linfa::Dataset::new(records, targets);
    let svm = linfa_svm::Svm::<f64, linfa::dataset::Pr>::params()
        .gaussian_kernel(1.5)
        .fit(&dataset)?;

    // Emit label 20 for Linfa's positive (`true`) class and 10 for `false`.
    let classifier = linfa_compat::svm_classifier(&svm, 20, 10)?;
    let bytes = to_bytes(&export_svm_classifier(&classifier)?)?;
    let mut session = Session::builder()?.commit_from_memory(&bytes)?;

    let probes = array![[-2.0, -2.0], [2.0, 2.0], [-1.0, 0.5], [1.2, 0.8], [0.0, 0.0]];
    let flat: Vec<f32> = probes.iter().map(|&value| value as f32).collect();
    let input = Tensor::<f32>::from_array(([probes.nrows(), probes.ncols()], flat))?;
    let outputs = session.run(ort::inputs![input])?;
    let labels = outputs[0].try_extract_tensor::<i64>()?.1;

    for (row, &onnx_label) in probes.outer_iter().zip(labels.iter()) {
        // Linfa predicts its positive class when weighted_sum - rho >= 0.
        let decision = svm.weighted_sum(&row.to_owned()) - svm.rho;
        let expected = if decision >= 0.0 { 20 } else { 10 };
        assert_eq!(onnx_label, expected, "row {row:?} decision {decision}");
    }
    Ok(())
}

#[test]
fn onnx_runtime_executes_nearest_centroid() -> Result<(), Box<dyn std::error::Error>> {
    let model = export_nearest_centroid(&CentroidModel::new(array![[-2.0, 0.0], [2.0, 0.0]])?);
    let bytes = to_bytes(&model)?;
    let mut session = Session::builder()?.commit_from_memory(&bytes)?;
    let input = Tensor::<f32>::from_array(([3, 2], vec![-3.0, 0.0, 3.0, 1.0, -1.0, 0.0]))?;
    let outputs = session.run(ort::inputs![input])?;
    let labels = outputs[0].try_extract_tensor::<i64>()?.1;
    assert_eq!(labels, [0, 1, 0]);
    Ok(())
}

#[test]
fn onnx_runtime_executes_gaussian_naive_bayes() -> Result<(), Box<dyn std::error::Error>> {
    let model = export_gaussian_naive_bayes(&GaussianNaiveBayes::new(
        array![[-2.0, 0.0], [2.0, 0.0]],
        array![[1.0, 1.0], [1.0, 1.0]],
        array![0.5, 0.5],
        vec![10, 20],
    )?);
    let bytes = to_bytes(&model)?;
    let mut session = Session::builder()?.commit_from_memory(&bytes)?;
    let input = Tensor::<f32>::from_array(([2, 2], vec![-3.0, 0.5, 3.0, -0.5]))?;
    let outputs = session.run(ort::inputs![input])?;
    assert_eq!(outputs[0].try_extract_tensor::<i64>()?.1, [10, 20]);
    Ok(())
}

#[test]
fn onnx_runtime_executes_knn() -> Result<(), Box<dyn std::error::Error>> {
    let samples = array![[-2.0], [-1.0], [1.0], [2.0]];
    for weight in [KnnWeight::Uniform, KnnWeight::Distance] {
        let regressor = export_knn_regressor(&KnnRegressor::new(
            samples.clone(),
            array![-2.0, -1.0, 1.0, 2.0],
            2,
            weight,
        )?);
        let output = run_f32_model(&to_bytes(&regressor)?, [2, 1], vec![-1.5, 1.5])?;
        assert!((output[0] + 1.5).abs() < 1e-6, "{output:?}");
        assert!((output[1] - 1.5).abs() < 1e-6, "{output:?}");

        let classifier = export_knn_classifier(&KnnClassifier::new(
            samples.clone(),
            vec![0, 0, 1, 1],
            vec![10, 20],
            2,
            weight,
        )?);
        let bytes = to_bytes(&classifier)?;
        let mut session = Session::builder()?.commit_from_memory(&bytes)?;
        let input = Tensor::<f32>::from_array(([2, 1], vec![-1.5, 1.5]))?;
        let outputs = session.run(ort::inputs![input])?;
        assert_eq!(outputs[0].try_extract_tensor::<i64>()?.1, [10, 20]);
    }
    Ok(())
}

#[test]
fn onnx_runtime_executes_gaussian_mixture() -> Result<(), Box<dyn std::error::Error>> {
    let model = export_gaussian_mixture(&GaussianMixture::new(
        array![[-2.0, 0.0], [2.0, 0.0]],
        ndarray::Array3::from_shape_vec((2, 2, 2), vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])?,
        array![0.0, 0.0],
    )?);
    let bytes = to_bytes(&model)?;
    let mut session = Session::builder()?.commit_from_memory(&bytes)?;
    let input = Tensor::<f32>::from_array(([2, 2], vec![-3.0, 0.0, 3.0, 0.0]))?;
    let outputs = session.run(ort::inputs![input])?;
    assert_eq!(outputs[0].try_extract_tensor::<i64>()?.1, [0, 1]);
    Ok(())
}
