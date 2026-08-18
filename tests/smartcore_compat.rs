//! Tests for version-pinned SmartCore serialization adapters.

#![cfg(feature = "smartcore-compat")]

use onnx_export_rs::adapters::smartcore_compat as compat;
use onnx_export_rs::canonical::SvmKernel;
use smartcore::ensemble::random_forest_classifier::{
    RandomForestClassifier, RandomForestClassifierParameters,
};
use smartcore::ensemble::random_forest_regressor::{
    RandomForestRegressor, RandomForestRegressorParameters,
};
use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore::svm::svc::{SVCParameters, SVC};
use smartcore::svm::svr::{SVRParameters, SVR};
use smartcore::svm::Kernels;
use smartcore::tree::decision_tree_classifier::DecisionTreeClassifier;
use smartcore::tree::decision_tree_regressor::DecisionTreeRegressor;
use smartcore::xgboost::{XGRegressor, XGRegressorParameters};

#[cfg(feature = "onnxruntime")]
fn run_regressor(
    model: &onnx_export_rs::proto::ModelProto,
    input: &[f32],
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    use ort::session::Session;
    use ort::value::Tensor;

    let feature_count = model.graph.as_ref().unwrap().input[0]
        .r#type
        .as_ref()
        .unwrap()
        .tensor_type
        .as_ref()
        .unwrap()
        .shape
        .as_ref()
        .unwrap()
        .dim[1]
        .value
        .as_ref()
        .and_then(|value| match value {
            onnx_export_rs::proto::tensor_shape_proto::dimension::Value::DimValue(value) => {
                usize::try_from(*value).ok()
            }
            _ => None,
        })
        .unwrap();
    let rows = input.len() / 2;
    let runtime_input = (0..rows)
        .flat_map(|row| input[row * 2..row * 2 + feature_count].iter().copied())
        .collect::<Vec<_>>();
    let bytes = onnx_export_rs::to_bytes(model)?;
    let mut session = Session::builder()?.commit_from_memory(&bytes)?;
    let input = Tensor::<f32>::from_array(([rows, feature_count], runtime_input))?;
    let outputs = session.run(ort::inputs![input])?;
    Ok(outputs[0].try_extract_tensor::<f32>()?.1.to_vec())
}

fn training_data() -> (DenseMatrix<f64>, Vec<f64>, Vec<i32>) {
    let x = DenseMatrix::from_2d_array(&[
        &[-2.0, 0.0],
        &[-1.0, 1.0],
        &[1.0, 0.0],
        &[2.0, 1.0],
        &[3.0, 0.5],
        &[-3.0, 0.5],
    ])
    .unwrap();
    let regression = vec![-2.0, -1.0, 1.0, 2.0, 3.0, -3.0];
    let classes = vec![10, 10, 20, 20, 20, 10];
    (x, regression, classes)
}

#[test]
fn adapts_smartcore_private_tree_and_forest_layouts() {
    let (x, y, classes) = training_data();
    let tree = DecisionTreeRegressor::fit(&x, &y, Default::default()).unwrap();
    let canonical = compat::decision_tree_regressor(&tree).unwrap();
    assert_eq!(canonical.trees.len(), 1);
    assert!(canonical.trees[0].nodes.len() > 1);

    let tree = DecisionTreeClassifier::fit(&x, &classes, Default::default()).unwrap();
    let (canonical, labels) = compat::decision_tree_classifier(&tree).unwrap();
    assert_eq!(labels, [10, 20]);
    assert_eq!(canonical.n_targets, 2);

    let forest = RandomForestRegressor::fit(
        &x,
        &y,
        RandomForestRegressorParameters::default().with_n_trees(3),
    )
    .unwrap();
    assert_eq!(
        compat::random_forest_regressor(&forest)
            .unwrap()
            .trees
            .len(),
        3
    );

    let forest = RandomForestClassifier::fit(
        &x,
        &classes,
        RandomForestClassifierParameters::default().with_n_trees(3),
    )
    .unwrap();
    let (canonical, labels) = compat::random_forest_classifier(&forest).unwrap();
    assert_eq!(canonical.trees.len(), 3);
    assert_eq!(labels, [10, 20]);
}

#[test]
fn adapts_smartcore_private_xgboost_layout() {
    let (x, y, _) = training_data();
    let model = XGRegressor::fit(
        &x,
        &y,
        XGRegressorParameters::default().with_n_estimators(3),
    )
    .unwrap();
    let canonical = compat::xgboost_regressor(&model).unwrap();
    assert_eq!(canonical.trees.len(), 3);
    assert_eq!(canonical.base_values, [0.5]);
}

#[test]
fn adapts_smartcore_private_svm_layouts() {
    let (x, y, classes) = training_data();
    let kernel = Kernels::linear();
    let svr_parameters = SVRParameters::default().with_kernel(kernel);
    let svr = SVR::fit(&x, &y, &svr_parameters).unwrap();
    let canonical = compat::svm_regressor(&svr, SvmKernel::Linear).unwrap();
    assert_eq!(canonical.support_vectors.ncols(), 2);
    assert!(!canonical.coefficients.is_empty());

    let kernel = Kernels::linear();
    let svc_parameters = SVCParameters::default().with_kernel(kernel);
    let svc = SVC::fit(&x, &classes, &svc_parameters).unwrap();
    let canonical = compat::svm_classifier(&svc, SvmKernel::Linear).unwrap();
    assert_eq!(canonical.class_labels, [10, 20]);
    assert_eq!(
        canonical.vectors_per_class.iter().sum::<usize>(),
        canonical.support_vectors.nrows()
    );
}

#[cfg(feature = "onnxruntime")]
#[test]
fn adapted_regressors_match_smartcore_in_onnx_runtime() -> Result<(), Box<dyn std::error::Error>> {
    use onnx_export_rs::exporters::{
        export_gradient_boosting, export_svm_regressor, export_tree_ensemble,
    };
    use smartcore::linalg::basic::arrays::Array;

    let (x, y, _) = training_data();
    let mut input = Vec::with_capacity(x.shape().0 * 2);
    for row in 0..x.shape().0 {
        for column in 0..2 {
            input.push(*x.get((row, column)) as f32);
        }
    }

    let tree = DecisionTreeRegressor::fit(&x, &y, Default::default())?;
    let exported = export_tree_ensemble(
        &compat::decision_tree_regressor(&tree)?,
        onnx_export_rs::canonical::TreeTask::Regression,
    )?;
    assert_close(&run_regressor(&exported, &input)?, &tree.predict(&x)?);

    let forest = RandomForestRegressor::fit(
        &x,
        &y,
        RandomForestRegressorParameters::default().with_n_trees(3),
    )?;
    let exported = export_tree_ensemble(
        &compat::random_forest_regressor(&forest)?,
        onnx_export_rs::canonical::TreeTask::Regression,
    )?;
    assert_close(&run_regressor(&exported, &input)?, &forest.predict(&x)?);

    let xgboost = XGRegressor::fit(
        &x,
        &y,
        XGRegressorParameters::default().with_n_estimators(3),
    )?;
    let exported = export_gradient_boosting(&compat::xgboost_regressor(&xgboost)?)?;
    assert_close(&run_regressor(&exported, &input)?, &xgboost.predict(&x)?);

    let kernel = Kernels::linear();
    let parameters = SVRParameters::default().with_kernel(kernel);
    let svr = SVR::fit(&x, &y, &parameters)?;
    let exported = export_svm_regressor(&compat::svm_regressor(&svr, SvmKernel::Linear)?);
    assert_close(&run_regressor(&exported, &input)?, &svr.predict(&x)?);
    Ok(())
}

#[cfg(feature = "onnxruntime")]
fn assert_close(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert!(
            (f64::from(actual) - expected).abs() < 1e-4,
            "{actual} != {expected}"
        );
    }
}

#[cfg(feature = "onnxruntime")]
#[test]
fn adapted_classifiers_match_smartcore_in_onnx_runtime() -> Result<(), Box<dyn std::error::Error>> {
    use onnx_export_rs::exporters::{export_svm_classifier, export_tree_ensemble};
    use onnx_export_rs::to_bytes;
    use smartcore::linalg::basic::arrays::Array;

    let (x, _, classes) = training_data();
    let mut input = Vec::with_capacity(x.shape().0 * 2);
    for row in 0..x.shape().0 {
        for column in 0..2 {
            input.push(*x.get((row, column)) as f32);
        }
    }

    let tree = DecisionTreeClassifier::fit(&x, &classes, Default::default())?;
    let (canonical, labels) = compat::decision_tree_classifier(&tree)?;
    let model = export_tree_ensemble(
        &canonical,
        onnx_export_rs::canonical::TreeTask::Classification,
    )?;
    let indices = run_i64(&model, &input, x.shape().0, 2)?;
    let actual = indices
        .iter()
        .map(|&index| labels[index as usize] as i32)
        .collect::<Vec<_>>();
    assert_eq!(actual, tree.predict(&x)?);

    let forest = RandomForestClassifier::fit(
        &x,
        &classes,
        RandomForestClassifierParameters::default().with_n_trees(3),
    )?;
    let (canonical, labels) = compat::random_forest_classifier(&forest)?;
    let model = export_tree_ensemble(
        &canonical,
        onnx_export_rs::canonical::TreeTask::Classification,
    )?;
    let indices = run_i64(&model, &input, x.shape().0, 2)?;
    let actual = indices
        .iter()
        .map(|&index| labels[index as usize] as i32)
        .collect::<Vec<_>>();
    assert_eq!(actual, forest.predict(&x)?);

    let kernel = Kernels::linear();
    let parameters = SVCParameters::default().with_kernel(kernel);
    let svc = SVC::fit(&x, &classes, &parameters)?;
    let model = export_svm_classifier(&compat::svm_classifier(&svc, SvmKernel::Linear)?)?;
    let actual = run_i64(&model, &input, x.shape().0, 2)?;
    let expected = svc
        .predict(&x)?
        .into_iter()
        .map(|label| label as i64)
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);

    // Ensure the model remains alive through session construction in this
    // test; `to_bytes` is also exercised directly for the classifier path.
    assert!(!to_bytes(&model)?.is_empty());
    Ok(())
}

#[cfg(feature = "onnxruntime")]
fn run_i64(
    model: &onnx_export_rs::proto::ModelProto,
    input: &[f32],
    rows: usize,
    source_columns: usize,
) -> Result<Vec<i64>, Box<dyn std::error::Error>> {
    use ort::session::Session;
    use ort::value::Tensor;

    let columns = model.graph.as_ref().unwrap().input[0]
        .r#type
        .as_ref()
        .unwrap()
        .tensor_type
        .as_ref()
        .unwrap()
        .shape
        .as_ref()
        .unwrap()
        .dim[1]
        .value
        .as_ref()
        .and_then(|value| match value {
            onnx_export_rs::proto::tensor_shape_proto::dimension::Value::DimValue(value) => {
                usize::try_from(*value).ok()
            }
            _ => None,
        })
        .unwrap();
    let runtime_input = (0..rows)
        .flat_map(|row| {
            input[row * source_columns..row * source_columns + columns]
                .iter()
                .copied()
        })
        .collect::<Vec<_>>();
    let bytes = onnx_export_rs::to_bytes(model)?;
    let mut session = Session::builder()?.commit_from_memory(&bytes)?;
    let input = Tensor::<f32>::from_array(([rows, columns], runtime_input))?;
    let outputs = session.run(ort::inputs![input])?;
    Ok(outputs[0].try_extract_tensor::<i64>()?.1.to_vec())
}
