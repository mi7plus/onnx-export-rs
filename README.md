# onnx-export-rs

Export inference-only Rust machine-learning model representations to ONNX.
The crate separates canonical weights/tree structures from graph exporters,
so an adapter for a training library does not need to implement ONNX itself.

The minimum supported Rust version is **1.91**, determined by the optional
Tract 0.23 validation dependency. Default export functionality itself avoids
runtime-specific native dependencies.

> Status: the canonical API, exporters, Tract validation, and adapters for
> `smartcore` linear/logistic/ridge/Lasso/Elastic Net and `linfa` linear/binary
> logistic/multiclass logistic and Linfa classification trees are implemented.
> SmartCore keeps fitted SVM, tree, forest, and XGBoost internals private. The
> opt-in `smartcore-compat` feature provides adapters pinned to SmartCore 0.5.5
> by reading its serialized representation. Layout changes are rejected as
> errors, and SVM adapters require the fitting kernel to be supplied explicitly.

## Format compatibility

Models use **ONNX IR 8**, core **opset 13**, and (for trees)
**`ai.onnx.ml` opset 3**. Protobuf bindings are a small `prost`-based subset of
the stable ONNX wire schema, checked into the crate as Rust rather than built
with `protoc`. This keeps builds reproducible and avoids coupling to private
`tract-onnx` bindings.

Exported numeric parameters are narrowed from `f64` to `f32`. This maximizes
runtime compatibility but can lose precision for extreme values. Inputs use a
symbolic `batch` first dimension.

| Model family | Emitted operators | Opset | Output |
|---|---|---:|---|
| Linear / Ridge / Lasso / ElasticNet | `Gemm` | 13 | `[batch, 1]` |
| Binary logistic | `Gemm`, `Sigmoid` | 13 | positive-class probability |
| Multiclass logistic | `Gemm`, `Softmax(axis=1)` | 13 | class probabilities |
| Decision tree / random forest regression | `TreeEnsembleRegressor` | ML 3 | target scores |
| Decision tree / random forest classification | `TreeEnsembleRegressor`, `ArgMax` | ML 3 / core 13 | zero-based class index |
| SVM regression / one-class SVM | `SVMRegressor` | ML 1 | score |
| SVM classification | `SVMClassifier` | ML 1 | integer label and class scores |
| Gradient-boosted trees | `TreeEnsembleRegressor` | ML 3 | target, probability, or class index |

Linear and logistic graphs are round-trip tested with Tract 0.23.4. Tract can
parse ONNX-ML tree ensembles but currently reports its typed translator as
unimplemented, so use ONNX Runtime or another ONNX-ML-capable runtime to execute
tree, SVM, and gradient-boosting exports. Enable `onnxruntime` to run the
Microsoft ONNX Runtime-backed integration tests for these operators.

## Example

```rust
use ndarray::array;
use onnx_export_rs::{canonical::LinearModelWeights, exporters::export_linear, save_to_file};

let weights = LinearModelWeights::new(array![2.0, -1.0], 0.5);
let model = export_linear(&weights);
save_to_file(&model, "linear.onnx")?;
# Ok::<(), onnx_export_rs::Error>(())
```

Binary logistic models use one coefficient row and `n_classes = 2`.
Multiclass models use one row per class. Tree adapters can recursively build
`RecursiveNode` values and pass them through `flatten_tree`.

Enable `validate` for Tract-backed `validate_export` and `compare_predictions`.
Enable `smartcore` or `linfa` for the corresponding fitted-model adapters.
Smartcore logistic adapters also expose the ordered class labels associated
with the exported probability columns. Enable `smartcore-compat` for
`decision_tree_regressor`, `decision_tree_classifier`,
`random_forest_regressor`, `random_forest_classifier`, `xgboost_regressor`,
`svm_regressor`, and binary `svm_classifier` in
`adapters::smartcore_compat`. The classifier tree/forest adapters return class
labels alongside their canonical forest because tree classification exports
produce zero-based class indices.

## Scope

- Clustering and Naive Bayes are unsupported because there is no comparable,
  broadly implemented standard ONNX operator.
- Gradient boosting is supported through the canonical tree representation;
  [`perpetual`](https://crates.io/crates/perpetual) remains preferable when its
  native exporter already covers the fitted model.

Licensed under MIT.
