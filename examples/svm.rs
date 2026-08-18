//! Exports a compact linear SVM regressor.

use ndarray::{array, Array2};
use onnx_export_rs::{
    canonical::{SvmKernel, SvmRegressor},
    exporters::export_svm_regressor,
    save_to_file,
};

fn main() -> onnx_export_rs::Result<()> {
    // ONNX permits a compact linear SVM: no support-vector rows and one
    // coefficient per input feature.
    let support_vectors = Array2::zeros((0, 2));
    let svm = SvmRegressor::new(
        support_vectors,
        array![1.5, -0.75],
        0.2,
        SvmKernel::Linear,
        false,
    )?;
    save_to_file(&export_svm_regressor(&svm), "svm.onnx")
}
