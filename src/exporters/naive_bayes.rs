use std::f64::consts::TAU;

use ndarray::{Array1, Array3};

use crate::canonical::GaussianNaiveBayes;
use crate::graph_builder::{
    assemble_model, int_attribute, make_i64_tensor, make_node, make_tensor, make_typed_value_info,
    make_value_info, Dimension, INT64,
};
use crate::proto::{GraphProto, ModelProto};
use crate::{IR_VERSION, OPSET_VERSION};

/// Exports Gaussian Naive Bayes prediction with core ONNX operators.
#[must_use]
pub fn export_gaussian_naive_bayes(model: &GaussianNaiveBayes) -> ModelProto {
    let classes = model.means.nrows();
    let features = model.n_features();
    let means = Array3::from_shape_fn((1, classes, features), |(_, class, feature)| {
        model.means[(class, feature)] as f32
    });
    let variances = Array3::from_shape_fn((1, classes, features), |(_, class, feature)| {
        model.variances[(class, feature)] as f32
    });
    let offsets = Array1::from_iter((0..classes).map(|class| {
        let normalization = model
            .variances
            .row(class)
            .iter()
            .map(|variance| (TAU * variance).ln())
            .sum::<f64>();
        (model.priors[class].ln() - 0.5 * normalization) as f32
    }));
    let minus_half = Array1::from_vec(vec![-0.5_f32]);
    let graph = GraphProto {
        node: vec![
            make_node("Unsqueeze", ["X", "axis_one"], ["expanded"], Vec::new()),
            make_node("Sub", ["expanded", "means"], ["delta"], Vec::new()),
            make_node("Mul", ["delta", "delta"], ["squared"], Vec::new()),
            make_node("Div", ["squared", "variances"], ["scaled"], Vec::new()),
            make_node(
                "ReduceSum",
                ["scaled", "axis_features"],
                ["sum"],
                vec![int_attribute("keepdims", 0)],
            ),
            make_node("Mul", ["sum", "minus_half"], ["likelihood"], Vec::new()),
            make_node("Add", ["likelihood", "offsets"], ["scores"], Vec::new()),
            make_node(
                "ArgMax",
                ["scores"],
                ["class_index"],
                vec![int_attribute("axis", 1), int_attribute("keepdims", 0)],
            ),
            make_node(
                "Gather",
                ["labels", "class_index"],
                ["label"],
                vec![int_attribute("axis", 0)],
            ),
        ],
        name: "gaussian_naive_bayes".into(),
        initializer: vec![
            make_tensor("means", &means.into_dyn()),
            make_tensor("variances", &variances.into_dyn()),
            make_tensor("offsets", &offsets.into_dyn()),
            make_tensor("minus_half", &minus_half.into_dyn()),
            make_i64_tensor("labels", &[classes], model.class_labels.clone()),
            make_i64_tensor("axis_one", &[1], vec![1]),
            make_i64_tensor("axis_features", &[1], vec![2]),
        ],
        doc_string: String::new(),
        input: vec![make_value_info(
            "X",
            &[
                Dimension::Symbolic("batch".into()),
                Dimension::Fixed(features),
            ],
        )],
        output: vec![make_typed_value_info(
            "label",
            &[Dimension::Symbolic("batch".into())],
            INT64,
        )],
        value_info: vec![make_value_info(
            "scores",
            &[
                Dimension::Symbolic("batch".into()),
                Dimension::Fixed(classes),
            ],
        )],
    };
    assemble_model(graph, OPSET_VERSION, IR_VERSION)
}
