//! Version-pinned adapters for Linfa models whose fitted state is private.
//!
//! These functions target Linfa 0.8.1's serde layout. Layout drift is returned
//! as an invalid-model error rather than silently producing a wrong graph.

use ndarray::{Array1, Array2};
use serde::Serialize;
use serde_json::Value;

use crate::canonical::{
    AffineModel, GaussianNaiveBayes, GeneralizedLinearModel, LinearScoreClassifier, LinkFunction,
};
use crate::{Error, Result};

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidModel(format!(
        "incompatible Linfa 0.8.1 layout: {}",
        message.into()
    ))
}

fn value<T: Serialize>(model: &T) -> Result<Value> {
    serde_json::to_value(model).map_err(|error| invalid(error.to_string()))
}

fn field<'a>(value: &'a Value, name: &str) -> Result<&'a Value> {
    value
        .get(name)
        .ok_or_else(|| invalid(format!("missing `{name}`")))
}

fn vector(value: &Value) -> Result<Vec<f64>> {
    value
        .as_array()
        .or_else(|| value.get("data").and_then(Value::as_array))
        .ok_or_else(|| invalid("expected numeric vector"))?
        .iter()
        .map(|item| item.as_f64().ok_or_else(|| invalid("non-numeric value")))
        .collect()
}

fn matrix(value: &Value) -> Result<(usize, usize, Vec<f64>)> {
    if let Some(dimensions) = value.get("dim").and_then(Value::as_array) {
        let rows = dimensions
            .first()
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid("invalid matrix rows"))? as usize;
        let columns = dimensions
            .get(1)
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid("invalid matrix columns"))? as usize;
        return Ok((rows, columns, vector(value)?));
    }
    let rows = value
        .as_array()
        .ok_or_else(|| invalid("expected numeric matrix"))?;
    let parsed = rows.iter().map(vector).collect::<Result<Vec<_>>>()?;
    let columns = parsed.first().map_or(0, Vec::len);
    Ok((
        parsed.len(),
        columns,
        parsed.into_iter().flatten().collect(),
    ))
}

fn class_entries(value: &Value) -> Result<Vec<(i64, &Value)>> {
    let mut entries = value
        .as_object()
        .ok_or_else(|| invalid("class_info is not an object"))?
        .iter()
        .map(|(label, info)| {
            label
                .parse::<i64>()
                .map(|label| (label, info))
                .map_err(|_| invalid("class label is not an integer"))
        })
        .collect::<Result<Vec<_>>>()?;
    entries.sort_by_key(|entry| entry.0);
    Ok(entries)
}

/// Converts Linfa Gaussian Naive Bayes with integer labels.
pub fn gaussian_naive_bayes<T: Serialize>(model: &T) -> Result<GaussianNaiveBayes> {
    let model = value(model)?;
    let entries = class_entries(field(&model, "class_info")?)?;
    let means = entries
        .iter()
        .map(|(_, info)| vector(field(info, "theta")?))
        .collect::<Result<Vec<_>>>()?;
    let variances = entries
        .iter()
        .map(|(_, info)| vector(field(info, "sigma")?))
        .collect::<Result<Vec<_>>>()?;
    let features = means.first().map_or(0, Vec::len);
    GaussianNaiveBayes::new(
        Array2::from_shape_vec(
            (entries.len(), features),
            means.into_iter().flatten().collect(),
        )
        .map_err(|error| invalid(error.to_string()))?,
        Array2::from_shape_vec(
            (entries.len(), features),
            variances.into_iter().flatten().collect(),
        )
        .map_err(|error| invalid(error.to_string()))?,
        Array1::from_iter(
            entries
                .iter()
                .map(|(_, info)| {
                    field(info, "prior").and_then(|value| {
                        value.as_f64().ok_or_else(|| invalid("invalid class prior"))
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        ),
        entries.iter().map(|entry| entry.0).collect(),
    )
}

/// Converts Linfa Multinomial Naive Bayes with integer labels.
pub fn multinomial_naive_bayes<T: Serialize>(model: &T) -> Result<LinearScoreClassifier> {
    let model = value(model)?;
    let entries = class_entries(field(&model, "class_info")?)?;
    let rows = entries
        .iter()
        .map(|(_, info)| vector(field(info, "feature_log_prob")?))
        .collect::<Result<Vec<_>>>()?;
    let features = rows.first().map_or(0, Vec::len);
    let coefficients = Array2::from_shape_fn((features, entries.len()), |(feature, class)| {
        rows[class][feature]
    });
    LinearScoreClassifier::new(
        coefficients,
        Array1::from_iter(
            entries
                .iter()
                .map(|(_, info)| {
                    field(info, "prior").and_then(|value| {
                        value
                            .as_f64()
                            .map(f64::ln)
                            .ok_or_else(|| invalid("invalid class prior"))
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        ),
        entries.iter().map(|entry| entry.0).collect(),
        None,
    )
}

/// Converts a fitted Linfa `TweedieRegressor` (generalized linear model) into
/// a canonical GLM. The private link function is recovered from the serialized
/// state and maps to the exporter's inverse-link activation.
pub fn tweedie_regressor<T: Serialize>(model: &T) -> Result<GeneralizedLinearModel> {
    let model = value(model)?;
    let coefficients = Array1::from(vector(field(&model, "coef")?)?);
    let intercept = field(&model, "intercept")?
        .as_f64()
        .ok_or_else(|| invalid("invalid intercept"))?;
    let link = match field(&model, "link")?.as_str() {
        Some("Identity") => LinkFunction::Identity,
        Some("Log") => LinkFunction::Log,
        Some("Logit") => LinkFunction::Logit,
        other => return Err(invalid(format!("unknown link function {other:?}"))),
    };
    Ok(GeneralizedLinearModel::new(coefficients, intercept, link))
}

/// Converts a fitted Linfa PLS prediction model into one affine graph.
pub fn pls<T: Serialize>(model: &T) -> Result<AffineModel> {
    let model = value(model)?;
    let inner = model.get(0).unwrap_or(&model);
    let (inputs, outputs, coefficient_values) = matrix(field(inner, "coefficients")?)?;
    let coefficients = Array2::from_shape_vec((inputs, outputs), coefficient_values)
        .map_err(|error| invalid(error.to_string()))?;
    let x_mean = vector(field(inner, "x_mean")?)?;
    let x_std = vector(field(inner, "x_std")?)?;
    let y_mean = vector(field(inner, "y_mean")?)?;
    let matrix = Array2::from_shape_fn((inputs, outputs), |(input, output)| {
        coefficients[(input, output)] / x_std[input]
    });
    let bias = Array1::from_iter((0..outputs).map(|output| {
        y_mean[output]
            - (0..inputs)
                .map(|input| x_mean[input] * matrix[(input, output)])
                .sum::<f64>()
    }));
    AffineModel::new(matrix, bias)
}
