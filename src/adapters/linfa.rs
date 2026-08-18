//! Adapters for `linfa` fitted models.

use ndarray::{Array1, Axis};

use crate::canonical::{
    flatten_tree, LinearModelWeights, LogisticModelWeights, RecursiveNode, TreeStructure,
};
use crate::{Error, Result};

/// Extracts canonical weights from a fitted `linfa-linear` model.
#[must_use]
pub fn linear_weights(model: &linfa_linear::FittedLinearRegression<f64>) -> LinearModelWeights {
    LinearModelWeights::new(model.params().clone(), model.intercept())
}

/// Extracts canonical weights from a fitted binary `linfa-logistic` model.
///
/// Its single output is the probability of the model's positive label.
///
/// # Errors
///
/// Returns an error if the fitted parameter shape is inconsistent.
pub fn binary_logistic_weights<C: PartialOrd + Clone>(
    model: &linfa_logistic::FittedLogisticRegression<f64, C>,
) -> Result<LogisticModelWeights> {
    LogisticModelWeights::new(
        model.params().clone().insert_axis(Axis(0)),
        Array1::from_vec(vec![model.intercept()]),
        2,
    )
}

/// Extracts canonical weights from a fitted multinomial `linfa-logistic` model.
///
/// # Errors
///
/// Returns an error if the fitted parameter shape is inconsistent.
pub fn multiclass_logistic_weights<C: PartialOrd + Clone>(
    model: &linfa_logistic::MultiFittedLogisticRegression<f64, C>,
) -> Result<LogisticModelWeights> {
    LogisticModelWeights::new(
        model.params().t().to_owned(),
        model.intercept().clone(),
        model.classes().len(),
    )
}

/// Returns multinomial class labels in exported probability-column order.
#[must_use]
pub fn multiclass_logistic_classes<C: PartialOrd + Clone>(
    model: &linfa_logistic::MultiFittedLogisticRegression<f64, C>,
) -> &[C] {
    model.classes()
}

/// Converts a fitted Linfa classification tree into canonical class scores.
///
/// Each leaf emits a one-hot score in the supplied class order. The class list
/// must contain every label fitted by the tree and should use the order desired
/// for exported output columns.
///
/// # Errors
///
/// Returns an error for missing children, a leaf label absent from `classes`,
/// or an empty class list.
pub fn classification_tree<L>(
    model: &linfa_trees::DecisionTree<f64, L>,
    classes: &[L],
) -> Result<TreeStructure>
where
    L: linfa::Label + std::fmt::Debug,
{
    if classes.is_empty() {
        return Err(Error::InvalidModel(
            "classification tree needs classes".into(),
        ));
    }

    fn convert<L>(node: &linfa_trees::TreeNode<f64, L>, classes: &[L]) -> Result<RecursiveNode>
    where
        L: linfa::Label + std::fmt::Debug,
    {
        if let Some(prediction) = node.prediction() {
            let class_index = classes
                .iter()
                .position(|class| *class == prediction)
                .ok_or_else(|| Error::InvalidModel("tree leaf has an unknown class".into()))?;
            let mut scores = vec![0.0; classes.len()];
            scores[class_index] = 1.0;
            return Ok(RecursiveNode::Leaf(scores));
        }
        let children = node.children();
        let left = children
            .first()
            .and_then(|child| child.as_deref())
            .ok_or_else(|| Error::InvalidModel("tree branch is missing its left child".into()))?;
        let right = children
            .get(1)
            .and_then(|child| child.as_deref())
            .ok_or_else(|| Error::InvalidModel("tree branch is missing its right child".into()))?;
        let (feature, threshold, _) = node.split();
        Ok(RecursiveNode::BranchLessThan {
            feature,
            threshold,
            left: Box::new(convert(left, classes)?),
            right: Box::new(convert(right, classes)?),
        })
    }

    flatten_tree(&convert(model.root_node(), classes)?)
}
