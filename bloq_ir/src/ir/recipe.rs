//! Immutable, program-wide readout payloads. A recipe has no execution or
//! decoder identity. Its records and ordered bindings belong to each user.

use std::sync::Arc;

use super::{ClassicalNode, InstanceBoundaryOperator, InstanceMeasurement, RecipeId};

/// A reusable sequence of physical records and boundary operators. Instance
/// IDs are program-global. A use inherits its consumer's scope and activation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ReadoutRecipe {
    /// Parity terms, preserving repeated occurrences.
    #[serde(with = "crate::binary::instance_measurements")]
    pub measurements: Vec<InstanceMeasurement>,
    /// Pauli factors in multiplication order.
    pub operators: Vec<InstanceBoundaryOperator>,
}

/// Append-only pool of immutable readout payloads. Entries contain no other
/// recipe references, so each use expands in time linear in its stored terms.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct RecipePool {
    #[serde(deserialize_with = "super::id::deserialize_pool")]
    pub(super) recipes: Vec<Arc<ReadoutRecipe>>,
}

impl RecipePool {
    /// Create an empty recipe pool.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register an owned recipe.
    ///
    /// # Panics
    /// Panics before insertion if the next ID exceeds `u32`.
    pub fn insert(&mut self, recipe: ReadoutRecipe) -> RecipeId {
        self.insert_shared(Arc::new(recipe))
    }

    /// Register a shared recipe without copying its contents.
    ///
    /// # Panics
    /// Panics before insertion if the next ID exceeds `u32`.
    pub fn insert_shared(&mut self, recipe: Arc<ReadoutRecipe>) -> RecipeId {
        let id = RecipeId(super::id::pool_index(self.len()));
        self.recipes.push(recipe);
        id
    }

    /// Look up one recipe by ID.
    pub fn get(&self, id: RecipeId) -> Option<&ReadoutRecipe> {
        self.recipes.get(id.0 as usize).map(Arc::as_ref)
    }

    /// Borrow the payloads in ID order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (RecipeId, &ReadoutRecipe)> {
        self.iter_shared().map(|(id, recipe)| (id, recipe.as_ref()))
    }

    /// Borrow shared handles in ID order.
    pub fn iter_shared(&self) -> impl ExactSizeIterator<Item = (RecipeId, &Arc<ReadoutRecipe>)> {
        self.recipes
            .iter()
            .enumerate()
            .map(|(i, r)| (RecipeId(super::id::pool_index(i)), r))
    }

    /// Number of stored recipes.
    pub fn len(&self) -> usize {
        self.recipes.len()
    }

    /// Whether the pool contains no recipes.
    pub fn is_empty(&self) -> bool {
        self.recipes.is_empty()
    }
}

impl ClassicalNode {
    /// Ordered shared payloads in addition to this node's inline terms.
    pub fn recipes(&self) -> &[RecipeId] {
        match self {
            Self::Observable { recipes, .. } => recipes,
            _ => &[],
        }
    }

    /// Inline and shared record terms of this node, before structural composition.
    ///
    /// # Panics
    /// Panics if a recipe ID does not belong to the pool. Validate untrusted IR first.
    pub fn readout_measurements<'a>(
        &'a self,
        pool: &'a RecipePool,
    ) -> impl Iterator<Item = InstanceMeasurement> + 'a {
        self.measurements()
            .iter()
            .copied()
            .chain(self.recipes().iter().flat_map(|&id| {
                pool.get(id)
                    .expect("validated readout recipe")
                    .measurements
                    .iter()
                    .copied()
            }))
    }

    /// Inline and shared operators in product order, before structural composition.
    ///
    /// # Panics
    /// Panics if a recipe ID does not belong to the pool. Validate untrusted IR first.
    pub fn readout_operators<'a>(
        &'a self,
        pool: &'a RecipePool,
    ) -> impl Iterator<Item = &'a InstanceBoundaryOperator> {
        self.operators().iter().chain(
            self.recipes()
                .iter()
                .flat_map(|&id| &pool.get(id).expect("validated readout recipe").operators),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Bloq, BloqNodeId, BloqValidationError, ClassicalAssignment, FlattenError, ResolveError,
        TemplateInstanceId,
    };

    const PROGRAM: &str = "BLOQIR 2
template t0 {
 circuit {
  R (0,0) (1,0) (2,0)
  M (0,0):m0 (1,0):m1
 }
}
recipe r0 {
 measurements i0:m0*i0:m0*i0:m1
 operators i0 output X(2,0)
}
recipe r1 {
 measurements i0:m1
 operators i0 output Z(2,0)
}
graph {
 n0 quantum {
  instance i0 t0 @ (0,0)
 }
 n1 observable fragment recipes r0
 n2 observable 7 recipes r1 r0
 n0 -> n1 order
 n1 -> n2 compose 4
}
";

    #[test]
    fn pooled_uses_preserve_physical_parity_dependencies_and_slices() {
        let bloq = Bloq::from_text(PROGRAM).unwrap();
        let text = bloq.to_text();
        assert_eq!(text.matches("recipe r0 {").count(), 1);
        let bytes = bloq.to_binary();
        let expanded = Bloq::from_text(&PROGRAM.replace("fragment recipes r0", "fragment measurements i0:m0*i0:m0*i0:m1 operators i0 output X(2,0)")
            .replace("7 recipes r1 r0", "7 measurements i0:m1*i0:m0*i0:m0*i0:m1 operators i0 output Z(2,0), i0 output X(2,0)")).unwrap();
        let expected = crate::detslice::program_detector_slices(&expanded).unwrap();
        let record = |measurement| InstanceMeasurement {
            instance: TemplateInstanceId(0),
            measurement,
        };
        for mut program in [
            Bloq::from_text(&text).unwrap(),
            Bloq::from_binary(&bytes).unwrap(),
            serde_json::from_str(&serde_json::to_string(&bloq).unwrap()).unwrap(),
        ] {
            assert_eq!(program.to_text(), text);
            assert_eq!(program.to_binary(), bytes);
            program.validate().unwrap();
            program.optimize().unwrap();
            program.flatten().unwrap();
            program.validate().unwrap();
            let node = BloqNodeId(2);
            assert_eq!(
                program[node].try_classical().unwrap().recipes(),
                [RecipeId(1), RecipeId(0)]
            );
            let assignment = ClassicalAssignment::Uniform(false);
            let value = program.resolve_classical(node, assignment).unwrap();
            assert_eq!(value.measurements, [record(1)].into());
            assert_eq!(value.decoder_observables, [7].into());
            assert_eq!(
                program.measurement_dependencies(node, assignment).unwrap(),
                [record(0), record(1)].into()
            );
            let actual = crate::detslice::program_detector_slices(&program).unwrap();
            assert_eq!(actual.per_node, expected.per_node);
            assert_eq!(actual.regions, expected.regions);
            assert_eq!(actual.breaks, expected.breaks);
        }
    }

    #[test]
    fn malformed_recipes_fail_before_expansion_or_mutation() {
        for text in [
            PROGRAM.replace("recipe r0", "recipe r1"),
            PROGRAM.replace("recipe r1", "recipe r0"),
            PROGRAM.replace("measurements i0:m1", "recipes r1"),
            PROGRAM.replace("recipes r1 r0", "recipes"),
            PROGRAM.replace("recipes r0", "recipes r4294967296"),
            PROGRAM.replace("recipes r0", "recipes t0"),
        ] {
            assert!(Bloq::from_text(&text).is_err(), "{text}");
        }
        let mut missing = Bloq::from_text(&PROGRAM.replace("recipes r1 r0", "recipes r9")).unwrap();
        let original = missing.to_binary();
        assert!(matches!(
            missing.validate(),
            Err(BloqValidationError::UnknownRecipe {
                node: BloqNodeId(2),
                recipe: RecipeId(9)
            })
        ));
        assert!(matches!(
            missing.resolve_classical(BloqNodeId(2), ClassicalAssignment::Uniform(false)),
            Err(ResolveError::UnknownRecipe(RecipeId(9)))
        ));
        assert!(matches!(
            missing.flatten(),
            Err(FlattenError::UnknownRecipe(RecipeId(9)))
        ));
        assert_eq!(missing.to_binary(), original);
    }

    #[test]
    fn each_recipe_use_checks_its_instance_measurement_and_order() {
        let validate =
            |a: &str, b: &str| Bloq::from_text(&PROGRAM.replace(a, b)).unwrap().validate();
        assert!(matches!(
            validate("i0:m0", "i0:m8"),
            Err(BloqValidationError::UnknownInstanceMeasurement { measurement: 8, .. })
        ));
        assert!(matches!(
            validate("operators i0", "operators i99"),
            Err(BloqValidationError::UnknownTemplateInstance {
                instance: TemplateInstanceId(99),
                ..
            })
        ));
        assert!(matches!(
            validate(
                "n0 -> n1 order",
                "n0 -> n1 order\n n3 observable 8 recipes r0"
            ),
            Err(BloqValidationError::UnorderedNodeMeasurement {
                node: BloqNodeId(3),
                ..
            })
        ));
    }
}
