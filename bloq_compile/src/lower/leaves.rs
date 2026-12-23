//! Signed frame equations for the native and pinned Clifford lowerers.
use bloq_ir::{
    Basis, Bloq, BloqEdge, BloqNode, BloqNodeId, ClassicalExpr, ClassicalNode, NodeProvenance,
};
use glam::IVec3;
use smallvec::SmallVec;

/// Allocate the frame immediately so other frames can reference it before
/// back-substitution. Every input occurrence owns a distinct slot (WF-11).
pub(crate) struct FrameExprBuilder {
    pub node: BloqNodeId,
    slot: u32,
    terms: SmallVec<[ClassicalExpr; 1]>,
    sign: bool,
}

impl FrameExprBuilder {
    pub(crate) fn new(bloq: &mut Bloq, port: IVec3, basis: Basis) -> Self {
        let node = bloq.add_node(
            BloqNode::classical(ClassicalNode::Compute {
                expr: ClassicalExpr::Const(false),
            })
            .with_provenance(NodeProvenance::OutputFrame { port, basis }),
        );
        Self {
            node,
            slot: 0,
            terms: SmallVec::new(),
            sign: false,
        }
    }

    fn input(&mut self, bloq: &mut Bloq, producer: BloqNodeId) -> ClassicalExpr {
        let slot = self.slot;
        self.slot += 1;
        bloq.add_edge(producer, self.node, BloqEdge::value(slot));
        ClassicalExpr::In(slot)
    }

    pub(crate) fn add(&mut self, bloq: &mut Bloq, producer: BloqNodeId, sign: bool) {
        let input = self.input(bloq, producer);
        self.terms.push(input);
        self.sign ^= sign;
    }

    pub(crate) fn fold(
        &mut self,
        bloq: &mut Bloq,
        producer: BloqNodeId,
        guard: Option<BloqNodeId>,
    ) {
        let value = self.input(bloq, producer);
        let term = match guard {
            Some(id) => ClassicalExpr::And(Box::new([self.input(bloq, id), value])),
            None => value,
        };
        self.terms.push(term);
    }

    pub(crate) fn finish(mut self, bloq: &mut Bloq, guard: Option<BloqNodeId>) {
        let mut expr = match std::mem::take(&mut self.terms).into_inner() {
            Ok([term]) => term,
            Err(terms) => ClassicalExpr::xor(terms.into_vec()),
        };
        if self.sign {
            expr = ClassicalExpr::Not(Box::new(expr));
        }
        if let Some(predicate) = guard {
            expr = ClassicalExpr::And(Box::new([self.input(bloq, predicate), expr]));
        }
        *bloq
            .node_mut(self.node)
            .and_then(BloqNode::try_classical_mut)
            .expect("frame is a compute node") = ClassicalNode::Compute { expr };
    }
}
