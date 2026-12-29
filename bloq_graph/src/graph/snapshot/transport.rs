//! Only source fields cross the wire. Keep graph-wide validation in the
//! checked restore methods and use constructors for constrained value types.

use glam::{IVec2, IVec3};
use serde::de::{Error, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use self::buffer::RawMapValue;
use super::{DefinitionSnapshot, SOURCE_SNAPSHOT_VERSION, SourceSnapshot};
use crate::{
    Basis, Block, BlockKind, BranchArm, CubeHeight, Direction, GradualRotation, ModuleRotation,
    PatchRotationKind, Pipe, PortRole, UDirection,
};

mod buffer;

// Preserve both version-1 representations for displaced rotations. The first
// two binary tags are the old Basis discriminants followed by the movement.
#[derive(Serialize, Deserialize)]
enum BinaryRotation {
    X(IVec2),
    Z(IVec2),
    Gradual(Basis, GradualRotation),
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RotationFields {
    basis: Basis,
    #[serde(skip_serializing_if = "Option::is_none")]
    movement: Option<IVec2>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gradual: Option<GradualRotation>,
}

impl Serialize for PatchRotationKind {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let gradual = self.gradual_rotation();
        if serializer.is_human_readable() {
            return RotationFields {
                basis: self.basis(),
                movement: gradual.is_none().then(|| self.movement()),
                gradual,
            }
            .serialize(serializer);
        }
        match (self.basis(), gradual) {
            (basis, Some(rotation)) => BinaryRotation::Gradual(basis, rotation),
            (Basis::X, None) => BinaryRotation::X(self.movement()),
            (Basis::Z, None) => BinaryRotation::Z(self.movement()),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PatchRotationKind {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if deserializer.is_human_readable() {
            let fields = RotationFields::deserialize(deserializer)?;
            match (fields.movement, fields.gradual) {
                (Some(movement), None) => Self::new(fields.basis, movement),
                (None, Some(rotation)) => Self::gradual(fields.basis, rotation),
                _ => {
                    return Err(D::Error::custom(
                        "expected exactly one of movement and gradual",
                    ));
                }
            }
        } else {
            match BinaryRotation::deserialize(deserializer)? {
                BinaryRotation::X(movement) => Self::new(Basis::X, movement),
                BinaryRotation::Z(movement) => Self::new(Basis::Z, movement),
                BinaryRotation::Gradual(basis, rotation) => Self::gradual(basis, rotation),
            }
        }
        .map_err(D::Error::custom)
    }
}

// The version belongs to the transport, not to Rust snapshot literals.
#[derive(Serialize)]
struct Envelope<'a> {
    version: u32,
    root: &'a DefinitionSnapshot,
    definitions: &'a [DefinitionSnapshot],
}

fn check_version<E: Error>(version: u32) -> Result<(), E> {
    if version != SOURCE_SNAPSHOT_VERSION {
        return Err(E::custom(format_args!(
            "unsupported source snapshot version {version}"
        )));
    }
    Ok(())
}

impl Serialize for SourceSnapshot {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Envelope {
            version: SOURCE_SNAPSHOT_VERSION,
            root: &self.root,
            definitions: &self.definitions,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SourceSnapshot {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_struct("Envelope", FIELDS, EnvelopeVisitor)
    }
}

const FIELDS: &[&str] = &["version", "root", "definitions"];

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "lowercase")]
enum Field {
    Version,
    Root,
    Definitions,
    Unknown(String),
}

struct EnvelopeVisitor;

impl<'de> Visitor<'de> for EnvelopeVisitor {
    type Value = SourceSnapshot;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a versioned source snapshot")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let version = seq
            .next_element()?
            .ok_or_else(|| A::Error::invalid_length(0, &self))?;
        check_version(version)?;
        Ok(SourceSnapshot {
            root: seq
                .next_element()?
                .ok_or_else(|| A::Error::invalid_length(1, &self))?,
            definitions: seq
                .next_element()?
                .ok_or_else(|| A::Error::invalid_length(2, &self))?,
        })
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        // A future version may replace the entire payload. Buffer at most the
        // two known fields before the header, deferring even schema errors.
        let mut root = None;
        let mut definitions = None;
        let mut error = None;
        loop {
            let field = map
                .next_key()?
                .ok_or_else(|| A::Error::missing_field("version"))?;
            let invalid = match field {
                Field::Version => {
                    check_version(map.next_value()?)?;
                    break;
                }
                Field::Root if root.is_none() => {
                    root = Some(map.next_value::<RawMapValue>()?);
                    continue;
                }
                Field::Definitions if definitions.is_none() => {
                    definitions = Some(map.next_value::<RawMapValue>()?);
                    continue;
                }
                Field::Root => A::Error::duplicate_field("root"),
                Field::Definitions => A::Error::duplicate_field("definitions"),
                Field::Unknown(name) => A::Error::unknown_field(&name, FIELDS),
            };
            error.get_or_insert(invalid);
            map.next_value::<IgnoredAny>()?;
        }
        if let Some(error) = error {
            return Err(error);
        }
        let mut root = root
            .map(DefinitionSnapshot::deserialize)
            .transpose()
            .map_err(A::Error::custom)?;
        let mut definitions = definitions
            .map(Vec::deserialize)
            .transpose()
            .map_err(A::Error::custom)?;
        while let Some(field) = map.next_key()? {
            match field {
                Field::Root if root.is_none() => root = Some(map.next_value()?),
                Field::Definitions if definitions.is_none() => {
                    definitions = Some(map.next_value()?)
                }
                Field::Version => return Err(A::Error::duplicate_field("version")),
                Field::Root => return Err(A::Error::duplicate_field("root")),
                Field::Definitions => return Err(A::Error::duplicate_field("definitions")),
                Field::Unknown(name) => return Err(A::Error::unknown_field(&name, FIELDS)),
            }
        }
        Ok(SourceSnapshot {
            root: root.ok_or_else(|| A::Error::missing_field("root"))?,
            definitions: definitions.ok_or_else(|| A::Error::missing_field("definitions"))?,
        })
    }
}

impl<'de> Deserialize<'de> for ModuleRotation {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Rotation {
            axis: UDirection,
            quarter_turns: u8,
        }
        let rotation = Rotation::deserialize(deserializer)?;
        if rotation.quarter_turns > 3 {
            return Err(D::Error::custom("invalid module rotation"));
        }
        Ok(Self::new(rotation.axis, i32::from(rotation.quarter_turns)))
    }
}

impl<'de> Deserialize<'de> for BranchArm {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Arm {
            blocks: Vec<Block>,
            pipes: Vec<Pipe>,
        }
        let arm = Arm::deserialize(deserializer)?;
        Ok(Self::new(arm.blocks, arm.pipes))
    }
}

impl<'de> Deserialize<'de> for Pipe {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            src: IVec3,
            dir: Direction,
            hadamard: bool,
            tag: String,
        }
        let fields = Fields::deserialize(deserializer)?;
        let pipe = Self::new(fields.src, fields.dir)
            .with_tag(fields.tag)
            .map_err(D::Error::custom)?;
        // BranchArm::new sorts by both endpoints before graph restoration.
        pipe.try_dst().map_err(D::Error::custom)?;
        Ok(if fields.hadamard {
            pipe.with_hadamard()
        } else {
            pipe
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BlockFields<Tag> {
    pos: IVec3,
    kind: BlockKind,
    height: Option<(u32, u32, i32)>,
    color: Option<[u8; 3]>,
    role: Option<PortRole>,
    tag: Tag,
}

impl Serialize for Block {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let height = self.height();
        BlockFields {
            pos: self.pos(),
            kind: self.kind(),
            height: (!height.is_default())
                .then(|| (height.numerator(), height.denominator(), height.offset())),
            color: self.port_color.map(|c| [c.r, c.g, c.b]),
            role: self.port_role(),
            tag: &self.tag,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Block {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let fields = BlockFields::<String>::deserialize(deserializer)?;
        let mut block = Self::new(fields.pos, fields.kind);
        if let Some((n, d, offset)) = fields.height {
            let height = CubeHeight::new(n, d, offset).map_err(D::Error::custom)?;
            block = block.with_height(height).map_err(D::Error::custom)?;
        }
        if let Some(color) = fields.color {
            block = block.with_port_color(color).map_err(D::Error::custom)?;
        }
        if let Some(role) = fields.role {
            block = block.with_port_role(role).map_err(D::Error::custom)?;
        }
        block
            .checked_reserved_positions()
            .map_err(D::Error::custom)?;
        block.with_tag(fields.tag).map_err(D::Error::custom)
    }
}
