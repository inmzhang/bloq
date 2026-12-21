//! Serialize the VM's JSON-shaped records directly into Python. Only the
//! final object construction needs the GIL. Keep the representation shared
//! with the Rust wire schema, including serde's renamed and tagged enums.

use std::fmt;

use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde::ser::{self, Impossible, Serialize, SerializeStruct, Serializer};

pub(crate) fn to_object(py: Python<'_>, value: &impl Serialize) -> PyResult<Py<PyAny>> {
    value
        .serialize(PyObjectSerializer(py))
        .map(Bound::unbind)
        .map_err(|err| err.0)
}

struct PyObjectSerializer<'py>(Python<'py>);

#[derive(Debug)]
struct Error(PyErr);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for Error {}

impl ser::Error for Error {
    fn custom<T: fmt::Display>(message: T) -> Self {
        Self(crate::errors::RuntimeError::new_err(message.to_string()))
    }
}

impl From<PyErr> for Error {
    fn from(err: PyErr) -> Self {
        Self(err)
    }
}

type Result<T> = std::result::Result<T, Error>;

macro_rules! scalars {
    ($($name:ident: $ty:ty),* $(,)?) => {
        $(fn $name(self, value: $ty) -> Result<Self::Ok> {
            Ok(value.into_bound_py_any(self.0)?)
        })*
    };
}

impl<'py> Serializer for PyObjectSerializer<'py> {
    type Ok = Bound<'py, PyAny>;
    type Error = Error;
    type SerializeSeq = List<'py>;
    type SerializeTuple = List<'py>;
    type SerializeTupleStruct = List<'py>;
    type SerializeStruct = Record<'py>;
    type SerializeMap = Impossible<Self::Ok, Error>;
    type SerializeTupleVariant = Impossible<Self::Ok, Error>;
    type SerializeStructVariant = Impossible<Self::Ok, Error>;

    scalars! {
        serialize_bool: bool, serialize_str: &str, serialize_char: char,
        serialize_i8: i8, serialize_i16: i16, serialize_i32: i32, serialize_i64: i64,
        serialize_u8: u8, serialize_u16: u16, serialize_u32: u32, serialize_u64: u64,
    }

    fn serialize_f64(self, value: f64) -> Result<Self::Ok> {
        // JSON encodes a non-finite float as null.
        Ok(value
            .is_finite()
            .then_some(value)
            .into_bound_py_any(self.0)?)
    }

    fn serialize_f32(self, value: f32) -> Result<Self::Ok> {
        self.serialize_f64(value.into())
    }

    fn serialize_bytes(self, bytes: &[u8]) -> Result<Self::Ok> {
        bytes.serialize(self)
    }

    fn serialize_unit(self) -> Result<Self::Ok> {
        Ok(self.0.None().into_bound(self.0))
    }

    fn serialize_unit_struct(self, _: &'static str) -> Result<Self::Ok> {
        self.serialize_unit()
    }

    fn serialize_none(self) -> Result<Self::Ok> {
        self.serialize_unit()
    }

    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Self::Ok> {
        value.serialize(self)
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        value: &T,
    ) -> Result<Self::Ok> {
        value.serialize(self)
    }

    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        name: &'static str,
    ) -> Result<Self::Ok> {
        self.serialize_str(name)
    }

    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq> {
        Ok(List(PyList::empty(self.0)))
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_struct(
        self,
        _: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct> {
        self.serialize_tuple(len)
    }

    fn serialize_struct(self, _: &'static str, _: usize) -> Result<Self::SerializeStruct> {
        Ok(Record(PyDict::new(self.0)))
    }

    // Neither VM result contains maps or externally tagged payloads. Fail
    // explicitly if the schema grows beyond the supported record shapes.
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap> {
        Err(ser::Error::custom("unexpected map in VM result"))
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        enum_name: &'static str,
        _: u32,
        name: &'static str,
        _: &T,
    ) -> Result<Self::Ok> {
        Err(ser::Error::custom(format_args!(
            "unsupported newtype variant {enum_name}::{name} in VM result"
        )))
    }

    fn serialize_tuple_variant(
        self,
        enum_name: &'static str,
        _: u32,
        name: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant> {
        Err(ser::Error::custom(format_args!(
            "unsupported tuple variant {enum_name}::{name} in VM result"
        )))
    }

    fn serialize_struct_variant(
        self,
        enum_name: &'static str,
        _: u32,
        name: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant> {
        Err(ser::Error::custom(format_args!(
            "unsupported struct variant {enum_name}::{name} in VM result"
        )))
    }
}

struct Record<'py>(Bound<'py, PyDict>);

impl<'py> SerializeStruct for Record<'py> {
    type Ok = Bound<'py, PyAny>;
    type Error = Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<()> {
        let value = value.serialize(PyObjectSerializer(self.0.py()))?;
        Ok(self.0.set_item(key, value)?)
    }

    fn end(self) -> Result<Self::Ok> {
        Ok(self.0.into_any())
    }
}

struct List<'py>(Bound<'py, PyList>);

// Tuples, fixed-size arrays and vectors are all JSON arrays.
macro_rules! list {
    ($trait:ident, $push:ident) => {
        impl<'py> ser::$trait for List<'py> {
            type Ok = Bound<'py, PyAny>;
            type Error = Error;

            fn $push<T: ?Sized + Serialize>(&mut self, item: &T) -> Result<()> {
                let value = item.serialize(PyObjectSerializer(self.0.py()))?;
                Ok(self.0.append(value)?)
            }

            fn end(self) -> Result<Self::Ok> {
                Ok(self.0.into_any())
            }
        }
    };
}
list!(SerializeSeq, serialize_element);
list!(SerializeTuple, serialize_element);
list!(SerializeTupleStruct, serialize_field);
