// Copyright 2026 FastLabs Developers
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Serde adapters for encoded byte fields.
//!
//! Use [`Array`] or [`OptionalArray`] for fixed-size arrays. With `alloc`, use a
//! profile directly for `Vec<u8>` or `OptionalVec` for `Option<Vec<u8>>`.
//!
//! Optional fields preserve Serde's `Some` and `None` representations. In JSON,
//! `null` means `None`, while an empty string represents a present, empty value.
//! Add `#[serde(default)]` to accept missing fields and
//! `#[serde(skip_serializing_if = "Option::is_none")]` to omit absent values.
//!
//! When using `use bases::*;`, import Serde traits from `::serde` to distinguish
//! the external crate from this module.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::marker::PhantomData;

use serde_core::Deserialize;
use serde_core::Deserializer;
use serde_core::Serialize;
use serde_core::Serializer;

use crate::Codec;

/// A Serde adapter for `[u8; N]` fields encoded with profile `C`.
///
/// The field type determines `N`. Deserialization rejects input that does
/// not decode to exactly `N` bytes.
///
/// The adapter works without `alloc`.
/// Allocation by the serializer or deserializer depends on the format.
///
/// # Examples
///
/// ```
/// use bases::Base16Lower;
/// use bases::serde::Array;
/// use serde::Deserialize;
/// use serde::Serialize;
///
/// #[derive(Debug, PartialEq, Serialize, Deserialize)]
/// struct Record {
///     #[serde(with = "Array::<Base16Lower>")]
///     digest: [u8; 4],
/// }
///
/// let record = Record {
///     digest: [0xde, 0xad, 0xbe, 0xef],
/// };
/// let json = r#"{"digest":"deadbeef"}"#;
/// assert_eq!(serde_json::to_string(&record).unwrap(), json);
/// assert_eq!(serde_json::from_str::<Record>(json).unwrap(), record);
/// ```
pub struct Array<C: Codec>(PhantomData<C>);

impl<C: Codec> Array<C> {
    /// Serializes a byte array as an encoded string using profile `C`.
    ///
    /// # Errors
    ///
    /// Returns any error reported by `serializer`.
    #[inline]
    pub fn serialize<S: Serializer, const N: usize>(
        bytes: &[u8; N],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        C::serialize(bytes, serializer)
    }

    /// Deserializes an encoded string into a byte array using profile `C`.
    ///
    /// # Errors
    ///
    /// Returns a deserialization error if the input is not a valid encoded
    /// string for this profile or does not decode to exactly `N` bytes.
    #[inline]
    pub fn deserialize<'de, D: Deserializer<'de>, const N: usize>(
        deserializer: D,
    ) -> Result<[u8; N], D::Error> {
        C::deserialize_array(deserializer)
    }
}

/// A Serde adapter for `Option<[u8; N]>` fields encoded with profile `C`.
///
/// Present values follow [`Array`]'s encoding and exact-length rules. Absent
/// values use Serde's `None` representation. This adapter works without `alloc`.
///
/// # Examples
///
/// ```
/// use bases::Base16Lower;
/// use bases::serde::OptionalArray;
/// use serde::Deserialize;
/// use serde::Serialize;
///
/// #[derive(Debug, PartialEq, Serialize, Deserialize)]
/// struct Record {
///     #[serde(
///         default,
///         with = "OptionalArray::<Base16Lower>",
///         skip_serializing_if = "Option::is_none"
///     )]
///     digest: Option<[u8; 4]>,
/// }
///
/// let absent = Record { digest: None };
/// assert_eq!(serde_json::from_str::<Record>("{}").unwrap(), absent);
/// assert_eq!(serde_json::to_string(&absent).unwrap(), "{}");
/// let json = r#"{"digest":"deadbeef"}"#;
/// let present = Record {
///     digest: Some([0xde, 0xad, 0xbe, 0xef]),
/// };
/// assert_eq!(serde_json::from_str::<Record>(json).unwrap(), present);
/// assert_eq!(serde_json::to_string(&present).unwrap(), json);
/// ```
pub struct OptionalArray<C: Codec>(PhantomData<C>);

impl<C: Codec> OptionalArray<C> {
    /// Serializes an optional byte array using profile `C` for present values.
    ///
    /// # Errors
    ///
    /// Returns any error reported by `serializer`.
    #[inline]
    pub fn serialize<S: Serializer, const N: usize>(
        bytes: &Option<[u8; N]>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serialize_option::<C, _, S>(bytes, serializer)
    }

    /// Deserializes an optional encoded string into a byte array using profile `C`.
    ///
    /// # Errors
    ///
    /// Returns a deserialization error if a present value is not valid for the
    /// profile or does not decode to exactly `N` bytes.
    #[inline]
    pub fn deserialize<'de, D: Deserializer<'de>, const N: usize>(
        deserializer: D,
    ) -> Result<Option<[u8; N]>, D::Error> {
        deserialize_option::<C, _, D>(deserializer)
    }
}

/// A Serde adapter for `Option<Vec<u8>>` fields encoded with profile `C`.
///
/// Present values follow the profile's encoding rules. Absent values use
/// Serde's `None` representation. An empty string decodes to `Some(Vec::new())`.
///
/// # Examples
///
/// ```
/// use bases::Base64;
/// use bases::serde::OptionalVec;
/// use serde::Deserialize;
/// use serde::Serialize;
///
/// #[derive(Debug, PartialEq, Serialize, Deserialize)]
/// struct Record {
///     #[serde(default, with = "OptionalVec::<Base64>")]
///     payload: Option<Vec<u8>>,
/// }
///
/// let absent = Record { payload: None };
/// assert_eq!(serde_json::from_str::<Record>("{}").unwrap(), absent);
/// assert_eq!(
///     serde_json::to_string(&absent).unwrap(),
///     r#"{"payload":null}"#
/// );
/// let empty = Record {
///     payload: Some(Vec::new()),
/// };
/// let json = r#"{"payload":""}"#;
/// assert_eq!(serde_json::from_str::<Record>(json).unwrap(), empty);
/// assert_eq!(serde_json::to_string(&empty).unwrap(), json);
/// ```
#[cfg(feature = "alloc")]
#[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
pub struct OptionalVec<C: Codec>(PhantomData<C>);

#[cfg(feature = "alloc")]
impl<C: Codec> OptionalVec<C> {
    /// Serializes an optional byte vector using profile `C` for present values.
    ///
    /// # Errors
    ///
    /// Returns any error reported by `serializer`.
    #[inline]
    pub fn serialize<S: Serializer>(
        bytes: &Option<Vec<u8>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serialize_option::<C, _, S>(bytes, serializer)
    }

    /// Deserializes an optional encoded string into a byte vector using profile `C`.
    ///
    /// # Errors
    ///
    /// Returns a deserialization error if a present value is not valid for the profile.
    #[inline]
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Vec<u8>>, D::Error> {
        deserialize_option::<C, _, D>(deserializer)
    }
}

// Wrap only the payload so Serde handles the option tag for every format.
struct Encoded<C, T>(T, PhantomData<C>);

impl<C: Codec> Serialize for Encoded<C, &[u8]> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        C::serialize(self.0, serializer)
    }
}

impl<'de, C: Codec, const N: usize> Deserialize<'de> for Encoded<C, [u8; N]> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        C::deserialize_array(deserializer).map(|bytes| Self(bytes, PhantomData))
    }
}

#[cfg(feature = "alloc")]
impl<'de, C: Codec> Deserialize<'de> for Encoded<C, Vec<u8>> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        C::deserialize(deserializer).map(|bytes| Self(bytes, PhantomData))
    }
}

fn serialize_option<C: Codec, T: AsRef<[u8]>, S: Serializer>(
    bytes: &Option<T>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    bytes
        .as_ref()
        .map(|bytes| Encoded::<C, _>(bytes.as_ref(), PhantomData))
        .serialize(serializer)
}

fn deserialize_option<'de, C, T, D>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    Encoded<C, T>: Deserialize<'de>,
{
    let value = Option::<Encoded<C, T>>::deserialize(deserializer)?;
    Ok(value.map(|encoded| encoded.0))
}

pub(crate) mod profile {
    #[cfg(feature = "alloc")]
    use alloc::vec::Vec;
    use core::fmt;
    use core::marker::PhantomData;

    use serde_core::Deserializer;
    use serde_core::Serializer;
    use serde_core::de::Error;
    use serde_core::de::Visitor;

    use crate::Codec;
    use crate::codec;

    pub fn serialize<C, T, S>(bytes: &T, serializer: S) -> Result<S::Ok, S::Error>
    where
        C: Codec,
        T: ?Sized + AsRef<[u8]>,
        S: Serializer,
    {
        serializer.collect_str(&C::display(bytes.as_ref()))
    }

    pub fn deserialize_array<'de, C, D, const N: usize>(
        deserializer: D,
    ) -> Result<[u8; N], D::Error>
    where
        C: Codec,
        D: Deserializer<'de>,
    {
        struct ArrayVisitor<C, const N: usize>(PhantomData<C>);

        impl<C: Codec, const N: usize> Visitor<'_> for ArrayVisitor<C, N> {
            type Value = [u8; N];

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "a {} encoded string", C::name())
            }

            fn visit_str<E: Error>(self, value: &str) -> Result<Self::Value, E> {
                codec::decode_array::<C, N>(value.as_bytes()).map_err(E::custom)
            }

            fn visit_bytes<E: Error>(self, value: &[u8]) -> Result<Self::Value, E> {
                codec::decode_array::<C, N>(value).map_err(E::custom)
            }
        }

        deserializer.deserialize_str(ArrayVisitor::<C, N>(PhantomData))
    }

    #[cfg(feature = "alloc")]
    pub fn deserialize<'de, C, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
    where
        C: Codec,
        D: Deserializer<'de>,
    {
        struct VecVisitor<C>(PhantomData<C>);

        impl<C: Codec> Visitor<'_> for VecVisitor<C> {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "a {} encoded string", C::name())
            }

            fn visit_str<E: Error>(self, value: &str) -> Result<Self::Value, E> {
                codec::decode::<C>(value.as_bytes()).map_err(E::custom)
            }

            fn visit_bytes<E: Error>(self, value: &[u8]) -> Result<Self::Value, E> {
                codec::decode::<C>(value).map_err(E::custom)
            }
        }

        deserializer.deserialize_str(VecVisitor::<C>(PhantomData))
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use serde::Deserialize;
    use serde::Serialize;

    #[derive(Debug, Eq, PartialEq, Serialize, Deserialize)]
    struct Packet {
        #[serde(with = "crate::Base64")]
        payload: Vec<u8>,
        #[serde(
            serialize_with = "crate::Base16Lower::serialize",
            deserialize_with = "crate::Base16Lower::deserialize_array"
        )]
        digest: [u8; 4],
        #[serde(with = "crate::Base64UrlUnpadded")]
        cursor: Vec<u8>,
    }

    #[test]
    fn serde_with_profile_roundtrip() {
        let packet = Packet {
            payload: vec![0x66, 0x6f, 0x6f],
            digest: [0xde, 0xad, 0xbe, 0xef],
            cursor: vec![0xfb, 0xff],
        };

        let json = serde_json::to_string(&packet).unwrap();
        assert_eq!(
            json,
            r#"{"payload":"Zm9v","digest":"deadbeef","cursor":"-_8"}"#
        );

        let decoded: Packet = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, packet);
    }

    #[test]
    fn serde_rejects_invalid_length_and_data() {
        let bad_len = r#"{"payload":"Zm9v","digest":"dead","cursor":"-_8"}"#;
        assert!(serde_json::from_str::<Packet>(bad_len).is_err());

        let bad_char = r#"{"payload":"Zm!v","digest":"deadbeef","cursor":"-_8"}"#;
        assert!(serde_json::from_str::<Packet>(bad_char).is_err());
    }
}

#[cfg(all(test, not(feature = "alloc")))]
mod tests_no_alloc {
    use serde::Deserialize;
    use serde::Serialize;

    use crate::Base64;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Digest {
        #[serde(
            serialize_with = "Base64::serialize",
            deserialize_with = "Base64::deserialize_array"
        )]
        bytes: [u8; 3],
    }

    #[test]
    fn fixed_array_serde_without_alloc() {
        let digest = Digest { bytes: *b"foo" };
        let wire = r#"{"bytes":"Zm9v"}"#;
        assert_eq!(serde_json::to_string(&digest).unwrap(), wire);
        assert_eq!(serde_json::from_str::<Digest>(wire).unwrap(), digest);
        for invalid in [
            r#"{"bytes":"Zg=="}"#,
            r#"{"bytes":"Zm9vYg=="}"#,
            r#"{"bytes":"Zm!v"}"#,
        ] {
            assert!(serde_json::from_str::<Digest>(invalid).is_err());
        }
    }
}

#[cfg(test)]
mod adapter_tests {
    use serde::Deserialize;
    use serde::Serialize;

    use crate::Base64;
    use crate::serde::Array;
    use crate::serde::OptionalArray;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Record {
        #[serde(with = "Array::<Base64>")]
        byte: [u8; 1],
        #[serde(with = "Array::<Base64>")]
        empty: [u8; 0],
        #[serde(default, with = "OptionalArray::<Base64>")]
        optional: Option<[u8; 1]>,
        #[serde(
            default,
            with = "OptionalArray::<Base64>",
            skip_serializing_if = "Option::is_none"
        )]
        optional_empty: Option<[u8; 0]>,
    }

    #[test]
    fn array_adapters_infer_each_field_length() {
        for (optional, optional_empty, json) in [
            (None, None, r#"{"byte":"Zg==","empty":"","optional":null}"#),
            (
                Some(*b"f"),
                Some([]),
                r#"{"byte":"Zg==","empty":"","optional":"Zg==","optional_empty":""}"#,
            ),
        ] {
            let record = Record {
                byte: *b"f",
                empty: [],
                optional,
                optional_empty,
            };
            assert_eq!(serde_json::to_string(&record).unwrap(), json);
            assert_eq!(serde_json::from_str::<Record>(json).unwrap(), record);
        }
    }

    #[test]
    fn array_adapters_enforce_length_and_profile() {
        for invalid in [
            r#"{"byte":"","empty":""}"#,
            r#"{"byte":"Zm8=","empty":""}"#,
            r#"{"byte":"Zh==","empty":""}"#,
            r#"{"byte":"Zg==","empty":"Zg=="}"#,
            r#"{"byte":"Zg==","empty":"","optional":""}"#,
            r#"{"byte":"Zg==","empty":"","optional":"Zm8="}"#,
            r#"{"byte":"Zg==","empty":"","optional":"Zg"}"#,
            r#"{"byte":"Zg==","empty":"","optional_empty":"Zg=="}"#,
        ] {
            assert!(
                serde_json::from_str::<Record>(invalid).is_err(),
                "{invalid}"
            );
        }
    }
}
