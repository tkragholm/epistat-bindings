//! Typed columns of a frame.
//!
//! Each reader takes the column by name and returns its values as the type
//! the estimator reads. A column already of that type is borrowed, not
//! copied. A column of another type is converted only when every value
//! converts exactly: whole numbers held as doubles, as R holds them, and
//! integers of another width, as Polars holds them. Anything else is an error
//! that names the column, and a null is an error that names the column and
//! its first null row. Nothing is dropped, filled or rounded.

use std::borrow::Cow;
use std::collections::HashMap;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type,
    UInt64Type,
};
use arrow_array::{Array, ArrayRef, PrimitiveArray, RecordBatch};
use arrow_schema::DataType;

use crate::error::{Error, Result};

/// The largest integer every smaller one of which a double holds exactly.
const EXACT_INTEGER: f64 = 9_007_199_254_740_992.0;

/// The column `name` of `batch`.
///
/// # Errors
///
/// When `batch` has no column `name`, naming the columns it has.
pub fn column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ArrayRef> {
    batch.column_by_name(name).ok_or_else(|| {
        let present: Vec<&str> = batch
            .schema_ref()
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect();
        Error::input(format!(
            "the frame has no column {name}; it has {}",
            if present.is_empty() {
                "none".to_owned()
            } else {
                present.join(", ")
            }
        ))
    })
}

/// Refuses a column with a null, naming its first null row.
fn no_nulls(array: &dyn Array, name: &str) -> Result<()> {
    match array.logical_nulls() {
        Some(nulls) if nulls.null_count() > 0 => {
            let row = nulls.iter().position(|valid| !valid).unwrap_or(0);
            Err(Error::input(format!(
                "column {name} has a null in row {row}; filter or fill it before the call"
            )))
        }
        _ => Ok(()),
    }
}

fn wrong_type(name: &str, found: &DataType, expected: &str) -> Error {
    Error::input(format!(
        "column {name} is {found}, and {expected} was expected"
    ))
}

/// Converts each value with `convert`, which says why a value does not fit.
fn convert<T, U: Copy + std::fmt::Display>(
    values: &[U],
    name: &str,
    convert: impl Fn(U) -> Option<T>,
    expected: &str,
) -> Result<Vec<T>> {
    values
        .iter()
        .enumerate()
        .map(|(row, &value)| {
            convert(value).ok_or_else(|| {
                Error::input(format!(
                    "column {name} holds {value} in row {row}, which is not {expected}"
                ))
            })
        })
        .collect()
}

fn values<T: arrow_array::types::ArrowPrimitiveType>(array: &dyn Array) -> &[T::Native] {
    array.as_primitive::<T>().values()
}

/// A double column.
///
/// Integer columns are converted, each value exactly.
///
/// # Errors
///
/// For a missing column, a null, another type, or an integer beyond 2^53.
pub fn f64s<'a>(batch: &'a RecordBatch, name: &str) -> Result<Cow<'a, [f64]>> {
    let array = column(batch, name)?;
    no_nulls(array, name)?;
    let exact = |v: f64| (v.abs() <= EXACT_INTEGER).then_some(v);
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "a conversion is kept only when it converts back to the same integer"
    )]
    Ok(match array.data_type() {
        DataType::Float64 => Cow::Borrowed(values::<Float64Type>(array)),
        DataType::Int32 => Cow::Owned(
            values::<Int32Type>(array)
                .iter()
                .map(|&v| f64::from(v))
                .collect(),
        ),
        DataType::UInt32 => Cow::Owned(
            values::<UInt32Type>(array)
                .iter()
                .map(|&v| f64::from(v))
                .collect(),
        ),
        DataType::Int64 => Cow::Owned(convert(
            values::<Int64Type>(array),
            name,
            |v| exact(v as f64).filter(|f| *f as i64 == v),
            "a double held exactly",
        )?),
        other => return Err(wrong_type(name, other, "a double or integer column")),
    })
}

/// An integer column as `i32`.
///
/// Other integer widths are converted when the value fits, and doubles when
/// they hold a whole number that fits.
///
/// # Errors
///
/// For a missing column, a null, another type, or a value that does not fit.
pub fn i32s<'a>(batch: &'a RecordBatch, name: &str) -> Result<Cow<'a, [i32]>> {
    let array = column(batch, name)?;
    no_nulls(array, name)?;
    let fits = "a whole number that fits a 32-bit integer";
    Ok(match array.data_type() {
        DataType::Int32 => Cow::Borrowed(values::<Int32Type>(array)),
        DataType::Int8 => Cow::Owned(
            values::<Int8Type>(array)
                .iter()
                .map(|&v| i32::from(v))
                .collect(),
        ),
        DataType::Int16 => Cow::Owned(
            values::<Int16Type>(array)
                .iter()
                .map(|&v| i32::from(v))
                .collect(),
        ),
        DataType::UInt8 => Cow::Owned(
            values::<UInt8Type>(array)
                .iter()
                .map(|&v| i32::from(v))
                .collect(),
        ),
        DataType::UInt16 => Cow::Owned(
            values::<UInt16Type>(array)
                .iter()
                .map(|&v| i32::from(v))
                .collect(),
        ),
        DataType::Int64 => Cow::Owned(convert(
            values::<Int64Type>(array),
            name,
            |v| i32::try_from(v).ok(),
            fits,
        )?),
        DataType::UInt32 => Cow::Owned(convert(
            values::<UInt32Type>(array),
            name,
            |v| i32::try_from(v).ok(),
            fits,
        )?),
        DataType::UInt64 => Cow::Owned(convert(
            values::<UInt64Type>(array),
            name,
            |v| i32::try_from(v).ok(),
            fits,
        )?),
        DataType::Float64 => Cow::Owned(convert(
            values::<Float64Type>(array),
            name,
            whole_i32,
            fits,
        )?),
        other => return Err(wrong_type(name, other, "an integer column")),
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "checked to be whole and in range first"
)]
fn whole_i32(v: f64) -> Option<i32> {
    (v.fract() == 0.0 && v >= f64::from(i32::MIN) && v <= f64::from(i32::MAX)).then_some(v as i32)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "checked to be whole and in range first"
)]
fn whole_u32(v: f64) -> Option<u32> {
    (v.fract() == 0.0 && v >= 0.0 && v <= f64::from(u32::MAX)).then_some(v as u32)
}

/// A column of codes from 0, as `u32`.
///
/// Signed integers and doubles are converted when they hold a whole number
/// from 0 that fits.
///
/// # Errors
///
/// For a missing column, a null, another type, or a value that does not fit.
pub fn u32s<'a>(batch: &'a RecordBatch, name: &str) -> Result<Cow<'a, [u32]>> {
    let array = column(batch, name)?;
    no_nulls(array, name)?;
    let fits = "a code from 0 that fits a 32-bit unsigned integer";
    Ok(match array.data_type() {
        DataType::UInt32 => Cow::Borrowed(values::<UInt32Type>(array)),
        DataType::UInt8 => Cow::Owned(
            values::<UInt8Type>(array)
                .iter()
                .map(|&v| u32::from(v))
                .collect(),
        ),
        DataType::UInt16 => Cow::Owned(
            values::<UInt16Type>(array)
                .iter()
                .map(|&v| u32::from(v))
                .collect(),
        ),
        DataType::Int32 => Cow::Owned(convert(
            values::<Int32Type>(array),
            name,
            |v| u32::try_from(v).ok(),
            fits,
        )?),
        DataType::Int64 => Cow::Owned(convert(
            values::<Int64Type>(array),
            name,
            |v| u32::try_from(v).ok(),
            fits,
        )?),
        DataType::UInt64 => Cow::Owned(convert(
            values::<UInt64Type>(array),
            name,
            |v| u32::try_from(v).ok(),
            fits,
        )?),
        DataType::Float64 => Cow::Owned(convert(
            values::<Float64Type>(array),
            name,
            whole_u32,
            fits,
        )?),
        other => return Err(wrong_type(name, other, "a column of integer codes")),
    })
}

/// The cluster code of each row, from a column of codes or of labels.
///
/// A column of integers, or of doubles holding whole numbers, is read as
/// codes from 0 by [`u32s`] and used as given. A column of text, or a
/// dictionary of text such as an R factor or a Polars categorical, holds
/// labels, and the labels are numbered from 0 in the order they first appear
/// in the rows. A dictionary is read by the text of its values, not by its
/// keys or the order of its levels.
///
/// # Errors
///
/// For a missing column, a null, another type, or a code that does not fit.
pub fn clusters<'a>(batch: &'a RecordBatch, name: &str) -> Result<Cow<'a, [u32]>> {
    let array = column(batch, name)?;
    no_nulls(array, name)?;
    let rows: Vec<&str> = match array.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => texts(array, name)?,
        DataType::Dictionary(_, _) => {
            let dictionary = array.as_any_dictionary();
            let values = texts(dictionary.values(), name)?;
            dictionary
                .normalized_keys()
                .iter()
                .map(|&key| values[key])
                .collect()
        }
        DataType::Boolean => {
            return Err(wrong_type(
                name,
                array.data_type(),
                "a column of integer codes or of text labels",
            ));
        }
        _ => return u32s(batch, name),
    };
    let mut index: HashMap<&str, u32> = HashMap::new();
    Ok(Cow::Owned(
        rows.iter()
            .map(|&label| {
                let next = code(index.len());
                *index.entry(label).or_insert(next)
            })
            .collect(),
    ))
}

/// A Boolean column.
///
/// # Errors
///
/// For a missing column, a null or another type.
pub fn bools(batch: &RecordBatch, name: &str) -> Result<Vec<bool>> {
    let array = column(batch, name)?;
    no_nulls(array, name)?;
    match array.data_type() {
        DataType::Boolean => Ok(array.as_boolean().values().iter().collect()),
        other => Err(wrong_type(name, other, "a Boolean column")),
    }
}

/// The levels of a grouping column: a code per row and the label of each
/// code, in the column's order.
///
/// Integers are ordered by value, Booleans false before true, and text by its
/// bytes. A dictionary column, such as an R factor or a Polars categorical,
/// keeps the order of its dictionary, so a factor's levels come in the order
/// it declares. Only the levels that occur are kept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Levels {
    pub codes: Vec<u32>,
    pub labels: Vec<String>,
}

/// The levels of the grouping column `name`.
///
/// # Errors
///
/// For a missing column, a null, or a type that is not integer, Boolean,
/// text or a dictionary of text.
pub fn levels(batch: &RecordBatch, name: &str) -> Result<Levels> {
    let array = column(batch, name)?;
    no_nulls(array, name)?;
    let ordered = match array.data_type() {
        DataType::Boolean => {
            let flags: Vec<i64> = array.as_boolean().values().iter().map(i64::from).collect();
            let out = by_integer(&flags);
            let labels = out
                .labels
                .iter()
                .map(|label| if label == "1" { "true" } else { "false" }.to_owned())
                .collect();
            Levels { labels, ..out }
        }
        DataType::Int8 => by_integer(&widen(values::<Int8Type>(array))),
        DataType::Int16 => by_integer(&widen(values::<Int16Type>(array))),
        DataType::Int32 => by_integer(&widen(values::<Int32Type>(array))),
        DataType::Int64 => by_integer(values::<Int64Type>(array)),
        DataType::UInt8 => by_integer(&widen(values::<UInt8Type>(array))),
        DataType::UInt16 => by_integer(&widen(values::<UInt16Type>(array))),
        DataType::UInt32 => by_integer(&widen(values::<UInt32Type>(array))),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            let texts = texts(array, name)?;
            let mut labels: Vec<&str> = texts.clone();
            labels.sort_unstable();
            labels.dedup();
            by_label(&texts, &labels)
        }
        DataType::Dictionary(_, _) => {
            let dictionary = array.as_any_dictionary();
            let values = texts(dictionary.values(), name)?;
            let keys = dictionary.normalized_keys();
            let rows: Vec<&str> = keys.iter().map(|&key| values[key]).collect();
            let mut labels: Vec<&str> = Vec::new();
            for value in &values {
                if !labels.contains(value) {
                    labels.push(value);
                }
            }
            by_label(&rows, &labels)
        }
        other => {
            return Err(wrong_type(
                name,
                other,
                "a grouping column of integers, Booleans, text or a dictionary of text",
            ));
        }
    };
    Ok(only_present(ordered))
}

fn widen<T: Copy + Into<i64>>(values: &[T]) -> Vec<i64> {
    values.iter().map(|&v| v.into()).collect()
}

fn by_integer(values: &[i64]) -> Levels {
    let mut distinct = values.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    let codes = values
        .iter()
        .map(|v| code(distinct.binary_search(v).expect("every value is a level")))
        .collect();
    Levels {
        codes,
        labels: distinct.iter().map(ToString::to_string).collect(),
    }
}

fn by_label(rows: &[&str], labels: &[&str]) -> Levels {
    let index: HashMap<&str, u32> = labels
        .iter()
        .enumerate()
        .map(|(i, &label)| (label, code(i)))
        .collect();
    Levels {
        codes: rows.iter().map(|row| index[row]).collect(),
        labels: labels.iter().map(|&label| label.to_owned()).collect(),
    }
}

fn code(i: usize) -> u32 {
    u32::try_from(i).expect("fewer levels than rows, and rows are numbered by u32")
}

/// Drops the labels no row has, keeping the order of the rest.
fn only_present(levels: Levels) -> Levels {
    let mut used = vec![false; levels.labels.len()];
    for &c in &levels.codes {
        used[c as usize] = true;
    }
    if used.iter().all(|&u| u) {
        return levels;
    }
    let mut renumber = vec![0u32; used.len()];
    let mut labels = Vec::new();
    for (old, label) in levels.labels.into_iter().enumerate() {
        if used[old] {
            renumber[old] = code(labels.len());
            labels.push(label);
        }
    }
    Levels {
        codes: levels.codes.iter().map(|&c| renumber[c as usize]).collect(),
        labels,
    }
}

/// The values of a text array, of any of Arrow's three text types.
fn texts<'a>(array: &'a dyn Array, name: &str) -> Result<Vec<&'a str>> {
    let all = |iter: &mut dyn Iterator<Item = Option<&'a str>>| -> Result<Vec<&'a str>> {
        iter.map(|value| {
            value.ok_or_else(|| Error::input(format!("column {name} has a null level")))
        })
        .collect()
    };
    match array.data_type() {
        DataType::Utf8 => all(&mut array.as_string::<i32>().iter()),
        DataType::LargeUtf8 => all(&mut array.as_string::<i64>().iter()),
        DataType::Utf8View => all(&mut array.as_string_view().iter()),
        other => Err(wrong_type(name, other, "text")),
    }
}

/// A dense code of each row's stratum, the combination of its levels of
/// `columns`, from 0.
///
/// # Errors
///
/// As [`levels`] for each column.
pub fn strata(batch: &RecordBatch, columns: &[String]) -> Result<Vec<u32>> {
    let levels = columns
        .iter()
        .map(|name| levels(batch, name))
        .collect::<Result<Vec<_>>>()?;
    let keys: Vec<Vec<u32>> = (0..batch.num_rows())
        .map(|row| levels.iter().map(|l| l.codes[row]).collect())
        .collect();
    let mut codes = std::collections::BTreeMap::new();
    for key in &keys {
        codes.entry(key.clone()).or_insert(0u32);
    }
    for (i, value) in codes.values_mut().enumerate() {
        *value = code(i);
    }
    Ok(keys.iter().map(|key| codes[key]).collect())
}

/// The levels of the grouping column `name` on the rows where `keep` holds,
/// with the codes of those rows only, in their order. The other rows are not
/// read and may be null.
///
/// # Errors
///
/// As [`levels`] for the rows kept.
pub fn levels_of(batch: &RecordBatch, name: &str, keep: &[bool]) -> Result<Levels> {
    let array = column(batch, name)?;
    let mask = arrow_array::BooleanArray::from(keep.to_vec());
    let kept = arrow_select::filter::filter(array.as_ref(), &mask)
        .map_err(|error| Error::input(format!("column {name}: {error}")))?;
    let sub = RecordBatch::try_from_iter([(name, kept)])
        .map_err(|error| Error::input(format!("column {name}: {error}")))?;
    levels(&sub, name)
}

/// A float column with nulls, for results.
pub(crate) fn optional_f64s(values: Vec<Option<f64>>) -> ArrayRef {
    std::sync::Arc::new(PrimitiveArray::<Float64Type>::from(values))
}

/// The rows of `name` that are not null, and the column taken to them as a
/// frame of its own, for the readers above.
fn present(batch: &RecordBatch, name: &str) -> Result<(Vec<bool>, RecordBatch)> {
    let array = column(batch, name)?;
    let keep: Vec<bool> = match array.logical_nulls() {
        Some(nulls) => nulls.iter().collect(),
        None => vec![true; array.len()],
    };
    let mask = arrow_array::BooleanArray::from(keep.clone());
    let kept = arrow_select::filter::filter(array.as_ref(), &mask)
        .map_err(|error| Error::input(format!("column {name}: {error}")))?;
    let sub = RecordBatch::try_from_iter([(name, kept)])
        .map_err(|error| Error::input(format!("column {name}: {error}")))?;
    Ok((keep, sub))
}

/// Puts the values of the rows kept back in their rows, `None` elsewhere.
fn scatter<T: Copy>(keep: &[bool], values: &[T]) -> Vec<Option<T>> {
    let mut values = values.iter();
    keep.iter()
        .map(|&kept| kept.then(|| *values.next().expect("one value per row kept")))
        .collect()
}

/// A column whose null marks a value that is not observed: a double column
/// as [`f64s`] reads it, or a Boolean one as 0 and 1, with `None` for a null.
///
/// # Errors
///
/// For a missing column, another type, or a value [`f64s`] refuses.
pub fn observed_f64s(batch: &RecordBatch, name: &str) -> Result<Vec<Option<f64>>> {
    let (keep, sub) = present(batch, name)?;
    let values: Vec<f64> = if matches!(sub.column(0).data_type(), DataType::Boolean) {
        bools(&sub, name)?
            .into_iter()
            .map(|b| f64::from(u8::from(b)))
            .collect()
    } else {
        f64s(&sub, name)?.into_owned()
    };
    Ok(scatter(&keep, &values))
}

/// A Boolean column whose null marks a value that is not observed, with
/// `None` for a null.
///
/// # Errors
///
/// For a missing column or another type.
pub fn observed_bools(batch: &RecordBatch, name: &str) -> Result<Vec<Option<bool>>> {
    let array = column(batch, name)?;
    match array.data_type() {
        DataType::Boolean => Ok(array.as_boolean().iter().collect()),
        other => Err(wrong_type(name, other, "a Boolean column")),
    }
}

/// A grouping column whose null puts a row in no group: the levels of the
/// rows that have one, as [`levels`] orders them, and each row's code.
///
/// # Errors
///
/// As [`levels`] for the rows that are not null.
pub fn group_levels(batch: &RecordBatch, name: &str) -> Result<(Vec<Option<u32>>, Vec<String>)> {
    let (keep, sub) = present(batch, name)?;
    let levels = levels(&sub, name)?;
    Ok((scatter(&keep, &levels.codes), levels.labels))
}

/// The text column `name`, which holds no null.
///
/// # Errors
///
/// For a missing column, a null, or a type that is not text.
pub fn strings(batch: &RecordBatch, name: &str) -> Result<Vec<String>> {
    let array = column(batch, name)?;
    no_nulls(array, name)?;
    Ok(texts(array.as_ref(), name)?
        .into_iter()
        .map(str::to_owned)
        .collect())
}

/// A list column of doubles, such as the draws of a result: per row the
/// list, `None` for a null row, and in a list `None` for a null value. A NaN
/// value is read as null.
///
/// # Errors
///
/// For a missing column, or one that is not a list of doubles.
pub fn double_lists(batch: &RecordBatch, name: &str) -> Result<Vec<Option<Vec<Option<f64>>>>> {
    let array = column(batch, name)?;
    let rows: Vec<Option<ArrayRef>> = match array.data_type() {
        DataType::List(_) => array.as_list::<i32>().iter().collect(),
        DataType::LargeList(_) => array.as_list::<i64>().iter().collect(),
        DataType::FixedSizeList(_, _) => array.as_fixed_size_list().iter().collect(),
        DataType::ListView(_) => array.as_list_view::<i32>().iter().collect(),
        DataType::LargeListView(_) => array.as_list_view::<i64>().iter().collect(),
        other => return Err(wrong_type(name, other, "a list of doubles")),
    };
    rows.into_iter()
        .map(|row| {
            row.map(|values| match values.data_type() {
                DataType::Float64 => Ok(values
                    .as_primitive::<Float64Type>()
                    .iter()
                    .map(|value| value.filter(|v| !v.is_nan()))
                    .collect()),
                other => Err(wrong_type(name, other, "a list of doubles")),
            })
            .transpose()
        })
        .collect()
}
