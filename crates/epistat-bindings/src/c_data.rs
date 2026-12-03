//! Frames across the Arrow C data interface.
//!
//! A frame enters and leaves as an `ArrowArrayStream` of record batches, the
//! form Polars, pyarrow, DuckDB and R's nanoarrow all export and import, or
//! enters as a single struct array with its schema. The buffers are taken
//! over, not copied. A stream of several batches is joined into one, which
//! copies; a Polars frame of one chunk, and an R data frame, arrive as one
//! batch.
//!
//! The import and the export are the only unsafe code of the crate. Each
//! takes a pointer from the Python or R layer, which owns the structure it
//! points to.

#![expect(unsafe_code, reason = "the C data interface hands over raw pointers")]

use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi, to_ffi};
use arrow_array::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow_array::{Array, RecordBatch, RecordBatchIterator, RecordBatchReader, StructArray};
use arrow_schema::DataType;

use crate::error::{Error, Result};

/// Reads the stream `stream` points to into one record batch, and leaves the
/// stream released.
///
/// # Safety
///
/// `stream` points to a valid, initialised `ArrowArrayStream` that nothing
/// else reads while this runs. Its contents are moved out, and the structure
/// left behind is released, so the owner may free it as usual.
///
/// # Errors
///
/// When the stream reports an error or its batches cannot be joined.
pub unsafe fn import_stream(stream: *mut FFI_ArrowArrayStream) -> Result<RecordBatch> {
    if stream.is_null() {
        return Err(Error::input("the frame's Arrow stream is a null pointer"));
    }
    // SAFETY: the caller guarantees a valid stream; `from_raw` moves its
    // contents out and leaves an empty, released structure in its place.
    let reader = unsafe { RecordBatchStreamReader::from_raw(stream) }.map_err(|error| {
        Error::input(format!("the frame's Arrow stream is not readable: {error}"))
    })?;
    let schema = reader.schema();
    let batches = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|error| Error::input(format!("the frame's Arrow stream failed: {error}")))?;
    if batches.is_empty() {
        return Ok(RecordBatch::new_empty(schema));
    }
    match <[RecordBatch; 1]>::try_from(batches) {
        Ok([batch]) => Ok(batch),
        Err(batches) => arrow_select::concat::concat_batches(&schema, &batches)
            .map_err(|error| Error::input(format!("the frame's batches do not join: {error}"))),
    }
}

/// `batch` as a stream of one batch, for the Python or R layer to import.
#[must_use]
pub fn export_stream(batch: RecordBatch) -> FFI_ArrowArrayStream {
    let schema = batch.schema();
    let reader: Box<dyn RecordBatchReader + Send> =
        Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema));
    FFI_ArrowArrayStream::new(reader)
}

/// Writes `batch` as a stream into the structure `out` points to.
///
/// # Safety
///
/// `out` points to writable memory for an `ArrowArrayStream` that holds no
/// live stream, such as one just allocated and released. Whatever it held is
/// overwritten without being released.
///
/// # Errors
///
/// When `out` is a null pointer.
pub unsafe fn export_stream_into(batch: RecordBatch, out: *mut FFI_ArrowArrayStream) -> Result<()> {
    if out.is_null() {
        return Err(Error::input("the result's Arrow stream is a null pointer"));
    }
    // SAFETY: the caller guarantees `out` is writable and holds nothing live.
    unsafe { std::ptr::write(out, export_stream(batch)) };
    Ok(())
}

/// Reads the struct array `array` describes with `schema` as one record
/// batch, and leaves the array released.
///
/// # Safety
///
/// `schema` and `array` point to a valid, initialised `ArrowSchema` and
/// `ArrowArray` that nothing else reads while this runs. The array's contents
/// are moved out and the structure left behind is released; the schema is
/// only read.
///
/// # Errors
///
/// When the array is not a struct array of columns, or has nulls at the top
/// level, which a frame cannot hold.
pub unsafe fn import_array(
    schema: *const FFI_ArrowSchema,
    array: *mut FFI_ArrowArray,
) -> Result<RecordBatch> {
    if schema.is_null() || array.is_null() {
        return Err(Error::input("the frame's Arrow array is a null pointer"));
    }
    // SAFETY: the caller guarantees both structures are valid; `from_raw`
    // moves the array's contents out and leaves it released.
    let data = unsafe {
        let array = FFI_ArrowArray::from_raw(array);
        from_ffi(array, &*schema)
    }
    .map_err(|error| Error::input(format!("the frame's Arrow array is not readable: {error}")))?;
    if !matches!(data.data_type(), DataType::Struct(_)) {
        return Err(Error::input(format!(
            "the frame's Arrow array is {}, and a struct array of columns was expected",
            data.data_type()
        )));
    }
    let columns = StructArray::from(data);
    if columns.null_count() > 0 {
        return Err(Error::input("the frame's Arrow array has null rows"));
    }
    Ok(RecordBatch::from(columns))
}

/// `batch` as one struct array and its schema, for the Python layer's
/// `__arrow_c_array__`.
///
/// # Errors
///
/// When Arrow cannot describe the batch's columns.
pub fn export_array(batch: RecordBatch) -> Result<(FFI_ArrowSchema, FFI_ArrowArray)> {
    let data = StructArray::from(batch).into_data();
    let (array, schema) = to_ffi(&data)
        .map_err(|error| Error::input(format!("the result cannot be exported: {error}")))?;
    Ok((schema, array))
}
