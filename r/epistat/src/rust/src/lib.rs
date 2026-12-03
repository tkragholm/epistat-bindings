//! The R layer: functions over `epistat_bindings`, with frames crossing
//! as nanoarrow array streams.
//!
//! Each returns a list. On success it holds `value`; on refusal it holds
//! `error`, the message, and `kind`, which the R wrappers raise as a
//! condition of class `epistat_<kind>_error`. Returning an `Err` would also
//! reach R as an error, but extendr raises it through a panic whose report is
//! printed to the console.

use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use epistat_bindings::{Error, c_data, spec};
use extendr_api::prelude::*;

fn refused(error: &Error) -> List {
    list!(error = error.message.as_str(), kind = error.kind.name())
}

fn done(value: impl Into<Robj>) -> List {
    list!(value = value.into())
}

/// The specification in `text` as JSON, or that of arm `arm` when it is a
/// string.
/// @noRd
#[extendr]
fn spec_json(text: &str, arm: Robj) -> List {
    let read = spec::read(text).and_then(|spec| match arm.as_str() {
        Some(name) => spec.arm(name).map(|arm| arm.to_json()),
        None => Ok(spec.to_json()),
    });
    match read {
        Ok(json) => done(json),
        Err(error) => refused(&error),
    }
}

/// The calls the specification in `text` implies as JSON, or those of arm
/// `arm` when it is a string.
/// @noRd
#[extendr]
fn plan_json(text: &str, arm: Robj) -> List {
    let planned =
        spec::read(text).and_then(|spec| epistat_bindings::plan::to_json(&spec, arm.as_str()));
    match planned {
        Ok(json) => done(json),
        Err(error) => refused(&error),
    }
}

/// The address of the stream a nanoarrow external pointer holds.
fn stream_of(robj: &Robj, what: &str) -> std::result::Result<*mut FFI_ArrowArrayStream, Error> {
    if robj.rtype() != Rtype::ExternalPtr || !robj.inherits("nanoarrow_array_stream") {
        return Err(Error::input(format!(
            "{what} is not a nanoarrow_array_stream"
        )));
    }
    #[expect(
        unsafe_code,
        reason = "a nanoarrow_array_stream points to an ArrowArrayStream"
    )]
    // SAFETY: the object is an external pointer of nanoarrow's stream class,
    // whose address is its `ArrowArrayStream`.
    let address = unsafe { robj.external_ptr_addr::<FFI_ArrowArrayStream>() };
    Ok(address)
}

/// Runs the call `kind` on the stream `frame` with the parameters `params`, a
/// TOML table, and writes the result into the empty stream `out`.
/// @noRd
#[extendr]
fn estimate_stream(kind: &str, frame: Robj, params: &str, out: Robj) -> List {
    let run = || -> std::result::Result<(), Error> {
        let input = stream_of(&frame, "the frame")?;
        let output = stream_of(&out, "the result")?;
        #[expect(
            unsafe_code,
            reason = "the streams are nanoarrow's, owned by the R wrapper"
        )]
        // SAFETY: `input` is a live stream the R wrapper made for this call
        // and does not read again; the import leaves it released. `output`
        // was allocated empty by the wrapper, so nothing live is overwritten.
        unsafe {
            let batch = c_data::import_stream(input)?;
            let result = epistat_bindings::call(kind, &batch, params)?;
            c_data::export_stream_into(result, output)
        }
    };
    match run() {
        Ok(()) => done(true),
        Err(error) => refused(&error),
    }
}

/// The kinds `estimate_stream` runs.
/// @noRd
#[extendr]
fn kinds() -> Vec<String> {
    epistat_bindings::KINDS
        .iter()
        .map(|&k| k.to_owned())
        .collect()
}

extendr_module! {
    mod epistat;
    fn spec_json;
    fn plan_json;
    fn estimate_stream;
    fn kinds;
}
