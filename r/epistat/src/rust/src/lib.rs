//! The R layer over `epistat_bindings`, with frames crossing as nanoarrow
//! array streams.
//!
//! Each returns a list. On success it holds `value`; on refusal it holds
//! `error`, the message, `kind`, and `code`, the epistat concept such as
//! `fit.not_converged` or `NULL`, which the R wrappers raise as a condition
//! of the classes of the kind and the concept. Returning an `Err` would also
//! reach R as an error, but extendr raises it through a panic whose report is
//! printed to the console.

use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use epistat_bindings::{Error, c_data, spec};
use extendr_api::prelude::*;

fn refused(error: &Error) -> List {
    let code: Robj = error.code_str().map_or_else(|| ().into(), Into::into);
    list!(
        error = error.message.as_str(),
        kind = error.kind.name(),
        code = code
    )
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

/// Runs the estimator `kind` on the streams `frames`, named by `names`, with
/// the parameters `params`, a TOML table, and writes the result into the
/// empty stream `out`.
/// @noRd
#[extendr]
fn estimate_streams(kind: &str, names: Vec<String>, frames: List, params: &str, out: Robj) -> List {
    let run = || -> std::result::Result<(), Error> {
        let output = stream_of(&out, "the result")?;
        let mut batches = Vec::with_capacity(names.len());
        for (name, frame) in names.iter().zip(frames.values()) {
            let input = stream_of(&frame, &format!("the frame {name}"))?;
            #[expect(
                unsafe_code,
                reason = "the streams are nanoarrow's, owned by the R wrapper"
            )]
            // SAFETY: `input` is a live stream the R wrapper made for this
            // call and does not read again; the import leaves it released.
            let batch = unsafe { c_data::import_stream(input)? };
            batches.push((name.as_str(), batch));
        }
        let borrowed: Vec<(&str, &arrow_array::RecordBatch)> =
            batches.iter().map(|(name, batch)| (*name, batch)).collect();
        let result = epistat_bindings::estimate(kind, &borrowed, params)?;
        #[expect(
            unsafe_code,
            reason = "the stream is nanoarrow's, owned by the R wrapper"
        )]
        // SAFETY: `output` was allocated empty by the wrapper, so nothing
        // live is overwritten.
        unsafe {
            c_data::export_stream_into(result, output)
        }
    };
    match run() {
        Ok(()) => done(true),
        Err(error) => refused(&error),
    }
}

/// The kinds `estimate_streams` runs.
/// @noRd
#[extendr]
fn kinds_list() -> Vec<String> {
    epistat_bindings::KINDS
        .iter()
        .map(|&k| k.to_owned())
        .collect()
}

/// What the estimator `kind` reads and returns, as JSON.
/// @noRd
#[extendr]
fn describe_json(kind: &str) -> List {
    let described = epistat_bindings::describe(kind).and_then(|description| {
        serde_json::to_string(&description).map_err(|error| Error::input(error.to_string()))
    });
    match described {
        Ok(json) => done(json),
        Err(error) => refused(&error),
    }
}

extendr_module! {
    mod epistat;
    fn spec_json;
    fn plan_json;
    fn estimate_streams;
    fn kinds_list;
    fn describe_json;
}
