//! The Python layer over `epistat_bindings`, with frames crossing through
//! the Arrow PyCapsule interface.
//!
//! `read_spec` reads a specification and returns it as JSON, and `plan_spec`
//! returns the calls it implies as JSON. `estimate` runs an estimator on
//! objects of the Arrow PyCapsule interface and returns an object of the
//! same interface; `kinds` and `describe` list the estimators and say what
//! each reads and returns. The package depends on no frame library: the
//! caller wraps the result in the one it uses. The Python package in
//! `epistat/` wraps these functions.

use std::ffi::CString;

use arrow_array::RecordBatch;
use arrow_array::ffi::FFI_ArrowSchema;
use epistat_bindings::{Concept, Error, Kind, c_data, spec};
use pyo3::create_exception;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict};

create_exception!(
    _native,
    SpecError,
    PyValueError,
    "A study specification that is not valid."
);
create_exception!(
    _native,
    InputError,
    PyValueError,
    "A frame or parameter a call refuses."
);
create_exception!(
    _native,
    UnsupportedError,
    PyNotImplementedError,
    "Something this version does not do yet."
);
create_exception!(
    _native,
    RefusedFit,
    PyRuntimeError,
    "A fit computed a result and refuses to return it as trusted."
);
create_exception!(
    _native,
    NotConverged,
    RefusedFit,
    "A fit that did not converge."
);
create_exception!(
    _native,
    Separation,
    RefusedFit,
    "A fit with separation, or a monotone likelihood."
);
create_exception!(
    _native,
    CellsFailed,
    RefusedFit,
    "An estimate whose cells failed or were refused."
);
create_exception!(
    _native,
    AlmostSolved,
    RefusedFit,
    "A program that ended almost, not fully, solved."
);
create_exception!(
    _native,
    LimitReached,
    RefusedFit,
    "A search stopped at a node or time limit before proving its solution optimal."
);
create_exception!(
    _native,
    OffTable,
    RefusedFit,
    "Follow-up time that lies off a rate table."
);
create_exception!(
    _native,
    UndefinedError,
    PyRuntimeError,
    "An estimand that is undefined for the data, as a ratio over no events."
);
create_exception!(
    _native,
    NumericalError,
    PyRuntimeError,
    "A computation that failed on accepted data: a singular system, an infeasible program."
);

// See the note on mimalloc in Cargo.toml.
#[cfg(windows)]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

const STREAM: &std::ffi::CStr = c"arrow_array_stream";
const SCHEMA: &std::ffi::CStr = c"arrow_schema";
const ARRAY: &std::ffi::CStr = c"arrow_array";

/// The exception of `error`, its class chosen by its kind and, for a
/// refused fit, by its concept, with the concept's code, or None, as its
/// attribute `code`.
fn raised(error: Error) -> PyErr {
    let code = error.code_str();
    let message = error.message;
    let raised = match error.kind {
        Kind::Spec => SpecError::new_err(message),
        Kind::Input => InputError::new_err(message),
        Kind::Unsupported => UnsupportedError::new_err(message),
        Kind::Undefined => UndefinedError::new_err(message),
        Kind::Numerical => NumericalError::new_err(message),
        Kind::Refused => match error.code {
            Some(Concept::NotConverged) => NotConverged::new_err(message),
            Some(Concept::Separation) => Separation::new_err(message),
            Some(Concept::CellsFailed) => CellsFailed::new_err(message),
            Some(Concept::AlmostSolved) => AlmostSolved::new_err(message),
            Some(Concept::LimitReached) => LimitReached::new_err(message),
            Some(Concept::OffTable) => OffTable::new_err(message),
            _ => RefusedFit::new_err(message),
        },
    };
    Python::attach(|py| match raised.value(py).setattr("code", code) {
        Ok(()) => raised,
        Err(failed) => failed,
    })
}

/// The specification in `text` as JSON, or the specification of arm `arm`
/// when given.
#[pyfunction]
#[pyo3(signature = (text, arm=None))]
fn read_spec(py: Python<'_>, text: &str, arm: Option<&str>) -> PyResult<String> {
    py.detach(|| {
        let spec = spec::read(text)?;
        match arm {
            Some(name) => spec.arm(name).map(|arm| arm.to_json()),
            None => Ok(spec.to_json()),
        }
    })
    .map_err(raised)
}

/// The calls the specification in `text` implies, or those of arm `arm`
/// when given, as JSON.
#[pyfunction]
#[pyo3(signature = (text, arm=None))]
fn plan_spec(py: Python<'_>, text: &str, arm: Option<&str>) -> PyResult<String> {
    py.detach(|| epistat_bindings::plan::to_json(&spec::read(text)?, arm))
        .map_err(raised)
}

/// Runs the estimator `kind` on `frames` with the parameters `params`, a
/// TOML table.
///
/// `frames` is a dict from frame names to objects of the Arrow PyCapsule
/// interface, or one such object, which is passed as the estimator's first
/// input. An object has `__arrow_c_stream__`, or `__arrow_c_array__` for a
/// single batch.
#[pyfunction]
fn estimate(
    py: Python<'_>,
    kind: &str,
    frames: &Bound<'_, PyAny>,
    params: &str,
) -> PyResult<ArrowFrame> {
    let named: Vec<(String, RecordBatch)> = if let Ok(dict) = frames.cast::<PyDict>() {
        dict.iter()
            .map(|(name, frame)| Ok((name.extract::<String>()?, import(py, &frame)?)))
            .collect::<PyResult<_>>()?
    } else {
        let description = epistat_bindings::describe(kind).map_err(raised)?;
        let name = description
            .inputs
            .first()
            .map_or("rows", |input| input.name);
        vec![(name.to_owned(), import(py, frames)?)]
    };
    let result = py
        .detach(|| {
            let borrowed: Vec<(&str, &RecordBatch)> = named
                .iter()
                .map(|(name, batch)| (name.as_str(), batch))
                .collect();
            epistat_bindings::estimate(kind, &borrowed, params)
        })
        .map_err(raised)?;
    Ok(ArrowFrame { batch: result })
}

/// The kinds `estimate` runs.
#[pyfunction]
fn kinds() -> Vec<&'static str> {
    epistat_bindings::KINDS.to_vec()
}

/// What the estimator `kind` reads and returns, as JSON.
#[pyfunction]
fn describe(kind: &str) -> PyResult<String> {
    let description = epistat_bindings::describe(kind).map_err(raised)?;
    serde_json::to_string(&description).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[expect(
    unsafe_code,
    reason = "the capsules hold Arrow C structures by the PyCapsule interface"
)]
fn import(py: Python<'_>, frame: &Bound<'_, PyAny>) -> PyResult<RecordBatch> {
    if frame.hasattr("__arrow_c_stream__")? {
        let capsule = frame.call_method1("__arrow_c_stream__", (py.None(),))?;
        let capsule = capsule.cast::<PyCapsule>()?;
        let pointer = capsule.pointer_checked(Some(STREAM))?;
        // SAFETY: a capsule named `arrow_array_stream` holds an
        // `ArrowArrayStream`, which the import moves out of, leaving it
        // released for the capsule's destructor.
        return unsafe { c_data::import_stream(pointer.as_ptr().cast()) }.map_err(raised);
    }
    if frame.hasattr("__arrow_c_array__")? {
        let pair = frame.call_method1("__arrow_c_array__", (py.None(),))?;
        let (schema, array): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
        let schema = schema.cast::<PyCapsule>()?.pointer_checked(Some(SCHEMA))?;
        let array = array.cast::<PyCapsule>()?.pointer_checked(Some(ARRAY))?;
        // SAFETY: capsules named `arrow_schema` and `arrow_array` hold an
        // `ArrowSchema` and an `ArrowArray`; the import moves the array out,
        // leaving it released, and only reads the schema.
        return unsafe { c_data::import_array(schema.as_ptr().cast(), array.as_ptr().cast()) }
            .map_err(raised);
    }
    Err(PyTypeError::new_err(format!(
        "the frame must implement the Arrow PyCapsule interface (__arrow_c_stream__ or \
         __arrow_c_array__), as Polars, pyarrow and DuckDB objects do; got {}",
        frame.get_type().name()?
    )))
}

/// A result frame, held in Rust and exported through the Arrow PyCapsule
/// interface, so that any Arrow library can take it over:
/// `polars.DataFrame(result)`, `pyarrow.table(result)`. Each export shares
/// the same buffers.
#[pyclass(module = "epistat._native", name = "ArrowFrame", frozen)]
struct ArrowFrame {
    batch: RecordBatch,
}

fn schema_capsule<'py>(py: Python<'py>, batch: &RecordBatch) -> PyResult<Bound<'py, PyCapsule>> {
    let schema = FFI_ArrowSchema::try_from(batch.schema().as_ref())
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    PyCapsule::new(py, schema, Some(CString::from(SCHEMA)))
}

fn no_requested_schema(requested_schema: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    if requested_schema.is_some_and(|schema| !schema.is_none()) {
        return Err(PyNotImplementedError::new_err(
            "the result is exported in its own schema; cast it after import",
        ));
    }
    Ok(())
}

#[pymethods]
impl ArrowFrame {
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        no_requested_schema(requested_schema)?;
        let stream = c_data::export_stream(self.batch.clone());
        PyCapsule::new(py, stream, Some(CString::from(STREAM)))
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyCapsule>, Bound<'py, PyCapsule>)> {
        no_requested_schema(requested_schema)?;
        let (schema, array) = c_data::export_array(self.batch.clone()).map_err(raised)?;
        Ok((
            PyCapsule::new(py, schema, Some(CString::from(SCHEMA)))?,
            PyCapsule::new(py, array, Some(CString::from(ARRAY)))?,
        ))
    }

    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        schema_capsule(py, &self.batch)
    }

    fn __len__(&self) -> usize {
        self.batch.num_rows()
    }

    /// The names of the columns.
    #[getter]
    fn column_names(&self) -> Vec<String> {
        self.batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "<epistat.ArrowFrame: {} rows; {}>",
            self.batch.num_rows(),
            self.column_names().join(", ")
        )
    }
}

#[pymodule]
#[pyo3(name = "_native")]
fn native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_spec, m)?)?;
    m.add_function(wrap_pyfunction!(plan_spec, m)?)?;
    m.add_function(wrap_pyfunction!(estimate, m)?)?;
    m.add_function(wrap_pyfunction!(kinds, m)?)?;
    m.add_function(wrap_pyfunction!(describe, m)?)?;
    m.add_class::<ArrowFrame>()?;
    m.add("SpecError", m.py().get_type::<SpecError>())?;
    m.add("InputError", m.py().get_type::<InputError>())?;
    m.add("UnsupportedError", m.py().get_type::<UnsupportedError>())?;
    m.add("RefusedFit", m.py().get_type::<RefusedFit>())?;
    m.add("NotConverged", m.py().get_type::<NotConverged>())?;
    m.add("Separation", m.py().get_type::<Separation>())?;
    m.add("CellsFailed", m.py().get_type::<CellsFailed>())?;
    m.add("AlmostSolved", m.py().get_type::<AlmostSolved>())?;
    m.add("LimitReached", m.py().get_type::<LimitReached>())?;
    m.add("OffTable", m.py().get_type::<OffTable>())?;
    m.add("UndefinedError", m.py().get_type::<UndefinedError>())?;
    m.add("NumericalError", m.py().get_type::<NumericalError>())?;
    Ok(())
}
