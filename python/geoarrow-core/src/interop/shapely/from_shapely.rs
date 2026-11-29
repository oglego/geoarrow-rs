use std::sync::Arc;

use crate::constructors::array::{
    linestrings, multilinestrings, multipoints, multipolygons, points, polygons,
};
use crate::interop::shapely::utils::import_shapely;
use crate::interop::utils::new_metadata;
use arrow_array::builder::BinaryBuilder;
use geoarrow_array::array::WkbArray;
use geoarrow_schema::{GeometryType, Metadata};
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::pybacked::{PyBackedBytes, PyBackedStr};
use pyo3::types::{PyDict, PyList, PySlice, PyTuple};
use pyo3::{IntoPyObjectExt, PyAny};
use pyo3_geoarrow::{PyCoordType, PyCrs, PyEdges, PyGeoArray, PyGeoArrowResult, PyGeoChunkedArray};

#[derive(Debug, Default, Clone, Copy)]
pub(crate) enum ShapelyConversionMethod {
    Ragged,
    #[default]
    Wkb,
}

impl<'a, 'py> FromPyObject<'a, 'py> for ShapelyConversionMethod {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let s = ob.extract::<PyBackedStr>()?.to_lowercase();
        match s.as_str() {
            "wkb" => Ok(Self::Wkb),
            "ragged" | "native" => Ok(Self::Ragged),
            _ => Err(PyValueError::new_err("Unexpected conversion method")),
        }
    }
}

/// Convert Shapely geometries to GeoArrow.
///
/// If `chunk_size` is `None`, returns a `GeoArray`. Otherwise the input is split into
/// slices of at most `chunk_size` geometries, each slice is converted independently, and a
/// `GeoChunkedArray` is returned.
#[pyfunction]
#[pyo3(
    signature = (input, *, crs = None, edges = None, method = ShapelyConversionMethod::Wkb, coord_type = None, chunk_size = None),
    text_signature = "(input, *, crs = None, edges = None, method = 'wkb', coord_type = None, chunk_size = None)")
]
pub(crate) fn from_shapely(
    py: Python,
    input: &Bound<PyAny>,
    crs: Option<PyCrs>,
    edges: Option<PyEdges>,
    method: ShapelyConversionMethod,
    coord_type: Option<PyCoordType>,
    chunk_size: Option<usize>,
) -> PyGeoArrowResult<Py<PyAny>> {
    match chunk_size {
        None => {
            let array = from_shapely_chunk(py, input, crs, edges, method, coord_type)?;
            let array = downcast_if_wkb(py, array, method, coord_type)?;
            Ok(array.into_py_any(py)?)
        }
        Some(chunk_size) => {
            from_shapely_chunked(py, input, crs, edges, method, coord_type, chunk_size)
        }
    }
}

/// Convert `input` in slices of `chunk_size` and assemble the result into a chunked array.
///
/// Each chunk is converted without downcasting, and the downcast is applied once to the
/// whole chunked array. Downcasting each chunk independently could produce chunks with
/// different data types (e.g. `Point` for one chunk and `MultiPoint` for another), which
/// cannot be combined into a single chunked array.
fn from_shapely_chunked(
    py: Python,
    input: &Bound<PyAny>,
    crs: Option<PyCrs>,
    edges: Option<PyEdges>,
    method: ShapelyConversionMethod,
    coord_type: Option<PyCoordType>,
    chunk_size: usize,
) -> PyGeoArrowResult<Py<PyAny>> {
    if chunk_size == 0 {
        return Err(PyValueError::new_err("chunk_size must be greater than 0").into());
    }

    let len = input.len()?;

    // Always produce at least one (possibly empty) chunk so that the chunked array has a
    // data type.
    let ranges: Vec<(usize, usize)> = if len == 0 {
        vec![(0, 0)]
    } else {
        (0..len)
            .step_by(chunk_size)
            .map(|start| (start, (start + chunk_size).min(len)))
            .collect()
    };

    let mut chunks = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        let slice = PySlice::new(py, start as isize, end as isize, 1);
        let mut chunk_input = input.get_item(slice)?;
        // Slicing a list returns a list, which shapely functions do not accept as an
        // array; convert to a numpy array so that behavior matches the unchunked path.
        if chunk_input.is_instance_of::<PyList>() {
            chunk_input = py
                .import(intern!(py, "numpy"))?
                .call_method1(intern!(py, "asarray"), (chunk_input,))?;
        }
        let chunk = from_shapely_chunk(py, &chunk_input, crs.clone(), edges, method, coord_type)?;
        chunks.push(chunk.into_inner());
    }

    let chunked = PyGeoChunkedArray::from_arrays(chunks)?.into_bound_py_any(py)?;
    match method {
        ShapelyConversionMethod::Wkb => {
            let kwargs = PyDict::new(py);
            if let Some(ctype) = coord_type {
                kwargs.set_item("coord_type", ctype)?;
            }
            Ok(chunked
                .call_method(intern!(py, "downcast"), (), Some(&kwargs))?
                .unbind())
        }
        // The ragged path already produces a native array type.
        ShapelyConversionMethod::Ragged => Ok(chunked.unbind()),
    }
}

/// Convert a single (unchunked) Shapely array. For the WKB method, the output is a generic
/// geometry array that has not yet been downcast.
fn from_shapely_chunk(
    py: Python,
    input: &Bound<PyAny>,
    crs: Option<PyCrs>,
    edges: Option<PyEdges>,
    method: ShapelyConversionMethod,
    coord_type: Option<PyCoordType>,
) -> PyGeoArrowResult<PyGeoArray> {
    match method {
        ShapelyConversionMethod::Wkb => from_shapely_via_wkb(py, input, crs, edges, coord_type),
        ShapelyConversionMethod::Ragged => from_shapely_via_ragged(py, input, crs, edges),
    }
}

/// Apply the Python-exposed `downcast` method to the output of the WKB method.
fn downcast_if_wkb<'py>(
    py: Python<'py>,
    array: PyGeoArray,
    method: ShapelyConversionMethod,
    coord_type: Option<PyCoordType>,
) -> PyGeoArrowResult<Bound<'py, PyAny>> {
    let py_geo_arr = array.into_bound_py_any(py)?;
    match method {
        ShapelyConversionMethod::Wkb => {
            let kwargs = PyDict::new(py);
            if let Some(ctype) = coord_type {
                kwargs.set_item("coord_type", ctype)?;
            }
            Ok(py_geo_arr.call_method(intern!(py, "downcast"), (), Some(&kwargs))?)
        }
        ShapelyConversionMethod::Ragged => Ok(py_geo_arr),
    }
}

fn from_shapely_via_wkb(
    py: Python,
    input: &Bound<PyAny>,
    crs: Option<PyCrs>,
    edges: Option<PyEdges>,
    coord_type: Option<PyCoordType>,
) -> PyGeoArrowResult<PyGeoArray> {
    let metadata = new_metadata(crs, edges);

    let wkb_arr = make_wkb_arr(py, input, metadata.clone())?;
    let to_type = GeometryType::new(metadata)
        .with_coord_type(coord_type.map(|c| c.into()).unwrap_or_default());
    let geom_arr = geoarrow_array::cast::from_wkb(&wkb_arr, to_type.into())?;
    Ok(PyGeoArray::new(geom_arr))
}

fn make_wkb_arr(
    py: Python,
    input: &Bound<PyAny>,
    metadata: Arc<Metadata>,
) -> PyGeoArrowResult<WkbArray> {
    let shapely_mod = import_shapely(py)?;
    let wkb_result = call_to_wkb(py, &shapely_mod, input)?;

    // TODO: use new WKB/WKT direct builder APIs
    // https://github.com/geoarrow/geoarrow-rs/issues/1349
    let mut builder = BinaryBuilder::with_capacity(wkb_result.len()?, 0);

    for item in wkb_result.try_iter()? {
        let buf = item?.extract::<PyBackedBytes>()?;
        builder.append_value(buf.as_ref());
    }

    Ok(WkbArray::new(builder.finish(), metadata))
}

/// Call shapely.to_wkb
fn call_to_wkb<'a>(
    py: Python<'a>,
    shapely_mod: &'a Bound<PyModule>,
    input: &'a Bound<PyAny>,
) -> PyGeoArrowResult<Bound<'a, PyAny>> {
    let args = (input,);

    let kwargs = PyDict::new(py);
    kwargs.set_item("output_dimension", 2)?;
    kwargs.set_item("include_srid", false)?;
    kwargs.set_item("flavor", "iso")?;

    Ok(shapely_mod.call_method(intern!(py, "to_wkb"), args, Some(&kwargs))?)
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ShapelyGeometryType {
    Point,
    LineString,
    Polygon,
    MultiPoint,
    MultiLineString,
    MultiPolygon,
}

impl<'a, 'py> FromPyObject<'a, 'py> for ShapelyGeometryType {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        match ob.extract::<isize>()? {
            0 => Ok(Self::Point),
            1 => Ok(Self::LineString),
            3 => Ok(Self::Polygon),
            4 => Ok(Self::MultiPoint),
            5 => Ok(Self::MultiLineString),
            6 => Ok(Self::MultiPolygon),
            _ => Err(PyValueError::new_err(format!(
                "Unexpected or unsupported geometry type: {}",
                ob.repr()?
            ))),
        }
    }
}

fn from_shapely_via_ragged(
    py: Python,
    input: &Bound<PyAny>,
    crs: Option<PyCrs>,
    edges: Option<PyEdges>,
) -> PyGeoArrowResult<PyGeoArray> {
    let numpy_mod = py.import(intern!(py, "numpy"))?;
    let shapely_mod = import_shapely(py)?;
    let kwargs = PyDict::new(py);

    let (geom_type, coords, offsets) = shapely_mod
        .call_method(intern!(py, "to_ragged_array"), (input,), Some(&kwargs))?
        .extract::<(ShapelyGeometryType, Bound<PyAny>, Py<PyAny>)>()?;

    let coords = numpy_mod.call_method1(
        intern!(py, "ascontiguousarray"),
        PyTuple::new(py, vec![coords])?,
    )?;

    match geom_type {
        ShapelyGeometryType::Point => points(coords.extract()?, crs, edges),
        ShapelyGeometryType::LineString => {
            let (geom_offsets,) = offsets.extract::<(Bound<PyAny>,)>(py)?;
            linestrings(coords.extract()?, geom_offsets.extract()?, crs, edges)
        }
        ShapelyGeometryType::Polygon => {
            let (ring_offsets, geom_offsets) =
                offsets.extract::<(Bound<PyAny>, Bound<PyAny>)>(py)?;

            polygons(
                coords.extract()?,
                geom_offsets.extract()?,
                ring_offsets.extract()?,
                crs,
                edges,
            )
        }
        ShapelyGeometryType::MultiPoint => {
            let (geom_offsets,) = offsets.extract::<(Bound<PyAny>,)>(py)?;
            multipoints(coords.extract()?, geom_offsets.extract()?, crs, edges)
        }
        ShapelyGeometryType::MultiLineString => {
            let (ring_offsets, geom_offsets) =
                offsets.extract::<(Bound<PyAny>, Bound<PyAny>)>(py)?;
            multilinestrings(
                coords.extract()?,
                geom_offsets.extract()?,
                ring_offsets.extract()?,
                crs,
                edges,
            )
        }
        ShapelyGeometryType::MultiPolygon => {
            let (ring_offsets, polygon_offsets, geom_offsets) =
                offsets.extract::<(Bound<PyAny>, Bound<PyAny>, Bound<PyAny>)>(py)?;

            multipolygons(
                coords.extract()?,
                geom_offsets.extract()?,
                polygon_offsets.extract()?,
                ring_offsets.extract()?,
                crs,
                edges,
            )
        }
    }
}
