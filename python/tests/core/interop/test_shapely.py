import contextlib
import pytest
import shapely
import pyarrow as pa
import numpy as np

from geoarrow.rust.core import GeoChunkedArray, from_shapely, points, polygons, from_wkb


@pytest.mark.parametrize("method", ["wkb", "ragged"])
def test_from_points(method):
    coords = np.array([[1, 4], [2, 5]], dtype="float64")
    geoms = shapely.points(coords)
    assert isinstance(geoms, np.ndarray)

    expected = points(coords)

    actual = from_shapely(geoms, method=method, coord_type="interleaved")

    assert actual == expected


@pytest.mark.parametrize("method", ["wkb", "ragged"])
def test_from_polygons(method):
    coords_ = np.array(
        [
            [[0, 3], [2, 3], [2, 5], [0, 5], [0, 3]],
            [[2, 1], [4, 1], [4, 3], [2, 3], [2, 1]],
        ],
        dtype="float64",
    )
    coords = coords_.reshape(-1, 2)
    ring_offsets = np.array([0, 5, 10])
    geom_offsets = np.array([0, 1, 2])

    geoms = shapely.polygons(coords_)
    assert isinstance(geoms, np.ndarray)

    expected = polygons(coords, geom_offsets=geom_offsets, ring_offsets=ring_offsets)

    actual = from_shapely(geoms, method=method, coord_type="interleaved")
    assert actual == expected


@pytest.mark.parametrize("method", ["wkb", "ragged"])
def test_from_geometry(method):
    geoms = np.array([shapely.box(0, 0, 2, 3), shapely.Point([2, 3])])

    responses = {
        "ragged": pytest.raises(ValueError, match="type combination is not supported"),
        "wkb": contextlib.nullcontext(),
    }

    expected = from_wkb(pa.array(shapely.to_wkb(geoms)))

    with responses[method]:
        actual = from_shapely(geoms, method=method)
        assert actual == expected



@pytest.mark.parametrize("method", ["wkb", "ragged"])
def test_from_shapely_chunked_points(method):
    coords = np.arange(10, dtype="float64").reshape(5, 2)
    geoms = shapely.points(coords)

    chunked = from_shapely(geoms, method=method, chunk_size=2)
    assert isinstance(chunked, GeoChunkedArray)
    assert chunked.num_chunks == 3
    assert [len(c) for c in chunked.chunks()] == [2, 2, 1]
    assert len(chunked) == 5

    # Same data as the unchunked conversion
    unchunked = from_shapely(geoms, method=method)
    assert chunked.type == unchunked.type
    assert pa.chunked_array(chunked).combine_chunks() == pa.array(unchunked)


@pytest.mark.parametrize("method", ["wkb", "ragged"])
def test_from_shapely_chunk_size_larger_than_input(method):
    geoms = shapely.points(np.array([[1, 4], [2, 5]], dtype="float64"))
    chunked = from_shapely(geoms, method=method, chunk_size=100)
    assert isinstance(chunked, GeoChunkedArray)
    assert chunked.num_chunks == 1
    assert len(chunked) == 2


def test_from_shapely_chunked_exact_multiple():
    geoms = shapely.points(np.arange(8, dtype="float64").reshape(4, 2))
    chunked = from_shapely(geoms, chunk_size=2)
    assert [len(c) for c in chunked.chunks()] == [2, 2]


def test_from_shapely_chunked_python_list_input():
    geoms = list(shapely.points(np.arange(10, dtype="float64").reshape(5, 2)))
    chunked = from_shapely(geoms, chunk_size=2)
    assert chunked.num_chunks == 3
    assert len(chunked) == 5


def test_from_shapely_chunked_types_differ_across_chunks():
    # The first chunk contains only points and the second only linestrings. Downcasting
    # each chunk independently would give mismatched types; all chunks must share one type.
    geoms = np.array(
        [
            shapely.Point(0, 1),
            shapely.Point(2, 3),
            shapely.LineString([(0, 0), (1, 1)]),
            shapely.LineString([(2, 2), (3, 3)]),
        ]
    )
    chunked = from_shapely(geoms, chunk_size=2)
    assert chunked.num_chunks == 2
    assert chunked.chunk(0).type == chunked.chunk(1).type
    assert chunked.type == from_shapely(geoms).type


def test_from_shapely_chunked_multipoint_downcast_across_chunks():
    # First chunk could downcast to Point; second chunk requires MultiPoint.
    geoms = np.array(
        [
            shapely.MultiPoint([(0, 0)]),
            shapely.MultiPoint([(1, 1)]),
            shapely.MultiPoint([(2, 2), (3, 3)]),
        ]
    )
    chunked = from_shapely(geoms, chunk_size=2)
    assert chunked.chunk(0).type == chunked.chunk(1).type
    assert chunked.type == from_shapely(geoms).type


def test_from_shapely_chunked_crs():
    geoms = shapely.points(np.arange(6, dtype="float64").reshape(3, 2))
    chunked = from_shapely(geoms, crs="EPSG:4326", chunk_size=2)
    for chunk in chunked.chunks():
        assert chunk.type.crs is not None
    assert chunked.type.crs is not None


def test_from_shapely_chunked_coord_type():
    geoms = shapely.points(np.arange(6, dtype="float64").reshape(3, 2))
    chunked = from_shapely(geoms, coord_type="interleaved", chunk_size=2)
    assert chunked.type == from_shapely(geoms, coord_type="interleaved").type


@pytest.mark.parametrize("chunk_size", [0])
def test_from_shapely_invalid_chunk_size(chunk_size):
    geoms = shapely.points(np.array([[1, 4], [2, 5]], dtype="float64"))
    with pytest.raises(ValueError, match="chunk_size"):
        from_shapely(geoms, chunk_size=chunk_size)


def test_from_shapely_chunked_ragged_mixed_chunks_error():
    geoms = np.array(
        [
            shapely.Point(0, 1),
            shapely.Point(2, 3),
            shapely.LineString([(0, 0), (1, 1)]),
            shapely.LineString([(2, 2), (3, 3)]),
        ]
    )
    with pytest.raises(Exception):
        from_shapely(geoms, method="ragged", chunk_size=2)
